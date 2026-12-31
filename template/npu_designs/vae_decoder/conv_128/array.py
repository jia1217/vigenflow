# Fixed tile addresses preserve the buffer layout used by the installed runtime instructions.
import numpy as np
import os
import sys

from ml_dtypes import bfloat16
from aie.extras.context import mlir_mod_ctx
from aie.dialects.aie import *
from aie.dialects.aiex import *
from aie.helpers.dialects.scf import _for as range_
from aie.extras.dialects import arith


# RTP write immediates cannot load from a runtime BO.  Iron emits one
# npu.rtp_write per 32-bit slot with this sentinel; the host replaces
# the low 8 bits with packed A[0:128] before the run.
BIAS_RTP_SENTINEL = 0x7A550000
# Packed bf16, two per i32.  Cin=256 so GN A/B are 128 i32 = 256 bf16.
# Bias stays N=128 (64 i32).
GN_A_RTP_SENTINEL = 0x7A560000
GN_B_RTP_SENTINEL = 0x7A570000


def _bias_rtp_placeholder(word_index):
    return BIAS_RTP_SENTINEL | word_index


def _gn_a_rtp_placeholder(word_index):
    return GN_A_RTP_SENTINEL | word_index


def _gn_b_rtp_placeholder(word_index):
    return GN_B_RTP_SENTINEL | word_index


def single_mat_vect_mult():
    """Fused 3x3 im2row + [M,1152]x[1152,128] GEMM.

    The image is 1024x1024x128 and there is only one N=128 weight panel, so
    every one of the 32 cores is a *spatial* lane: column `col`, row `row`
    owns output image rows col*128 + 4*output_row + row. 

      * a core owns a 64-pixel W block (tile_m = 64) and holds a [64,128]
        accumulator, so one B tile is matmul'd against both 32-pixel halves.
        B is streamed once per 64 output pixels instead of once per 32.
      * raw A is streamed one k-tile wide (64 channels), so the core's raw
        window is [66,64] = 8,448 B and im2row is one load per raw row.
      * the column memtile keeps two 6-row A slabs and multicasts them to the
        four cores below it, so the A fill overlaps the A distribution.

    The per-channel bias is fused: each core seeds its accumulator with
    bias[0:128] instead of zero, so no host-side pass is needed.  The 128 bf16
    values ride in the prefix of sequence argument A; iron bakes placeholder
    RTP immediates that the host overwrites with A[0:128], so changing the
    bias needs no rebuild at all.

    GroupNorm apply is fused into the pre-im2row SiLU: each raw [66,64]
    window becomes silu(x*A[c]+B[c]).  A and B (length Cin=256) are two more
    RTP buffers the host patches the same way.  A=1, B=0 applies
    SiLU without GroupNorm.

    Weights are one compact [9*Cin,128] BFP panel whose K64 tiles are ordered
    [channel chunk][kernel row][kernel col] - the order the cores consume
    them in (the host permutes the prepared file into it).
    """

    dtype_in = np.dtype[bfloat16]
    dtype_out = np.dtype[bfloat16]
    dtype_bfp16 = np.dtype[v8bfp16ebs8]
    input_channels = int(os.environ.get("GN_INPUT_CHANNELS", "128"))
    if input_channels not in (128, 256):
        raise ValueError("Expected 128 or 256 input channels")

    @device(AIEDevice.npu2)
    def device_body():
        tile_m = 64
        tile_k = 64
        tile_n = 128
        rows_per_col = 4
        num_shims = 8

        all_cols = tuple(range(8))
        num_cores = len(all_cols) * rows_per_col

        # A is streamed one k-tile wide (64 channels), not 128. The raw window
        # is [66,64] = 8,448 B, keeping im2row at one load per raw row.
        raw_channels = tile_k
        raw_a_w = tile_m + 2                      # 64 output pixels + 2 W halo
        raw_a_size = raw_a_w * raw_channels       # 4,224 elem = 8,448 B
        packed_half = tile_m // 2                 # 32 pixels per packed tile
        packed_a_size = packed_half * tile_k
        b_tile_size = tile_k * tile_n // 8
        mt_b_size = 128 * tile_n // 8             # two k-tiles per memtile BD
        c_tile_size = tile_m * tile_n             # 8,192 elem = 16,384 B
        bias_elems = tile_n                       # full N, prefix of A
        gn_elems = 256                            # Cin; four 64-channel chunks

        raw_a_ty = np.ndarray[(raw_a_size,), dtype_in]
        packed_a_ty = np.ndarray[(packed_a_size,), dtype_in]
        mt_a_slab_ty = np.ndarray[(6 * raw_a_size,), dtype_in]
        b_tile_ty = np.ndarray[(b_tile_size,), dtype_bfp16]
        mt_b_ty = np.ndarray[(mt_b_size,), dtype_bfp16]
        c_tile_ty = np.ndarray[(c_tile_size,), dtype_out]
        mt_c_group_ty = np.ndarray[(4 * c_tile_size,), dtype_out]
        rtp_ty = np.ndarray[(32,), np.dtype[np.int32]]
        # 64 i32 = 128 bf16, one full N panel of bias per core.
        bias_rtp_ty = np.ndarray[(bias_elems // 2,), np.dtype[np.int32]]
        gn_rtp_ty = np.ndarray[(gn_elems // 2,), np.dtype[np.int32]]

        # (raw, packed, W tap, half) - `half` selects output pixels 0..31 or
        # 32..63 of this core's 64-pixel block.
        im2row_left = external_func(
            "im2row_blockA_left_one_block",
            inputs=[raw_a_ty, packed_a_ty, T.i32(), T.i32()], link_with="mm_own.o")
        im2row_middle = external_func(
            "im2row_blockA_middle_one_block",
            inputs=[raw_a_ty, packed_a_ty, T.i32(), T.i32()], link_with="mm_own.o")
        im2row_right = external_func(
            "im2row_blockA_right_one_block",
            inputs=[raw_a_ty, packed_a_ty, T.i32(), T.i32()], link_with="mm_own.o")
        matmul = external_func(
            "matmul_bf16_f32",
            inputs=[packed_a_ty, b_tile_ty, c_tile_ty, T.i32()], link_with="mm_own.o")
        silu_affine_input = external_func(
            "silu_affine_input",
            # (raw, A, B, k pairs, output rows, boundary lane)
            inputs=[raw_a_ty, gn_rtp_ty, gn_rtp_ty, T.i32(), T.i32(),
                    T.i32()], link_with="mm_own.o")
        init_bias = external_func(
            "init_c_with_bias", inputs=[c_tile_ty, bias_rtp_ty, T.i32()], link_with="mm_own.o")

        tiles = [[tile(col, row) for col in all_cols] for row in range(6)]
        shim_tiles = tiles[0]
        mem_tiles = tiles[1]
        core_tiles = tiles[2:]

        # ---- memtile channel map ----
        # Memtile BDs 0-23 serve even channels and 24-47 odd ones.  Every
        # column here distributes A (4 channels x 6 BDs) *and* drains C
        # (4 x 2 in, 8 out), and column 3 also relays B, so the two pools
        # have to be balanced by hand:
        #   even: S2MM 0 (A in, 2) + S2MM 2,4 (C in, 4) + MM2S 0,2,4 (A, 18)
        #         = 24
        #   odd : S2MM 1,3 (C in, 4) + S2MM 5 (B in, 2) + MM2S 1 (A, 6)
        #         + MM2S 3 (C out, 8) + MM2S 5 (B out, 2) = 22
        a_in_channel = 0
        a_out_channels = (0, 2, 4, 1)
        c_in_channels = (1, 2, 3, 4)
        c_out_channel = 3
        b_in_channel = 5
        b_out_channel = 5
        b_hub_col = 3

        # ---- shim DMA channel allocation ----
        shim_dma_allocation("B_LEFT_SHM_MT", shim_tiles[b_hub_col], DMAChannelDir.MM2S, 1)
        for col in all_cols:
            shim_dma_allocation(f"A{col}_SHM_MT", shim_tiles[col], DMAChannelDir.MM2S, 0)
            shim_dma_allocation(f"C{col}_MT_SHM", shim_tiles[col], DMAChannelDir.S2MM, 0)

        # ---- memtile A slabs: two 6-row windows per column ----
        MTA_prod = [None] * num_shims
        MTA_stage = [None] * num_shims
        MTA_buffers = [None] * num_shims
        for col in all_cols:
            MTA_prod[col] = lock(
                mem_tiles[col], lock_id=0, init=2, sym_name=f"MTA_prod_{col}"
            )
            MTA_stage[col] = [
                lock(
                    mem_tiles[col],
                    lock_id=1 + row,
                    init=0,
                    sym_name=f"MTA_stage_{col}_{row}",
                )
                for row in range(rows_per_col)
            ]
            MTA_buffers[col] = [
                buffer(
                    tile=mem_tiles[col],
                    datatype=mt_a_slab_ty,
                    address=131072 + 65536 * slot, name=f"MTA_{col}_{slot}",
                )
                for slot in range(2)
            ]

        # ---- the single B hub: one N=128 panel for all 32 cores ----
        MTB_prod_lock = lock(
            mem_tiles[b_hub_col], lock_id=9, init=2, sym_name="MTB_prod"
        )
        MTB_con_lock = lock(
            mem_tiles[b_hub_col], lock_id=10, init=0, sym_name="MTB_con"
        )
        MTB_buffers = [
            buffer(tile=mem_tiles[b_hub_col], datatype=mt_b_ty, address=262144 + 65536 * slot, name=f"MTB_{slot}")
            for slot in range(2)
        ]

        # ---- memtile grouped C (all columns) ----
        MTC_groups = [
            [
                buffer(
                    tile=mem_tiles[col],
                    datatype=mt_c_group_ty,
                    address=65536 * group, name=f"MTC_group_{col}_{group}",
                )
                for group in range(2)
            ]
            for col in all_cols
        ]
        MTC_prod = [None] * num_cores
        MTC_con = [None] * num_cores
        for core_id in range(num_cores):
            owner_col = core_id // rows_per_col
            lane = core_id % rows_per_col
            MTC_prod[core_id] = lock(
                mem_tiles[owner_col],
                lock_id=18 + lane,
                init=2,
                sym_name=f"MTC_prod_{core_id}",
            )
            MTC_con[core_id] = lock(
                mem_tiles[owner_col],
                lock_id=22 + lane,
                init=0,
                sym_name=f"MTC_con_{core_id}",
            )

        # ---- compute-tile locks and buffers ----
        raw_a_prod = [None] * num_shims
        raw_a_con = [None] * num_shims
        raw_a_buffers = [None] * num_shims
        b_prod = [None] * num_shims
        b_con = [None] * num_shims
        b_buffers = [None] * num_shims
        c_prod = [None] * num_shims
        c_con = [None] * num_shims
        c_buffers = [None] * num_shims
        packed_a_buffers = [None] * num_shims
        rtp_locks = [None] * num_shims
        rtp_buffers = [None] * num_shims
        bias_rtp_buffers = [None] * num_shims
        gn_a_rtp_buffers = [None] * num_shims
        gn_b_rtp_buffers = [None] * num_shims

        for col in all_cols:
            raw_a_prod[col] = [None] * rows_per_col
            raw_a_con[col] = [None] * rows_per_col
            raw_a_buffers[col] = [None] * rows_per_col
            b_prod[col] = [None] * rows_per_col
            b_con[col] = [None] * rows_per_col
            b_buffers[col] = [None] * rows_per_col
            c_prod[col] = [None] * rows_per_col
            c_con[col] = [None] * rows_per_col
            c_buffers[col] = [None] * rows_per_col
            packed_a_buffers[col] = [None] * rows_per_col
            rtp_locks[col] = [None] * rows_per_col
            rtp_buffers[col] = [None] * rows_per_col
            bias_rtp_buffers[col] = [None] * rows_per_col
            gn_a_rtp_buffers[col] = [None] * rows_per_col
            gn_b_rtp_buffers[col] = [None] * rows_per_col
            for row in range(rows_per_col):
                # One raw A window per core. The memtile double-buffers A.
                raw_a_prod[col][row] = lock(
                    core_tiles[row][col],
                    lock_id=0,
                    init=1,
                    sym_name=f"raw_a_prod_{col}_{row}",
                )
                raw_a_con[col][row] = lock(
                    core_tiles[row][col],
                    lock_id=1,
                    init=0,
                    sym_name=f"raw_a_con_{col}_{row}",
                )
                raw_a_buffers[col][row] = [
                    buffer(
                        tile=core_tiles[row][col],
                        datatype=raw_a_ty,
                        address=4096, name=f"raw_a_{col}_{row}_0",
                    )
                ]
                # Packed BF16 scratch, never DMA'd: one tile per output half.
                packed_a_buffers[col][row] = [
                    buffer(
                        tile=core_tiles[row][col],
                        datatype=packed_a_ty,
                        address=41984 + 16384 * half, name=f"packed_a_{col}_{row}_{half}",
                    )
                    for half in range(2)
                ]
                b_prod[col][row] = lock(
                    core_tiles[row][col],
                    lock_id=2,
                    init=2,
                    sym_name=f"b_prod_{col}_{row}",
                )
                b_con[col][row] = lock(
                    core_tiles[row][col],
                    lock_id=3,
                    init=0,
                    sym_name=f"b_con_{col}_{row}",
                )
                b_buffers[col][row] = [
                    buffer(
                        tile=core_tiles[row][col],
                        datatype=b_tile_ty,
                        address=32768, name=f"b_{col}_{row}_0",
                    ),
                    buffer(
                        tile=core_tiles[row][col],
                        datatype=b_tile_ty,
                        address=49152, name=f"b_{col}_{row}_1",
                    ),
                ]
                c_prod[col][row] = lock(
                    core_tiles[row][col],
                    lock_id=4,
                    init=1,
                    sym_name=f"c_prod_{col}_{row}",
                )
                c_con[col][row] = lock(
                    core_tiles[row][col],
                    lock_id=5,
                    init=0,
                    sym_name=f"c_con_{col}_{row}",
                )
                c_buffers[col][row] = [
                    buffer(
                        tile=core_tiles[row][col],
                        datatype=c_tile_ty,
                        address=16384, name=f"c_{col}_{row}",
                    ),
                ]
                rtp_locks[col][row] = lock(
                    core_tiles[row][col],
                    lock_id=6,
                    init=0,
                    sym_name=f"rtp_lock_{col}_{row}",
                )
                rtp_buffers[col][row] = [
                    buffer(
                        tile=core_tiles[row][col],
                        datatype=rtp_ty,
                        address=13056, name=f"rtp_{col}_{row}",
                        use_write_rtp=True,
                    ),
                ]
                # Written by the same runtime-sequence burst as rtp_buffers
                # and released by the same lock, so one acquire covers both.
                bias_rtp_buffers[col][row] = [
                    buffer(
                        tile=core_tiles[row][col],
                        datatype=bias_rtp_ty,
                        address=62464, name=f"bias_rtp_{col}_{row}",
                        use_write_rtp=True,
                    ),
                ]
                gn_a_rtp_buffers[col][row] = [
                    buffer(
                        tile=core_tiles[row][col],
                        datatype=gn_rtp_ty,
                        address=12544, name=f"gn_a_rtp_{col}_{row}",
                        use_write_rtp=True,
                    ),
                ]
                gn_b_rtp_buffers[col][row] = [
                    buffer(
                        tile=core_tiles[row][col],
                        datatype=gn_rtp_ty,
                        address=46080, name=f"gn_b_rtp_{col}_{row}",
                        use_write_rtp=True,
                    ),
                ]

        def core_id_for(col, row):
            return col * rows_per_col + row

        def c_storage(core_id, slot):
            owner_col = core_id // rows_per_col
            lane = core_id % rows_per_col
            group = lane // 2
            offset = (2 * (lane % 2) + slot) * c_tile_size
            return MTC_groups[owner_col][group], offset

        c_reorder_dimensions = [
            (tile_m // 8, 8 * tile_n),
            (tile_n // 8, 8),
            (8, tile_n),
            (8, 1),
        ]

        # ---- B: one hub column feeds every core ----
        flow(
            shim_tiles[b_hub_col],
            WireBundle.DMA,
            1,
            mem_tiles[b_hub_col],
            WireBundle.DMA,
            b_in_channel,
        )
        for col in all_cols:
            for row in range(rows_per_col):
                flow(
                    mem_tiles[b_hub_col],
                    WireBundle.DMA,
                    b_out_channel,
                    core_tiles[row][col],
                    WireBundle.DMA,
                    1,
                )

        # ---- A: shim -> column memtile -> the four cores in that column ----
        # ---- C: core -> column memtile -> shim ----
        for col in all_cols:
            flow(
                shim_tiles[col],
                WireBundle.DMA,
                0,
                mem_tiles[col],
                WireBundle.DMA,
                a_in_channel,
            )
            for row in range(rows_per_col):
                flow(
                    mem_tiles[col],
                    WireBundle.DMA,
                    a_out_channels[row],
                    core_tiles[row][col],
                    WireBundle.DMA,
                    0,
                )
                flow(
                    core_tiles[row][col],
                    WireBundle.DMA,
                    0,
                    mem_tiles[col],
                    WireBundle.DMA,
                    c_in_channels[row],
                )
            flow(
                mem_tiles[col],
                WireBundle.DMA,
                c_out_channel,
                shim_tiles[col],
                WireBundle.DMA,
                0,
            )

        # ---- memtile DMA ----
        def build_memtile(col):
            is_hub = col == b_hub_col

            @memtile_dma(mem_tiles[col])
            def m(block):
                # Each section is (direction, channel, first BD key, emitter).
                # They are chained in order and the last one falls through to
                # the terminating EndOp block.
                sections = []

                # A in: the shim drops one 6-row slab per channel chunk into
                # the two slots in turn.
                def emit_a_in():
                    for slot in range(2):
                        with block[("a_in", slot)]:
                            use_lock(
                                MTA_prod[col],
                                LockAction.AcquireGreaterEqual,
                                value=1,
                            )
                            dma_bd(
                                MTA_buffers[col][slot],
                                offset=0,
                                transfer_len=6 * raw_a_size,
                            )
                            use_lock(
                                MTA_stage[col][0], LockAction.Release, value=1
                            )
                            next_bd(block[("a_in", (slot + 1) % 2)])

                sections.append(
                    (DMAChannelDir.S2MM, a_in_channel, ("a_in", 0), emit_a_in)
                )

                # A out: core row r takes H taps r, r+1, r+2 of the slab.  The
                # stage locks pass a token down the column so the four
                # channels walk the slab together, and each channel's 6-BD
                # ring (2 slots x 3 taps) stays in phase with the S2MM slot
                # alternation above.
                slot_ring = [(slot, kh) for slot in range(2) for kh in range(3)]

                def make_a_out(row):
                    def emit_a_out():
                        for index, (slot, kh) in enumerate(slot_ring):
                            next_slot, next_kh = slot_ring[
                                (index + 1) % len(slot_ring)
                            ]
                            with block[("a_out", row, slot, kh)]:
                                use_lock(
                                    MTA_stage[col][row],
                                    LockAction.AcquireGreaterEqual,
                                    value=1,
                                )
                                dma_bd(
                                    MTA_buffers[col][slot],
                                    offset=(row + kh) * raw_a_size,
                                    transfer_len=raw_a_size,
                                )
                                if row < rows_per_col - 1:
                                    use_lock(
                                        MTA_stage[col][row + 1],
                                        LockAction.Release,
                                        value=1,
                                    )
                                elif kh < 2:
                                    use_lock(
                                        MTA_stage[col][0],
                                        LockAction.Release,
                                        value=1,
                                    )
                                else:
                                    use_lock(
                                        MTA_prod[col],
                                        LockAction.Release,
                                        value=1,
                                    )
                                next_bd(
                                    block[("a_out", row, next_slot, next_kh)]
                                )

                    return emit_a_out

                for row in range(rows_per_col):
                    sections.append(
                        (
                            DMAChannelDir.MM2S,
                            a_out_channels[row],
                            ("a_out", row, 0, 0),
                            make_a_out(row),
                        )
                    )

                # C in: one channel per core, ping-ponging the two slots the
                # core owns inside its group buffer.  The 8x8 blocked
                # accumulator is unpacked to row-major on the way in.
                def make_c_in(row):
                    core_id = core_id_for(col, row)

                    def emit_c_in():
                        for slot in range(2):
                            c_buffer, c_offset = c_storage(core_id, slot)
                            with block[("c_in", row, slot)]:
                                use_lock(
                                    MTC_prod[core_id],
                                    LockAction.AcquireGreaterEqual,
                                    value=1,
                                )
                                dma_bd(
                                    c_buffer,
                                    offset=c_offset,
                                    transfer_len=c_tile_size,
                                    sizes=[d[0] for d in c_reorder_dimensions], strides=[d[1] for d in c_reorder_dimensions],
                                )
                                use_lock(
                                    MTC_con[core_id],
                                    LockAction.Release,
                                    value=1,
                                )
                                next_bd(block[("c_in", row, (slot + 1) % 2)])

                    return emit_c_in

                for row in range(rows_per_col):
                    sections.append(
                        (
                            DMAChannelDir.S2MM,
                            c_in_channels[row],
                            ("c_in", row, 0),
                            make_c_in(row),
                        )
                    )

                # C out: one wave of four core tiles per output row, then the
                # same four from the other slot.
                c_ring = [
                    (row, slot) for slot in range(2) for row in range(rows_per_col)
                ]

                def emit_c_out():
                    for index, (row, slot) in enumerate(c_ring):
                        core_id = core_id_for(col, row)
                        c_buffer, c_offset = c_storage(core_id, slot)
                        next_row, next_slot = c_ring[(index + 1) % len(c_ring)]
                        with block[("c_out", row, slot)]:
                            use_lock(
                                MTC_con[core_id],
                                LockAction.AcquireGreaterEqual,
                                value=1,
                            )
                            dma_bd(c_buffer, offset=c_offset, transfer_len=c_tile_size)
                            use_lock(
                                MTC_prod[core_id], LockAction.Release, value=1
                            )
                            next_bd(block[("c_out", next_row, next_slot)])

                sections.append(
                    (
                        DMAChannelDir.MM2S,
                        c_out_channel,
                        ("c_out", c_ring[0][0], c_ring[0][1]),
                        emit_c_out,
                    )
                )

                if is_hub:

                    def emit_b_in():
                        for slot in range(2):
                            with block[("b_in", slot)]:
                                use_lock(
                                    MTB_prod_lock,
                                    LockAction.AcquireGreaterEqual,
                                    value=1,
                                )
                                dma_bd(
                                    MTB_buffers[slot], offset=0, transfer_len=mt_b_size
                                )
                                use_lock(
                                    MTB_con_lock, LockAction.Release, value=1
                                )
                                next_bd(block[("b_in", (slot + 1) % 2)])

                    def emit_b_out():
                        for slot in range(2):
                            with block[("b_out", slot)]:
                                use_lock(
                                    MTB_con_lock,
                                    LockAction.AcquireGreaterEqual,
                                    value=1,
                                )
                                dma_bd(
                                    MTB_buffers[slot], offset=0, transfer_len=mt_b_size
                                )
                                use_lock(
                                    MTB_prod_lock, LockAction.Release, value=1
                                )
                                next_bd(block[("b_out", (slot + 1) % 2)])

                    sections.append(
                        (DMAChannelDir.S2MM, b_in_channel, ("b_in", 0), emit_b_in)
                    )
                    sections.append(
                        (
                            DMAChannelDir.MM2S,
                            b_out_channel,
                            ("b_out", 0),
                            emit_b_out,
                        )
                    )

                for index, (direction, channel, first, emitter) in enumerate(
                    sections
                ):
                    chain = (
                        block[("start", index + 1)]
                        if index + 1 < len(sections)
                        else block["end"]
                    )
                    if index == 0:
                        dma_start(
                            direction, channel, dest=block[first], chain=chain
                        )
                    else:
                        with block[("start", index)]:
                            dma_start(
                                direction, channel, dest=block[first], chain=chain
                            )
                    emitter()
                with block["end"]:
                    EndOp()

        for col in all_cols:
            build_memtile(col)

        def emit_core_body(col, row):
            """Identical on every core: im2row the local raw A, then GEMM.

            Each raw chunk carries one k-tile (64 channels) over 66 W pixels.
            For each of the three W taps the core packs both output halves and
            fires two matmuls against the *same* B tile, so B is acquired three
            times per chunk instead of six - half the B traffic per pixel.
            """

            @core(core_tiles[row][col], stack_size=4 * 1024)
            def fused_core():
                for _ in range_(sys.maxsize):
                    int_type = IntegerType.get_signless(32)
                    panel_indices = [
                        arith.constant(index, int_type) for index in range(3)
                    ]
                    halves = [arith.constant(index, int_type) for index in range(2)]
                    # One N=128 panel here, so every core takes panel 0.
                    bias_panel = arith.constant(0, int_type)
                    a_bufs = packed_a_buffers[col][row]
                    c_buf = c_buffers[col][row][0]
                    bias_buf = bias_rtp_buffers[col][row][0]
                    gn_a_buf = gn_a_rtp_buffers[col][row][0]
                    gn_b_buf = gn_b_rtp_buffers[col][row][0]
                    # Lanes whose windows can hold an image-boundary pad row:
                    # the top group's core row 0 reads H = -1, the bottom
                    # group's core row 3 reads H = image_height.
                    spatial_group = col
                    if spatial_group == 0 and row == 0:
                        boundary_lane = 1
                    elif (spatial_group == len(all_cols) - 1
                          and row == rows_per_col - 1):
                        boundary_lane = 2
                    else:
                        boundary_lane = 0
                    boundary_lane = arith.constant(boundary_lane, int_type)

                    def im2row_gemm_chunk(im2row_fn, b_start, input_pairs):
                        # b_start keeps the core's B-slot walk in step with the
                        # DMA's ping-pong: three tiles per chunk is odd, so the
                        # parity flips and chunks must be issued in pairs.
                        raw_buf = raw_a_buffers[col][row][0]
                        use_lock(
                            raw_a_con[col][row],
                            LockAction.AcquireGreaterEqual,
                            value=1,
                        )
                        # Fused GroupNorm apply + SiLU on the raw 66x64
                        # window, before its three W taps are im2row'd.
                        # input_pairs tells the kernel how many 64-channel
                        # chunks a row has (2 at Cin=128, 4 at Cin=256).
                        # output_rows / boundary_lane let the kernel zero the
                        # image-boundary pad windows after this pre-pass.
                        silu_affine_input(
                            raw_buf, gn_a_buf, gn_b_buf, input_pairs,
                            output_rows, boundary_lane
                        )
                        for panel in range(3):
                            for half in range(2):
                                im2row_fn(raw_buf, a_bufs[half],
                                          panel_indices[panel], halves[half])
                            if panel == 2:
                                use_lock(
                                    raw_a_prod[col][row],
                                    LockAction.Release,
                                    value=1,
                                )
                            b_buf = b_buffers[col][row][(b_start + panel) % 2]
                            use_lock(
                                b_con[col][row],
                                LockAction.AcquireGreaterEqual,
                                value=1,
                            )
                            for half in range(2):
                                matmul(a_bufs[half], b_buf, c_buf, halves[half])
                            use_lock(b_prod[col][row], LockAction.Release, value=1)

                    def accumulate_output(im2row_fn, input_pairs):
                        # Chunks are issued in pairs so the B ping-pong parity
                        # is restored at the end of every output row; the pair
                        # count is an RTP, so this core program is the same
                        # binary for Cin=128 (3 pairs) and Cin=256 (6 pairs).
                        use_lock(
                            c_prod[col][row],
                            LockAction.AcquireGreaterEqual,
                            value=1,
                        )
                        init_bias(c_buf, bias_buf, bias_panel)
                        for _input_pair in range_(input_pairs):
                            im2row_gemm_chunk(im2row_fn, 0, input_pairs)
                            im2row_gemm_chunk(im2row_fn, 1, input_pairs)
                        use_lock(c_con[col][row], LockAction.Release, value=1)

                    use_lock(
                        rtp_locks[col][row], LockAction.AcquireGreaterEqual, value=1
                    )
                    middle_pairs = rtp_buffers[col][row][0][0]
                    output_rows = rtp_buffers[col][row][0][1]
                    input_pairs = rtp_buffers[col][row][0][2]
                    for _output_row in range_(output_rows):
                        accumulate_output(im2row_left, input_pairs)
                    for _middle_pair in range_(middle_pairs):
                        for _output_row in range_(output_rows):
                            accumulate_output(im2row_middle, input_pairs)
                        for _output_row in range_(output_rows):
                            accumulate_output(im2row_middle, input_pairs)
                    for _output_row in range_(output_rows):
                        accumulate_output(im2row_right, input_pairs)

        def build_core(col, row):
            @mem(core_tiles[row][col])
            def fused_mem(block):
                # Raw A arrives straight from the column memtile's multicast;
                # every core just receives one k-tile-wide chunk and im2rows it.
                a_in = dma_start(DMAChannelDir.S2MM, 0, dest=block[1], chain=block[3])
                with block[1]:
                    use_lock(
                        raw_a_prod[col][row], LockAction.AcquireGreaterEqual, value=1
                    )
                    dma_bd(raw_a_buffers[col][row][0], offset=0, transfer_len=raw_a_size)
                    use_lock(raw_a_con[col][row], LockAction.Release, value=1)
                    next_bd(block[1])
                with block[3]:
                    b_in = dma_start(DMAChannelDir.S2MM, 1, dest=block[4], chain=block[6])
                with block[4]:
                    use_lock(b_prod[col][row], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(b_buffers[col][row][0], offset=0, transfer_len=b_tile_size)
                    use_lock(b_con[col][row], LockAction.Release, value=1)
                    next_bd(block[5])
                with block[5]:
                    use_lock(b_prod[col][row], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(b_buffers[col][row][1], offset=0, transfer_len=b_tile_size)
                    use_lock(b_con[col][row], LockAction.Release, value=1)
                    next_bd(block[4])
                with block[6]:
                    c_out = dma_start(DMAChannelDir.MM2S, 0, dest=block[7], chain=block[9])
                with block[7]:
                    use_lock(c_con[col][row], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(c_buffers[col][row][0], offset=0, transfer_len=c_tile_size)
                    use_lock(c_prod[col][row], LockAction.Release, value=1)
                    next_bd(block[7])
                with block[9]:
                    EndOp()

            emit_core_body(col, row)

        for col in all_cols:
            for row in range(rows_per_col):
                build_core(col, row)

        # ---- problem size ----
        # Input channels are the one knob that may be retuned here.  Nothing in
        # the array configuration above depends on it - the core's K loop count
        # arrives as an RTP - so switching 128 <-> 256 changes only the
        # instruction file, never the xclbin.
        #
        # Must be a multiple of 128: the column memtile keeps two A slabs and
        # each A-out channel walks a 6-BD ring (2 slots x 3 kernel rows), so an
        # odd number of 64-channel chunks per output row would leave the ring
        # out of phase from one output row to the next.
       

        # Chunks of A per output row: 2 at Cin=128, 4 at Cin=256.  These only
        # shape the shim BDs and the RTP word below.
       
        

        # A carries two halo rows, plus one row of slack: the last width block
        # fetches a junk W pixel one past the row end, which wraps past the end
        # of the final image row.
        # image_file_rows = image_rows + 2
        # runtime_rows = image_file_rows + 1

        @runtime_sequence(
            np.ndarray[(bias_elems + 1027 * 1024 * input_channels,), dtype_in],
            np.ndarray[(9 * input_channels * 128 // 8,), dtype_bfp16],
            np.ndarray[(1024 * 1024 * 128,), dtype_out],
        )
        def sequence(A, B, C):

            image_width = 1024
            image_rows = 1024
            output_channels = 128
            assert input_channels % 128 == 0
            assert output_channels == tile_n
            channel_chunks = input_channels // raw_channels
            input_chunks = 3 * channel_chunks       # 3 H taps per channel chunk
            input_pairs = input_chunks // 2
            gemm_k = 3 * 3 * input_channels

            # 32 spatial lanes (8 columns x 4 rows), 32 image rows each.
            output_rows_per_lane = image_rows // (len(all_cols) * rows_per_col)
            width_blocks = image_width // tile_m
            middle_blocks = width_blocks - 2
            assert middle_blocks % 2 == 0
            middle_pairs = middle_blocks // 2

            for col in all_cols:
                for row in range(rows_per_col):
                    rtp_buffers[col][row][0][0] = middle_pairs
                    rtp_buffers[col][row][0][1] = output_rows_per_lane
                    rtp_buffers[col][row][0][2] = input_pairs
                    # Placeholders; the host rewrites these immediates with
                    # the packed bf16 bias it puts in A[0:128].
                    for word_index in range(bias_elems // 2):
                        bias_rtp_buffers[col][row][0][word_index] = (
                            _bias_rtp_placeholder(word_index)
                        )
                    for word_index in range(gn_elems // 2):
                        gn_a_rtp_buffers[col][row][0][word_index] = (
                            _gn_a_rtp_placeholder(word_index)
                        )
                        gn_b_rtp_buffers[col][row][0][word_index] = (
                            _gn_b_rtp_placeholder(word_index)
                        )
                    set_lock_value(rtp_locks[col][row], 1)

            b_total = gemm_k * tile_n // 8

            def make_a_tasks(output_row, width_block):
                w0 = 0 if width_block == 0 else width_block * tile_m - 1
                tasks = []
                for col in all_cols:
                    base_row = (
                        col * rows_per_col * output_rows_per_lane
                        + rows_per_col * output_row
                    )
                    tasks.append(shim_dma_single_bd_task(
                        alloc=f"A{col}_SHM_MT",
                        mem=A,
                        # The picture starts after the bias prefix.
                        offset=bias_elems
                        + base_row * image_width * input_channels
                        + w0 * input_channels,
                        # [channel chunk][H row][W pixel][channel]: one
                        # memtile slot fill per channel chunk, six H rows
                        # so core row r can take taps r, r+1, r+2.
                        sizes=[channel_chunks, 6, raw_a_w, raw_channels],
                        strides=[
                            raw_channels,
                            image_width * input_channels,
                            input_channels,
                            1,
                        ],
                        issue_token=True,
                    ))
                return tasks

            def make_c_tasks(width_block):
                tasks = []
                for col in all_cols:
                    base_row = col * rows_per_col * output_rows_per_lane
                    tasks.append(
                        shim_dma_single_bd_task(
                            alloc=f"C{col}_MT_SHM",
                            mem=C,
                            offset=base_row * image_width * output_channels
                            + width_block * tile_m * output_channels,
                            sizes=[
                                output_rows_per_lane,
                                rows_per_col,
                                tile_m,
                                tile_n,
                            ],
                            strides=[
                                rows_per_col * image_width * output_channels,
                                image_width * output_channels,
                                output_channels,
                                1,
                            ],
                            issue_token=True,
                        )
                    )
                return tasks

            for width_block in range(width_blocks):
                b_task = shim_dma_single_bd_task(
                    alloc="B_LEFT_SHM_MT",
                    mem=B,
                    offset=0,
                    sizes=[output_rows_per_lane, 1, 1, b_total],
                    strides=[0, 0, 0, 1],
                )
                c_tasks = make_c_tasks(width_block)
                dma_start_task(b_task, *c_tasks)
                previous_a = None
                for output_row in range(output_rows_per_lane):
                    a_tasks = make_a_tasks(output_row, width_block)
                    dma_start_task(*a_tasks)
                    if previous_a is not None:
                        dma_await_task(*previous_a)
                        dma_free_task(*previous_a)
                    previous_a = a_tasks

                dma_await_task(*previous_a, *c_tasks)
                dma_free_task(b_task, *previous_a, *c_tasks)


with mlir_mod_ctx() as ctx:
    single_mat_vect_mult()
    res = ctx.module.operation.verify()
    if res == True:
        print(ctx.module)
    else:
        print(res)
