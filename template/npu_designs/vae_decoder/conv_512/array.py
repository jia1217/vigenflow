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
# the low 8 bits with packed A[0:512] before the run.
BIAS_RTP_SENTINEL = 0x7A550000
# Same packing as bias: 256 i32 = 512 bf16 GroupNorm A and B (input channels).
GN_A_RTP_SENTINEL = 0x7A560000
GN_B_RTP_SENTINEL = 0x7A570000
# RTP slot 3: 1 skips GroupNorm+SiLU for an already-activated input.



def _dims(pairs):
    return dict(sizes=[size for size, _ in pairs], strides=[stride for _, stride in pairs])


def _bias_rtp_placeholder(word_index):
    return BIAS_RTP_SENTINEL | word_index


def _gn_a_rtp_placeholder(word_index):
    return GN_A_RTP_SENTINEL | word_index


def _gn_b_rtp_placeholder(word_index):
    return GN_B_RTP_SENTINEL | word_index


# Instruction variants (defaults reproduce the 256x256, GN-on build):
#   IMAGE_WIDTH=128|256|512  SILU_GN_OFF=0|1
_IMAGE_WIDTH = int(os.environ.get("IMAGE_WIDTH", "256"))
# The VAE encoder also needs 256 input channels, so its cores read the number of K pairs from
# RTP slot 2. The decoder's cores always run 512 input channels.
_KLOOP = int(os.environ.get("GN_KLOOP", "0"))


def single_mat_vect_mult():
    """Fused 3x3 im2row + [M,4608]x[4608,512] GEMM + per-channel bias.

    Bias stays on the baked RTP path (npu.rtp_write into a core L1
    buffer).  The 512 bf16 values are the prefix of sequence argument A
    (four N=128 panels).  Iron bakes placeholder immediates; the host
    copies A[0:512] into those writes.  Image DMA uses a compile-time
    offset of 512 so the prefix does not overlap the picture.

    Two independent four-column groups (cols 0..3 and 4..7).  Memtiles 0/4
    own the spatial A slabs and multicast each raw slab to all four columns
    on their row; every core then runs its own im2row and accumulates.

    Weights are four compact [4608,128] BFP panels (N=128 each).  Four hub
    shims/memtiles load the panels and each memtile broadcasts to two columns:
      B0 @ ST/MT1 -> cols 0,4
      B1 @ ST/MT2 -> cols 1,5
      B2 @ ST/MT3 -> cols 2,6
      B3 @ ST/MT5 -> cols 3,7

    GroupNorm apply is fused into the pre-im2row SiLU: each raw [66,64]
    window becomes silu(x*A[c]+B[c]).  A and B (length Cin=512) are two
    more RTP buffers the host patches the same way.  A=1, B=0
    applies SiLU without GroupNorm.
    """

    dtype_in = np.dtype[bfloat16]
    dtype_out = np.dtype[bfloat16]
    dtype_bfp16 = np.dtype[v8bfp16ebs8]

    @device(AIEDevice.npu2)
    def device_body():
        # tile_m is the W block a core owns.  At 64 a single B tile feeds two
        # 32-pixel halves, so B is streamed once per 64 output pixels instead
        # of once per 32 - the design is B-bound, so that is the win.
        tile_m = 64
        tile_k = 64
        tile_n = 128
        input_channels = 512
        rows_per_col = 4
        group_cols = 4
        num_shims = 8

        all_cols = tuple(range(8))
        source_cols = (0, 4)
        num_cores = len(all_cols) * rows_per_col

        # A is streamed one k-tile wide (64 channels), not 128.  That keeps the
        # raw window at [66,64] = 8,448 B so it can still be double buffered
        # inside L1 next to the [64,128] accumulator, and it keeps im2row at
        # one load per raw row - a [66,128] window would fit only as a single
        # slot and would force each row to be re-read once per k-tile.
        raw_channels = tile_k
        raw_a_w = tile_m + 2                      # 64 output pixels + 2 W halo
        raw_a_size = raw_a_w * raw_channels       # 4,224 elem = 8,448 B
        packed_half = tile_m // 2                 # 32 pixels per packed tile
        packed_a_size = packed_half * tile_k      # 2,048 elem = 4,096 B
        channel_chunks = input_channels // raw_channels     # 8
        input_chunks = 3 * channel_chunks                   # 24 (3 H taps each)
        b_tile_size = tile_k * tile_n // 8
        mt_b_size = 128 * tile_n // 8
        c_tile_size = tile_m * tile_n             # 8,192 elem = 16,384 B
        bias_elems = 512                          # full N, prefix of A

        raw_a_ty = np.ndarray[(raw_a_size,), dtype_in]
        packed_a_ty = np.ndarray[(packed_a_size,), dtype_in]
        mt_a_group_ty = np.ndarray[(6 * raw_a_size,), dtype_in]
        b_tile_ty = np.ndarray[(b_tile_size,), dtype_bfp16]
        mt_b_ty = np.ndarray[(mt_b_size,), dtype_bfp16]
        c_tile_ty = np.ndarray[(c_tile_size,), dtype_out]
        mt_c_group_ty = np.ndarray[(4 * c_tile_size,), dtype_out]
        rtp_ty = np.ndarray[(32,), np.dtype[np.int32]]
        # 256 i32 = 512 bf16.  Panel col%4 selects this core's N=128.
        bias_rtp_ty = np.ndarray[(bias_elems // 2,), np.dtype[np.int32]]

        # (raw, packed, W tap, half) - `half` selects output pixels 0..31 or
        # 32..63 of this core's 64-pixel block.
        im2row_left = external_func(
            "im2row_blockA_left_one_block",
            inputs=[raw_a_ty, packed_a_ty, T.i32(), T.i32()], link_with="mm_own.o"
        )
        im2row_middle = external_func(
            "im2row_blockA_middle_one_block",
            inputs=[raw_a_ty, packed_a_ty, T.i32(), T.i32()], link_with="mm_own.o"
        )
        im2row_right = external_func(
            "im2row_blockA_right_one_block",
            inputs=[raw_a_ty, packed_a_ty, T.i32(), T.i32()], link_with="mm_own.o"
        )
        matmul = external_func(
            "matmul_bf16_f32",
            inputs=[packed_a_ty, b_tile_ty, c_tile_ty, T.i32()], link_with="mm_own.o"
        )
        silu_affine_input = external_func(
            "silu_affine_input",
            # (raw, A, B, k pairs, silu_gn_off, output rows, boundary lane)
            inputs=[raw_a_ty, bias_rtp_ty, bias_rtp_ty, T.i32(), T.i32(),
                    T.i32(), T.i32()], link_with="mm_own.o"
        )
        init_bias = external_func(
            "init_c_with_bias", inputs=[c_tile_ty, bias_rtp_ty, T.i32()], link_with="mm_own.o"
        )

        tiles = [[tile(col, row) for col in all_cols] for row in range(6)]
        shim_tiles = tiles[0]
        mem_tiles = tiles[1]
        core_tiles = tiles[2:]

        # ---- shim DMA channel allocation ----
        b_hub_cols = (1, 2, 3, 5)
        b_panel_cols = ((0, 4), (1, 5), (2, 6), (3, 7))
        for col in source_cols:
            shim_dma_allocation(f"A{col}_SHM_MT", shim_tiles[col], DMAChannelDir.MM2S, 0)
        for panel, hub_col in enumerate(b_hub_cols):
            shim_dma_allocation(f"B{panel}_SHM_MT", shim_tiles[hub_col], DMAChannelDir.MM2S, 1)
        for col in all_cols:
            shim_dma_allocation(f"C{col}_MT_SHM", shim_tiles[col], DMAChannelDir.S2MM, 0)

        # ---- memtile A windows (source memtiles 0 and 4 only) ----
        MTA_prod = [None] * len(source_cols)
        MTA_stage = [None] * len(source_cols)
        MTA_buffers = [None] * len(source_cols)
        for group, col in enumerate(source_cols):
            MTA_prod[group] = lock(mem_tiles[col], lock_id=0, init=2, sym_name=f"MTA_prod_{col}")
            MTA_stage[group] = [
                lock(mem_tiles[col], lock_id=1 + row, init=0, sym_name=f"MTA_stage_{col}_{row}")
                for row in range(rows_per_col)
            ]
            MTA_buffers[group] = [
                buffer(tile=mem_tiles[col], datatype=mt_a_group_ty, address=131072 + 65536 * slot, name=f"MTA_{col}_{slot}")
                for slot in range(2)
            ]

        # ---- four B hub memtiles: one N=128 panel each ----
        MTB_prod_lock = [None] * group_cols
        MTB_con_lock = [None] * group_cols
        MTB_relay_lock = [None] * group_cols
        MTB_buffers = [None] * group_cols
        for panel, hub_col in enumerate(b_hub_cols):
            MTB_prod_lock[panel] = lock(mem_tiles[hub_col], lock_id=9, init=2, sym_name=f"MTB_prod_{panel}")
            MTB_con_lock[panel] = lock(mem_tiles[hub_col], lock_id=10, init=0, sym_name=f"MTB_con_{panel}")
            MTB_relay_lock[panel] = lock(mem_tiles[hub_col], lock_id=11, init=0, sym_name=f"MTB_relay_{panel}")
            MTB_buffers[panel] = [
                buffer(tile=mem_tiles[hub_col], datatype=mt_b_ty, address=131072, name=f"MTB_{panel}_0"),
                buffer(tile=mem_tiles[hub_col], datatype=mt_b_ty, address=196608, name=f"MTB_{panel}_1"),
            ]

        # ---- memtile grouped C (all columns) ----
        MTC_groups = [
            [
                buffer(tile=mem_tiles[col], datatype=mt_c_group_ty, address=65536 * group, name=f"MTC_group_{col}_{group}")
                for group in range(2)
            ]
            for col in all_cols
        ]
        MTC_prod = [None] * num_cores
        MTC_con = [None] * num_cores
        for core_id in range(num_cores):
            owner_col = core_id // rows_per_col
            lane = core_id % rows_per_col
            MTC_prod[core_id] = lock(mem_tiles[owner_col], lock_id=18 + lane, init=2, sym_name=f"MTC_prod_{core_id}")
            MTC_con[core_id] = lock(mem_tiles[owner_col], lock_id=22 + lane, init=0, sym_name=f"MTC_con_{core_id}")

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

        for col in [0, 1, 2, 3, 4, 5, 6, 7]:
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
                # Every core now owns raw A and runs its own im2row.  On a source
                # Single raw-A slot.  L1 is four 16 KB banks and a buffer cannot
                # straddle one, so the two 9,216 B B tiles plus a second 8,448 B
                # raw slot would claim all four banks and leave no bank for the
                # 16,384 B accumulator.  With the memtile multicasting A there
                # is no forward stage left, so the slot only has to cover
                # fill -> compute.
                raw_a_prod[col][row] = lock(core_tiles[row][col], lock_id=0, init=1, sym_name=f"raw_a_prod_{col}_{row}")
                raw_a_con[col][row] = lock(core_tiles[row][col], lock_id=1, init=0, sym_name=f"raw_a_con_{col}_{row}")
                raw_a_buffers[col][row] = [
                    buffer(tile=core_tiles[row][col], datatype=raw_a_ty, address=4096, name=f"raw_a_{col}_{row}_0"),
                ]
                # Core-local scratch: written by im2row, read by the matmul
                # that follows it, never DMA'd.  Two tiles, one per output-pixel
                # half, so both are live while a single B tile is held.
                packed_a_buffers[col][row] = [
                    buffer(tile=core_tiles[row][col], datatype=packed_a_ty, address=41984 + 16384 * half, name=f"packed_a_{col}_{row}_{half}")
                    for half in range(2)
                ]
                b_prod[col][row] = lock(core_tiles[row][col], lock_id=2, init=2, sym_name=f"b_prod_{col}_{row}")
                b_con[col][row] = lock(core_tiles[row][col], lock_id=3, init=0, sym_name=f"b_con_{col}_{row}")
                b_buffers[col][row] = [
                    buffer(tile=core_tiles[row][col], datatype=b_tile_ty, address=32768, name=f"b_{col}_{row}_0"),
                    buffer(tile=core_tiles[row][col], datatype=b_tile_ty, address=49152, name=f"b_{col}_{row}_1"),
                ]
                c_prod[col][row] = lock(core_tiles[row][col], lock_id=4, init=1, sym_name=f"c_prod_{col}_{row}")
                c_con[col][row] = lock(core_tiles[row][col], lock_id=5, init=0, sym_name=f"c_con_{col}_{row}")
                c_buffers[col][row] = [
                    buffer(tile=core_tiles[row][col], datatype=c_tile_ty, address=16384, name=f"c_{col}_{row}"),
                ]
                rtp_locks[col][row] = lock(core_tiles[row][col], lock_id=6, init=0, sym_name=f"rtp_lock_{col}_{row}")
                rtp_buffers[col][row] = [
                    buffer(tile=core_tiles[row][col], datatype=rtp_ty, address=13568, name=f"rtp_{col}_{row}", use_write_rtp=True),
                ]
                bias_rtp_buffers[col][row] = [
                    buffer(
                        tile=core_tiles[row][col],
                        datatype=bias_rtp_ty,
                        address=12544, name=f"bias_rtp_{col}_{row}",
                        use_write_rtp=True,
                    ),
                ]
                gn_a_rtp_buffers[col][row] = [
                    buffer(
                        tile=core_tiles[row][col],
                        datatype=bias_rtp_ty,
                        address=46080, name=f"gn_a_rtp_{col}_{row}",
                        use_write_rtp=True,
                    ),
                ]
                gn_b_rtp_buffers[col][row] = [
                    buffer(
                        tile=core_tiles[row][col],
                        datatype=bias_rtp_ty,
                        address=62464, name=f"gn_b_rtp_{col}_{row}",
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

        # ---- B: each hub sends its panel to two four-core columns ----
        for panel, hub_col in enumerate(b_hub_cols):
            col_lo, col_hi = b_panel_cols[panel]
            flow(shim_tiles[hub_col], WireBundle.DMA, 1, mem_tiles[hub_col], WireBundle.DMA, 5)
            for row in range(rows_per_col):
                flow(mem_tiles[hub_col], WireBundle.DMA, 5, core_tiles[row][col_lo], WireBundle.DMA, 1)
                flow(mem_tiles[hub_col], WireBundle.DMA, 5, core_tiles[row][col_hi], WireBundle.DMA, 1)

        # ---- A: shim -> source memtile -> all four CTs on the row ----
        # Channel `row` multicasts one slab to every column in the group, the
        # same hardware fan-out the B hubs use.  The memtile still injects each
        # chunk exactly once; the stream switch replicates it at the branch, so
        # no core has to receive a chunk into L1 and re-transmit it.
        for col in source_cols:
            flow(shim_tiles[col], WireBundle.DMA, 0, mem_tiles[col], WireBundle.DMA, 0)
            for row in range(rows_per_col):
                for member_col in range(col, col + group_cols):
                    flow(mem_tiles[col], WireBundle.DMA, row, core_tiles[row][member_col], WireBundle.DMA, 0)

        # ---- C: CT -> same-column memtile -> shim ----
        # Memtile BDs 0-23 serve even channels and 24-47 odd ones, so the four
        # ping-ponged A-distribution channels fill the even pool on a source
        # memtile.  Those columns push C out on odd channel 5 instead (free
        # there: only B hubs use MM2S 5).
        c_out_channels = {col: (5 if col in source_cols else 4) for col in all_cols}
        for col in range(num_shims):
            for row in range(rows_per_col):
                flow(core_tiles[row][col], WireBundle.DMA, 0, mem_tiles[col], WireBundle.DMA, 1 + row)
            flow(mem_tiles[col], WireBundle.DMA, c_out_channels[col], shim_tiles[col], WireBundle.DMA, 0)

        # ---- memtile DMA (MM2 style: inline in source_memtile / sink_memtile) ----
        def source_memtile(col):
            @memtile_dma(mem_tiles[col])
            def m(block):
                group = col // group_cols
                # Slot 0 keeps the original BD numbering; the slot-1 BDs are
                # appended above the C blocks so the C section stays untouched.
                a_in_bds = (1, 45)
                dma_start(DMAChannelDir.S2MM, 0, dest=block[a_in_bds[0]], chain=block[2])
                # Match MM2_one2: advance the CT wave after every channel chunk.
                for slot, bd in enumerate(a_in_bds):
                    with block[bd]:
                        use_lock(
                            MTA_prod[group], LockAction.AcquireGreaterEqual, value=1
                        )
                        dma_bd(MTA_buffers[group][slot], offset=0, transfer_len=6 * raw_a_size)
                        use_lock(
                            MTA_stage[group][0], LockAction.Release, value=1
                        )
                        next_bd(block[a_in_bds[(slot + 1) % 2]])

                control_bds = (2, 6, 10, 14)
                # data_bds[row][slot][kh]: each channel walks slot 0's three
                # kernel rows, then slot 1's, so its 6-BD cycle stays in phase
                # with the S2MM slot alternation above.
                data_bds = (
                    ((3, 4, 5), (46, 47, 48)),
                    ((7, 8, 9), (49, 50, 51)),
                    ((11, 12, 13), (52, 53, 54)),
                    ((15, 16, 17), (55, 56, 57)),
                )
                slot_ring = [(slot, kh) for slot in range(2) for kh in range(3)]
                for row in range(rows_per_col):
                    next_control = (
                        block[control_bds[row + 1]]
                        if row + 1 < rows_per_col
                        else block[18]
                    )
                    with block[control_bds[row]]:
                        dma_start(
                            DMAChannelDir.MM2S,
                            row,
                            dest=block[data_bds[row][0][0]],
                            chain=next_control,
                        )
                    for index, (slot, kh) in enumerate(slot_ring):
                        next_slot, next_kh = slot_ring[(index + 1) % len(slot_ring)]
                        with block[data_bds[row][slot][kh]]:
                            use_lock(
                                MTA_stage[group][row],
                                LockAction.AcquireGreaterEqual, value=1,
                            )
                            dma_bd(
                                MTA_buffers[group][slot],
                                offset=(row + kh) * raw_a_size,
                                transfer_len=raw_a_size,
                            )
                            if row < rows_per_col - 1:
                                use_lock(
                                    MTA_stage[group][row + 1],
                                    LockAction.Release, value=1,
                                )
                            elif kh < 2:
                                use_lock(MTA_stage[group][0], LockAction.Release, value=1)
                            else:
                                use_lock(MTA_prod[group], LockAction.Release, value=1)
                            next_bd(block[data_bds[row][next_slot][next_kh]])
                with block[18]:
                    dma_start(DMAChannelDir.S2MM, 1, dest=block[19], chain=block[22])
                    core_id = core_id_for(col, 0)
                    with block[19]:
                        c_buffer, c_offset = c_storage(core_id, 0)
                        use_lock(MTC_prod[core_id], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(c_buffer, offset=c_offset, transfer_len=c_tile_size, **_dims(c_reorder_dimensions))
                        use_lock(MTC_con[core_id], LockAction.Release, value=1)
                        next_bd(block[20])
                    with block[20]:
                        c_buffer, c_offset = c_storage(core_id, 1)
                        use_lock(MTC_prod[core_id], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(c_buffer, offset=c_offset, transfer_len=c_tile_size, **_dims(c_reorder_dimensions))
                        use_lock(MTC_con[core_id], LockAction.Release, value=1)
                        next_bd(block[19])
                with block[22]:
                    dma_start(DMAChannelDir.S2MM, 2, dest=block[23], chain=block[26])
                    core_id = core_id_for(col, 1)
                    with block[23]:
                        c_buffer, c_offset = c_storage(core_id, 0)
                        use_lock(MTC_prod[core_id], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(c_buffer, offset=c_offset, transfer_len=c_tile_size, **_dims(c_reorder_dimensions))
                        use_lock(MTC_con[core_id], LockAction.Release, value=1)
                        next_bd(block[24])
                    with block[24]:
                        c_buffer, c_offset = c_storage(core_id, 1)
                        use_lock(MTC_prod[core_id], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(c_buffer, offset=c_offset, transfer_len=c_tile_size, **_dims(c_reorder_dimensions))
                        use_lock(MTC_con[core_id], LockAction.Release, value=1)
                        next_bd(block[23])
                with block[26]:
                    dma_start(DMAChannelDir.S2MM, 3, dest=block[27], chain=block[30])
                    core_id = core_id_for(col, 2)
                    with block[27]:
                        c_buffer, c_offset = c_storage(core_id, 0)
                        use_lock(MTC_prod[core_id], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(c_buffer, offset=c_offset, transfer_len=c_tile_size, **_dims(c_reorder_dimensions))
                        use_lock(MTC_con[core_id], LockAction.Release, value=1)
                        next_bd(block[28])
                    with block[28]:
                        c_buffer, c_offset = c_storage(core_id, 1)
                        use_lock(MTC_prod[core_id], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(c_buffer, offset=c_offset, transfer_len=c_tile_size, **_dims(c_reorder_dimensions))
                        use_lock(MTC_con[core_id], LockAction.Release, value=1)
                        next_bd(block[27])
                with block[30]:
                    dma_start(DMAChannelDir.S2MM, 4, dest=block[31], chain=block[34])
                    core_id = core_id_for(col, 3)
                    with block[31]:
                        c_buffer, c_offset = c_storage(core_id, 0)
                        use_lock(MTC_prod[core_id], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(c_buffer, offset=c_offset, transfer_len=c_tile_size, **_dims(c_reorder_dimensions))
                        use_lock(MTC_con[core_id], LockAction.Release, value=1)
                        next_bd(block[32])
                    with block[32]:
                        c_buffer, c_offset = c_storage(core_id, 1)
                        use_lock(MTC_prod[core_id], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(c_buffer, offset=c_offset, transfer_len=c_tile_size, **_dims(c_reorder_dimensions))
                        use_lock(MTC_con[core_id], LockAction.Release, value=1)
                        next_bd(block[31])
                with block[34]:
                    dma_start(DMAChannelDir.MM2S, c_out_channels[col], dest=block[35], chain=block[44])
                    ring = [(row, slot) for slot in range(2) for row in range(rows_per_col)]
                    for index, (row, slot) in enumerate(ring):
                        core_id = core_id_for(col, row)
                        c_buffer, c_offset = c_storage(core_id, slot)
                        bd = 35 + index
                        next_c_bd = 35 + (index + 1) % len(ring)
                        with block[bd]:
                            use_lock(MTC_con[core_id], LockAction.AcquireGreaterEqual, value=1)
                            dma_bd(c_buffer, offset=c_offset, transfer_len=c_tile_size)
                            use_lock(MTC_prod[core_id], LockAction.Release, value=1)
                            next_bd(block[next_c_bd])
                with block[44]:
                    EndOp()

        for col in source_cols:
            source_memtile(col)

        # ---- follower memtiles: C plus local four-core B multicast ----
        def b_hub_memtile(hub_col, panel):
            @memtile_dma(mem_tiles[hub_col])
            def m(block):
                dma_start(DMAChannelDir.S2MM, 1, dest=block[1], chain=block[4])
                core_id = core_id_for(hub_col, 0)
                with block[1]:
                    c_buffer, c_offset = c_storage(core_id, 0)
                    use_lock(MTC_prod[core_id], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(c_buffer, offset=c_offset, transfer_len=c_tile_size, **_dims(c_reorder_dimensions))
                    use_lock(MTC_con[core_id], LockAction.Release, value=1)
                    next_bd(block[2])
                with block[2]:
                    c_buffer, c_offset = c_storage(core_id, 1)
                    use_lock(MTC_prod[core_id], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(c_buffer, offset=c_offset, transfer_len=c_tile_size, **_dims(c_reorder_dimensions))
                    use_lock(MTC_con[core_id], LockAction.Release, value=1)
                    next_bd(block[1])
                with block[4]:
                    dma_start(DMAChannelDir.S2MM, 2, dest=block[5], chain=block[8])
                    core_id = core_id_for(hub_col, 1)
                    with block[5]:
                        c_buffer, c_offset = c_storage(core_id, 0)
                        use_lock(MTC_prod[core_id], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(c_buffer, offset=c_offset, transfer_len=c_tile_size, **_dims(c_reorder_dimensions))
                        use_lock(MTC_con[core_id], LockAction.Release, value=1)
                        next_bd(block[6])
                    with block[6]:
                        c_buffer, c_offset = c_storage(core_id, 1)
                        use_lock(MTC_prod[core_id], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(c_buffer, offset=c_offset, transfer_len=c_tile_size, **_dims(c_reorder_dimensions))
                        use_lock(MTC_con[core_id], LockAction.Release, value=1)
                        next_bd(block[5])
                with block[8]:
                    dma_start(DMAChannelDir.S2MM, 3, dest=block[9], chain=block[12])
                    core_id = core_id_for(hub_col, 2)
                    with block[9]:
                        c_buffer, c_offset = c_storage(core_id, 0)
                        use_lock(MTC_prod[core_id], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(c_buffer, offset=c_offset, transfer_len=c_tile_size, **_dims(c_reorder_dimensions))
                        use_lock(MTC_con[core_id], LockAction.Release, value=1)
                        next_bd(block[10])
                    with block[10]:
                        c_buffer, c_offset = c_storage(core_id, 1)
                        use_lock(MTC_prod[core_id], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(c_buffer, offset=c_offset, transfer_len=c_tile_size, **_dims(c_reorder_dimensions))
                        use_lock(MTC_con[core_id], LockAction.Release, value=1)
                        next_bd(block[9])
                with block[12]:
                    dma_start(DMAChannelDir.S2MM, 4, dest=block[13], chain=block[16])
                    core_id = core_id_for(hub_col, 3)
                    with block[13]:
                        c_buffer, c_offset = c_storage(core_id, 0)
                        use_lock(MTC_prod[core_id], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(c_buffer, offset=c_offset, transfer_len=c_tile_size, **_dims(c_reorder_dimensions))
                        use_lock(MTC_con[core_id], LockAction.Release, value=1)
                        next_bd(block[14])
                    with block[14]:
                        c_buffer, c_offset = c_storage(core_id, 1)
                        use_lock(MTC_prod[core_id], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(c_buffer, offset=c_offset, transfer_len=c_tile_size, **_dims(c_reorder_dimensions))
                        use_lock(MTC_con[core_id], LockAction.Release, value=1)
                        next_bd(block[13])
                with block[16]:
                    dma_start(DMAChannelDir.MM2S, 4, dest=block[17], chain=block[26])
                    ring = [(row, slot) for slot in range(2) for row in range(rows_per_col)]
                    for index, (row, slot) in enumerate(ring):
                        core_id = core_id_for(hub_col, row)
                        c_buffer, c_offset = c_storage(core_id, slot)
                        bd = 17 + index
                        next_c_bd = 17 + (index + 1) % len(ring)
                        with block[bd]:
                            use_lock(MTC_con[core_id], LockAction.AcquireGreaterEqual, value=1)
                            dma_bd(c_buffer, offset=c_offset, transfer_len=c_tile_size)
                            use_lock(MTC_prod[core_id], LockAction.Release, value=1)
                            next_bd(block[next_c_bd])
                with block[26]:
                    dma_start(DMAChannelDir.S2MM, 5, dest=block[27], chain=block[30])
                    with block[27]:
                        use_lock(MTB_prod_lock[panel], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(MTB_buffers[panel][0], offset=0, transfer_len=mt_b_size)
                        use_lock(MTB_con_lock[panel], LockAction.Release, value=1)
                        next_bd(block[28])
                    with block[28]:
                        use_lock(MTB_prod_lock[panel], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(MTB_buffers[panel][1], offset=0, transfer_len=mt_b_size)
                        use_lock(MTB_con_lock[panel], LockAction.Release, value=1)
                        next_bd(block[27])
                with block[30]:
                    dma_start(DMAChannelDir.MM2S, 5, dest=block[31], chain=block[38])
                    with block[31]:
                        use_lock(MTB_con_lock[panel], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(MTB_buffers[panel][0], offset=0, transfer_len=mt_b_size)
                        use_lock(MTB_prod_lock[panel], LockAction.Release, value=1)
                        next_bd(block[32])
                    with block[32]:
                        use_lock(MTB_con_lock[panel], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(MTB_buffers[panel][1], offset=0, transfer_len=mt_b_size)
                        use_lock(MTB_prod_lock[panel], LockAction.Release, value=1)
                        next_bd(block[31])
                with block[38]:
                    EndOp()

        for panel, hub_col in enumerate(b_hub_cols):
            b_hub_memtile(hub_col, panel)

        # ---- edge memtiles 6/7: C only (B comes from hubs 3 and 5) ----
        def c_only_memtile(col):
            @memtile_dma(mem_tiles[col])
            def m(block):
                dma_start(DMAChannelDir.S2MM, 1, dest=block[1], chain=block[4])
                core_id = core_id_for(col, 0)
                with block[1]:
                    c_buffer, c_offset = c_storage(core_id, 0)
                    use_lock(MTC_prod[core_id], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(c_buffer, offset=c_offset, transfer_len=c_tile_size, **_dims(c_reorder_dimensions))
                    use_lock(MTC_con[core_id], LockAction.Release, value=1)
                    next_bd(block[2])
                with block[2]:
                    c_buffer, c_offset = c_storage(core_id, 1)
                    use_lock(MTC_prod[core_id], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(c_buffer, offset=c_offset, transfer_len=c_tile_size, **_dims(c_reorder_dimensions))
                    use_lock(MTC_con[core_id], LockAction.Release, value=1)
                    next_bd(block[1])
                with block[4]:
                    dma_start(DMAChannelDir.S2MM, 2, dest=block[5], chain=block[8])
                    core_id = core_id_for(col, 1)
                    with block[5]:
                        c_buffer, c_offset = c_storage(core_id, 0)
                        use_lock(MTC_prod[core_id], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(c_buffer, offset=c_offset, transfer_len=c_tile_size, **_dims(c_reorder_dimensions))
                        use_lock(MTC_con[core_id], LockAction.Release, value=1)
                        next_bd(block[6])
                    with block[6]:
                        c_buffer, c_offset = c_storage(core_id, 1)
                        use_lock(MTC_prod[core_id], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(c_buffer, offset=c_offset, transfer_len=c_tile_size, **_dims(c_reorder_dimensions))
                        use_lock(MTC_con[core_id], LockAction.Release, value=1)
                        next_bd(block[5])
                with block[8]:
                    dma_start(DMAChannelDir.S2MM, 3, dest=block[9], chain=block[12])
                    core_id = core_id_for(col, 2)
                    with block[9]:
                        c_buffer, c_offset = c_storage(core_id, 0)
                        use_lock(MTC_prod[core_id], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(c_buffer, offset=c_offset, transfer_len=c_tile_size, **_dims(c_reorder_dimensions))
                        use_lock(MTC_con[core_id], LockAction.Release, value=1)
                        next_bd(block[10])
                    with block[10]:
                        c_buffer, c_offset = c_storage(core_id, 1)
                        use_lock(MTC_prod[core_id], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(c_buffer, offset=c_offset, transfer_len=c_tile_size, **_dims(c_reorder_dimensions))
                        use_lock(MTC_con[core_id], LockAction.Release, value=1)
                        next_bd(block[9])
                with block[12]:
                    dma_start(DMAChannelDir.S2MM, 4, dest=block[13], chain=block[16])
                    core_id = core_id_for(col, 3)
                    with block[13]:
                        c_buffer, c_offset = c_storage(core_id, 0)
                        use_lock(MTC_prod[core_id], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(c_buffer, offset=c_offset, transfer_len=c_tile_size, **_dims(c_reorder_dimensions))
                        use_lock(MTC_con[core_id], LockAction.Release, value=1)
                        next_bd(block[14])
                    with block[14]:
                        c_buffer, c_offset = c_storage(core_id, 1)
                        use_lock(MTC_prod[core_id], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(c_buffer, offset=c_offset, transfer_len=c_tile_size, **_dims(c_reorder_dimensions))
                        use_lock(MTC_con[core_id], LockAction.Release, value=1)
                        next_bd(block[13])
                with block[16]:
                    dma_start(DMAChannelDir.MM2S, 4, dest=block[17], chain=block[26])
                    ring = [(row, slot) for slot in range(2) for row in range(rows_per_col)]
                    for index, (row, slot) in enumerate(ring):
                        core_id = core_id_for(col, row)
                        c_buffer, c_offset = c_storage(core_id, slot)
                        bd = 17 + index
                        next_c_bd = 17 + (index + 1) % len(ring)
                        with block[bd]:
                            use_lock(MTC_con[core_id], LockAction.AcquireGreaterEqual, value=1)
                            dma_bd(c_buffer, offset=c_offset, transfer_len=c_tile_size)
                            use_lock(MTC_prod[core_id], LockAction.Release, value=1)
                            next_bd(block[next_c_bd])
                with block[26]:
                    EndOp()

        for col in [6, 7]:
            c_only_memtile(col)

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
                    panel_indices = [arith.constant(index, int_type) for index in range(3)]
                    halves = [arith.constant(index, int_type) for index in range(2)]
                    bias_panel = arith.constant(col % group_cols, int_type)
                    a_bufs = packed_a_buffers[col][row]
                    c_buf = c_buffers[col][row][0]
                    bias_buf = bias_rtp_buffers[col][row][0]
                    gn_a_buf = gn_a_rtp_buffers[col][row][0]
                    gn_b_buf = gn_b_rtp_buffers[col][row][0]
                    # Lanes whose windows can hold an image-boundary pad row:
                    # the top group's core row 0 reads H = -1, the bottom
                    # group's core row 3 reads H = image_height.
                    spatial_group = col // group_cols
                    if spatial_group == 0 and row == 0:
                        boundary_lane = 1
                    elif (spatial_group == len(source_cols) - 1
                          and row == rows_per_col - 1):
                        boundary_lane = 2
                    else:
                        boundary_lane = 0
                    boundary_lane = arith.constant(boundary_lane, int_type)
                    if not _KLOOP:
                        input_pairs_c = arith.constant(input_chunks // 2, int_type)

                    def im2row_gemm_chunk(im2row_fn, b_start, silu_gn_off):
                        # b_start keeps the core's B-slot walk in step with the
                        # DMA's ping-pong: three tiles per chunk is odd, so the
                        # parity flips and chunks must be issued in pairs.
                        raw_buf = raw_a_buffers[col][row][0]
                        use_lock(raw_a_con[col][row], LockAction.AcquireGreaterEqual, value=1)
                        # Fused GroupNorm apply + SiLU on the raw 66x64
                        # window, before its three W taps are im2row'd.
                        # input_pairs tells the kernel how many 64-channel
                        # chunks a row has (8 at Cin=512).
                        # output_rows / boundary_lane let the kernel zero the
                        # image-boundary pad windows after this pre-pass.
                        silu_affine_input(
                            raw_buf, gn_a_buf, gn_b_buf, input_pairs_c,
                            silu_gn_off, output_rows, boundary_lane
                        )
                        for panel in range(3):
                            for half in range(2):
                                im2row_fn(raw_buf, a_bufs[half], panel_indices[panel], halves[half])
                            if panel == 2:
                                use_lock(raw_a_prod[col][row], LockAction.Release, value=1)
                            b_buf = b_buffers[col][row][(b_start + panel) % 2]
                            use_lock(b_con[col][row], LockAction.AcquireGreaterEqual, value=1)
                            for half in range(2):
                                matmul(a_bufs[half], b_buf, c_buf, halves[half])
                            use_lock(b_prod[col][row], LockAction.Release, value=1)

                    def accumulate_output(im2row_fn, silu_gn_off):
                        use_lock(c_prod[col][row], LockAction.AcquireGreaterEqual, value=1)
                        init_bias(c_buf, bias_buf, bias_panel)
                        for _input_pair in range_(input_pairs_c if _KLOOP else input_chunks // 2):
                            im2row_gemm_chunk(im2row_fn, 0, silu_gn_off)
                            im2row_gemm_chunk(im2row_fn, 1, silu_gn_off)
                        use_lock(c_con[col][row], LockAction.Release, value=1)

                    use_lock(rtp_locks[col][row], LockAction.AcquireGreaterEqual, value=1)
                    middle_pairs = rtp_buffers[col][row][0][0]
                    output_rows = rtp_buffers[col][row][0][1]
                    if _KLOOP:
                        input_pairs_c = rtp_buffers[col][row][0][2]
                    silu_gn_off = rtp_buffers[col][row][0][3]
                    for _output_row in range_(output_rows):
                        accumulate_output(im2row_left, silu_gn_off)
                    for _middle_pair in range_(middle_pairs):
                        for _output_row in range_(output_rows):
                            accumulate_output(im2row_middle, silu_gn_off)
                        for _output_row in range_(output_rows):
                            accumulate_output(im2row_middle, silu_gn_off)
                    for _output_row in range_(output_rows):
                        accumulate_output(im2row_right, silu_gn_off)

        def build_core(col, row):
            @mem(core_tiles[row][col])
            def fused_mem(block):
                # Raw A arrives straight from the source memtile's multicast;
                # every core - leader or follower - just receives and im2rows it.
                a_in = dma_start(DMAChannelDir.S2MM, 0, dest=block[1], chain=block[3])
                with block[1]:
                    use_lock(raw_a_prod[col][row], LockAction.AcquireGreaterEqual, value=1)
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

      
        @runtime_sequence(
            np.ndarray[(512 + (_IMAGE_WIDTH + 2) * _IMAGE_WIDTH * 512,), dtype_in],
            np.ndarray[(4608 * 512 // 8,), dtype_bfp16],
            np.ndarray[(_IMAGE_WIDTH * _IMAGE_WIDTH * 512,), dtype_out],
        )
        def sequence(A, B, C):
            image_width = _IMAGE_WIDTH
            input_channels = 512
            output_channels = 512
            output_rows_per_lane = image_width // 8  # 512 rows / 8 spatial lanes
            width_blocks = image_width // tile_m
            middle_blocks = width_blocks - 2
            assert middle_blocks % 2 == 0
            middle_pairs = middle_blocks // 2
            SILU_GN_OFF = int(os.environ.get("SILU_GN_OFF", "0"))
            for col in all_cols:
                for row in range(rows_per_col):
                    rtp_buffers[col][row][0][0] = middle_pairs
                    rtp_buffers[col][row][0][1] = output_rows_per_lane
                    if _KLOOP:
                        rtp_buffers[col][row][0][2] = 3 * channel_chunks // 2
                    rtp_buffers[col][row][0][3] = SILU_GN_OFF
                    for word_index in range(bias_elems // 2):
                        bias_rtp_buffers[col][row][0][word_index] = (
                            _bias_rtp_placeholder(word_index)
                        )
                        gn_a_rtp_buffers[col][row][0][word_index] = (
                            _gn_a_rtp_placeholder(word_index)
                        )
                        gn_b_rtp_buffers[col][row][0][word_index] = (
                            _gn_b_rtp_placeholder(word_index)
                        )
                    set_lock_value(rtp_locks[col][row], 1)

            b_total = 4608 * tile_n // 8
            def make_a_tasks(output_row, width_block):
                w0 = 0 if width_block == 0 else width_block * tile_m - 1
                tasks = []
                for col in source_cols:
                    base_row = (
                        (col // group_cols)
                        * rows_per_col
                        * output_rows_per_lane
                        + rows_per_col * output_row
                    )
                    tasks.append(
                        shim_dma_single_bd_task(
                            alloc=f"A{col}_SHM_MT",
                            mem=A,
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
                        )
                    )
                return tasks

            def make_c_tasks(width_block):
                tasks = []
                for col in all_cols:
                    base_row = (
                        (col // group_cols)
                        * rows_per_col
                        * output_rows_per_lane
                    )
                    tasks.append(
                        shim_dma_single_bd_task(
                            alloc=f"C{col}_MT_SHM",
                            mem=C,
                            offset=base_row * image_width * output_channels
                            + width_block * tile_m * output_channels
                            + (col % group_cols) * tile_n,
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
                b_tasks = [
                    shim_dma_single_bd_task(
                        alloc=f"B{panel}_SHM_MT",
                        mem=B,
                        offset=panel * b_total,
                        sizes=[output_rows_per_lane, 1, 1, b_total],
                        strides=[0, 0, 0, 1],
                    )
                    for panel in range(group_cols)
                ]
                c_tasks = make_c_tasks(width_block)
                dma_start_task(*b_tasks, *c_tasks)
                previous_a = None
                for output_row in range(output_rows_per_lane):
                    a_tasks = make_a_tasks(output_row, width_block)
                    dma_start_task(*a_tasks)
                    if previous_a is not None:
                        dma_await_task(*previous_a)
                        dma_free_task(*previous_a)
                    previous_a = a_tasks

                dma_await_task(*previous_a)
                dma_free_task(*previous_a)

                dma_await_task(*c_tasks)
                dma_free_task(*b_tasks)



with mlir_mod_ctx() as ctx:
    single_mat_vect_mult()
    res = ctx.module.operation.verify()
    if res == True:
        print(ctx.module)
    else:
        print(res)
