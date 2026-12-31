"""BFP16 arrays: two-row bias, four-row bias with activation, and no bias with K packing of 256 or 512."""
import re
import sys

import numpy as np
from ml_dtypes import bfloat16
from aie.dialects.aie import *
from aie.dialects.aiex import *
from aie.extras.context import mlir_mod_ctx
from aie.extras.dialects import arith
from aie.helpers.dialects.scf import _for as range_

BIAS_RTP_SENTINEL = 0x7A500000
MAX_BIAS_N = 12288


def _dims(pairs):
    return dict(sizes=[size for size, _ in pairs], strides=[stride for _, stride in pairs])


def bias_rtp_placeholder(col, word_index):
    return BIAS_RTP_SENTINEL | (col << 16) | word_index


def shape(variant):
    match = re.fullmatch(r'mm_(bias_m128r2|bias|nk256|nk512)_M(\d+)_K(\d+)_N(\d+)(_silu)?', variant)
    if not match:
        raise ValueError(f'Unknown BFP16 projection: {variant}')
    return match[1], *map(int, match.groups()[1:4]), bool(match[5])


def make_array(variant):
    program, M_size, K_size, N_size, silu = shape(variant)
    biased = program in ('bias', 'bias_m128r2')
    n_aie_rows = 2 if program == 'bias_m128r2' else 4
    k_pack = 256 if program == 'nk256' else 512
    activation = 'act_m_float' if program == 'bias' else 'silu_m_float'
    # FLUX.1's denoiser replaces 0x7AC00000 with the mode of each layer. Elsewhere it is fixed: SiLU or none.
    mode = 0x7AC00000 if program == 'bias' else int(silu)

    dtype_out = np.dtype[bfloat16]
    dtype_bfp16 = np.dtype[v8bfp16ebs8]

    @device(AIEDevice.npu2)
    def device_body():

        m_size = 128
        k_size = 64
        n_size = 128

        B_size = k_size * n_size // 8
        C_size = m_size * n_size
        CT_A_size = 32*k_size
        CT_A_blk = CT_A_size // 8
        MT_A_size = m_size * k_pack
        MT_A_blk = MT_A_size // 8
        MT_B_size = 128*128 // 8
        MT_C_size = m_size*n_size
        r = 8
        r_blk = r  # (the C BD loop below reuses r as the core row index)
        t = 8

        CT_A_ty = np.ndarray[(CT_A_blk,), dtype_bfp16]
        B_ty = np.ndarray[(B_size,), dtype_bfp16]
        MT_A_ty = np.ndarray[(MT_A_blk,), dtype_bfp16]
        MT_B_ty = np.ndarray[(MT_B_size,), dtype_bfp16]
        midC_ty = np.ndarray[(C_size,), dtype_out]
        buffer_c_ty = np.ndarray[(MT_C_size*n_aie_rows,), dtype_out]
        rtp_config_ty = np.ndarray[(32,), np.dtype[np.int32]]
        if biased:
            bias_rtp_ty = np.ndarray[(MAX_BIAS_N // 8 // 2,), np.dtype[np.int32]]
            init_bias = external_func("init_c_with_bias", inputs=[midC_ty, bias_rtp_ty, T.i32()], link_with="mm_own.o")

        matmul = external_func(
            "matmul_bf16_f32",
            inputs=[CT_A_ty, B_ty, midC_ty, T.i32()], link_with="mm_own.o")
        matmul_init = external_func(
            "matmul_bf16_f32_init",
            inputs=[CT_A_ty, B_ty, midC_ty, T.i32()], link_with="mm_own.o")
        activate = external_func(activation, inputs=[midC_ty, T.i32()], link_with="mm_own.o")

        n_aie_cols = 8
        tiles = [
            [tile(col, row) for col in range(0, n_aie_cols)] for row in range(0, 6)
        ]

        shim_tiles = tiles[0]
        mem_tiles = tiles[1]
        core_tiles = tiles[2:]

        for i in range(n_aie_cols):
            if i < n_aie_rows:  # shim i feeds core row i (multicast to mem tiles i and i + 4)
                shim_dma_allocation(f"A{i}_SHM_CT", shim_tiles[i], DMAChannelDir.MM2S, 0)  # A input
            shim_dma_allocation(f"B{i}_SHM_CT", shim_tiles[i], DMAChannelDir.MM2S, 1)   #B input
            shim_dma_allocation(f"C{i}_CT_SHM", shim_tiles[i], DMAChannelDir.S2MM, 0)   #C output

        MTA_prod_lock = [None]*n_aie_cols
        MTA_con_lock = [None]*n_aie_cols
        MTB_prod_lock = [None]*n_aie_cols
        MTB_con_lock = [None]*n_aie_cols
        MTC_prod_lock = [None]*n_aie_cols
        MTC_con_lock = [None]*n_aie_cols
        MTA_buffers = [None]*n_aie_cols
        MTB_buffers = [None]*n_aie_cols
        MTC_buffers = [None]*n_aie_cols

        for col in range(n_aie_cols):
            MTA_prod_lock[col] = [
                lock(mem_tiles[col], lock_id=0, init=2, sym_name=f"MTA0_prod_{col}_0_lock"),
                ]
            MTA_con_lock[col] = [
                lock(mem_tiles[col], lock_id=1, init=0, sym_name=f"MTA0_con_{col}_0_lock"),
                lock(mem_tiles[col], lock_id=2, init=0, sym_name=f"MTA0_con_{col}_1_lock"),
                lock(mem_tiles[col], lock_id=3, init=0, sym_name=f"MTA0_con_{col}_2_lock"),
                lock(mem_tiles[col], lock_id=4, init=0, sym_name=f"MTA0_con_{col}_3_lock"),
                lock(mem_tiles[col], lock_id=5, init=0, sym_name=f"MTA0_con_{col}_4_lock"),
                lock(mem_tiles[col], lock_id=6, init=0, sym_name=f"MTA0_con_{col}_5_lock"),
                lock(mem_tiles[col], lock_id=7, init=0, sym_name=f"MTA0_con_{col}_6_lock"),
                lock(mem_tiles[col], lock_id=8, init=0, sym_name=f"MTA0_con_{col}_7_lock"),
                ]
            MTB_prod_lock[col] = [
                lock(mem_tiles[col], lock_id=9, init=2, sym_name=f"MTB0_prod_{col}_0_lock"),
                ]
            MTB_con_lock[col] = [
                lock(mem_tiles[col], lock_id=10, init=0, sym_name=f"MTB0_con_{col}_0_lock"),
                lock(mem_tiles[col], lock_id=11, init=0, sym_name=f"MTB0_con_{col}_1_lock"),
                lock(mem_tiles[col], lock_id=12, init=0, sym_name=f"MTB0_con_{col}_2_lock"),
                lock(mem_tiles[col], lock_id=13, init=0, sym_name=f"MTB0_con_{col}_3_lock"),
                lock(mem_tiles[col], lock_id=14, init=0, sym_name=f"MTB0_con_{col}_4_lock"),
                lock(mem_tiles[col], lock_id=15, init=0, sym_name=f"MTB0_con_{col}_5_lock"),
                lock(mem_tiles[col], lock_id=16, init=0, sym_name=f"MTB0_con_{col}_6_lock"),
                lock(mem_tiles[col], lock_id=17, init=0, sym_name=f"MTB0_con_{col}_7_lock"),
                ]
            MTC_prod_lock[col] = [
                lock(mem_tiles[col], lock_id=(18, 19, 21, 22)[r], init=1, sym_name=f"MTC0_prod_{col}_{r}_lock")
                for r in range(n_aie_rows)
                ]
            MTC_con_lock[col] = [
                lock(mem_tiles[col], lock_id=23 + r, init=0, sym_name=f"MTC0_con_{col}_{r}_lock")
                for r in range(n_aie_rows)
                ]
            MTA_buffers[col] = [
                buffer(tile=mem_tiles[col], datatype=MT_A_ty, name=f"MTA0_{col}_0"),
                buffer(tile=mem_tiles[col], datatype=MT_A_ty, name=f"MTA0_{col}_1")
            ]
            MTB_buffers[col] = [
                buffer(tile=mem_tiles[col], datatype=MT_B_ty, name=f"MTB0_{col}_0"),
                buffer(tile=mem_tiles[col], datatype=MT_B_ty, name=f"MTB0_{col}_1")
            ]
            MTC_buffers[col] = [
                buffer(tile=mem_tiles[col], datatype=buffer_c_ty, name=f"MTC0_{col}_0"),

            ]

        n_ct_per_col = n_aie_rows
        inA_col_prod_lock = [None]*n_aie_cols
        inA_col_con_lock = [None]*n_aie_cols
        inB_col_prod_lock = [None]*n_aie_cols
        inB_col_con_lock = [None]*n_aie_cols
        outC_col_prod_lock = [None]*n_aie_cols
        outC_col_con_lock = [None]*n_aie_cols
        inA_col_buffers = [None]*n_aie_cols
        inB_col_buffers = [None]*n_aie_cols
        outC_col_buffers = [None]*n_aie_cols
        midC_col_buffers = [None]*n_aie_cols
        rtp00_config_buffers = [None]*n_aie_cols
        rtp00_lock = [None]*n_aie_cols
        bias_rtp_buffers = [None]*n_aie_cols
        for col in range(n_aie_cols):
            inA_col_prod_lock[col] = [None]*n_ct_per_col
            inA_col_con_lock[col] = [None]*n_ct_per_col
            inB_col_prod_lock[col] = [None]*n_ct_per_col
            inB_col_con_lock[col] = [None]*n_ct_per_col
            outC_col_prod_lock[col] = [None]*n_ct_per_col
            outC_col_con_lock[col] = [None]*n_ct_per_col
            inA_col_buffers[col] = [None]*n_ct_per_col
            inB_col_buffers[col] = [None]*n_ct_per_col
            outC_col_buffers[col] = [None]*n_ct_per_col
            midC_col_buffers[col] = [None]*n_ct_per_col
            rtp00_config_buffers[col] = [None]*n_ct_per_col
            rtp00_lock[col] = [None]*n_ct_per_col
            bias_rtp_buffers[col] = [None]*n_ct_per_col
            for row in range(n_ct_per_col):
                inA_col_prod_lock[col][row] = lock(core_tiles[row][col], lock_id=0, init=2, sym_name=f"inA0_CT0_{row}_{col}_prod_lock")
                inA_col_con_lock[col][row] = lock(core_tiles[row][col], lock_id=1, init=0, sym_name=f"inA0_CT0_{row}_{col}_con_lock")
                inA_col_buffers[col][row] = [
                    buffer(tile=core_tiles[row][col], datatype=CT_A_ty, name=f"inA0_mt_to_ct0_{row}_{col}_0"),
                    buffer(tile=core_tiles[row][col], datatype=CT_A_ty, name=f"inA0_mt_to_ct0_{row}_{col}_1")
                ]
                inB_col_prod_lock[col][row] = lock(core_tiles[row][col], lock_id=2, init=2, sym_name=f"inB0_CT0_{row}_{col}_prod_lock")
                inB_col_con_lock[col][row] = lock(core_tiles[row][col], lock_id=3, init=0, sym_name=f"inB0_CT0_{row}_{col}_con_lock")
                inB_col_buffers[col][row] = [
                    buffer(tile=core_tiles[row][col], datatype=B_ty, name=f"inB0_mt_to_ct0_{row}_{col}_0"),
                    buffer(tile=core_tiles[row][col], datatype=B_ty, name=f"inB0_mt_to_ct0_{row}_{col}_1")
                ]
                outC_col_prod_lock[col][row] = lock(core_tiles[row][col], lock_id=4, init=1, sym_name=f"outC0_CT0_{row}_{col}_prod_lock")
                outC_col_con_lock[col][row] = lock(core_tiles[row][col], lock_id=5, init=0, sym_name=f"outC0_CT0_{row}_{col}_con_lock")
                outC_col_buffers[col][row] = [
                    buffer(tile=core_tiles[row][col], datatype=midC_ty, name=f"outC0_ct0_to_mt_{row}_{col}_0"),
                ]
                rtp00_config_buffers[col][row] = [
                    buffer(tile=core_tiles[row][col], datatype=rtp_config_ty, initial_value= np.array([1], dtype=np.int32), name=f"rtp0_config{row}_{col}", use_write_rtp=True)
                ]
                rtp00_lock[col][row] = lock(core_tiles[row][col], lock_id=6, init=0, sym_name=f"rtp0{row}_{col}_lock")
                if biased:
                    bias_rtp_buffers[col][row] = [
                        buffer(tile=core_tiles[row][col], datatype=bias_rtp_ty, name=f"bias_rtp{row}_{col}", use_write_rtp=True)
                    ]

        for r in range(n_aie_rows):
            half = n_aie_cols // 2
            flow(shim_tiles[r], WireBundle.DMA, 0, mem_tiles[r], WireBundle.DMA, 0)
            flow(shim_tiles[r], WireBundle.DMA, 0, mem_tiles[r + half], WireBundle.DMA, 0)
            for c in range(half):
                flow(mem_tiles[r], WireBundle.DMA, 0, core_tiles[r][c], WireBundle.DMA, 0)
                flow(mem_tiles[r + half], WireBundle.DMA, 0, core_tiles[r][c + half], WireBundle.DMA, 0)
        for col in range(n_aie_cols):
            flow(shim_tiles[col], WireBundle.DMA, 1, mem_tiles[col], WireBundle.DMA, 1)
            for r in range(n_aie_rows):
                flow(mem_tiles[col], WireBundle.DMA, 1, core_tiles[r][col], WireBundle.DMA, 1)
                flow(core_tiles[r][col], WireBundle.DMA, 0, mem_tiles[col], WireBundle.DMA, 2 + r)
            flow(mem_tiles[col], WireBundle.DMA, 2, shim_tiles[col], WireBundle.DMA, 0)

        a_mem_cols = [r for r in range(n_aie_rows)] + [r + n_aie_cols // 2 for r in range(n_aie_rows)]
        for col in range(n_aie_cols):
            MT_tile = mem_tiles[col]
            has_a = col in a_mem_cols
            @memtile_dma(MT_tile)
            def m(block):
                if has_a:
                    dma_start(DMAChannelDir.S2MM, 0, dest=block[1], chain=block[3]) #receive A from shim
                    with block[1]:
                        use_lock(MTA_prod_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(MTA_buffers[col][0], offset= 0, transfer_len= MT_A_blk)
                        use_lock(MTA_con_lock[col][0], LockAction.Release, value=1)
                        next_bd(block[2])
                    with block[2]:
                        use_lock(MTA_prod_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(MTA_buffers[col][1], offset= 0, transfer_len= MT_A_blk)
                        use_lock(MTA_con_lock[col][0], LockAction.Release, value=1)
                        next_bd(block[1])
                    with block[3]:
                        dma_start(DMAChannelDir.MM2S, 0, dest=block[4], chain=block[11]) #send A to cores
                    with block[4]:
                        use_lock(MTA_con_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(MTA_buffers[col][0], offset= 0, transfer_len= MT_A_blk)
                        use_lock(MTA_prod_lock[col][0], LockAction.Release, value=1)
                        next_bd(block[5])
                    with block[5]:
                        use_lock(MTA_con_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(MTA_buffers[col][1], offset= 0, transfer_len= MT_A_blk)
                        use_lock(MTA_prod_lock[col][0], LockAction.Release, value=1)
                        next_bd(block[4])
                    with block[11]:
                        dma_start(DMAChannelDir.S2MM, 1, dest=block[12], chain=block[14]) #receive B from shim
                else:
                    dma_start(DMAChannelDir.S2MM, 1, dest=block[12], chain=block[14]) #receive B from shim
                with block[12]:
                    use_lock(MTB_prod_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTB_buffers[col][0], offset= 0, transfer_len= MT_B_size)
                    use_lock(MTB_con_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[13])
                with block[13]:
                    use_lock(MTB_prod_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTB_buffers[col][1], offset= 0, transfer_len= MT_B_size)
                    use_lock(MTB_con_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[12])
                with block[14]:
                    dma_start(DMAChannelDir.MM2S, 1, dest=block[15], chain=block[19]) #send B to cores
                with block[15]:
                    use_lock(MTB_con_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTB_buffers[col][0], offset= 0, transfer_len= MT_B_size)
                    use_lock(MTB_prod_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[16])
                with block[16]:
                    use_lock(MTB_con_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTB_buffers[col][1], offset= 0, transfer_len= MT_B_size)
                    use_lock(MTB_prod_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[15])
                for r in range(n_aie_rows):
                    with block[19 + 2 * r]:
                        dma_start(DMAChannelDir.S2MM, 2 + r, dest=block[20 + 2 * r], chain=block[21 + 2 * r])
                    with block[20 + 2 * r]:
                        use_lock(MTC_prod_lock[col][r], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(MTC_buffers[col][0], offset= MT_C_size * r, transfer_len= MT_C_size, **_dims([(m_size // r_blk, r_blk * n_size), (n_size // t, t), (r_blk, n_size), (t, 1)]))
                        use_lock(MTC_con_lock[col][r], LockAction.Release, value=1)
                        next_bd(block[20 + 2 * r])
                with block[19 + 2 * n_aie_rows]:
                    dma_start(DMAChannelDir.MM2S, 2, dest=block[40], chain=block[50])
                for c_row in range(n_aie_rows):
                    with block[40 + c_row]:
                        use_lock(MTC_con_lock[col][c_row], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(MTC_buffers[col][0], offset=MT_C_size * c_row, transfer_len=MT_C_size)
                        use_lock(MTC_prod_lock[col][c_row], LockAction.Release, value=1)
                        next_bd(block[40 + (c_row + 1) % n_aie_rows])
                with block[50]:
                    EndOp()

        for col in range(n_aie_cols):
            for row in range(n_ct_per_col):
                @mem(core_tiles[row][col])
                def m(block):
                    A = dma_start(DMAChannelDir.S2MM, 0, dest=block[1], chain=block[3])
                    with block[1]:
                        use_lock(inA_col_prod_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(inA_col_buffers[col][row][0], offset= 0, transfer_len= CT_A_blk)
                        use_lock(inA_col_con_lock[col][row], LockAction.Release, value=1)
                        next_bd(block[2])
                    with block[2]:
                        use_lock(inA_col_prod_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(inA_col_buffers[col][row][1], offset= 0, transfer_len= CT_A_blk)
                        use_lock(inA_col_con_lock[col][row], LockAction.Release, value=1)
                        next_bd(block[1])
                    with block[3]:
                        B = dma_start(DMAChannelDir.S2MM, 1, dest=block[4], chain=block[6])
                    with block[4]:
                        use_lock(inB_col_prod_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(inB_col_buffers[col][row][0], offset=0, transfer_len=B_size)
                        use_lock(inB_col_con_lock[col][row], LockAction.Release, value=1)
                        next_bd(block[5])
                    with block[5]:
                        use_lock(inB_col_prod_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(inB_col_buffers[col][row][1], offset=0, transfer_len=B_size)
                        use_lock(inB_col_con_lock[col][row], LockAction.Release, value=1)
                        next_bd(block[4])
                    with block[6]:
                        C = dma_start(DMAChannelDir.MM2S, 0, dest=block[7], chain=block[9])
                    with block[7]:
                        use_lock(outC_col_con_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(outC_col_buffers[col][row][0], offset=0, transfer_len=C_size)
                        use_lock(outC_col_prod_lock[col][row], LockAction.Release, value=1)
                        next_bd(block[7])

                    with block[9]:
                        EndOp()
            for row in range(n_ct_per_col):
                @core(core_tiles[row][col], stack_size=1024 * 4)
                def core_body():
                    for _ in range_(sys.maxsize):

                        def k_tile(buffer_index, kernel=matmul):
                            use_lock(inB_col_con_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                            ele_b = inB_col_buffers[col][row][buffer_index]
                            for j in range_(0, m_size // 32, 2):
                                int_type = IntegerType.get_signless(32)
                                i32_val = arith.index_cast(j, to=int_type)
                                i32_val_1 = arith.addi(i32_val, arith.constant(1, int_type))
                                use_lock(inA_col_con_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                                kernel(inA_col_buffers[col][row][0], ele_b, ele_out, i32_val)
                                use_lock(inA_col_prod_lock[col][row], LockAction.Release, value=1)
                                use_lock(inA_col_con_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                                kernel(inA_col_buffers[col][row][1], ele_b, ele_out, i32_val_1)
                                use_lock(inA_col_prod_lock[col][row], LockAction.Release, value=1)
                            use_lock(inB_col_prod_lock[col][row], LockAction.Release, value=1)

                        use_lock(rtp00_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                        num_iter = rtp00_config_buffers[col][row][0][0]
                        num_N = rtp00_config_buffers[col][row][0][1]
                        num_M = rtp00_config_buffers[col][row][0][2]
                        act = rtp00_config_buffers[col][row][0][3]

                        # CLIP iterates over N first. Biased GEMMs stream one M group at a time.
                        for _ in range_(num_M if biased else num_N):
                            for panel_index in range_(num_N if biased else num_M):
                                use_lock(outC_col_prod_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                                ele_out = outC_col_buffers[col][row][0]
                                if biased:
                                    int_type = IntegerType.get_signless(32)
                                    panel = arith.index_cast(panel_index, to=int_type)
                                    init_bias(ele_out, bias_rtp_buffers[col][row][0], panel)
                                    k_tile(0)
                                else:
                                    k_tile(0, matmul_init)
                                k_tile(1)
                                for i in range_(1, num_iter):
                                    k_tile(0)
                                    k_tile(1)
                                activate(ele_out, act)
                                use_lock(outC_col_con_lock[col][row], LockAction.Release,value=1)

        whole_row_size = m_size * n_aie_rows            # rows per M chunk
        assert M_size % whole_row_size == 0, f"M must be a multiple of {whole_row_size}"
        assert K_size % k_pack == 0, f"K must be a multiple of {k_pack}"
        assert N_size % (n_size * n_aie_cols) == 0, "N must be a multiple of 1024"
        assert not biased or N_size <= MAX_BIAS_N, f"bias RTP holds N <= {MAX_BIAS_N}"

        @runtime_sequence(np.ndarray[(M_size * K_size // 8,), dtype_bfp16],
                          np.ndarray[(K_size * N_size // 8,), dtype_bfp16],
                          np.ndarray[(M_size * N_size,), dtype_out])
        def sequence(A, B, C):
            K_div_k = K_size // k_size // 2
            num_N = N_size // n_size // n_aie_cols      # N panels per AIE column
            num_M = M_size // whole_row_size            # whole_row_size-row chunks
            bias_words = num_N * n_size // 2            # this column's bias, two bf16 per i32
            for col in range(n_aie_cols):
                for i in range(n_aie_rows):
                    rtp00_config_buffers[col][i][0][0] = K_div_k
                    rtp00_config_buffers[col][i][0][1] = num_N
                    rtp00_config_buffers[col][i][0][2] = num_M
                    rtp00_config_buffers[col][i][0][3] = mode
                    if biased:
                        for word_index in range(bias_words):
                            bias_rtp_buffers[col][i][0][word_index] = bias_rtp_placeholder(col, word_index)
                    set_lock_value(rtp00_lock[col][i], 1)

            one_A_size = m_size * K_size                # one m_size-row A slab, in values
            one_A_blk = one_A_size // 8                 # ... in bfp16 blocks (host pre-tiles slabs)
            one_C_size = m_size * N_size
            B_per_col_offset = K_size // 8 * N_size // n_aie_cols

            def start_chunk(chunk):
                a_off = chunk * one_A_size * n_aie_rows
                c_off = chunk * one_C_size * n_aie_rows
                a_tasks, b_tasks, c_tasks = [], [], []
                for j in range(n_aie_cols):
                    if j < n_aie_rows:
                        t = shim_dma_single_bd_task(
                            alloc=f"A{j}_SHM_CT", mem=A,
                            offset=(a_off + j * m_size * K_size) // 8,
                            sizes=[num_N, 1, 1, one_A_blk],
                            strides=[0, 0, 0, 1],       # stride-0 outer dim = repeat once per N panel
                        )
                        dma_start_task(t)
                        a_tasks.append(t)
                    t = shim_dma_single_bd_task(
                        alloc=f"B{j}_SHM_CT", mem=B,
                        offset=B_per_col_offset * j,
                        sizes=[1, 1, 1, B_per_col_offset],
                        strides=[0, 0, 0, 1],
                    )
                    dma_start_task(t)
                    b_tasks.append(t)
                    t = shim_dma_single_bd_task(
                        alloc=f"C{j}_CT_SHM", mem=C,
                        offset=c_off + j * n_size,
                        sizes=[1, num_N, n_aie_rows * m_size, n_size],
                        strides=[0, n_aie_cols * n_size, N_size, 1],
                        issue_token=True,
                    )
                    dma_start_task(t)
                    c_tasks.append(t)
                return a_tasks, b_tasks, c_tasks

            def finish_chunk(tasks):
                a_tasks, b_tasks, c_tasks = tasks
                for t in c_tasks:
                    dma_await_task(t)
                for j in range(n_aie_cols):
                    if j < len(a_tasks):
                        dma_free_task(a_tasks[j], b_tasks[j])
                    else:
                        dma_free_task(b_tasks[j])

            previous = None
            for chunk in range(num_M):
                # The NK arrays drain the DMA queue before an unpaired final chunk.
                if not biased and chunk == num_M - 1 and num_M % 2 and previous is not None:
                    finish_chunk(previous)
                    previous = None
                current = start_chunk(chunk)
                if previous is not None:
                    finish_chunk(previous)
                previous = current
            finish_chunk(previous)


if __name__ == '__main__':
    with mlir_mod_ctx() as ctx:
        make_array(sys.argv[1])
        print(ctx.module)
