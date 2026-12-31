"""FLUX.1 BF16 projection."""
from pathlib import Path
import sys

import numpy as np
from ml_dtypes import bfloat16
from aie.dialects.aie import *
from aie.dialects.aiex import *
from aie.extras.context import mlir_mod_ctx
from aie.extras.dialects import arith
from aie.helpers.dialects.scf import _for as range_

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from instructions.shim import projection


def _dims(pairs):
    return dict(sizes=[size for size, _ in pairs], strides=[stride for _, stride in pairs])


def make_array(variant):
    dtype_in = np.dtype[bfloat16]
    dtype_out = np.dtype[bfloat16]
    dtype_midc = np.dtype[np.float32]

    @device(AIEDevice.npu2)
    def device_body():

        m_size = 128
        k_size = 64
        n_size = 64

        B_size = k_size * n_size
        C_size = m_size * n_size
        CT_A_size = 2*8*k_size
        CT_C_size = 64
        MT_A_size = 128*512
        MT_B_size = 512*64
        MT_C_size = 128*64
        r = 8
        s = 8
        t = 8

        CT_A_ty = np.ndarray[(CT_A_size,), dtype_in]
        CT_C_ty = np.ndarray[(CT_C_size,), dtype_out]
        B_ty = np.ndarray[(B_size,), dtype_in]
        MT_A_ty = np.ndarray[(MT_A_size,), dtype_in]
        MT_B_ty = np.ndarray[(MT_B_size,), dtype_in]
        midC_ty = np.ndarray[(C_size,), dtype_midc]
        buffer_c_ty = np.ndarray[(MT_C_size*4,), dtype_out]
        rtp_config_ty = np.ndarray[(1,), np.dtype[np.int32]]
        dtype_in_str = "bf16"
        dtype_out_str = "f32"
        matmul_func_name = (
            f"matmul_{dtype_in_str}_{dtype_out_str}"
        )
        matmul = external_func(
            matmul_func_name,
            inputs=[CT_A_ty, B_ty, midC_ty, T.i32()], link_with="mm_own.o")
        passthrough = external_func("pass_m_float", inputs=[midC_ty, CT_C_ty, T.i32()], link_with="mm_own.o")
        zero = external_func("zero_m_f32", inputs=[midC_ty], link_with="mm_own.o")

        n_aie_cols = 8
        tiles = [
            [tile(col, row) for col in range(0, n_aie_cols)] for row in range(0, 6)
        ]

        shim_tiles = tiles[0]
        mem_tiles = tiles[1]
        core_tiles = tiles[2:]
        for i in range(4):
            shim_dma_allocation(f"A{i}_SHM_CT", shim_tiles[i], DMAChannelDir.MM2S, 0)   #A input
        for i in range(8):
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
                lock(mem_tiles[col], lock_id=18, init=2, sym_name=f"MTC0_prod_{col}_0_lock"),
                lock(mem_tiles[col], lock_id=19, init=0, sym_name=f"MTC0_prod_{col}_1_lock"),
                lock(mem_tiles[col], lock_id=21, init=0, sym_name=f"MTC0_prod_{col}_2_lock"),
                lock(mem_tiles[col], lock_id=22, init=0, sym_name=f"MTC0_prod_{col}_3_lock"),
                ]
            MTC_con_lock[col] = [
                lock(mem_tiles[col], lock_id=23, init=0, sym_name=f"MTC0_con_{col}_0_lock"),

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
                buffer(tile=mem_tiles[col], datatype=buffer_c_ty, name=f"MTC0_{col}_1"),

            ]

        n_ct_per_col = 4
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
        rtp_config_buffers = [None]*n_aie_cols
        rtp_lock = [None]*n_aie_cols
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
            rtp_config_buffers[col] = [None]*n_ct_per_col
            rtp_lock[col] = [None]*n_ct_per_col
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
                outC_col_prod_lock[col][row] = lock(core_tiles[row][col], lock_id=4, init=2, sym_name=f"outC0_CT0_{row}_{col}_prod_lock")
                outC_col_con_lock[col][row] = lock(core_tiles[row][col], lock_id=5, init=0, sym_name=f"outC0_CT0_{row}_{col}_con_lock")
                outC_col_buffers[col][row] = [
                    buffer(tile=core_tiles[row][col], datatype=CT_C_ty, name=f"outC0_ct0_to_mt_{row}_{col}_0"),
                    buffer(tile=core_tiles[row][col], datatype=CT_C_ty, name=f"outC0_ct0_to_mt_{row}_{col}_1")
                ]
                midC_col_buffers[col][row] = [
                    buffer(tile=core_tiles[row][col], datatype=midC_ty, name=f"midC0_ct0_to_mt_{row}_{col}_0"),
                ]
                rtp_config_buffers[col][row] = [
                    buffer(tile=core_tiles[row][col], datatype=rtp_config_ty, initial_value= np.array([1], dtype=np.int32), name=f"rtp0_config{row}_{col}", use_write_rtp=True)
                ]
                rtp_lock[col][row] = lock(core_tiles[row][col], lock_id=6, init=0, sym_name=f"rtp0{row}_{col}_lock")

        for col in range(n_aie_cols//2):
            flow(shim_tiles[col], WireBundle.DMA, 0, mem_tiles[col], WireBundle.DMA, 0)  #write A to CT
            flow(shim_tiles[col], WireBundle.DMA, 1, mem_tiles[col], WireBundle.DMA, 1)  #write B to CT

            flow(mem_tiles[col], WireBundle.DMA, 0, core_tiles[col][0], WireBundle.DMA, 0)
            flow(mem_tiles[col], WireBundle.DMA, 0, core_tiles[col][1], WireBundle.DMA, 0)
            flow(mem_tiles[col], WireBundle.DMA, 0, core_tiles[col][2], WireBundle.DMA, 0)
            flow(mem_tiles[col], WireBundle.DMA, 0, core_tiles[col][3], WireBundle.DMA, 0)
            flow(mem_tiles[col], WireBundle.DMA, 0, core_tiles[col][4], WireBundle.DMA, 0)
            flow(mem_tiles[col], WireBundle.DMA, 0, core_tiles[col][5], WireBundle.DMA, 0)
            flow(mem_tiles[col], WireBundle.DMA, 0, core_tiles[col][6], WireBundle.DMA, 0)
            flow(mem_tiles[col], WireBundle.DMA, 0, core_tiles[col][7], WireBundle.DMA, 0)

            flow(mem_tiles[col], WireBundle.DMA, 1, core_tiles[0][col], WireBundle.DMA, 1)
            flow(mem_tiles[col], WireBundle.DMA, 1, core_tiles[1][col], WireBundle.DMA, 1)
            flow(mem_tiles[col], WireBundle.DMA, 1, core_tiles[2][col], WireBundle.DMA, 1)
            flow(mem_tiles[col], WireBundle.DMA, 1, core_tiles[3][col], WireBundle.DMA, 1)

            flow(core_tiles[0][col], WireBundle.DMA, 0, mem_tiles[col], WireBundle.DMA, 2)  #write C to CT
            flow(core_tiles[1][col], WireBundle.DMA, 0, mem_tiles[col], WireBundle.DMA, 3)  #write C to CT
            flow(core_tiles[2][col], WireBundle.DMA, 0, mem_tiles[col], WireBundle.DMA, 4)  #write C to CT
            flow(core_tiles[3][col], WireBundle.DMA, 0, mem_tiles[col], WireBundle.DMA, 5)  #write C to CT

            flow(mem_tiles[col], WireBundle.DMA, 2, shim_tiles[col], WireBundle.DMA, 0)  #write C to CT
        for col in range(n_aie_cols//2, n_aie_cols):

            flow(shim_tiles[col], WireBundle.DMA, 1, mem_tiles[col], WireBundle.DMA, 1)  #write B to CT

            flow(mem_tiles[col], WireBundle.DMA, 1, core_tiles[0][col], WireBundle.DMA, 1)
            flow(mem_tiles[col], WireBundle.DMA, 1, core_tiles[1][col], WireBundle.DMA, 1)
            flow(mem_tiles[col], WireBundle.DMA, 1, core_tiles[2][col], WireBundle.DMA, 1)
            flow(mem_tiles[col], WireBundle.DMA, 1, core_tiles[3][col], WireBundle.DMA, 1)

            flow(core_tiles[0][col], WireBundle.DMA, 0, mem_tiles[col], WireBundle.DMA, 2)  #write C to CT
            flow(core_tiles[1][col], WireBundle.DMA, 0, mem_tiles[col], WireBundle.DMA, 3)  #write C to CT
            flow(core_tiles[2][col], WireBundle.DMA, 0, mem_tiles[col], WireBundle.DMA, 4)  #write C to CT
            flow(core_tiles[3][col], WireBundle.DMA, 0, mem_tiles[col], WireBundle.DMA, 5)  #write C to CT

            flow(mem_tiles[col], WireBundle.DMA, 2, shim_tiles[col], WireBundle.DMA, 0)  #write C to CT

        for col in range(n_aie_cols//2):
            MT_tile = mem_tiles[col]
            @memtile_dma(MT_tile)
            def m(block):
                s0 = dma_start(DMAChannelDir.S2MM, 0, dest=block[1], chain=block[3]) #receive A from ST
                with block[1]:
                    use_lock(MTA_prod_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTA_buffers[col][0], offset= 0, transfer_len= MT_A_size, **_dims([(16, 512), (8, 64), (8, 8192), (64, 1)]))
                    use_lock(MTA_con_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[2])
                with block[2]:
                    use_lock(MTA_prod_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTA_buffers[col][1], offset= 0, transfer_len= MT_A_size, **_dims([(16, 512), (8, 64), (8, 8192), (64, 1)]))
                    use_lock(MTA_con_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[1])
                with block[3]:
                    r0 = dma_start(DMAChannelDir.MM2S, 0, dest=block[4], chain=block[11]) #receive B from ST
                with block[4]:
                    use_lock(MTA_con_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTA_buffers[col][0], offset= 0, transfer_len= MT_A_size, **_dims([(m_size // r, r * 64), (64 // s, s), (r, 64), (s, 1)]))  #(8,1)
                    use_lock(MTA_prod_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[5])
                with block[5]:
                    use_lock(MTA_con_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTA_buffers[col][1], offset= 0, transfer_len= MT_A_size, **_dims([(m_size // r, r * 64), (64 // s, s), (r, 64), (s, 1)]))  #(8,1)
                    use_lock(MTA_prod_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[4])
                with block[11]:
                    s1 = dma_start(DMAChannelDir.S2MM, 1, dest=block[12], chain=block[14]) #receive C from ST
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
                    r1 = dma_start(DMAChannelDir.MM2S, 1, dest=block[15], chain=block[24]) #receive C from ST
                with block[15]:
                    use_lock(MTB_con_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTB_buffers[col][0], offset= 0, transfer_len= MT_B_size, **_dims([(64 // s, s * n_size), (n_size // t, t), (s, n_size), (t, 1)]))  #(8,1)
                    use_lock(MTB_prod_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[16])
                with block[16]:
                    use_lock(MTB_con_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTB_buffers[col][1], offset= 0, transfer_len= MT_B_size, **_dims([(64 // s, s * n_size), (n_size // t, t), (s, n_size), (t, 1)]))  #(8,1)
                    use_lock(MTB_prod_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[15])
                with block[24]:
                    s2 = dma_start(DMAChannelDir.S2MM, 2, dest=block[25], chain=block[27]) #receive C from ST
                with block[25]:
                    use_lock(MTC_prod_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTC_buffers[col][0], offset= 0, transfer_len= MT_C_size, **_dims([(m_size // r, r * n_size), (n_size // t, t), (r, n_size), (t, 1)]))                 #(8,1)
                    use_lock(MTC_prod_lock[col][1], LockAction.Release, value=1)
                    next_bd(block[26])
                with block[26]:
                    use_lock(MTC_prod_lock[col][0], LockAction.AcquireGreaterEqual)
                    dma_bd(MTC_buffers[col][1], offset= 0, transfer_len= MT_C_size, **_dims([(m_size // r, r * n_size), (n_size // t, t), (r, n_size), (t, 1)]))                 #(8,1)
                    use_lock(MTC_prod_lock[col][1], LockAction.Release, value=1)
                    next_bd(block[25])
                with block[27]:
                    s2 = dma_start(DMAChannelDir.S2MM, 3, dest=block[28], chain=block[30]) #receive C from ST
                with block[28]:
                    use_lock(MTC_prod_lock[col][1], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTC_buffers[col][0], offset= MT_C_size, transfer_len= MT_C_size, **_dims([(m_size // r, r * n_size), (n_size // t, t), (r, n_size), (t, 1)]))                 #(8,1)
                    use_lock(MTC_prod_lock[col][2], LockAction.Release, value=1)
                    next_bd(block[29])
                with block[29]:
                    use_lock(MTC_prod_lock[col][1], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTC_buffers[col][1], offset= MT_C_size, transfer_len= MT_C_size, **_dims([(m_size // r, r * n_size), (n_size // t, t), (r, n_size), (t, 1)]))                 #(8,1)
                    use_lock(MTC_prod_lock[col][2], LockAction.Release, value=1)
                    next_bd(block[28])
                with block[30]:
                    s2 = dma_start(DMAChannelDir.S2MM, 4, dest=block[31], chain=block[33]) #receive C from ST
                with block[31]:
                    use_lock(MTC_prod_lock[col][2], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTC_buffers[col][0], offset= MT_C_size * 2, transfer_len= MT_C_size, **_dims([(m_size // r, r * n_size), (n_size // t, t), (r, n_size), (t, 1)]))                 #(8,1)
                    use_lock(MTC_prod_lock[col][3], LockAction.Release, value=1)
                    next_bd(block[32])
                with block[32]:
                    use_lock(MTC_prod_lock[col][2], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTC_buffers[col][1], offset= MT_C_size * 2, transfer_len= MT_C_size, **_dims([(m_size // r, r * n_size), (n_size // t, t), (r, n_size), (t, 1)]))                 #(8,1)
                    use_lock(MTC_prod_lock[col][3], LockAction.Release, value=1)
                    next_bd(block[31])
                with block[33]:
                    s2 = dma_start(DMAChannelDir.S2MM, 5, dest=block[34], chain=block[36]) #receive C from ST
                with block[34]:
                    use_lock(MTC_prod_lock[col][3], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTC_buffers[col][0], offset= MT_C_size * 3, transfer_len= MT_C_size, **_dims([(m_size // r, r * n_size), (n_size // t, t), (r, n_size), (t, 1)]))                 #(8,1)
                    use_lock(MTC_con_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[35])
                with block[35]:
                    use_lock(MTC_prod_lock[col][3], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTC_buffers[col][1], offset= MT_C_size * 3, transfer_len= MT_C_size, **_dims([(m_size // r, r * n_size), (n_size // t, t), (r, n_size), (t, 1)]))                 #(8,1)
                    use_lock(MTC_con_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[34])
                with block[36]:
                    s2 = dma_start(DMAChannelDir.MM2S, 2, dest=block[37], chain=block[39]) #receive C from ST
                with block[37]:
                    use_lock(MTC_con_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTC_buffers[col][0], offset= 0, transfer_len= MT_C_size * 4)               #(8,1)
                    use_lock(MTC_prod_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[38])
                with block[38]:
                    use_lock(MTC_con_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTC_buffers[col][1], offset= 0, transfer_len= MT_C_size * 4)             #(8,1)
                    use_lock(MTC_prod_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[37])
                with block[39]:
                    EndOp()

        for col in range(n_aie_cols//2, n_aie_cols):
            MT_tile = mem_tiles[col]
            @memtile_dma(MT_tile)
            def m(block):
                s1 = dma_start(DMAChannelDir.S2MM, 1, dest=block[12], chain=block[14]) #receive C from ST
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
                    r1 = dma_start(DMAChannelDir.MM2S, 1, dest=block[15], chain=block[24]) #receive C from ST
                with block[15]:
                    use_lock(MTB_con_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTB_buffers[col][0], offset= 0, transfer_len= MT_B_size, **_dims([(64 // s, s * n_size), (n_size // t, t), (s, n_size), (t, 1)]))  #(8,1)
                    use_lock(MTB_prod_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[16])
                with block[16]:
                    use_lock(MTB_con_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTB_buffers[col][1], offset= 0, transfer_len= MT_B_size, **_dims([(64 // s, s * n_size), (n_size // t, t), (s, n_size), (t, 1)]))  #(8,1)
                    use_lock(MTB_prod_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[15])
                with block[24]:
                    s2 = dma_start(DMAChannelDir.S2MM, 2, dest=block[25], chain=block[27]) #receive C from ST
                with block[25]:
                    use_lock(MTC_prod_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTC_buffers[col][0], offset= 0, transfer_len= MT_C_size, **_dims([(m_size // r, r * n_size), (n_size // t, t), (r, n_size), (t, 1)]))                 #(8,1)
                    use_lock(MTC_prod_lock[col][1], LockAction.Release, value=1)
                    next_bd(block[26])
                with block[26]:
                    use_lock(MTC_prod_lock[col][0], LockAction.AcquireGreaterEqual)
                    dma_bd(MTC_buffers[col][1], offset= 0, transfer_len= MT_C_size, **_dims([(m_size // r, r * n_size), (n_size // t, t), (r, n_size), (t, 1)]))                 #(8,1)
                    use_lock(MTC_prod_lock[col][1], LockAction.Release, value=1)
                    next_bd(block[25])
                with block[27]:
                    s2 = dma_start(DMAChannelDir.S2MM, 3, dest=block[28], chain=block[30]) #receive C from ST
                with block[28]:
                    use_lock(MTC_prod_lock[col][1], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTC_buffers[col][0], offset= MT_C_size, transfer_len= MT_C_size, **_dims([(m_size // r, r * n_size), (n_size // t, t), (r, n_size), (t, 1)]))                 #(8,1)
                    use_lock(MTC_prod_lock[col][2], LockAction.Release, value=1)
                    next_bd(block[29])
                with block[29]:
                    use_lock(MTC_prod_lock[col][1], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTC_buffers[col][1], offset= MT_C_size, transfer_len= MT_C_size, **_dims([(m_size // r, r * n_size), (n_size // t, t), (r, n_size), (t, 1)]))                 #(8,1)
                    use_lock(MTC_prod_lock[col][2], LockAction.Release, value=1)
                    next_bd(block[28])
                with block[30]:
                    s2 = dma_start(DMAChannelDir.S2MM, 4, dest=block[31], chain=block[33]) #receive C from ST
                with block[31]:
                    use_lock(MTC_prod_lock[col][2], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTC_buffers[col][0], offset= MT_C_size * 2, transfer_len= MT_C_size, **_dims([(m_size // r, r * n_size), (n_size // t, t), (r, n_size), (t, 1)]))                 #(8,1)
                    use_lock(MTC_prod_lock[col][3], LockAction.Release, value=1)
                    next_bd(block[32])
                with block[32]:
                    use_lock(MTC_prod_lock[col][2], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTC_buffers[col][1], offset= MT_C_size * 2, transfer_len= MT_C_size, **_dims([(m_size // r, r * n_size), (n_size // t, t), (r, n_size), (t, 1)]))                 #(8,1)
                    use_lock(MTC_prod_lock[col][3], LockAction.Release, value=1)
                    next_bd(block[31])
                with block[33]:
                    s2 = dma_start(DMAChannelDir.S2MM, 5, dest=block[34], chain=block[36]) #receive C from ST
                with block[34]:
                    use_lock(MTC_prod_lock[col][3], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTC_buffers[col][0], offset= MT_C_size * 3, transfer_len= MT_C_size, **_dims([(m_size // r, r * n_size), (n_size // t, t), (r, n_size), (t, 1)]))                 #(8,1)
                    use_lock(MTC_con_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[35])
                with block[35]:
                    use_lock(MTC_prod_lock[col][3], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTC_buffers[col][1], offset= MT_C_size * 3, transfer_len= MT_C_size, **_dims([(m_size // r, r * n_size), (n_size // t, t), (r, n_size), (t, 1)]))                 #(8,1)
                    use_lock(MTC_con_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[34])
                with block[36]:
                    s2 = dma_start(DMAChannelDir.MM2S, 2, dest=block[37], chain=block[39]) #receive C from ST
                with block[37]:
                    use_lock(MTC_con_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTC_buffers[col][0], offset= 0, transfer_len= MT_C_size * 4)               #(8,1)
                    use_lock(MTC_prod_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[38])
                with block[38]:
                    use_lock(MTC_con_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTC_buffers[col][1], offset= 0, transfer_len= MT_C_size * 4)             #(8,1)
                    use_lock(MTC_prod_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[37])
                with block[39]:
                    EndOp()

        for col in range(n_aie_cols):
            for row in range(n_ct_per_col):
                @mem(core_tiles[row][col])
                def m(block):
                    A = dma_start(DMAChannelDir.S2MM, 0, dest=block[1], chain=block[3])
                    with block[1]:
                        use_lock(inA_col_prod_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(inA_col_buffers[col][row][0], offset= 0, transfer_len= CT_A_size)
                        use_lock(inA_col_con_lock[col][row], LockAction.Release, value=1)
                        next_bd(block[2])
                    with block[2]:
                        use_lock(inA_col_prod_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(inA_col_buffers[col][row][1], offset= 0, transfer_len= CT_A_size)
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
                        dma_bd(outC_col_buffers[col][row][0], offset=0, transfer_len=CT_C_size)
                        use_lock(outC_col_prod_lock[col][row], LockAction.Release, value=1)
                        next_bd(block[8])
                    with block[8]:
                        use_lock(outC_col_con_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(outC_col_buffers[col][row][1], offset=0, transfer_len=CT_C_size)
                        use_lock(outC_col_prod_lock[col][row], LockAction.Release, value=1)
                        next_bd(block[7])
                    with block[9]:
                        EndOp()
            for row in range(n_ct_per_col):
                @core(core_tiles[row][col])
                def core_body():
                    for _ in range_(sys.maxsize):

                        def buffer_0():
                            use_lock(inA_col_con_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                            ele_a = inA_col_buffers[col][row][0]
                            matmul(ele_a, ele_b, mid_c, i32_val)
                            use_lock(inA_col_prod_lock[col][row], LockAction.Release,value=1)

                        def buffer_1():
                            use_lock(inA_col_con_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                            ele_a = inA_col_buffers[col][row][1]
                            matmul(ele_a, ele_b, mid_c, i32_val_1)
                            use_lock(inA_col_prod_lock[col][row], LockAction.Release,value=1)

                        use_lock(rtp_lock[col][row], LockAction.Acquire, value=1)
                        num_iter = rtp_config_buffers[col][row][0][0]

                        mid_c = midC_col_buffers[col][row][0]
                        zero(mid_c)
                        for i in range_(num_iter):
                            use_lock(inB_col_con_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                            ele_b = inB_col_buffers[col][row][0]
                            for j in range_(0, 8, 2):
                                int_type = IntegerType.get_signless(32)
                                i32_val = arith.index_cast(j, to=int_type)
                                c1 = arith.constant(1, int_type)
                                i32_val_1 = arith.addi(i32_val, c1)
                                buffer_0()
                                buffer_1()
                            use_lock(inB_col_prod_lock[col][row], LockAction.Release,value=1)

                            use_lock(inB_col_con_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                            ele_b = inB_col_buffers[col][row][1]
                            for j in range_(0, 8, 2):
                                int_type = IntegerType.get_signless(32)
                                i32_val = arith.index_cast(j, to=int_type)
                                c1 = arith.constant(1, int_type)
                                i32_val_1 = arith.addi(i32_val, c1)
                                buffer_0()
                                buffer_1()
                            use_lock(inB_col_prod_lock[col][row], LockAction.Release,value=1)

                        for k in range_(0, 128, 2):
                            use_lock(outC_col_prod_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                            ele_out = outC_col_buffers[col][row][0]
                            i32_index = arith.index_cast(k, to=int_type)
                            passthrough(mid_c, ele_out, i32_index)
                            use_lock(outC_col_con_lock[col][row], LockAction.Release,value=1)

                            use_lock(outC_col_prod_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                            ele_out = outC_col_buffers[col][row][1]
                            c1 = arith.constant(1, int_type)
                            i32_index_1 = arith.addi(i32_index, c1)
                            passthrough(mid_c, ele_out, i32_index_1)
                            use_lock(outC_col_con_lock[col][row], LockAction.Release,value=1)

        projection('output_projection', variant, dtype_in, rtp_config_buffers, rtp_lock)


if __name__ == '__main__':
    with mlir_mod_ctx() as ctx:
        make_array(sys.argv[1])
        print(ctx.module)
