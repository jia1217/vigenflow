# Keep the tile addresses used by the older skip projection.
import os
import sys
import numpy as np
from ml_dtypes import bfloat16
from aie.extras.dialects import arith
from aie.dialects.aie import *
from aie.dialects.aiex import *
from aie.extras.context import mlir_mod_ctx
from aie.helpers.dialects.scf import _for as range_, if_, else_
from aie.dialects.arith import cmpi

# Skip 1x1 GEMM. One xclbin, two insts (same cores):
#   atten_fv.txt      M=512*512, K=512, N=256, all 8 columns
#   atten_fv_128.txt  M=1024*1024, K=256, N=128, N-panel 0 (cols 0,2,4,6)
# A is broadcast to both N-panels, so parked GEMM cols still drain A.
# Do not wrap park/drain in range_(enable): a zero-trip scf.for on AIE can
# still enter compute and wait on B that the N=128 sequence never DMAs.
# The build sets SKIP_N=128 only when emitting the second insts MLIR.
SKIP_N = os.environ.get("SKIP_N", "256")
assert SKIP_N in ("128", "256"), SKIP_N
print(f"atten_fv SKIP_N={SKIP_N}", file=sys.stderr)




def _dims(pairs):
    return dict(sizes=[size for size, _ in pairs], strides=[stride for _, stride in pairs])


def single_mat_vect_mult():
        
    dtype_in = np.dtype[bfloat16]
    dtype_out = np.dtype[bfloat16]
    dtype_bfp16 = np.dtype[v8bfp16ebs8]
    @device(AIEDevice.npu2)
    
    def device_body():
    
        m_size = 128  
        k_size = 64
        n_size = 128
        # Memtile A depth. Input K stays 512; shim issues K/MT_K fills per slab.
        MT_K = 256

        B_size = k_size * n_size // 8
        C_size = m_size * n_size
        CT_A_size = 32*k_size
        MT_A_size = m_size * MT_K
        MT_B_size = 128*128 // 8
        MT_C_size = 128*128
        bias_size = 128*8*2
        add_bias_size = 64*128
        r = 8
        s = 8
        t = 8
        # Memtile S2MM: incoming stream is row-major [m_size, MT_K]; it is
        # written as [k_tile][m][k_within] so a core reads one contiguous
        # 8,192-element k-tile block.
        #
        # CAREFUL: at MT_K=512 three unrelated quantities all equal 512 --
        # MT_K, r*64, and the m-group stride -- so the literal dims
        # [(16,512),(8,64),(8,8192),(64,1)] are ambiguous.  Only the *k-tile
        # count* scales with MT_K; the m-group stride is m_group*64 and the
        # k-tile stride is m_size*64, both independent of MT_K.
        m_group = 8                                   # rows per packed group
        mt_a_s2mm_dims = [
            (m_size // m_group, m_group * 64),        # 16 groups, stride 512
            (m_group, 64),                            # m within group
            (MT_K // 64, m_size * 64),                # k-tiles, stride 8192
            (64, 1),                                  # k within tile
        ]
        # Memtile MM2S to cores (k_size=64 microtiles).  Reads one k-tile
        # block, whose internal layout does not depend on MT_K -- so the first
        # stride is r*64, NOT MT_K.
        mt_a_mm2s_dims = [
            (m_size // r, r * 64),
            (64 // s, s),
            (r, 64),
            (s, 1),
        ]

        CT_A_ty = np.ndarray[(CT_A_size,), dtype_in]
        B_ty = np.ndarray[(B_size,), dtype_bfp16]
        C_ty = np.ndarray[(C_size,), dtype_out]
        MT_A_ty = np.ndarray[(MT_A_size,), dtype_in]
        MT_B_ty = np.ndarray[(MT_B_size,), dtype_bfp16]
        midC_ty = np.ndarray[(C_size,), dtype_out]
        buffer_c_ty = np.ndarray[(MT_C_size*4,), dtype_out]
        rtp_config_ty = np.ndarray[(32,), np.dtype[np.int32]]
        bias_ty = np.ndarray[(bias_size,), dtype_out]
        add_bias_ty = np.ndarray[(add_bias_size,), dtype_out]

        matmul = external_func(
            "matmul_bf16_f32",
            inputs=[CT_A_ty, B_ty, midC_ty, T.i32()], link_with="mm_own.o"
        )
        zero = external_func("zero_m_float", inputs=[midC_ty], link_with="mm_own.o")
        add_bias_skip = external_func("add_bias_skip_bf16", inputs=[add_bias_ty, bias_ty, add_bias_ty, add_bias_ty, T.i32()], link_with="mm_own.o")


        n_shim_cols = 8   # A0-A7 shim/mem columns
        n_aie_cols = 8    # compute columns (C0/C1)
        n_aie_rows = 4
        tiles = [
            [tile(col, row) for col in range(0, n_shim_cols)] for row in range(0, 6)
        ]

        shim_tiles = tiles[0]
        mem_tiles = tiles[1]
        core_tiles = tiles[2:]
        # define the the shim_dma  V
        shim_dma_allocation(f"B0_SHM_CT", shim_tiles[0], DMAChannelDir.MM2S, 1)   #B input
        shim_dma_allocation(f"B1_SHM_CT", shim_tiles[1], DMAChannelDir.MM2S, 1)   #B input
        for i in range(4):
            shim_dma_allocation(f"C{i+4}_CT_SHM", shim_tiles[i+4], DMAChannelDir.S2MM, 0)   #C output
            shim_dma_allocation(f"Skip{i+4}_SHM_CT", shim_tiles[i+4], DMAChannelDir.MM2S, 1)   #skip input
        for i in range(n_shim_cols):
            shim_dma_allocation(f"A{i}_SHM_CT", shim_tiles[i], DMAChannelDir.MM2S, 0)   #A input

        MTA_prod_lock = [None]*n_shim_cols
        MTA_con_lock = [None]*n_shim_cols
        MTB_prod_lock = [None]*n_aie_cols
        MTB_con_lock = [None]*n_aie_cols
        MTC_prod_lock = [None]*n_aie_cols
        MTC_con_lock = [None]*n_aie_cols
        MTA_buffers = [None]*n_shim_cols
        MTB_buffers = [None]*n_aie_cols
        MTC_buffers = [None]*n_aie_cols
        MTbias_prod_lock = [None]*n_aie_cols
        MTbias_con_lock = [None]*n_aie_cols
        MTbias_done_lock = [None]*n_aie_cols
        MTbias_buffers = [None]*n_aie_cols
        MTskip_prod_lock = [None]*n_aie_cols
        MTskip_con_lock = [None]*n_aie_cols
        MTskip_buffers = [None]*n_aie_cols
        # A memtile buffers on all 8 shim columns
        for col in range(n_shim_cols):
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
            MTA_buffers[col] = [
                buffer(tile=mem_tiles[col], datatype=MT_A_ty, address=131072 if col >= 4 else 0, name=f"MTA0_{col}_0"),
                buffer(tile=mem_tiles[col], datatype=MT_A_ty, address=196608 if col >= 4 else 65536, name=f"MTA0_{col}_1")
            ]

        # B/C memtile buffers only on the 2 compute columns
        for col in [0, 1]:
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
            MTB_buffers[col] = [
                buffer(tile=mem_tiles[col], datatype=MT_B_ty, address=131072, name=f"MTB0_{col}_0"),
                buffer(tile=mem_tiles[col], datatype=MT_B_ty, address=196608, name=f"MTB0_{col}_1")
            ]
        for col in [4, 5, 6, 7]:
            MTC_prod_lock[col] = [
                lock(mem_tiles[col], lock_id=18, init=1, sym_name=f"MTC0_prod_{col}_0_lock"),
                lock(mem_tiles[col], lock_id=19, init=0, sym_name=f"MTC0_prod_{col}_1_lock"),
                lock(mem_tiles[col], lock_id=21, init=0, sym_name=f"MTC0_prod_{col}_2_lock"),
                lock(mem_tiles[col], lock_id=22, init=0, sym_name=f"MTC0_prod_{col}_3_lock"),
                ]
            MTC_con_lock[col] = [
                lock(mem_tiles[col], lock_id=23, init=0, sym_name=f"MTC0_con_{col}_0_lock"),
                ]
            MTC_buffers[col] = [
                buffer(tile=mem_tiles[col], datatype=buffer_c_ty, address=0, name=f"MTC0_{col}_0"),
            ]
            MTbias_prod_lock[col] = [
                lock(mem_tiles[col], lock_id=9, init=1, sym_name=f"MTbias0_prod_{col}_0_lock"),
            ]
            MTbias_con_lock[col] = [
                lock(mem_tiles[col], lock_id=14, init=0, sym_name=f"MTbias0_con_{col}_0_lock"),
            ]
            MTbias_done_lock[col] = [
                lock(mem_tiles[col], lock_id=16, init=0, sym_name=f"MTbias0_done_{col}_0_lock"),
            ]
            MTbias_buffers[col] = [
                buffer(tile=mem_tiles[col], datatype=bias_ty, address=327680, name=f"MTbias0_{col}_0"),
            ]
            MTskip_prod_lock[col] = [
                lock(mem_tiles[col], lock_id=15, init=2, sym_name=f"MTskip0_prod_{col}_0_lock"),
            ]
            MTskip_con_lock[col] = [
                lock(mem_tiles[col], lock_id=10, init=0, sym_name=f"MTskip0_con_{col}_0_lock"),
                lock(mem_tiles[col], lock_id=11, init=0, sym_name=f"MTskip0_con_{col}_1_lock"),
                lock(mem_tiles[col], lock_id=12, init=0, sym_name=f"MTskip0_con_{col}_2_lock"),
                lock(mem_tiles[col], lock_id=13, init=0, sym_name=f"MTskip0_con_{col}_3_lock"),
            ]
            # 128x128, same as one GEMM C tile. 4D MM2S uses the 128-row
            # pattern so both 64-row add_bias_skip packets see one kernel stream.
            MTskip_buffers[col] = [
                buffer(tile=mem_tiles[col], datatype=C_ty, address=262144, name=f"MTskip0_{col}_0"),
                buffer(tile=mem_tiles[col], datatype=C_ty, address=294912, name=f"MTskip0_{col}_1"),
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
        rtp00_config_buffers = [None]*n_aie_cols
        rtp00_lock = [None]*n_aie_cols
        for col in [0, 1, 2, 3]:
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
            for row in range(n_ct_per_col):
                inA_col_prod_lock[col][row] = lock(core_tiles[row][col], lock_id=0, init=2, sym_name=f"inA0_CT0_{row}_{col}_prod_lock")
                inA_col_con_lock[col][row] = lock(core_tiles[row][col], lock_id=1, init=0, sym_name=f"inA0_CT0_{row}_{col}_con_lock")
                inA_col_buffers[col][row] = [
                    buffer(tile=core_tiles[row][col], datatype=CT_A_ty, address=55296, name=f"inA0_mt_to_ct0_{row}_{col}_0"),
                    buffer(tile=core_tiles[row][col], datatype=CT_A_ty, address=59392, name=f"inA0_mt_to_ct0_{row}_{col}_1")
                ]
                inB_col_prod_lock[col][row] = lock(core_tiles[row][col], lock_id=2, init=2, sym_name=f"inB0_CT0_{row}_{col}_prod_lock")
                inB_col_con_lock[col][row] = lock(core_tiles[row][col], lock_id=3, init=0, sym_name=f"inB0_CT0_{row}_{col}_con_lock")
                inB_col_buffers[col][row] = [
                    buffer(tile=core_tiles[row][col], datatype=B_ty, address=36864, name=f"inB0_mt_to_ct0_{row}_{col}_0"),
                    buffer(tile=core_tiles[row][col], datatype=B_ty, address=46080, name=f"inB0_mt_to_ct0_{row}_{col}_1")
                ]
                outC_col_prod_lock[col][row] = lock(core_tiles[row][col], lock_id=4, init=1, sym_name=f"outC0_CT0_{row}_{col}_prod_lock")
                outC_col_con_lock[col][row] = lock(core_tiles[row][col], lock_id=5, init=0, sym_name=f"outC0_CT0_{row}_{col}_con_lock")
                outC_col_buffers[col][row] = [
                    buffer(tile=core_tiles[row][col], datatype=midC_ty, address=4096, name=f"outC0_ct0_to_mt_{row}_{col}_0"),
                ]
                rtp00_config_buffers[col][row] = [
                    buffer(tile=core_tiles[row][col], datatype=rtp_config_ty, initial_value= np.array([1], dtype=np.int32), address=63488, name=f"rtp0_config{row}_{col}", use_write_rtp=True)
                ]
                rtp00_lock[col][row] = lock(core_tiles[row][col], lock_id=6, init=0, sym_name=f"rtp0{row}_{col}_lock")
        ##########################################################
        
        inC_in_prod_lock = [None]*n_aie_cols
        inC_in_con_lock = [None]*n_aie_cols
        inC_in_buffers = [None]*n_aie_cols
        inC_out_prod_lock = [None]*n_aie_cols
        inC_out_con_lock = [None]*n_aie_cols
        inC_out_buffers = [None]*n_aie_cols
        in_bias_prod_lock = [None]*n_aie_cols
        in_bias_con_lock = [None]*n_aie_cols
        in_bias_buffer = [None]*n_aie_cols
        in_skip_prod_lock = [None]*n_aie_cols
        in_skip_con_lock = [None]*n_aie_cols
        in_skip_buffer = [None]*n_aie_cols
        for col in [4, 5, 6, 7]:
            inC_in_prod_lock[col] = [None]*n_ct_per_col
            inC_in_con_lock[col] = [None]*n_ct_per_col
            inC_in_buffers[col] = [None]*n_ct_per_col
            inC_out_prod_lock[col] = [None]*n_ct_per_col
            inC_out_con_lock[col] = [None]*n_ct_per_col
            inC_out_buffers[col] = [None]*n_ct_per_col
            in_bias_prod_lock[col] = [None]*n_ct_per_col
            in_bias_con_lock[col] = [None]*n_ct_per_col
            in_bias_buffer[col] = [None]*n_ct_per_col
            in_skip_prod_lock[col] = [None]*n_ct_per_col
            in_skip_con_lock[col] = [None]*n_ct_per_col
            in_skip_buffer[col] = [None]*n_ct_per_col
            rtp00_config_buffers[col] = [None]*n_ct_per_col
            rtp00_lock[col] = [None]*n_ct_per_col
            for row in range(n_ct_per_col):
                inC_in_prod_lock[col][row] = lock(core_tiles[row][col], lock_id=1, init=1, sym_name=f"inC_in_CT0_{row}_{col}_prod_lock")
                inC_in_con_lock[col][row] = lock(core_tiles[row][col], lock_id=2, init=0, sym_name=f"inC_in_CT0_{row}_{col}_con_lock")
                inC_in_buffers[col][row] = [
                    buffer(tile=core_tiles[row][col], datatype=add_bias_ty, address=16384, name=f"inC_in_mt_to_ct0_{row}_{col}_0"),
                ]
                inC_out_prod_lock[col][row] = lock(core_tiles[row][col], lock_id=3, init=1, sym_name=f"inC_out_CT0_{row}_{col}_prod_lock")
                inC_out_con_lock[col][row] = lock(core_tiles[row][col], lock_id=4, init=0, sym_name=f"inC_out_CT0_{row}_{col}_con_lock")
                inC_out_buffers[col][row] = [
                    buffer(tile=core_tiles[row][col], datatype=add_bias_ty, address=32768, name=f"inC_out_ct0_to_mt_{row}_{col}_0"),
                ]
                in_bias_prod_lock[col][row] = lock(core_tiles[row][col], lock_id=5, init=1, sym_name=f"inbias_out_CT0_{row}_{col}_prod_lock")
                in_bias_con_lock[col][row] = lock(core_tiles[row][col], lock_id=6, init=0, sym_name=f"inbias_out_CT0_{row}_{col}_con_lock")
                in_bias_buffer[col][row] = [
                    buffer(tile=core_tiles[row][col], datatype=bias_ty, address=4096, name=f"inbias_out_ct0_to_mt_{row}_{col}_0"),
                ]
                in_skip_prod_lock[col][row] = lock(core_tiles[row][col], lock_id=8, init=1, sym_name=f"inskip_CT0_{row}_{col}_prod_lock")
                in_skip_con_lock[col][row] = lock(core_tiles[row][col], lock_id=9, init=0, sym_name=f"inskip_CT0_{row}_{col}_con_lock")
                in_skip_buffer[col][row] = [
                    buffer(tile=core_tiles[row][col], datatype=add_bias_ty, address=49152, name=f"inskip_mt_to_ct0_{row}_{col}_0"),
                ]
                rtp00_config_buffers[col][row] = [
                    buffer(tile=core_tiles[row][col], datatype=rtp_config_ty, initial_value= np.array([1], dtype=np.int32), address=8192, name=f"rtp0_config{row}_{col}", use_write_rtp=True)
                ]
                rtp00_lock[col][row] = lock(core_tiles[row][col], lock_id=7, init=0, sym_name=f"rtp0{row}_{col}_lock")

        flow(shim_tiles[0], WireBundle.DMA, 1, mem_tiles[0], WireBundle.DMA, 1)  #write B to CT
        flow(mem_tiles[0], WireBundle.DMA, 1, core_tiles[0][0], WireBundle.DMA, 1)
        flow(mem_tiles[0], WireBundle.DMA, 1, core_tiles[0][2], WireBundle.DMA, 1)
        flow(mem_tiles[0], WireBundle.DMA, 1, core_tiles[1][0], WireBundle.DMA, 1)
        flow(mem_tiles[0], WireBundle.DMA, 1, core_tiles[1][2], WireBundle.DMA, 1)
        flow(mem_tiles[0], WireBundle.DMA, 1, core_tiles[2][0], WireBundle.DMA, 1)
        flow(mem_tiles[0], WireBundle.DMA, 1, core_tiles[2][2], WireBundle.DMA, 1)
        flow(mem_tiles[0], WireBundle.DMA, 1, core_tiles[3][0], WireBundle.DMA, 1) ##broadcast B
        flow(mem_tiles[0], WireBundle.DMA, 1, core_tiles[3][2], WireBundle.DMA, 1)

        ##########################################################

        flow(shim_tiles[1], WireBundle.DMA, 1, mem_tiles[1], WireBundle.DMA, 1)  #write B to CT
        flow(mem_tiles[1], WireBundle.DMA, 1, core_tiles[0][1], WireBundle.DMA, 1)
        flow(mem_tiles[1], WireBundle.DMA, 1, core_tiles[0][3], WireBundle.DMA, 1)
        flow(mem_tiles[1], WireBundle.DMA, 1, core_tiles[1][1], WireBundle.DMA, 1)
        flow(mem_tiles[1], WireBundle.DMA, 1, core_tiles[1][3], WireBundle.DMA, 1)
        flow(mem_tiles[1], WireBundle.DMA, 1, core_tiles[2][1], WireBundle.DMA, 1)
        flow(mem_tiles[1], WireBundle.DMA, 1, core_tiles[2][3], WireBundle.DMA, 1)
        flow(mem_tiles[1], WireBundle.DMA, 1, core_tiles[3][1], WireBundle.DMA, 1) ##broadcast B
        flow(mem_tiles[1], WireBundle.DMA, 1, core_tiles[3][3], WireBundle.DMA, 1)

        # Skip: ST{4-7} MM2S1 -> MT S2MM1 -> unicast MM2S 1/3/4/5 -> each row S2MM1
        for col in [4, 5, 6, 7]:
            flow(shim_tiles[col], WireBundle.DMA, 1, mem_tiles[col], WireBundle.DMA, 1)
            flow(mem_tiles[col], WireBundle.DMA, 1, core_tiles[0][col], WireBundle.DMA, 1)
            flow(mem_tiles[col], WireBundle.DMA, 3, core_tiles[1][col], WireBundle.DMA, 1)
            flow(mem_tiles[col], WireBundle.DMA, 4, core_tiles[2][col], WireBundle.DMA, 1)
            flow(mem_tiles[col], WireBundle.DMA, 5, core_tiles[3][col], WireBundle.DMA, 1)
           


        # define the data flow of it
        # Shimtile vs Computetile
        for col in range(8):
            flow(shim_tiles[col], WireBundle.DMA, 0, mem_tiles[col], WireBundle.DMA, 0)  #write A to CT
             
            
        flow(mem_tiles[0], WireBundle.DMA, 0, core_tiles[0][0], WireBundle.DMA, 0)
        flow(mem_tiles[0], WireBundle.DMA, 0, core_tiles[0][1], WireBundle.DMA, 0)
        flow(mem_tiles[1], WireBundle.DMA, 0, core_tiles[1][0], WireBundle.DMA, 0)
        flow(mem_tiles[1], WireBundle.DMA, 0, core_tiles[1][1], WireBundle.DMA, 0)
        flow(mem_tiles[2], WireBundle.DMA, 0, core_tiles[2][0], WireBundle.DMA, 0)
        flow(mem_tiles[2], WireBundle.DMA, 0, core_tiles[2][1], WireBundle.DMA, 0)
        flow(mem_tiles[3], WireBundle.DMA, 0, core_tiles[3][0], WireBundle.DMA, 0)
        flow(mem_tiles[3], WireBundle.DMA, 0, core_tiles[3][1], WireBundle.DMA, 0)

        flow(mem_tiles[4], WireBundle.DMA, 0, core_tiles[0][2], WireBundle.DMA, 0)
        flow(mem_tiles[4], WireBundle.DMA, 0, core_tiles[0][3], WireBundle.DMA, 0)
        flow(mem_tiles[5], WireBundle.DMA, 0, core_tiles[1][2], WireBundle.DMA, 0)
        flow(mem_tiles[5], WireBundle.DMA, 0, core_tiles[1][3], WireBundle.DMA, 0)
        flow(mem_tiles[6], WireBundle.DMA, 0, core_tiles[2][2], WireBundle.DMA, 0)
        flow(mem_tiles[6], WireBundle.DMA, 0, core_tiles[2][3], WireBundle.DMA, 0)
        flow(mem_tiles[7], WireBundle.DMA, 0, core_tiles[3][2], WireBundle.DMA, 0)
        flow(mem_tiles[7], WireBundle.DMA, 0, core_tiles[3][3], WireBundle.DMA, 0)

        for col in range(4):
            flow(core_tiles[0][col], WireBundle.DMA, 0, core_tiles[0][col+4], WireBundle.DMA, 0)  #write C to CT
            flow(core_tiles[1][col], WireBundle.DMA, 0, core_tiles[1][col+4], WireBundle.DMA, 0)  #write C to CT
            flow(core_tiles[2][col], WireBundle.DMA, 0, core_tiles[2][col+4], WireBundle.DMA, 0)  #write C to CT
            flow(core_tiles[3][col], WireBundle.DMA, 0, core_tiles[3][col+4], WireBundle.DMA, 0)  #write C to CT

            flow(core_tiles[0][col+4], WireBundle.DMA, 0, mem_tiles[col+4], WireBundle.DMA, 2)  #write C to CT
            flow(core_tiles[1][col+4], WireBundle.DMA, 0, mem_tiles[col+4], WireBundle.DMA, 3)  #write C to CT
            flow(core_tiles[2][col+4], WireBundle.DMA, 0, mem_tiles[col+4], WireBundle.DMA, 4)  #write C to CT
            flow(core_tiles[3][col+4], WireBundle.DMA, 0, mem_tiles[col+4], WireBundle.DMA, 5)  #write C to CT
            flow(mem_tiles[col+4], WireBundle.DMA, 2, shim_tiles[col+4], WireBundle.DMA, 0)  #write C to CT

      
        
       
        for col in range(2):
            MT_tile = mem_tiles[col]
            @memtile_dma(MT_tile)
            def m(block):
                s0 = dma_start(DMAChannelDir.S2MM, 0, dest=block[1], chain=block[3]) #receive A from ST
                with block[1]:
                    use_lock(MTA_prod_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTA_buffers[col][0], offset= 0, transfer_len= MT_A_size, **_dims(mt_a_s2mm_dims))
                    use_lock(MTA_con_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[2])
                with block[2]:
                    use_lock(MTA_prod_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTA_buffers[col][1], offset= 0, transfer_len= MT_A_size, **_dims(mt_a_s2mm_dims))
                    use_lock(MTA_con_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[1])
                with block[3]:
                    r0 = dma_start(DMAChannelDir.MM2S, 0, dest=block[4], chain=block[11]) #receive B from ST
                with block[4]:
                    use_lock(MTA_con_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTA_buffers[col][0], offset= 0, transfer_len= MT_A_size, **_dims(mt_a_mm2s_dims))  #(8,1)
                    use_lock(MTA_prod_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[5])
                with block[5]:
                    use_lock(MTA_con_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTA_buffers[col][1], offset= 0, transfer_len= MT_A_size, **_dims(mt_a_mm2s_dims))  #(8,1)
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
                    dma_bd(MTB_buffers[col][0], offset= 0, transfer_len= MT_B_size)#, dimensions=[(64 // s, s * n_size), (n_size // t, t), (s, n_size), (t, 1)])  #(8,1)
                    use_lock(MTB_prod_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[16])    
                with block[16]:
                    use_lock(MTB_con_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTB_buffers[col][1], offset= 0, transfer_len= MT_B_size)#, dimensions=[(64 // s, s * n_size), (n_size // t, t), (s, n_size), (t, 1)])  #(8,1)
                    use_lock(MTB_prod_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[15])
                with block[24]:
                    EndOp()
                    
      
        # --- cols 2 and 3: A only (feed GEMM cores [2]/[3][0]/[1]) ---
        for col in [2, 3]:
            MT_tile = mem_tiles[col]
            @memtile_dma(MT_tile)
            def m(block):
                s0 = dma_start(DMAChannelDir.S2MM, 0, dest=block[1], chain=block[3])  # A in
                with block[1]:
                    use_lock(MTA_prod_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTA_buffers[col][0], offset=0, transfer_len=MT_A_size,
                           **_dims(mt_a_s2mm_dims))
                    use_lock(MTA_con_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[2])
                with block[2]:
                    use_lock(MTA_prod_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTA_buffers[col][1], offset=0, transfer_len=MT_A_size,
                           **_dims(mt_a_s2mm_dims))
                    use_lock(MTA_con_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[1])
                with block[3]:
                    r0 = dma_start(DMAChannelDir.MM2S, 0, dest=block[4], chain=block[24])  # A out
                with block[4]:
                    use_lock(MTA_con_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTA_buffers[col][0], offset=0, transfer_len=MT_A_size,
                           **_dims(mt_a_mm2s_dims))
                    use_lock(MTA_prod_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[5])
                with block[5]:
                    use_lock(MTA_con_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTA_buffers[col][1], offset=0, transfer_len=MT_A_size,
                           **_dims(mt_a_mm2s_dims))
                    use_lock(MTA_prod_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[4])
                with block[24]:
                    EndOp()

        for col in range(4, 8):
            MT_tile = mem_tiles[col]
            @memtile_dma(MT_tile)
            def m(block):
                s0 = dma_start(DMAChannelDir.S2MM, 0, dest=block[1], chain=block[3]) #receive A from ST
                with block[1]:
                    use_lock(MTA_prod_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTA_buffers[col][0], offset= 0, transfer_len= MT_A_size, **_dims(mt_a_s2mm_dims))
                    use_lock(MTA_con_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[2])
                with block[2]:
                    use_lock(MTA_prod_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTA_buffers[col][1], offset= 0, transfer_len= MT_A_size, **_dims(mt_a_s2mm_dims))
                    use_lock(MTA_con_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[1])
                with block[3]:
                    r0 = dma_start(DMAChannelDir.MM2S, 0, dest=block[4], chain=block[24]) #receive B from ST
                with block[4]:
                    use_lock(MTA_con_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTA_buffers[col][0], offset= 0, transfer_len= MT_A_size, **_dims(mt_a_mm2s_dims))  #(8,1)
                    use_lock(MTA_prod_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[5])
                with block[5]:
                    use_lock(MTA_con_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTA_buffers[col][1], offset= 0, transfer_len= MT_A_size, **_dims(mt_a_mm2s_dims))  #(8,1)
                    use_lock(MTA_prod_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[4])
                with block[24]:
                    s2 = dma_start(DMAChannelDir.S2MM, 2, dest=block[25], chain=block[27]) #receive C from ST
                with block[25]:
                    use_lock(MTC_prod_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTC_buffers[col][0], offset= 0, transfer_len= MT_C_size, **_dims([(m_size // r, r * n_size), (n_size // t, t), (r, n_size), (t, 1)]))                 #(8,1)
                    use_lock(MTC_prod_lock[col][1], LockAction.Release, value=1)
                    next_bd(block[25])
    
                with block[27]:
                    s2 = dma_start(DMAChannelDir.S2MM, 3, dest=block[28], chain=block[30]) #receive C from ST
                with block[28]:
                    use_lock(MTC_prod_lock[col][1], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTC_buffers[col][0], offset= MT_C_size, transfer_len= MT_C_size, **_dims([(m_size // r, r * n_size), (n_size // t, t), (r, n_size), (t, 1)]))                 #(8,1)
                    use_lock(MTC_prod_lock[col][2], LockAction.Release, value=1)
                    next_bd(block[28])
   
                with block[30]:
                    s2 = dma_start(DMAChannelDir.S2MM, 4, dest=block[31], chain=block[33]) #receive C from ST
                with block[31]:
                    use_lock(MTC_prod_lock[col][2], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTC_buffers[col][0], offset= MT_C_size * 2, transfer_len= MT_C_size, **_dims([(m_size // r, r * n_size), (n_size // t, t), (r, n_size), (t, 1)]))                 #(8,1)
                    use_lock(MTC_prod_lock[col][3], LockAction.Release, value=1)
                    next_bd(block[31])
      
                with block[33]:
                    s2 = dma_start(DMAChannelDir.S2MM, 5, dest=block[34], chain=block[36]) #receive C from ST
                with block[34]:
                    use_lock(MTC_prod_lock[col][3], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTC_buffers[col][0], offset= MT_C_size * 3, transfer_len= MT_C_size, **_dims([(m_size // r, r * n_size), (n_size // t, t), (r, n_size), (t, 1)]))                 #(8,1)
                    use_lock(MTC_con_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[34])

                with block[36]:
                    s2 = dma_start(DMAChannelDir.MM2S, 2, dest=block[37], chain=block[40]) # C to shim
                with block[37]:
                    use_lock(MTC_con_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTC_buffers[col][0], offset= 0, transfer_len= MT_C_size * 4)
                    use_lock(MTC_prod_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[37])

                # Skip/bias from ST MM2S1: bias once, then 4x 128x128 in the
                # same 4D layout as C. Each 16384 stream splits into the two
                # 64-row add_bias_skip packets on the core (same as GEMM C_in).
                skip_4d = [(m_size // r, r * n_size), (n_size // t, t), (r, n_size), (t, 1)]
                with block[40]:
                    s_skip = dma_start(DMAChannelDir.S2MM, 1, dest=block[41], chain=block[60])
                with block[41]:
                    use_lock(MTbias_prod_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTbias_buffers[col][0], offset=0, transfer_len=bias_size)
                    use_lock(MTbias_con_lock[col][0], LockAction.Release, value=4)
                    next_bd(block[42])
                with block[42]:
                    use_lock(MTskip_prod_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTskip_buffers[col][0], offset=0, transfer_len=C_size)
                    use_lock(MTskip_con_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[43])
                with block[43]:
                    use_lock(MTskip_prod_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTskip_buffers[col][1], offset=0, transfer_len=C_size)
                    use_lock(MTskip_con_lock[col][1], LockAction.Release, value=1)
                    next_bd(block[44])
                with block[44]:
                    use_lock(MTskip_prod_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTskip_buffers[col][0], offset=0, transfer_len=C_size)
                    use_lock(MTskip_con_lock[col][2], LockAction.Release, value=1)
                    next_bd(block[45])
                with block[45]:
                    use_lock(MTskip_prod_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTskip_buffers[col][1], offset=0, transfer_len=C_size)
                    use_lock(MTskip_con_lock[col][3], LockAction.Release, value=1)
                    next_bd(block[42])

                with block[60]:
                    r_s0 = dma_start(DMAChannelDir.MM2S, 1, dest=block[61], chain=block[64])
                with block[61]:
                    use_lock(MTbias_con_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTbias_buffers[col][0], offset=0, transfer_len=bias_size)
                    use_lock(MTbias_done_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[62])
                with block[62]:
                    use_lock(MTskip_con_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTskip_buffers[col][0], offset=0, transfer_len=C_size, **_dims(skip_4d))
                    use_lock(MTskip_prod_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[62])

                with block[64]:
                    r_s1 = dma_start(DMAChannelDir.MM2S, 3, dest=block[65], chain=block[68])
                with block[65]:
                    use_lock(MTbias_con_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTbias_buffers[col][0], offset=0, transfer_len=bias_size)
                    use_lock(MTbias_done_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[66])
                with block[66]:
                    use_lock(MTskip_con_lock[col][1], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTskip_buffers[col][1], offset=0, transfer_len=C_size, **_dims(skip_4d))
                    use_lock(MTskip_prod_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[66])

                with block[68]:
                    r_s2 = dma_start(DMAChannelDir.MM2S, 4, dest=block[69], chain=block[72])
                with block[69]:
                    use_lock(MTbias_con_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTbias_buffers[col][0], offset=0, transfer_len=bias_size)
                    use_lock(MTbias_done_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[70])
                with block[70]:
                    use_lock(MTskip_con_lock[col][2], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTskip_buffers[col][0], offset=0, transfer_len=C_size, **_dims(skip_4d))
                    use_lock(MTskip_prod_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[70])

                with block[72]:
                    r_s3 = dma_start(DMAChannelDir.MM2S, 5, dest=block[73], chain=block[76])
                with block[73]:
                    use_lock(MTbias_con_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTbias_buffers[col][0], offset=0, transfer_len=bias_size)
                    use_lock(MTbias_done_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[74])
                with block[74]:
                    use_lock(MTskip_con_lock[col][3], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(MTskip_buffers[col][1], offset=0, transfer_len=C_size, **_dims(skip_4d))
                    use_lock(MTskip_prod_lock[col][0], LockAction.Release, value=1)
                    next_bd(block[74])

                with block[76]:
                    EndOp()
                 
#######first col
        for col in range(4):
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
                        dma_bd(outC_col_buffers[col][row][0], offset=0, transfer_len=C_size)
                        use_lock(outC_col_prod_lock[col][row], LockAction.Release, value=1)
                        next_bd(block[7])
                    with block[9]:
                        EndOp()
            for row in range(n_ct_per_col): 
                @core(core_tiles[row][col], stack_size=1024 * 4)
                def core_body():
                    for _ in range_(sys.maxsize):
            
                        def buffer_0():                  
                            use_lock(inA_col_con_lock[col][row], LockAction.AcquireGreaterEqual, value=1)          
                            ele_a = inA_col_buffers[col][row][0]
                            matmul(ele_a, ele_b, ele_out, i32_val)
                            use_lock(inA_col_prod_lock[col][row], LockAction.Release,value=1) 
                        

                        def buffer_1():
                            use_lock(inA_col_con_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                            ele_a = inA_col_buffers[col][row][1]
                            matmul(ele_a, ele_b, ele_out, i32_val_1)
                            use_lock(inA_col_prod_lock[col][row], LockAction.Release,value=1)
            
                        
                        def drain_0():
                            use_lock(inA_col_con_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                            use_lock(inA_col_prod_lock[col][row], LockAction.Release, value=1)

                        def drain_1():
                            use_lock(inA_col_con_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                            use_lock(inA_col_prod_lock[col][row], LockAction.Release, value=1)

                        use_lock(rtp00_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                        num_iter = rtp00_config_buffers[col][row][0][0]
                        num_N = rtp00_config_buffers[col][row][0][1]
                        num_M = rtp00_config_buffers[col][row][0][2]
                        enable = rtp00_config_buffers[col][row][0][3]
                        int_type = IntegerType.get_signless(32)
                        c1 = arith.constant(1, int_type)
                        c0 = arith.constant(0, int_type)
                        enable_live = cmpi("ne", enable, c0)

                        # enable=1: full GEMM. enable=0: drain A only so the
                        # N-panel-0 sibling can keep the A broadcast moving.
                        for idex_N in range_(num_N):
                            for index_M in range_(num_M):
                                with if_(enable_live) as if_op:
                                    use_lock(outC_col_prod_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                                    ele_out = outC_col_buffers[col][row][0]
                                    zero(ele_out)
                                    for i in range_(num_iter):
                                        use_lock(inB_col_con_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                                        ele_b = inB_col_buffers[col][row][0]
                                        for j in range_(0, 4, 2):
                                            i32_val = arith.index_cast(j, to=int_type)
                                            i32_val_1 = arith.addi(i32_val, c1)
                                            buffer_0()
                                            buffer_1()
                                        use_lock(inB_col_prod_lock[col][row], LockAction.Release,value=1)

                                        use_lock(inB_col_con_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                                        ele_b = inB_col_buffers[col][row][1]
                                        for j in range_(0, 4, 2):
                                            i32_val = arith.index_cast(j, to=int_type)
                                            i32_val_1 = arith.addi(i32_val, c1)
                                            buffer_0()
                                            buffer_1()
                                        use_lock(inB_col_prod_lock[col][row], LockAction.Release,value=1)
                                    use_lock(outC_col_con_lock[col][row], LockAction.Release,value=1)
                                with else_(if_op):
                                    for i in range_(num_iter):
                                        for j in range_(4):
                                            drain_0()
                                            drain_1()
                    
        for col in [4, 5, 6, 7]:
            for row in range(n_ct_per_col):
                @mem(core_tiles[row][col])
                def m(block):
                    A = dma_start(DMAChannelDir.S2MM, 0, dest=block[1], chain=block[2])
                    with block[1]:
                        use_lock(inC_in_prod_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(inC_in_buffers[col][row][0], offset= 0, transfer_len= add_bias_size)
                        use_lock(inC_in_con_lock[col][row], LockAction.Release, value=1)
                        next_bd(block[1])
                    with block[2]:
                     A = dma_start(DMAChannelDir.S2MM, 1, dest=block[3], chain=block[4])
                    with block[3]:
                        use_lock(in_bias_prod_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(in_bias_buffer[col][row][0], offset= 0, transfer_len= bias_size)
                        use_lock(in_bias_con_lock[col][row], LockAction.Release, value=1)
                        next_bd(block[10])
                    with block[10]:
                        use_lock(in_skip_prod_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(in_skip_buffer[col][row][0], offset= 0, transfer_len= add_bias_size)
                        use_lock(in_skip_con_lock[col][row], LockAction.Release, value=1)
                        next_bd(block[10])
                    with block[4]:
                     C = dma_start(DMAChannelDir.MM2S, 0, dest=block[7], chain=block[9])
                    with block[7]:
                        use_lock(inC_out_con_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(inC_out_buffers[col][row][0], offset=0, transfer_len=add_bias_size)
                        use_lock(inC_out_prod_lock[col][row], LockAction.Release, value=1)
                        next_bd(block[7])
                    with block[9]:
                        EndOp()
            # Sibling of @mem loop (not nested) — nesting redefines each core 4x.
            for row in range(n_ct_per_col):
                @core(core_tiles[row][col], stack_size=1024 * 4)
                def core_body():
                    for _ in range_(sys.maxsize):
                        def buffer_0():
                            use_lock(inC_in_con_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                            use_lock(inC_out_prod_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                            use_lock(in_skip_con_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                            ele_a = inC_in_buffers[col][row][0]
                            ele_out = inC_out_buffers[col][row][0]
                            ele_skip = in_skip_buffer[col][row][0]
                            add_bias_skip(ele_a, bias, ele_skip, ele_out, offset)
                            use_lock(inC_in_prod_lock[col][row], LockAction.Release,value=1)
                            use_lock(in_skip_prod_lock[col][row], LockAction.Release,value=1)
                            use_lock(inC_out_con_lock[col][row], LockAction.Release,value=1)

                        use_lock(rtp00_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                        offset = rtp00_config_buffers[col][row][0][0]
                        num_N = rtp00_config_buffers[col][row][0][1]
                        num_M = rtp00_config_buffers[col][row][0][2]
                        enable = rtp00_config_buffers[col][row][0][3]
                        int_type = IntegerType.get_signless(32)
                        enable_live = cmpi("ne", enable, arith.constant(0, int_type))

                        # enable=0: park. Do not acquire bias/C/skip (no shim DMA).
                        with if_(enable_live):
                            use_lock(in_bias_con_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                            bias = in_bias_buffer[col][row][0]

                            for idex_N in range_(num_N):
                                for index_M in range_(num_M):
                                    buffer_0()
                                    buffer_0()
                            use_lock(in_bias_prod_lock[col][row], LockAction.Release,value=1)

        # Same 8-col graph. Sequence only:
        #   256: M=512*512, K=512, N=256, both N-panels
        #   128: M=1024*1024, K=256, N=128, N-panel 0 (cols 0,2,4,6)
        seq_M = 262144 if SKIP_N == "256" else 1048576
        seq_K = 512 if SKIP_N == "256" else 256
        seq_N = 256 if SKIP_N == "256" else 128
        n_panels_seq = 2 if SKIP_N == "256" else 1

        @runtime_sequence(
            np.ndarray[(seq_M * seq_K + 8 * 128 * 2,), dtype_in],
            np.ndarray[(seq_K * seq_N // 8,), dtype_bfp16],
            np.ndarray[(seq_M * seq_N,), dtype_out],
            np.ndarray[(seq_M * seq_N,), dtype_out],
        )
        def sequence(A, B, C, Skip):
                M_size = seq_M
                K_size = seq_K
                N_size = seq_N
                n_panels = n_panels_seq 
                K_size_8 = K_size // 8
                K_div_k = K_size // k_size // 2
                # One N-tile per live panel. Do not use N//n//2 (that is 0 at N=128).
                num_N = 1
                num_M = M_size // m_size // 4 // 2
                for i in range(4):
                    for gemm_col in range(4):
                        enable = 1 if (n_panels == 2 or gemm_col % 2 == 0) else 0
                        rtp00_config_buffers[gemm_col][i][0][0] = K_div_k
                        rtp00_config_buffers[gemm_col][i][0][1] = num_N
                        rtp00_config_buffers[gemm_col][i][0][2] = num_M
                        rtp00_config_buffers[gemm_col][i][0][3] = enable
                        set_lock_value(rtp00_lock[gemm_col][i], 1)
                    for skip_col in range(4, 8):
                        enable = 1 if (n_panels == 2 or skip_col % 2 == 0) else 0
                        rtp00_config_buffers[skip_col][i][0][0] = skip_col % 2
                        rtp00_config_buffers[skip_col][i][0][1] = num_N
                        rtp00_config_buffers[skip_col][i][0][2] = num_M
                        rtp00_config_buffers[skip_col][i][0][3] = enable
                        set_lock_value(rtp00_lock[skip_col][i], 1)

                whole_row_size = m_size * n_aie_rows
                M_num = M_size // whole_row_size
                MT_K_size = MT_K
                one_A_size = m_size * K_size
                one_C_size = m_size * N_size
                B_total = K_size_8 * N_size
                b_chunk = B_total // n_panels

                live_skip = [4 + p + 2 * s for s in range(2) for p in range(n_panels)]
                row_bias_tasks = [None] * len(live_skip)
                for bi, col in enumerate(live_skip):
                    row_bias_tasks[bi] = shim_dma_single_bd_task(
                        alloc=f"Skip{col}_SHM_CT",
                        mem=A,
                        offset=0,
                        sizes=[1, 1, 1, bias_size],
                        strides=[0, 0, 0, 1],
                        issue_token=True,
                    )
                    dma_start_task(row_bias_tasks[bi])
                dma_await_task(*row_bias_tasks)
                dma_free_task(*row_bias_tasks)

                n_kt = K_size // MT_K_size
                n_c = 4 * n_panels
                row_A_tasks = [None] * (16 * n_kt)
                row_B_tasks = [None] * (2 * n_panels)
                row_C_tasks = [None] * n_c
                row_skip_tasks = [None] * n_c

                def start_A_cols(task_base, col_start, col_end, extra_row_off):
                    for j in range(col_start, col_end):
                        for kt in range(n_kt):
                            idx = task_base + (j - col_start) * n_kt + kt
                            row_A_tasks[idx] = shim_dma_single_bd_task(
                                alloc=f"A{j}_SHM_CT",
                                mem=A,
                                offset=A_offset
                                + (j - col_start) * m_size * K_size
                                + extra_row_off
                                + kt * MT_K_size,
                                sizes=[1, 1, m_size, MT_K_size],
                                strides=[0, MT_K_size, K_size, 1],
                            )
                            dma_start_task(row_A_tasks[idx])

                def start_B(task_base):
                    for p in range(n_panels):
                        row_B_tasks[task_base + p] = shim_dma_single_bd_task(
                            alloc=f"B{p}_SHM_CT",
                            mem=B,
                            offset=p * b_chunk,
                            sizes=[1, 1, 1, b_chunk],
                            strides=[0, 0, 0, 1],
                        )
                        dma_start_task(row_B_tasks[task_base + p])

                def start_C_skip(task_base, slab_parity, m_off):
                    for p in range(n_panels):
                        idx = task_base + p
                        col = 4 + p + 2 * slab_parity
                        row_C_tasks[idx] = shim_dma_single_bd_task(
                            alloc=f"C{col}_CT_SHM",
                            mem=C,
                            offset=C_offset_all + m_off + p * n_size,
                            sizes=[1, num_N, 4 * m_size, n_size],
                            strides=[0, n_size, N_size, 1],
                            issue_token=True,
                        )
                        dma_start_task(row_C_tasks[idx])
                        row_skip_tasks[idx] = shim_dma_single_bd_task(
                            alloc=f"Skip{col}_SHM_CT",
                            mem=Skip,
                            offset=C_offset_all + m_off + p * n_size,
                            sizes=[1, num_N, 4 * m_size, n_size],
                            strides=[0, n_size, N_size, 1],
                        )
                        dma_start_task(row_skip_tasks[idx])

                for i in range(M_num // 4):
                    A_offset = i * one_A_size * n_aie_rows * 4 + bias_size
                    C_offset_all = i * one_C_size * n_aie_rows * 4
                    start_A_cols(0, 0, 4, 0)
                    start_B(0)
                    start_C_skip(0, 0, 0)
                    start_A_cols(4 * n_kt, 4, 8, one_A_size * n_aie_rows)
                    start_C_skip(n_panels, 1, one_C_size * n_aie_rows)

                    if i > 0:
                        dma_await_task(*row_C_tasks[2 * n_panels : 4 * n_panels])
                        dma_free_task(
                            *row_A_tasks[8 * n_kt : 16 * n_kt],
                            *row_B_tasks[n_panels : 2 * n_panels],
                            *row_C_tasks[2 * n_panels : 4 * n_panels],
                            *row_skip_tasks[2 * n_panels : 4 * n_panels],
                        )

                    start_A_cols(8 * n_kt, 0, 4, one_A_size * n_aie_rows * 2)
                    start_B(n_panels)
                    start_C_skip(2 * n_panels, 0, one_C_size * n_aie_rows * 2)
                    start_A_cols(12 * n_kt, 4, 8, one_A_size * n_aie_rows * 3)
                    start_C_skip(3 * n_panels, 1, one_C_size * n_aie_rows * 3)

                    dma_await_task(*row_C_tasks[0 : 2 * n_panels])
                    dma_free_task(
                        *row_A_tasks[0 : 8 * n_kt],
                        *row_B_tasks[0:n_panels],
                        *row_C_tasks[0 : 2 * n_panels],
                        *row_skip_tasks[0 : 2 * n_panels],
                    )

                dma_await_task(*row_C_tasks[2 * n_panels : 4 * n_panels])
                dma_free_task(
                    *row_A_tasks[8 * n_kt : 16 * n_kt],
                    *row_B_tasks[n_panels : 2 * n_panels],
                    *row_C_tasks[2 * n_panels : 4 * n_panels],
                    *row_skip_tasks[2 * n_panels : 4 * n_panels],
                )



with mlir_mod_ctx() as ctx:
    single_mat_vect_mult()
    res = ctx.module.operation.verify()
    if res == True:
        print(ctx.module)
    else:
        print(res)
