"""FLUX.1 packet GEMV array for the four timestep vectors."""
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
from instructions.shim import gemv


def make_array(variant):
    dtype_in = np.dtype[bfloat16]
    dtype_out = np.dtype[bfloat16]
    dtype_midc = np.dtype[np.float32]

    @device(AIEDevice.npu2)
    def device_body():

        M_size = 3072
        K_size = 256
        m_size = 64
        k_size = 64

        M_size_2 = 3072
        K_size_2 = 3072
        K_div_k_2 = K_size_2 // k_size

        K_div_k = K_size // k_size
        m_x_k = m_size * k_size
        header_ty  = np.ndarray[(m_x_k+2,), dtype_in]
        A_ty = np.ndarray[(m_x_k,), dtype_in]
        B_ty = np.ndarray[(m_x_k,), dtype_in]
        bias_ty = np.ndarray[(M_size + K_size,), dtype_in]
        C_ty = np.ndarray[(m_size, ), dtype_out]
        midC_ty = np.ndarray[(m_size,), dtype_midc]
        double_C = np.ndarray[(m_size*2,), dtype_in]

        pass_vector = external_func("pass_m_float", inputs=[midC_ty, C_ty], link_with="mvm_b16.o")
        add_vectorized = external_func("add_m_bf16", inputs=[C_ty, bias_ty, C_ty, T.i32(), T.i32()], link_with="mvm_b16.o")
        zero = external_func("zero_m_f32", inputs=[midC_ty], link_with="mvm_b16.o")
        mv_all_bf16 = external_func(
            "mv_all_bf16",
            inputs=[A_ty, bias_ty, midC_ty, T.i32()], link_with="mvm_b16.o")
        kernel_copy_m_bf16 = external_func("kernel_copy_m_bf16", inputs=[B_ty, bias_ty, T.i32()], link_with="mvm_b16.o")
        exp = external_func("exp_bf16_1024", inputs=[C_ty, C_ty], link_with="mvm_b16.o")
        add_div = external_func("add_div_bf16", inputs=[C_ty, C_ty, C_ty], link_with="mvm_b16.o")

        n_aie_cols = 4
        n_aie_rows = 4
        tiles = [
            [tile(col, row) for col in range(0, n_aie_cols)] for row in range(0, 6)
        ]
        shim_tiles = tiles[0]
        mem_tiles = tiles[1]
        core_tiles = tiles[2:]   ###col[row][col]
        for i in range(4):
            shim_dma_allocation(f"C_MT_SHM_{i}", shim_tiles[i], DMAChannelDir.S2MM, 0)
            shim_dma_allocation(f"A_SHM_MT_{i}", shim_tiles[i], DMAChannelDir.MM2S, 0)
            shim_dma_allocation(f"B_SHM_MT_{i}", shim_tiles[i], DMAChannelDir.MM2S, 1)

        inA_mem_prod_lock = [None]*n_aie_cols
        inA_mem_con_lock = [None]*n_aie_cols
        inA_mem_prod_lock_2 = [None]*n_aie_cols
        inA_mem_con_lock_2 = [None]*n_aie_cols
        inA_mem_buffers = [None]*n_aie_cols
        inA_buffers = [None]*n_aie_cols
        inB_mem_prod_lock = [None]*n_aie_cols
        inB_mem_con_lock = [None]*n_aie_cols
        inB_mem_prod_lock_2 = [None]*n_aie_cols
        inB_mem_con_lock_2 = [None]*n_aie_cols
        inB_mem_buffers = [None]*n_aie_cols
        inB_buffers = [None]*n_aie_cols
        outC_mem_prod_lock = [None]*n_aie_cols
        outC_mem_con_lock = [None]*n_aie_cols
        outC_mem_prod_lock_2 = [None]*n_aie_cols
        outC_mem_buffers = [None]*n_aie_cols

        for i in range(n_aie_cols):
            inA_mem_prod_lock[i] = lock(mem_tiles[i], lock_id=1, init=1)
            inA_mem_con_lock[i] = lock(mem_tiles[i], lock_id=2, init= 0)
            inA_mem_prod_lock_2[i] = lock(mem_tiles[i], lock_id=3, init=2)
            inA_mem_con_lock_2[i] = lock(mem_tiles[i], lock_id=4, init= 0)
            inA_mem_buffers[i] = [
                buffer(tile=mem_tiles[i], datatype=header_ty, name=f"inA_shim_to_mt_0_{i}" ),
                buffer(tile=mem_tiles[i], datatype=header_ty, name=f"inA_shim_to_mt_1_{i}" )
            ]
            inA_buffers[i] = buffer(tile=mem_tiles[i], datatype=header_ty, name=f"inA_mt_to_mt_0_{i}")

            inB_mem_prod_lock[i] = lock(mem_tiles[i], lock_id=6, init=1)
            inB_mem_con_lock[i] = lock(mem_tiles[i], lock_id=7, init= 0)
            inB_mem_prod_lock_2[i] = lock(mem_tiles[i], lock_id=8, init=2)
            inB_mem_con_lock_2[i] = lock(mem_tiles[i], lock_id=9, init= 0)
            inB_mem_buffers[i] = [
                buffer(tile=mem_tiles[i], datatype=header_ty, name=f"inB_shim_to_mt_0_{i}" ),
                buffer(tile=mem_tiles[i], datatype=header_ty, name=f"inB_shim_to_mt_1_{i}" )
            ]
            inB_buffers[i] = buffer(tile=mem_tiles[i], datatype=header_ty, name=f"inB_mt_to_mt_0_{i}")

            outC_mem_prod_lock[i] = lock(mem_tiles[i], lock_id=11, init=2)
            outC_mem_con_lock[i] = lock(mem_tiles[i], lock_id=12, init=0)
            outC_mem_prod_lock_2[i] = lock(mem_tiles[i], lock_id=13, init=0)
            outC_mem_buffers[i] = [
                buffer(tile=mem_tiles[i], datatype=double_C, name=f"outC_mt_to_shim_0_{i}"),
                buffer(tile=mem_tiles[i], datatype=double_C, name=f"outC_mt_to_shim_1_{i}")
            ]

        inA_CT0_prod_lock = [None]*n_aie_cols
        inA_CT0_con_lock = [None]*n_aie_cols
        inA_CT0_buffers = [None]*n_aie_cols
        inB_CT0_prod_lock = [None]*n_aie_cols
        inB_CT0_con_lock = [None]*n_aie_cols
        inB_CT0_buffers = [None]*n_aie_cols
        buffer_B0 = [None]*n_aie_cols
        outC_CT0_prod_lock = [None]*n_aie_cols
        outC_CT0_con_lock = [None]*n_aie_cols
        outC_CT0_buffers = [None]*n_aie_cols
        midC0_buffers = [None]*n_aie_cols

        for j in range(n_aie_cols):
            inA_CT0_prod_lock[j] = [None]*n_aie_rows
            inA_CT0_con_lock[j] = [None]*n_aie_rows
            inA_CT0_buffers[j] = [None]*n_aie_rows
            inB_CT0_prod_lock[j] = [None]*n_aie_rows
            inB_CT0_con_lock[j] = [None]*n_aie_rows
            inB_CT0_buffers[j] = [None]*n_aie_rows
            buffer_B0[j] = [None]*n_aie_rows
            outC_CT0_prod_lock[j] = [None]*n_aie_rows
            outC_CT0_con_lock[j] = [None]*n_aie_rows
            outC_CT0_buffers[j] = [None]*n_aie_rows
            midC0_buffers[j] = [None]*n_aie_rows
            for i in range(n_aie_rows):
                inA_CT0_prod_lock[j][i] = lock(core_tiles[i][j], lock_id=0, init=1, sym_name=f"inA_CT0{i}_prod_lock_{j}")
                inA_CT0_con_lock[j][i] = lock(core_tiles[i][j], lock_id=1, init=0, sym_name=f"inA_CT0{i}_con_lock_{j}")
                inA_CT0_buffers[j][i]  = [
                    buffer(tile=core_tiles[i][j], datatype=A_ty, name=f"inA_mt_to_ct0{i}_0_{j}"),
                ]

                inB_CT0_prod_lock[j][i] = lock(core_tiles[i][j], lock_id=4, init=2, sym_name=f"inB_CT0{i}_prod_lock_{j}")
                inB_CT0_con_lock[j][i] = lock(core_tiles[i][j], lock_id=5, init=0, sym_name=f"inB_CT0{i}_con_lock_{j}")
                inB_CT0_buffers[j][i] = [
                    buffer(tile=core_tiles[i][j], datatype=B_ty, name=f"inB_mt_to_ct0{i}_0_{j}"),
                    buffer(tile=core_tiles[i][j], datatype=B_ty, name=f"inB_mt_to_ct0{i}_1_{j}")
                ]
                buffer_B0[j][i] = buffer(tile=core_tiles[i][j], datatype=bias_ty, name=f"inB_mt_to_ct0{i}_2_{j}")

                outC_CT0_prod_lock[j][i] = lock(core_tiles[i][j], lock_id=8, init=1,sym_name=f"outC_CT0{i}_prod_lock_{j}")
                outC_CT0_con_lock[j][i] = lock(core_tiles[i][j], lock_id=9, init=0, sym_name=f"outC_CT0{i}_con_lock_{j}")
                outC_CT0_buffers[j][i] = [
                    buffer(tile=core_tiles[i][j], datatype=C_ty, name=f"in_C_ct0{i}_to_mt_0_{j}"),
                    buffer(tile=core_tiles[i][j], datatype=C_ty, name=f"in_C_ct0{i}_to_mt_1_{j}")
                ]
                midC0_buffers[j][i] = buffer(tile=core_tiles[i][j], datatype=midC_ty, name=f"midC_ct0{i}_to_mt_0_{j}")

        for i in range(n_aie_cols):
            packetflow(pkt_id=0, source=shim_tiles[i], source_port=WireBundle.DMA, source_channel=0, dests={"dest": mem_tiles[i], "port": WireBundle.DMA, "channel": 0},keep_pkt_header=True, )
            packetflow(pkt_id=1, source=shim_tiles[i], source_port=WireBundle.DMA, source_channel=1, dests={"dest": mem_tiles[i], "port": WireBundle.DMA, "channel": 1},keep_pkt_header=True, )

            flow(mem_tiles[i],  WireBundle.DMA, 2, shim_tiles[i], WireBundle.DMA, 0)

            packetflow(pkt_id=0, source=mem_tiles[i], source_port=WireBundle.DMA, source_channel=0, dests={"dest": core_tiles[0][i], "port": WireBundle.DMA, "channel": 0})# ,keep_pkt_header=True, )
            packetflow(pkt_id=1, source=mem_tiles[i], source_port=WireBundle.DMA, source_channel=1, dests={"dest": core_tiles[1][i], "port": WireBundle.DMA, "channel": 0})#,keep_pkt_header=True, )
            packetflow(pkt_id=4, source=core_tiles[0][i], source_port=WireBundle.DMA, source_channel=0, dests={"dest": mem_tiles[i], "port": WireBundle.DMA, "channel": 2})#,keep_pkt_header=True, )
            packetflow(pkt_id=5, source=core_tiles[1][i], source_port=WireBundle.DMA, source_channel=0, dests={"dest": mem_tiles[i], "port": WireBundle.DMA, "channel": 3})#,keep_pkt_header=True, )

            packetflow(pkt_id=2, source=shim_tiles[i], source_port=WireBundle.DMA, source_channel=0, dests={"dest": mem_tiles[i], "port": WireBundle.DMA, "channel": 0},keep_pkt_header=True, )
            packetflow(pkt_id=3, source=shim_tiles[i], source_port=WireBundle.DMA, source_channel=1, dests={"dest": mem_tiles[i], "port": WireBundle.DMA, "channel": 1},keep_pkt_header=True, )

            packetflow(pkt_id=2, source=mem_tiles[i], source_port=WireBundle.DMA, source_channel=0, dests={"dest": core_tiles[2][i], "port": WireBundle.DMA, "channel": 0})#,keep_pkt_header=True, )
            packetflow(pkt_id=3, source=mem_tiles[i], source_port=WireBundle.DMA, source_channel=1, dests={"dest": core_tiles[3][i], "port": WireBundle.DMA, "channel": 0})#,keep_pkt_header=True, )
            packetflow(pkt_id=6, source=core_tiles[2][i], source_port=WireBundle.DMA, source_channel=0, dests={"dest": mem_tiles[i], "port": WireBundle.DMA, "channel": 2})#,keep_pkt_header=True, )
            packetflow(pkt_id=7, source=core_tiles[3][i], source_port=WireBundle.DMA, source_channel=0, dests={"dest": mem_tiles[i], "port": WireBundle.DMA, "channel": 3})#,keep_pkt_header=True, )

        for col in range(n_aie_cols):
            @memtile_dma(mem_tiles[col])
            def m(block):
                r0 = dma_start(DMAChannelDir.S2MM, 0, dest=block[1], chain=block[4])
                with block[1]:
                    use_lock(inB_mem_prod_lock[col], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(inB_buffers[col])
                    use_lock(inB_mem_con_lock[col], LockAction.Release, value=1)
                    next_bd(block[2])
                with block[2]:
                    use_lock(inB_mem_prod_lock_2[col], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(inB_mem_buffers[col][0])
                    use_lock(inB_mem_con_lock_2[col], LockAction.Release, value=1)
                    next_bd(block[3])
                with block[3]:
                    use_lock(inB_mem_prod_lock_2[col], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(inB_mem_buffers[col][1])
                    use_lock(inB_mem_con_lock_2[col], LockAction.Release, value=1)
                    next_bd(block[2])
                with block[4]:
                    s0 = dma_start(DMAChannelDir.MM2S, 0, dest=block[5], chain=block[11])
                with block[5]:
                    use_lock(inB_mem_con_lock[col], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(inB_buffers[col])
                    use_lock(inB_mem_prod_lock[col], LockAction.Release, value=1)
                    next_bd(block[6])
                with block[6]:
                    use_lock(inB_mem_con_lock_2[col], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(inB_mem_buffers[col][0])
                    use_lock(inB_mem_prod_lock_2[col], LockAction.Release, value=1)
                    next_bd(block[7])
                with block[7]:
                    use_lock(inB_mem_con_lock_2[col], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(inB_mem_buffers[col][1])
                    use_lock(inB_mem_prod_lock_2[col], LockAction.Release, value=1)
                    next_bd(block[6])
                with block[11]:
                    r0 = dma_start(DMAChannelDir.S2MM, 1, dest=block[12], chain=block[15])
                with block[12]:
                    use_lock(inA_mem_prod_lock[col], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(inA_buffers[col])
                    use_lock(inA_mem_con_lock[col], LockAction.Release, value=1)
                    next_bd(block[13])
                with block[13]:
                    use_lock(inA_mem_prod_lock_2[col], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(inA_mem_buffers[col][0])
                    use_lock(inA_mem_con_lock_2[col], LockAction.Release, value=1)
                    next_bd(block[14])
                with block[14]:
                    use_lock(inA_mem_prod_lock_2[col], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(inA_mem_buffers[col][1])
                    use_lock(inA_mem_con_lock_2[col], LockAction.Release, value=1)
                    next_bd(block[13])
                with block[15]:
                    s0 = dma_start(DMAChannelDir.MM2S, 1, dest=block[16], chain=block[22])
                with block[16]:
                    use_lock(inA_mem_con_lock[col], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(inA_buffers[col])
                    use_lock(inA_mem_prod_lock[col], LockAction.Release, value=1)
                    next_bd(block[17])
                with block[17]:
                    use_lock(inA_mem_con_lock_2[col], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(inA_mem_buffers[col][0])
                    use_lock(inA_mem_prod_lock_2[col], LockAction.Release, value=1)
                    next_bd(block[18])
                with block[18]:
                    use_lock(inA_mem_con_lock_2[col], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(inA_mem_buffers[col][1])
                    use_lock(inA_mem_prod_lock_2[col], LockAction.Release, value=1)
                    next_bd(block[17])
                with block[22]:#receive C
                    s0 = dma_start(DMAChannelDir.S2MM, 2, dest=block[23], chain=block[25])
                with block[23]:
                    use_lock(outC_mem_prod_lock[col], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(outC_mem_buffers[col][0], offset=0, transfer_len=m_size)
                    use_lock(outC_mem_prod_lock_2[col], LockAction.Release, value=1)
                    next_bd(block[24])
                with block[24]:
                    use_lock(outC_mem_prod_lock[col], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(outC_mem_buffers[col][1], offset=0, transfer_len=m_size)
                    use_lock(outC_mem_prod_lock_2[col], LockAction.Release, value=1)
                    next_bd(block[23])
                with block[25]:
                    s0 = dma_start(DMAChannelDir.S2MM, 3, dest=block[26], chain=block[28])
                with block[26]:
                    use_lock(outC_mem_prod_lock_2[col], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(outC_mem_buffers[col][0], offset=m_size, transfer_len=m_size)
                    use_lock(outC_mem_con_lock[col], LockAction.Release, value=1)
                    next_bd(block[27])
                with block[27]:
                    use_lock(outC_mem_prod_lock_2[col], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(outC_mem_buffers[col][1], offset=m_size, transfer_len=m_size)
                    use_lock(outC_mem_con_lock[col], LockAction.Release, value=1)
                    next_bd(block[26])
                with block[28]:
                    s0 = dma_start(DMAChannelDir.MM2S, 2, dest=block[29], chain=block[31])
                with block[29]:
                    use_lock(outC_mem_con_lock[col], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(outC_mem_buffers[col][0], offset=0, transfer_len=m_size*2)
                    use_lock(outC_mem_prod_lock[col], LockAction.Release, value=1)
                    next_bd(block[30])
                with block[30]:
                    use_lock(outC_mem_con_lock[col], LockAction.AcquireGreaterEqual, value=1)
                    dma_bd(outC_mem_buffers[col][1], offset=0, transfer_len=m_size*2)
                    use_lock(outC_mem_prod_lock[col], LockAction.Release, value=1)
                    next_bd(block[29])
                with block[31]:
                    EndOp()
        for col in range(n_aie_cols):
            for row in range(4):
                @mem(core_tiles[row][col])
                def m(block):
                    s0 = dma_start(DMAChannelDir.S2MM, 0, dest=block[1], chain=block[6])

                    with block[1]:
                        use_lock(inB_CT0_prod_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(inB_CT0_buffers[col][row][1], offset= 0, transfer_len= m_x_k)
                        use_lock(inB_CT0_con_lock[col][row], LockAction.Release, value=1)
                        next_bd(block[2])
                    with block[2]:
                        use_lock(inB_CT0_prod_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(inB_CT0_buffers[col][row][0], offset= 0, transfer_len= m_x_k)
                        use_lock(inB_CT0_con_lock[col][row], LockAction.Release, value=1)
                        next_bd(block[4])
                    with block[4]:
                        use_lock(inA_CT0_prod_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(inA_CT0_buffers[col][row][0], offset=0, transfer_len= m_x_k)
                        use_lock(inA_CT0_con_lock[col][row], LockAction.Release, value=1)
                        next_bd(block[2])
                    with block[6]:
                        s2  = dma_start(DMAChannelDir.MM2S, 0, dest=block[7], chain=block[9])
                    with block[7]:
                        use_lock(outC_CT0_con_lock[col][row], LockAction.AcquireGreaterEqual, value=1)
                        dma_bd(outC_CT0_buffers[col][row][0], offset=0, transfer_len=m_size, packet=(0, 4+row))
                        use_lock(outC_CT0_prod_lock[col][row], LockAction.Release, value=1)
                        next_bd(block[7])
                    with block[9]:
                        EndOp()

            @core(core_tiles[0][col])
            def core_body():
                use_lock(inB_CT0_con_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                kernel_copy_m_bf16(inB_CT0_buffers[col][0][1], buffer_B0[col][0], K_size)
                use_lock(inB_CT0_prod_lock[col][0], LockAction.Release,value=1)
                for j in range_(0, M_size//m_size, 2):
                    def buffer_0():
                        use_lock(inA_CT0_con_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                        ele_a = inA_CT0_buffers[col][0][0]
                        mv_all_bf16(ele_a, buffer_B0[col][0], midC0_buffers[col][0], i32_val)
                        use_lock(inA_CT0_prod_lock[col][0], LockAction.Release,value=1)

                    def buffer_1():
                        use_lock(inB_CT0_con_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                        ele_a = inB_CT0_buffers[col][0][0]
                        mv_all_bf16(ele_a, buffer_B0[col][0], midC0_buffers[col][0], i32_val)
                        use_lock(inB_CT0_prod_lock[col][0], LockAction.Release,value=1)

                    mid_c = midC0_buffers[col][0]
                    zero(mid_c)
                    for i in range_(0, K_div_k, 2):
                        int_type = IntegerType.get_signless(32)
                        i32_val = arith.index_cast(i, to=int_type)
                        buffer_1()
                        c1 = arith.constant(1, int_type)
                        i32_val = arith.addi(i32_val, c1)
                        buffer_0()
                    i32_bias = arith.index_cast(j, to=int_type)
                    use_lock(outC_CT0_prod_lock[col][0], LockAction.AcquireGreaterEqual, value=1)
                    ele_out = outC_CT0_buffers[col][0][0]
                    ele_out_buffer = outC_CT0_buffers[col][0][1]
                    pass_vector(mid_c, ele_out_buffer)
                    add_vectorized(ele_out_buffer, buffer_B0[col][0], ele_out_buffer, i32_bias, K_size)
                    exp(ele_out_buffer,  ele_out)
                    add_div(ele_out_buffer, ele_out, ele_out)
                    use_lock(outC_CT0_con_lock[col][0], LockAction.Release,value=1)
            @core(core_tiles[1][col])
            def core_body():
                use_lock(inB_CT0_con_lock[col][1], LockAction.AcquireGreaterEqual, value=1)
                kernel_copy_m_bf16(inB_CT0_buffers[col][1][1], buffer_B0[col][1], K_size)
                use_lock(inB_CT0_prod_lock[col][1], LockAction.Release,value=1)
                for j in range_(0, M_size//m_size, 2):
                    def buffer_0():
                        use_lock(inA_CT0_con_lock[col][1], LockAction.AcquireGreaterEqual, value=1)
                        ele_a = inA_CT0_buffers[col][1][0]
                        mv_all_bf16(ele_a, buffer_B0[col][1], mid_c, i32_val)
                        use_lock(inA_CT0_prod_lock[col][1], LockAction.Release,value=1)

                    def buffer_1():
                        use_lock(inB_CT0_con_lock[col][1], LockAction.AcquireGreaterEqual, value=1)
                        ele_a = inB_CT0_buffers[col][1][0]
                        mv_all_bf16(ele_a, buffer_B0[col][1], mid_c, i32_val)
                        use_lock(inB_CT0_prod_lock[col][1], LockAction.Release,value=1)

                    mid_c = midC0_buffers[col][1]
                    zero(mid_c)
                    for i in range_(0, K_div_k, 2):
                        int_type = IntegerType.get_signless(32)
                        i32_val = arith.index_cast(i, to=int_type)
                        buffer_1()
                        c1 = arith.constant(1, int_type)
                        i32_val = arith.addi(i32_val, c1)

                        buffer_0()
                    i32_bias = arith.index_cast(j, to=int_type)
                    use_lock(outC_CT0_prod_lock[col][1], LockAction.AcquireGreaterEqual, value=1)
                    ele_out = outC_CT0_buffers[col][1][0]
                    ele_out_buffer = outC_CT0_buffers[col][1][1]
                    pass_vector(mid_c, ele_out_buffer)
                    c1 = arith.constant(1, int_type)
                    i32_bias = arith.addi(i32_bias, c1)
                    add_vectorized(ele_out_buffer, buffer_B0[col][1], ele_out_buffer, i32_bias, K_size)
                    exp(ele_out_buffer,  ele_out)
                    add_div(ele_out_buffer, ele_out, ele_out)
                    use_lock(outC_CT0_con_lock[col][1], LockAction.Release,value=1)

            @core(core_tiles[2][col])
            def core_body():
                use_lock(inB_CT0_con_lock[col][2], LockAction.AcquireGreaterEqual, value=1)
                kernel_copy_m_bf16(inB_CT0_buffers[col][2][1], buffer_B0[col][2], K_size)
                use_lock(inB_CT0_prod_lock[col][2], LockAction.Release,value=1)
                for j in range_(0, M_size_2//m_size, 2):
                    def buffer_0():
                        use_lock(inA_CT0_con_lock[col][2], LockAction.AcquireGreaterEqual, value=1)
                        ele_a = inA_CT0_buffers[col][2][0]
                        mv_all_bf16(ele_a, buffer_B0[col][2], mid_c, i32_val)
                        use_lock(inA_CT0_prod_lock[col][2], LockAction.Release,value=1)

                    def buffer_1():
                        use_lock(inB_CT0_con_lock[col][2], LockAction.AcquireGreaterEqual, value=1)
                        ele_a = inB_CT0_buffers[col][2][0]
                        mv_all_bf16(ele_a, buffer_B0[col][2], mid_c, i32_val)
                        use_lock(inB_CT0_prod_lock[col][2], LockAction.Release,value=1)

                    mid_c = midC0_buffers[col][2]
                    zero(mid_c)
                    for i in range_(0, K_div_k_2, 2):
                        int_type = IntegerType.get_signless(32)
                        i32_val = arith.index_cast(i, to=int_type)
                        buffer_1()
                        c1 = arith.constant(1, int_type)
                        i32_val = arith.addi(i32_val, c1)
                        buffer_0()

                    use_lock(outC_CT0_prod_lock[col][2], LockAction.AcquireGreaterEqual, value=1)
                    ele_out = outC_CT0_buffers[col][2][0]
                    pass_vector(mid_c, ele_out)
                    use_lock(outC_CT0_con_lock[col][2], LockAction.Release,value=1)

            @core(core_tiles[3][col])
            def core_body():
                use_lock(inB_CT0_con_lock[col][3], LockAction.AcquireGreaterEqual, value=1)
                kernel_copy_m_bf16(inB_CT0_buffers[col][3][1], buffer_B0[col][3], K_size)
                use_lock(inB_CT0_prod_lock[col][3], LockAction.Release,value=1)
                for j in range_(0, M_size_2//m_size, 2):
                    def buffer_0():
                        use_lock(inA_CT0_con_lock[col][3], LockAction.AcquireGreaterEqual, value=1)
                        ele_a = inA_CT0_buffers[col][3][0]
                        mv_all_bf16(ele_a, buffer_B0[col][3], mid_c, i32_val)
                        use_lock(inA_CT0_prod_lock[col][3], LockAction.Release,value=1)

                    def buffer_1():
                        use_lock(inB_CT0_con_lock[col][3], LockAction.AcquireGreaterEqual, value=1)
                        ele_a = inB_CT0_buffers[col][3][0]
                        mv_all_bf16(ele_a, buffer_B0[col][3], mid_c, i32_val)
                        use_lock(inB_CT0_prod_lock[col][3], LockAction.Release,value=1)

                    mid_c = midC0_buffers[col][3]
                    zero(mid_c)
                    for i in range_(0, K_div_k_2, 2):
                        int_type = IntegerType.get_signless(32)
                        i32_val = arith.index_cast(i, to=int_type)
                        buffer_1()
                        c1 = arith.constant(1, int_type)
                        i32_val = arith.addi(i32_val, c1)
                        buffer_0()

                    use_lock(outC_CT0_prod_lock[col][3], LockAction.AcquireGreaterEqual, value=1)
                    ele_out = outC_CT0_buffers[col][3][0]
                    pass_vector(mid_c, ele_out)
                    use_lock(outC_CT0_con_lock[col][3], LockAction.Release,value=1)

        gemv('mv_num', variant, dtype_in)


if __name__ == '__main__':
    with mlir_mod_ctx() as ctx:
        make_array(sys.argv[1])
        ctx.module.operation.verify()
        print(ctx.module)
