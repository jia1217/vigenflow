"""FLUX.1 packet GEMV array for the CLIP pooled vector."""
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
        K_size = 768
        K_size_2 = 3072
        m_size = 64
        k_size = 64

        K_div_k = K_size // k_size
        K_div_k_2 = K_size_2 // k_size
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

        ShimTile = tile(0, 0)
        shim_dma_allocation("C_MT_SHM", ShimTile, DMAChannelDir.S2MM, 0)
        shim_dma_allocation("A_SHM_MT", ShimTile, DMAChannelDir.MM2S, 0)
        shim_dma_allocation("B_SHM_MT", ShimTile, DMAChannelDir.MM2S, 1)

        ShimTile_2 = tile(1, 0)
        MemTile = tile(0, 1)
        ComputeTile = tile(0, 2)
        ComputeTile_2 = tile(0, 3)

        ComputeTile_3 = tile(0, 4)
        ComputeTile_4 = tile(0, 5)

        inA_mem_prod_lock = lock(MemTile, lock_id=1, init=1)
        inA_mem_con_lock = lock(MemTile, lock_id=2, init= 0)
        inA_mem_prod_lock_2 = lock(MemTile, lock_id=3, init=2)
        inA_mem_con_lock_2 = lock(MemTile, lock_id=4, init= 0)
        inA_mem_con_lock_3 = lock(MemTile, lock_id=5, init= 0)
        inA_mem_buffers = [
            buffer(tile=MemTile, datatype=header_ty, name="inA_shim_to_mt_0" ),
            buffer(tile=MemTile, datatype=header_ty, name="inA_shim_to_mt_1" )
        ]
        inA_buffers = [
            buffer(tile=MemTile, datatype=header_ty, name="inA_mt_to_mt_0"),
        ]

        inB_mem_prod_lock = lock(MemTile, lock_id=6, init=1)
        inB_mem_con_lock = lock(MemTile, lock_id=7, init= 0)
        inB_mem_prod_lock_2 = lock(MemTile, lock_id=8, init=2)
        inB_mem_con_lock_2 = lock(MemTile, lock_id=9, init= 0)
        inB_mem_con_lock_3 = lock(MemTile, lock_id=10, init= 0)
        inB_mem_buffers = [
            buffer(tile=MemTile, datatype=header_ty, name="inB_shim_to_mt_0" ),
            buffer(tile=MemTile, datatype=header_ty, name="inB_shim_to_mt_1" )
        ]
        inB_buffers = [
            buffer(tile=MemTile, datatype=header_ty, name="inB_mt_to_mt_0"),
        ]
        outC_mem_prod_lock = lock(MemTile, lock_id=11, init=2)
        outC_mem_con_lock = lock(MemTile, lock_id=12, init=0)
        outC_mem_prod_lock_2 = lock(MemTile, lock_id=13, init=0)
        outC_mem_buffers = [
            buffer(tile=MemTile, datatype=double_C, name="outC_mt_to_shim_0"),
            buffer(tile=MemTile, datatype=double_C, name="outC_mt_to_shim_1")
        ]

        inA_CT_prod_lock = lock(ComputeTile, lock_id=0, init=1, sym_name="inA_CT_prod_lock")
        inA_CT_con_lock = lock(ComputeTile, lock_id=1, init=0, sym_name="inA_CT_con_lock")
        inA_CT_buffers  = [
            buffer(tile=ComputeTile, datatype=A_ty, name="inA_mt_to_ct_0"),
        ]

        inB_CT_prod_lock = lock(ComputeTile, lock_id=4, init=2, sym_name="inB_CT_prod_lock")
        inB_CT_con_lock = lock(ComputeTile, lock_id=5, init=0, sym_name="inB_CT_con_lock")
        inB_CT_buffers = [
            buffer(tile=ComputeTile, datatype=B_ty, name="inB_mt_to_ct_0"),
            buffer(tile=ComputeTile, datatype=B_ty, name="inB_mt_to_ct_1")
        ]
        buffer_B = buffer(tile=ComputeTile, datatype=bias_ty, name="inB_mt_to_ct_2")

        outC_CT_prod_lock = lock(ComputeTile, lock_id=8, init=1,sym_name="outC_CT_prod_lock")
        outC_CT_con_lock = lock(ComputeTile, lock_id=9, init=0, sym_name="outC_CT_con_lock")
        outC_CT_buffers = [
            buffer(tile=ComputeTile, datatype=C_ty, name="in_C_ct_to_mt_0"),
            buffer(tile=ComputeTile, datatype=C_ty, name="in_C_ct_to_mt_1")
        ]
        midC_buffers = [buffer(tile=ComputeTile, datatype=midC_ty, name="midC_ct_to_mt_0")]

        inA_CT_prod_lock_2 = lock(ComputeTile_2, lock_id=0, init=1, sym_name="inA_CT2_prod_lock")
        inA_CT_con_lock_2 = lock(ComputeTile_2, lock_id=1, init=0, sym_name="inA_CT2_con_lock")
        inA_CT_buffers_2  = [
            buffer(tile=ComputeTile_2, datatype=A_ty, name="inA_mt_to_ct2_0"),
        ]

        inB_CT_prod_lock_2 = lock(ComputeTile_2, lock_id=4, init=2, sym_name="inB_CT2_prod_lock")
        inB_CT_con_lock_2 = lock(ComputeTile_2, lock_id=5, init=0, sym_name="inB_CT2_con_lock")
        inB_CT_buffers_2 = [
            buffer(tile=ComputeTile_2, datatype=B_ty, name="inB_mt_to_ct2_0"),
            buffer(tile=ComputeTile_2, datatype=B_ty, name="inB_mt_to_ct2_1")
        ]
        buffer_B_2 = buffer(tile=ComputeTile_2, datatype=bias_ty, name="inB_mt_to_ct2_2")

        outC_CT_prod_lock_2 = lock(ComputeTile_2, lock_id=8, init=1,sym_name="outC_CT2_prod_lock")
        outC_CT_con_lock_2 = lock(ComputeTile_2, lock_id=9, init=0, sym_name="outC_CT2_con_lock")
        outC_CT_buffers_2 = [
            buffer(tile=ComputeTile_2, datatype=C_ty, name="in_C_ct2_to_mt_0"),
            buffer(tile=ComputeTile_2, datatype=C_ty, name="in_C_ct2_to_mt_1")
        ]
        midC_buffers_2 = [buffer(tile=ComputeTile_2, datatype=midC_ty, name="midC_ct2_to_mt_0")]

        inA_CT_prod_lock_3 = lock(ComputeTile_3, lock_id=0, init=1, sym_name="inA_CT3_prod_lock")
        inA_CT_con_lock_3 = lock(ComputeTile_3, lock_id=1, init=0, sym_name="inA_CT3_con_lock")
        inA_CT_buffers_3  = [
            buffer(tile=ComputeTile_3, datatype=A_ty, name="inA_mt_to_ct3_0"),
        ]

        inB_CT_prod_lock_3 = lock(ComputeTile_3, lock_id=4, init=2, sym_name="inB_CT3_prod_lock")
        inB_CT_con_lock_3 = lock(ComputeTile_3, lock_id=5, init=0, sym_name="inB_CT3_con_lock")
        inB_CT_buffers_3 = [
            buffer(tile=ComputeTile_3, datatype=B_ty, name="inB_mt_to_ct3_0"),
            buffer(tile=ComputeTile_3, datatype=B_ty, name="inB_mt_to_ct3_1")
        ]
        buffer_B_3 = buffer(tile=ComputeTile_3, datatype=bias_ty, name="inB_mt_to_ct3_2")

        outC_CT_prod_lock_3 = lock(ComputeTile_3, lock_id=8, init=1,sym_name="outC_CT3_prod_lock")
        outC_CT_con_lock_3 = lock(ComputeTile_3, lock_id=9, init=0, sym_name="outC_CT3_con_lock")
        outC_CT_buffers_3 = [
            buffer(tile=ComputeTile_3, datatype=C_ty, name="in_C_ct3_to_mt_0"),
            buffer(tile=ComputeTile_3, datatype=C_ty, name="in_C_ct3_to_mt_1")
        ]
        midC_buffers_3 = [buffer(tile=ComputeTile_3, datatype=midC_ty, name="midC_ct3_to_mt_0")]

        inA_CT_prod_lock_4 = lock(ComputeTile_4, lock_id=0, init=1, sym_name="inA_CT4_prod_lock")
        inA_CT_con_lock_4 = lock(ComputeTile_4, lock_id=1, init=0, sym_name="inA_CT4_con_lock")
        inA_CT_buffers_4  = [
            buffer(tile=ComputeTile_4, datatype=A_ty, name="inA_mt_to_ct4_0"),
        ]

        inB_CT_prod_lock_4 = lock(ComputeTile_4, lock_id=4, init=2, sym_name="inB_CT4_prod_lock")
        inB_CT_con_lock_4 = lock(ComputeTile_4, lock_id=5, init=0, sym_name="inB_CT4_con_lock")
        inB_CT_buffers_4 = [
            buffer(tile=ComputeTile_4, datatype=B_ty, name="inB_mt_to_ct4_0"),
            buffer(tile=ComputeTile_4, datatype=B_ty, name="inB_mt_to_ct4_1")
        ]
        buffer_B_4 = buffer(tile=ComputeTile_4, datatype=bias_ty, name="inB_mt_to_ct4_2")

        outC_CT_prod_lock_4 = lock(ComputeTile_4, lock_id=8, init=1,sym_name="outC_CT4_prod_lock")
        outC_CT_con_lock_4 = lock(ComputeTile_4, lock_id=9, init=0, sym_name="outC_CT4_con_lock")
        outC_CT_buffers_4 = [
            buffer(tile=ComputeTile_4, datatype=C_ty, name="in_C_ct4_to_mt_0"),
            buffer(tile=ComputeTile_4, datatype=C_ty, name="in_C_ct4_to_mt_1")
        ]
        midC_buffers_4 = [buffer(tile=ComputeTile_4, datatype=midC_ty, name="midC_ct4_to_mt_0")]
        packetflow(pkt_id=0, source=ShimTile, source_port=WireBundle.DMA, source_channel=0, dests={"dest": MemTile, "port": WireBundle.DMA, "channel": 0},keep_pkt_header=True, )
        packetflow(pkt_id=1, source=ShimTile, source_port=WireBundle.DMA, source_channel=1, dests={"dest": MemTile, "port": WireBundle.DMA, "channel": 1},keep_pkt_header=True, )

        flow(MemTile,  WireBundle.DMA, 2, ShimTile, WireBundle.DMA, 0)

        packetflow(pkt_id=0, source=MemTile, source_port=WireBundle.DMA, source_channel=0, dests={"dest": ComputeTile, "port": WireBundle.DMA, "channel": 0})
        packetflow(pkt_id=1, source=MemTile, source_port=WireBundle.DMA, source_channel=1, dests={"dest": ComputeTile_2, "port": WireBundle.DMA, "channel": 0})
        packetflow(pkt_id=2, source=ComputeTile, source_port=WireBundle.DMA, source_channel=0, dests={"dest": MemTile, "port": WireBundle.DMA, "channel": 2})
        packetflow(pkt_id=3, source=ComputeTile_2, source_port=WireBundle.DMA, source_channel=0, dests={"dest": MemTile, "port": WireBundle.DMA, "channel": 3})

        packetflow(pkt_id=4, source=ShimTile, source_port=WireBundle.DMA, source_channel=0, dests={"dest": MemTile, "port": WireBundle.DMA, "channel": 0},keep_pkt_header=True, )
        packetflow(pkt_id=5, source=ShimTile, source_port=WireBundle.DMA, source_channel=1, dests={"dest": MemTile, "port": WireBundle.DMA, "channel": 1},keep_pkt_header=True, )

        packetflow(pkt_id=4, source=MemTile, source_port=WireBundle.DMA, source_channel=0, dests={"dest": ComputeTile_3, "port": WireBundle.DMA, "channel": 0})
        packetflow(pkt_id=5, source=MemTile, source_port=WireBundle.DMA, source_channel=1, dests={"dest": ComputeTile_4, "port": WireBundle.DMA, "channel": 0})
        packetflow(pkt_id=6, source=ComputeTile_3, source_port=WireBundle.DMA, source_channel=0, dests={"dest": MemTile, "port": WireBundle.DMA, "channel": 2})
        packetflow(pkt_id=7, source=ComputeTile_4, source_port=WireBundle.DMA, source_channel=0, dests={"dest": MemTile, "port": WireBundle.DMA, "channel": 3})

        @memtile_dma(MemTile)
        def m(block):
            r0 = dma_start(DMAChannelDir.S2MM, 0, dest=block[1], chain=block[4])
            with block[1]:
                use_lock(inB_mem_prod_lock, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(inB_buffers[0])
                use_lock(inB_mem_con_lock, LockAction.Release, value=1)
                next_bd(block[2])
            with block[2]:
                use_lock(inB_mem_prod_lock_2, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(inB_mem_buffers[0])
                use_lock(inB_mem_con_lock_2, LockAction.Release, value=1)
                next_bd(block[3])
            with block[3]:
                use_lock(inB_mem_prod_lock_2, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(inB_mem_buffers[1])
                use_lock(inB_mem_con_lock_2, LockAction.Release, value=1)
                next_bd(block[2])
            with block[4]:
                s0 = dma_start(DMAChannelDir.MM2S, 0, dest=block[5], chain=block[11])
            with block[5]:
                use_lock(inB_mem_con_lock, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(inB_buffers[0])
                use_lock(inB_mem_prod_lock, LockAction.Release, value=1)
                next_bd(block[6])
            with block[6]:
                use_lock(inB_mem_con_lock_2, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(inB_mem_buffers[0])
                use_lock(inB_mem_prod_lock_2, LockAction.Release, value=1)
                next_bd(block[7])
            with block[7]:
                use_lock(inB_mem_con_lock_2, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(inB_mem_buffers[1])
                use_lock(inB_mem_prod_lock_2, LockAction.Release, value=1)
                next_bd(block[6])
            with block[11]:
                r0 = dma_start(DMAChannelDir.S2MM, 1, dest=block[12], chain=block[15])
            with block[12]:
                use_lock(inA_mem_prod_lock, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(inA_buffers[0])
                use_lock(inA_mem_con_lock, LockAction.Release, value=1)
                next_bd(block[13])
            with block[13]:
                use_lock(inA_mem_prod_lock_2, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(inA_mem_buffers[0])
                use_lock(inA_mem_con_lock_2, LockAction.Release, value=1)
                next_bd(block[14])
            with block[14]:
                use_lock(inA_mem_prod_lock_2, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(inA_mem_buffers[1])
                use_lock(inA_mem_con_lock_2, LockAction.Release, value=1)
                next_bd(block[13])
            with block[15]:
                s0 = dma_start(DMAChannelDir.MM2S, 1, dest=block[16], chain=block[22])
            with block[16]:
                use_lock(inA_mem_con_lock, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(inA_buffers[0])
                use_lock(inA_mem_prod_lock, LockAction.Release, value=1)
                next_bd(block[17])
            with block[17]:
                use_lock(inA_mem_con_lock_2, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(inA_mem_buffers[0])
                use_lock(inA_mem_prod_lock_2, LockAction.Release, value=1)
                next_bd(block[18])
            with block[18]:
                use_lock(inA_mem_con_lock_2, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(inA_mem_buffers[1])
                use_lock(inA_mem_prod_lock_2, LockAction.Release, value=1)
                next_bd(block[17])
            with block[22]:#receive C
                s0 = dma_start(DMAChannelDir.S2MM, 2, dest=block[23], chain=block[25])
            with block[23]:
                use_lock(outC_mem_prod_lock, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(outC_mem_buffers[0], offset=0, transfer_len=m_size)
                use_lock(outC_mem_prod_lock_2, LockAction.Release, value=1)
                next_bd(block[24])
            with block[24]:
                use_lock(outC_mem_prod_lock, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(outC_mem_buffers[1], offset=0, transfer_len=m_size)
                use_lock(outC_mem_prod_lock_2, LockAction.Release, value=1)
                next_bd(block[23])
            with block[25]:
                s0 = dma_start(DMAChannelDir.S2MM, 3, dest=block[26], chain=block[28])
            with block[26]:
                use_lock(outC_mem_prod_lock_2, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(outC_mem_buffers[0], offset=m_size, transfer_len=m_size)
                use_lock(outC_mem_con_lock, LockAction.Release, value=1)
                next_bd(block[27])
            with block[27]:
                use_lock(outC_mem_prod_lock_2, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(outC_mem_buffers[1], offset=m_size, transfer_len=m_size)
                use_lock(outC_mem_con_lock, LockAction.Release, value=1)
                next_bd(block[26])
            with block[28]:
                s0 = dma_start(DMAChannelDir.MM2S, 2, dest=block[29], chain=block[31])
            with block[29]:
                use_lock(outC_mem_con_lock, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(outC_mem_buffers[0], offset=0, transfer_len=m_size*2)
                use_lock(outC_mem_prod_lock, LockAction.Release, value=1)
                next_bd(block[30])
            with block[30]:
                use_lock(outC_mem_con_lock, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(outC_mem_buffers[1], offset=0, transfer_len=m_size*2)
                use_lock(outC_mem_prod_lock, LockAction.Release, value=1)
                next_bd(block[29])
            with block[31]:
                EndOp()

        @mem(ComputeTile)
        def m(block):
            s0 = dma_start(DMAChannelDir.S2MM, 0, dest=block[1], chain=block[6])

            with block[1]:
                use_lock(inB_CT_prod_lock, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(inB_CT_buffers[1], offset= 0, transfer_len= m_x_k)
                use_lock(inB_CT_con_lock, LockAction.Release, value=1)
                next_bd(block[2])
            with block[2]:
                use_lock(inB_CT_prod_lock, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(inB_CT_buffers[0], offset= 0, transfer_len= m_x_k)# dimensions=[ (k_size // 4, 4), (m_size, k_size), (4, 1)])
                use_lock(inB_CT_con_lock, LockAction.Release, value=1)
                next_bd(block[4])
            with block[4]:
                use_lock(inA_CT_prod_lock, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(inA_CT_buffers[0], offset=0, transfer_len= m_x_k)# dimensions=[ (k_size // 4, 4), (m_size, k_size), (4, 1)])
                use_lock(inA_CT_con_lock, LockAction.Release, value=1)
                next_bd(block[2])
            with block[6]:
                s2  = dma_start(DMAChannelDir.MM2S, 0, dest=block[7], chain=block[9])
            with block[7]:
                use_lock(outC_CT_con_lock, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(outC_CT_buffers[0], offset=0, transfer_len=m_size, packet=(0, 2))
                use_lock(outC_CT_prod_lock, LockAction.Release, value=1)
                next_bd(block[7])
            with block[9]:
                EndOp()

        @core(ComputeTile)
        def core_body():
            use_lock(inB_CT_con_lock, LockAction.AcquireGreaterEqual, value=1)
            kernel_copy_m_bf16(inB_CT_buffers[1], buffer_B, K_size)
            use_lock(inB_CT_prod_lock, LockAction.Release,value=1)
            for j in range_(0, M_size//m_size, 2):
                def buffer_0():
                    use_lock(inA_CT_con_lock, LockAction.AcquireGreaterEqual, value=1)
                    ele_a = inA_CT_buffers[0]
                    mv_all_bf16(ele_a, buffer_B, mid_c, i32_val)
                    use_lock(inA_CT_prod_lock, LockAction.Release,value=1)

                def buffer_1():
                    use_lock(inB_CT_con_lock, LockAction.AcquireGreaterEqual, value=1)
                    ele_a = inB_CT_buffers[0]
                    mv_all_bf16(ele_a, buffer_B, mid_c, i32_val)
                    use_lock(inB_CT_prod_lock, LockAction.Release,value=1)

                mid_c = midC_buffers[0]
                zero(mid_c)
                for i in range_(0, K_div_k, 2):
                    int_type = IntegerType.get_signless(32)
                    i32_val = arith.index_cast(i, to=int_type)
                    buffer_1()
                    c1 = arith.constant(1, int_type)
                    i32_val = arith.addi(i32_val, c1)
                    buffer_0()
                i32_bias = arith.index_cast(j, to=int_type)
                use_lock(outC_CT_prod_lock, LockAction.AcquireGreaterEqual, value=1)
                ele_out = outC_CT_buffers[0]
                ele_out_buffer = outC_CT_buffers[1]
                pass_vector(mid_c, ele_out_buffer)
                add_vectorized(ele_out_buffer, buffer_B, ele_out_buffer, i32_bias, K_size)
                exp(ele_out_buffer,  ele_out)
                add_div(ele_out_buffer, ele_out, ele_out)
                use_lock(outC_CT_con_lock, LockAction.Release,value=1)

        @mem(ComputeTile_2)
        def m(block):
            s0 = dma_start(DMAChannelDir.S2MM, 0, dest=block[1], chain=block[6])

            with block[1]:
                use_lock(inB_CT_prod_lock_2, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(inB_CT_buffers_2[1], offset= 0, transfer_len= m_x_k)
                use_lock(inB_CT_con_lock_2, LockAction.Release, value=1)
                next_bd(block[2])
            with block[2]:
                use_lock(inB_CT_prod_lock_2, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(inB_CT_buffers_2[0], offset= 0, transfer_len= m_x_k)# dimensions=[ (k_size // 4, 4), (m_size, k_size), (4, 1)])
                use_lock(inB_CT_con_lock_2, LockAction.Release, value=1)
                next_bd(block[4])
            with block[4]:
                use_lock(inA_CT_prod_lock_2, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(inA_CT_buffers_2[0], offset=0, transfer_len= m_x_k)# dimensions=[ (k_size // 4, 4), (m_size, k_size), (4, 1)])
                use_lock(inA_CT_con_lock_2, LockAction.Release, value=1)
                next_bd(block[2])
            with block[6]:
                s2  = dma_start(DMAChannelDir.MM2S, 0, dest=block[7], chain=block[9])
            with block[7]:
                use_lock(outC_CT_con_lock_2, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(outC_CT_buffers_2[0], offset=0, transfer_len=m_size, packet=(0, 3))
                use_lock(outC_CT_prod_lock_2, LockAction.Release, value=1)
                next_bd(block[7])
            with block[9]:
                EndOp()

        @core(ComputeTile_2)
        def core_body():
            use_lock(inB_CT_con_lock_2, LockAction.AcquireGreaterEqual, value=1)
            kernel_copy_m_bf16(inB_CT_buffers_2[1], buffer_B_2, K_size)
            use_lock(inB_CT_prod_lock_2, LockAction.Release,value=1)
            for j in range_(0, M_size//m_size, 2):
                def buffer_0():
                    use_lock(inA_CT_con_lock_2, LockAction.AcquireGreaterEqual, value=1)
                    ele_a = inA_CT_buffers_2[0]
                    mv_all_bf16(ele_a, buffer_B_2, mid_c, i32_val)
                    use_lock(inA_CT_prod_lock_2, LockAction.Release,value=1)

                def buffer_1():
                    use_lock(inB_CT_con_lock_2, LockAction.AcquireGreaterEqual, value=1)
                    ele_a = inB_CT_buffers_2[0]
                    mv_all_bf16(ele_a, buffer_B_2, mid_c, i32_val)
                    use_lock(inB_CT_prod_lock_2, LockAction.Release,value=1)

                mid_c = midC_buffers_2[0]
                zero(mid_c)
                for i in range_(0, K_div_k, 2):
                    int_type = IntegerType.get_signless(32)
                    i32_val = arith.index_cast(i, to=int_type)
                    buffer_1()
                    c1 = arith.constant(1, int_type)
                    i32_val = arith.addi(i32_val, c1)
                    buffer_0()

                i32_bias = arith.index_cast(j, to=int_type)
                use_lock(outC_CT_prod_lock_2, LockAction.AcquireGreaterEqual, value=1)
                ele_out = outC_CT_buffers_2[0]
                ele_out_buffer = outC_CT_buffers_2[1]
                pass_vector(mid_c, ele_out_buffer)
                c1 = arith.constant(1, int_type)
                i32_bias = arith.addi(i32_bias, c1)
                add_vectorized(ele_out_buffer, buffer_B_2, ele_out_buffer, i32_bias, K_size)
                exp(ele_out_buffer,  ele_out)
                add_div(ele_out_buffer, ele_out, ele_out)
                use_lock(outC_CT_con_lock_2, LockAction.Release,value=1)

        @mem(ComputeTile_3)
        def m(block):
            s0 = dma_start(DMAChannelDir.S2MM, 0, dest=block[1], chain=block[6])

            with block[1]:
                use_lock(inB_CT_prod_lock_3, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(inB_CT_buffers_3[1], offset= 0, transfer_len= m_x_k)
                use_lock(inB_CT_con_lock_3, LockAction.Release, value=1)
                next_bd(block[2])
            with block[2]:
                use_lock(inB_CT_prod_lock_3, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(inB_CT_buffers_3[0], offset= 0, transfer_len= m_x_k)# dimensions=[ (k_size // 4, 4), (m_size, k_size), (4, 1)])
                use_lock(inB_CT_con_lock_3, LockAction.Release, value=1)
                next_bd(block[4])
            with block[4]:
                use_lock(inA_CT_prod_lock_3, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(inA_CT_buffers_3[0], offset=0, transfer_len= m_x_k)# dimensions=[ (k_size // 4, 4), (m_size, k_size), (4, 1)])
                use_lock(inA_CT_con_lock_3, LockAction.Release, value=1)
                next_bd(block[2])
            with block[6]:
                s2  = dma_start(DMAChannelDir.MM2S, 0, dest=block[7], chain=block[9])
            with block[7]:
                use_lock(outC_CT_con_lock_3, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(outC_CT_buffers_3[0], offset=0, transfer_len=m_size, packet=(0, 6))
                use_lock(outC_CT_prod_lock_3, LockAction.Release, value=1)
                next_bd(block[7])
            with block[9]:
                EndOp()

        @core(ComputeTile_3)
        def core_body():
            use_lock(inB_CT_con_lock_3, LockAction.AcquireGreaterEqual, value=1)
            kernel_copy_m_bf16(inB_CT_buffers_3[1], buffer_B_3, K_size)
            use_lock(inB_CT_prod_lock_3, LockAction.Release,value=1)
            for j in range_(0, M_size//m_size, 2):
                def buffer_0():
                    use_lock(inA_CT_con_lock_3, LockAction.AcquireGreaterEqual, value=1)
                    ele_a = inA_CT_buffers_3[0]
                    mv_all_bf16(ele_a, buffer_B_3, mid_c, i32_val)
                    use_lock(inA_CT_prod_lock_3, LockAction.Release,value=1)

                def buffer_1():
                    use_lock(inB_CT_con_lock_3, LockAction.AcquireGreaterEqual, value=1)
                    ele_a = inB_CT_buffers_3[0]
                    mv_all_bf16(ele_a, buffer_B_3, mid_c, i32_val)
                    use_lock(inB_CT_prod_lock_3, LockAction.Release,value=1)

                mid_c = midC_buffers_3[0]
                zero(mid_c)
                for i in range_(0, K_div_k_2, 2):
                    int_type = IntegerType.get_signless(32)
                    i32_val = arith.index_cast(i, to=int_type)
                    buffer_1()
                    c1 = arith.constant(1, int_type)
                    i32_val = arith.addi(i32_val, c1)
                    buffer_0()

                use_lock(outC_CT_prod_lock_3, LockAction.AcquireGreaterEqual, value=1)
                ele_out = outC_CT_buffers_3[0]
                pass_vector(mid_c, ele_out)
                use_lock(outC_CT_con_lock_3, LockAction.Release,value=1)

        @mem(ComputeTile_4)
        def m(block):
            s0 = dma_start(DMAChannelDir.S2MM, 0, dest=block[1], chain=block[6])

            with block[1]:
                use_lock(inB_CT_prod_lock_4, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(inB_CT_buffers_4[1], offset= 0, transfer_len= m_x_k)
                use_lock(inB_CT_con_lock_4, LockAction.Release, value=1)
                next_bd(block[2])
            with block[2]:
                use_lock(inB_CT_prod_lock_4, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(inB_CT_buffers_4[0], offset= 0, transfer_len= m_x_k)
                use_lock(inB_CT_con_lock_4, LockAction.Release, value=1)
                next_bd(block[4])
            with block[4]:
                use_lock(inA_CT_prod_lock_4, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(inA_CT_buffers_4[0], offset=0, transfer_len= m_x_k)
                use_lock(inA_CT_con_lock_4, LockAction.Release, value=1)
                next_bd(block[2])
            with block[6]:
                s2  = dma_start(DMAChannelDir.MM2S, 0, dest=block[7], chain=block[9])
            with block[7]:
                use_lock(outC_CT_con_lock_4, LockAction.AcquireGreaterEqual, value=1)
                dma_bd(outC_CT_buffers_4[0], offset=0, transfer_len=m_size, packet=(0, 7))
                use_lock(outC_CT_prod_lock_4, LockAction.Release, value=1)
                next_bd(block[7])
            with block[9]:
                EndOp()

        @core(ComputeTile_4)
        def core_body():
            use_lock(inB_CT_con_lock_4, LockAction.AcquireGreaterEqual, value=1)
            kernel_copy_m_bf16(inB_CT_buffers_4[1], buffer_B_4, K_size)
            use_lock(inB_CT_prod_lock_4, LockAction.Release,value=1)
            for j in range_(0, M_size//m_size, 2):
                def buffer_0():
                    use_lock(inA_CT_con_lock_4, LockAction.AcquireGreaterEqual, value=1)
                    ele_a = inA_CT_buffers_4[0]
                    mv_all_bf16(ele_a, buffer_B_4, mid_c, i32_val)
                    use_lock(inA_CT_prod_lock_4, LockAction.Release,value=1)

                def buffer_1():
                    use_lock(inB_CT_con_lock_4, LockAction.AcquireGreaterEqual, value=1)
                    ele_a = inB_CT_buffers_4[0]
                    mv_all_bf16(ele_a, buffer_B_4, mid_c, i32_val)
                    use_lock(inB_CT_prod_lock_4, LockAction.Release,value=1)

                mid_c = midC_buffers_4[0]
                zero(mid_c)
                for i in range_(0, K_div_k_2, 2):
                    int_type = IntegerType.get_signless(32)
                    i32_val = arith.index_cast(i, to=int_type)
                    buffer_1()
                    c1 = arith.constant(1, int_type)
                    i32_val = arith.addi(i32_val, c1)
                    buffer_0()

                use_lock(outC_CT_prod_lock_4, LockAction.AcquireGreaterEqual, value=1)
                ele_out = outC_CT_buffers_4[0]
                pass_vector(mid_c, ele_out)
                use_lock(outC_CT_con_lock_4, LockAction.Release,value=1)

        gemv('mv_clip', variant, dtype_in)


if __name__ == '__main__':
    with mlir_mod_ctx() as ctx:
        make_array(sys.argv[1])
        ctx.module.operation.verify()
        print(ctx.module)
