"""Express shim transfers as explicit MLIR-AIE descriptors.

Several projection and GEMV arrays share this helper. The historical compiler
preserved 2D descriptors even when adjacent strides were contiguous. Current
memcpy lowering may fold them into a single row.
"""
import numpy as np
from aie.dialects.aie import DMAChannelDir
from aie.dialects.aiex import (set_lock_value, npu_address_patch, npu_dma_wait, npu_maskwrite32,
                               npu_push_queue, npu_write32, npu_writebd, runtime_sequence)

from instructions import packets
from instructions import schedules


class Shim:
    def __init__(self, family):
        self.family = family

    def dma(self, col, bd, arg, offset, length, *, width=0, height=0,
            row_stride=1, plane_stride=1, repeat=1, step=1, packet=None, channel=None):
        numeric = self.family == 'mv_num'
        npu_writebd(
            column=col, row=0, bd_id=bd, buffer_length=length, buffer_offset=0,
            enable_packet=int(packet is not None), out_of_order_id=0, packet_id=packet or 0,
            packet_type=0, d0_size=width, d0_stride=0, d1_size=height, d1_stride=row_stride - 1,
            d2_size=0, d2_stride=plane_stride - 1, axcache=0 if numeric else 2,
            d0_zero_before=0, d1_zero_before=0, d2_zero_before=0,
            d0_zero_after=0, d1_zero_after=0, d2_zero_after=0,
            iteration_current=0, iteration_size=repeat - 1 if step != 1 else 0,
            iteration_stride=step - 1, next_bd=0, use_next_bd=0, valid_bd=1,
            lock_rel_val=0, lock_rel_id=0, lock_acq_enable=0, lock_acq_val=0, lock_acq_id=0)
        address = 0x1D000 + bd * 32
        npu_address_patch(addr=(col << 25) + address + 4, arg_idx=arg, arg_plus=offset)
        if numeric and arg == 2:
            # This earlier design sets only the low four token-controller bits.
            npu_maskwrite32(column=col, row=0, address=0x1D200, value=0xF00, mask=0xF00)
            npu_write32(column=col, row=0, address=0x1D204, value=(1 << 31) | bd)
        else:
            npu_push_queue(column=col, row=0, issue_token=arg == 2, repeat_count=repeat - 1,
                           bd_id=bd, channel=(arg % 2 if channel is None else channel),
                           direction=DMAChannelDir.S2MM if arg == 2 else DMAChannelDir.MM2S)
        if self.family == 'output_projection':
            npu_maskwrite32(column=col, row=0, address=address + 20, value=0xE000000, mask=0xF000000)

    def wait(self, columns=8):
        for col in range(columns):
            if self.family == 'mv_num':
                token = f'C_MT_SHM_{col}'
            elif self.family == 'mv_clip':
                token = 'C_MT_SHM'
            else:
                token = f'C{col}_CT_SHM'
            npu_dma_wait(token)


def gemv(family, variant, dtype):
    k = packets.PROGRAMS[family][variant]
    columns = 1 if family == 'mv_clip' else 4
    weights = k * 3072
    headers = (weights // 4096) * 2

    @runtime_sequence(np.ndarray[(weights + headers,), dtype], np.ndarray[(4096 * columns,), dtype],
                      np.ndarray[(3072 * columns,), dtype])
    def sequence(a, b, c):
        packets.emit(Shim(family), family, variant)

def projection(family, variant, dtype, params, locks):
    m, k, n = schedules.PROGRAMS[family][variant]
    counts = schedules.counts(family, m, k, n)

    @runtime_sequence(np.ndarray[(m * k,), dtype], np.ndarray[(k * n,), dtype],
                      np.ndarray[(m * n,), dtype])
    def sequence(a, b, c):
        for row in range(4):
            for col in range(8):
                for i, count in enumerate(counts):
                    params[col][row][0][i] = count
            for col in range(8):
                set_lock_value(locks[col][row], 1)
        schedules.transfers(Shim(family), family, m, k, n)
