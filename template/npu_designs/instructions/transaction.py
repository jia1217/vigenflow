"""Write the matrix instruction files from their schedules, without a compiler.

build.py --check compares them with the release. The arrays send the same schedules
through MLIR-AIE (shim.py).
"""
import struct

from instructions import packets, schedules


class Transaction:
    """NPU2 v0.1 operations. DMA lengths and strides use words, relocations use bytes."""

    def __init__(self, family):
        self.data = bytearray()
        self.count = 0
        self.numeric_gemv = family == 'mv_num'
        self.inline_offsets = family in ('block_gemm', 't5_bias')
        self.write_through = family == 'output_projection'

    def op(self, *words):
        self.data.extend(struct.pack(f'<{len(words)}I', *words))
        self.count += 1

    def write(self, addr, value):
        self.op(0, 0, addr, 0, value, 24)

    def dma(self, col, bd, arg, offset, length, *, width=0, height=0,
            row_stride=1, plane_stride=1, repeat=1, step=1, packet=None, channel=None):
        base = col << 25
        addr = base + 0x1D000 + bd * 32
        if not (0 <= bd < 16 and 0 <= col < 8 and arg in (0, 1, 2)
                and 1 <= repeat <= 256 and 0 < length and offset % 4 == 0
                and 0 <= width < 1024 and 0 <= height < 1024
                and all(1 <= s <= 1 << 20 for s in (row_stride, plane_stride, step))):
            raise ValueError('Invalid shim DMA descriptor')
        # Write the eight-word descriptor and its buffer relocation.
        flags = 0 if packet is None else 0x40000000 | (packet << 19)
        self.op(1, 0, addr, 48, length, offset if self.inline_offsets else 0, flags,
                width << 20, 0xC0000000 | (height << 20) | (row_stride - 1),
                (0 if self.numeric_gemv else 0x02000000) | (plane_stride - 1),
                ((repeat - 1) << 20 | (step - 1)) if step != 1 else 0, 0x02000000)
        self.op(129, 48, 0, 0, 0, 0, addr + 4, 0, arg, 0, offset, 0)
        # Queue S2MM with a completion token for C. A and B use MM2S.
        if arg == 2:
            self.op(3, 0, base + 0x1D200, 0, 0xF00, 0xF00 if self.numeric_gemv else 0x1F00, 28)
            queue = 0x1D204
        else:
            queue = 0x1D214 + 8 * (arg if channel is None else channel)
        self.write(base + queue, (int(arg == 2) << 31) | ((repeat - 1) << 16) | bd)
        if self.write_through:
            self.op(3, 0, addr + 20, 0, 0xE000000, 0xF000000, 28)

    def wait(self, columns=8):
        for col in range(columns):
            self.op(128, 16, col << 16, 0x10100)

    def binary(self):
        return struct.pack('<4I', 0x06040100, 0x108, self.count, len(self.data) + 16) + self.data


def generate(design, name):
    """Instruction bytes for one shape of a design, or None if only the compiler writes them."""
    design = schedules.FAMILIES.get(design, design)
    tx = Transaction(design)
    if design in packets.PROGRAMS:
        packets.emit(tx, design, name)
    elif design in schedules.PROGRAMS:
        schedules.emit(tx, design, name)
    else:
        return None
    return tx.binary()
