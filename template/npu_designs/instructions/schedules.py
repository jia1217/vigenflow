"""How the host moves A, B and C for the matrix designs, one DMA transfer at a time.

The shapes are padded M, K, N as seen by the device. These generate host
instructions only. No weights, compiled programs or transaction templates are read.
"""
import re

PROGRAMS = {
    'input_projection': {'img_input': (4096, 64, 3072), 't5_input': (256, 4096, 3072)},
    # FLUX.2 klein: timestep, modulation, text and image inputs. Then Z-Image: timestep, modulation, caption
    # and image inputs, and the final projection to the velocity.
    'projection': {f'proj_M{m}_K{k}_N{n}': (m, k, n) for m, k, n in (
        (256, 256, 3072), (256, 3072, 3072), (256, 3072, 6144), (256, 3072, 9216), (256, 3072, 18432),
        (512, 7680, 3072), (4096, 128, 3072),
        (256, 256, 1024), (256, 1024, 512), (256, 256, 15360), (256, 256, 4096),
        (512, 2560, 4096), (4096, 64, 4096), (4096, 3840, 512))},
    'output_projection': {'final_fc_new': (4096, 3072, 512)},
    'block_gemm': {},
    't5_bias': {},
}
# Design -> family, for a design that uses another one's array for its own shapes.
FAMILIES = {'z_image_projection': 'projection'}


def core(col, row):
    return (col << 25) | ((row + 2) << 20)


def biased(tx, family, name):
    """Column-first RTPs. The runtime substitutes packed bias pairs and activation mode."""
    match = re.fullmatch(r'mm_bias(?:_m128r2)?_M(\d+)_K(\d+)_N(\d+)', name)
    if not match:
        raise ValueError(f'Unexpected bias instruction name: {name}')
    m, k, n = map(int, match.groups())
    rows = 2 if family == 't5_bias' else 4
    block = rows * 128
    if not (0 < m <= 4608 and m % block == 0 and 0 < k <= 15360 and k % 128 == 0
            and 0 < n <= 12288 and n % 1024 == 0):
        raise ValueError(f'Unsupported bias shape: {name}')
    for col in range(8):
        for row in range(rows):
            tile = core(col, row)
            for i, value in enumerate((k // 128, n // 1024, m // block, 0 if rows == 2 else 0x7AC00000)):
                tx.write(tile + 0xF600 + 4 * i, value)
            for pair in range(n // 16):
                tx.write(tile + 0xD800 + 4 * pair, 0x7A500000 | (col << 16) | pair)
            tx.write(tile + 0x1F060, 1)

    # BFP16 stores each block of eight values in nine bytes.
    a_bytes = 128 * k // 8 * 9
    b_bytes = k * n // 8 // 8 * 9
    for group in range(m // block):
        for col in range(8):
            bd = (group % 2) * (3 if col < rows else 2)
            if col < rows:
                tx.dma(col, bd, 0, (group * rows + col) * a_bytes, a_bytes // 4, repeat=n // 1024)
                bd += 1
            tx.dma(col, bd, 1, col * b_bytes, b_bytes // 4)
            tx.dma(col, bd + 1, 2, (group * block * n + col * 128) * 2, block * n // 16,
                   width=64, height=block, row_stride=n // 2, plane_stride=512)
        if group:
            tx.wait()
    tx.wait()


def setup(tx, family, counts):
    base = {'input_projection': 0xB000, 'projection': 0xB000, 'output_projection': 0xD500}[family]
    for row in range(4):
        for col in range(8):
            for i, count in enumerate(counts):
                tx.write(core(col, row) + base + 4 * i, count)
        for col in range(8):
            tx.write(core(col, row) + 0x1F060, 1)


def emit(tx, family, name):
    if family in ('block_gemm', 't5_bias'):
        return biased(tx, family, name)
    m, k, n = PROGRAMS[family][name]
    tm, tk, tn = tile_sizes(family)
    setup(tx, family, counts(family, m, k, n))
    transfers(tx, family, m, k, n)


def counts(family, m, k, n):
    """Runtime parameters of a core: pairs of K tiles, then N groups and M blocks if it reads them."""
    tm, tk, tn = tile_sizes(family)
    pairs = k // (2 * tk)
    return (pairs, n // (tn * 8), m // (tm * 4)) if family == 'projection' else (pairs,)


def tile_sizes(family):
    return (64, 32, 64) if family in ('input_projection', 'projection') else (128, 64, 64)


def transfers(tx, family, m, k, n):
    # A grid of 4 rows and 8 columns. Each core consumes two K tiles per iteration.
    small = family in ('input_projection', 'projection')
    tm, tk, tn = tile_sizes(family)
    rows, cols = tm * 4, tn * 8
    groups = n // cols
    # Replay A and step B across N from a single descriptor.
    slots = m // rows
    alternating = not small and slots % 2 == 0
    repeat = groups
    for slot in range(slots):
        m0 = slot * rows
        for col in range(8):
            bd = 5 * (slot % 2) if alternating else 0
            if col < 4:
                width = 16 if small else 256
                tx.dma(col, bd, 0, (m0 + col * tm) * k * 2, tm * k // 2,
                       width=width, height=tm, row_stride=k // 2,
                       plane_stride=width if k > width * 2 else 1, repeat=repeat)
                bd += 1
            else:
                bd += 3
            off = col * tn
            step = cols // 2 if repeat > 1 else 1
            tx.dma(col, bd, 1, off * 2, k * tn // 2, width=tn // 2, height=tk,
                   row_stride=n // 2, plane_stride=tk * n // 2, repeat=repeat, step=step)
            tx.dma(col, bd + 1, 2, (m0 * n + off) * 2, rows * tn // 2, width=tn // 2,
                   height=tm, row_stride=n // 2, plane_stride=tm * n // 2,
                   repeat=repeat, step=step)
        if not alternating or slot != 1:
            tx.wait()
    if alternating:
        tx.wait()
