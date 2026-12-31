"""Attention array: softmax(Q K^T / sqrt(128)) V on 32 cores.

All 32 cores work on the same head. Each one takes 48 queries, so one query group is
32 x 48 = 1536 queries of one head. The keys and values of that head are broadcast to every core,
64 tokens at a time. A core cannot hold a whole row of scores, so it computes the softmax online:
it keeps the row maximum m, the sum of exponentials l and the unnormalized result y, and rescales
l and y whenever m grows.

The instruction file is a template with two query groups. The host
(runtime/instructions/runtime_attention.hpp) repeats them for the real number of queries and heads,
and replaces the three markers below. It checks the layout, so change both files together.
"""
import numpy as np
from ml_dtypes import bfloat16
from aie.dialects.aie import *
from aie.dialects.aiex import *
from aie.extras.context import mlir_mod_ctx
from aie.extras.dialects import arith
from aie.helpers.dialects.scf import _for as range_

COLS, ROWS = 8, 4
HEADS = 32        # heads in the template's buffers. The host sets the real number
CHANNELS = 128    # of one head
QUERIES = 48      # of one core
KEYS = 64         # tokens in one K or V block
KV_SLOTS = 4      # K/V pairs buffered in the memory tile. Two were slower, more did not help

BFP_ROW = CHANNELS // 8 * 9           # bytes of one BFP16 row: eight values take nine bytes
Q_BLOCK = QUERIES * CHANNELS // 8     # in BFP16 blocks of eight values
KV_BLOCK = KEYS * CHANNELS // 8       # in BFP16 blocks of eight values
O_BLOCK = QUERIES * CHANNELS          # in BF16 values

# Placeholders for the core parameters: K/V iterations, valid keys, query groups.
MARKERS = (0x4F514954, 0x4F514B45, 0x4F514752)

ACQUIRE, RELEASE = LockAction.AcquireGreaterEqual, LockAction.Release
S2MM, MM2S = DMAChannelDir.S2MM, DMAChannelDir.MM2S


def array_of(count, dtype):
    return np.ndarray[(count,), np.dtype[dtype]]


Q_TY = array_of(Q_BLOCK, v8bfp16ebs8)
KV_TY = array_of(KV_BLOCK, v8bfp16ebs8)
SCORES_TY = array_of(QUERIES * KEYS, bfloat16)
SUMS_TY = array_of(QUERIES * 8, bfloat16)
Y_TY = array_of(O_BLOCK, bfloat16)
ROW_F32_TY = array_of(QUERIES, np.float32)    # one value per query
ROW_BF16_TY = array_of(QUERIES, bfloat16)
O_SLICE_TY = array_of(8 * CHANNELS, bfloat16)  # eight finished rows
CONFIG_TY = array_of(3, np.int32)


def ring(block, name, after, direction, channel, buffers, acquire, release, **bd):
    """One DMA channel that goes through its buffers in turn, forever. `after` is the next channel's block."""
    dma_start(direction, channel, dest=block[name, 0], chain=block[after])
    for n, data in enumerate(buffers):
        with block[name, n]:
            use_lock(acquire, ACQUIRE, value=1)
            dma_bd(data, **bd)
            use_lock(release, RELEASE, value=1)
            next_bd(block[name, (n + 1) % len(buffers)])


def dma_channels(block, channels):
    """Start several rings. Each channel is (direction, channel, buffers, acquire, release, bd settings)."""
    for i, (direction, channel, buffers, acquire, release, bd) in enumerate(channels):
        with block[i]:
            ring(block, f'channel {i}', i + 1, direction, channel, buffers, acquire, release, **bd)
    with block[len(channels)]:
        EndOp()


def memory_tile(col, tile_):
    """Splits Q into four core blocks and joins four core outputs. Column 0 also buffers K and V."""
    def locks(first_id, names):
        return [lock(tile_, lock_id=first_id + i, init=2 if i == 0 else 0, sym_name=name)
                for i, name in enumerate(names)]

    def buffers(prefix, dtype, count, suffix=''):
        return [buffer(tile=tile_, datatype=dtype, name=f'{prefix}_{n}{suffix}') for n in range(count)]

    four_q, four_o = array_of(Q_BLOCK * ROWS, v8bfp16ebs8), array_of(O_BLOCK * ROWS, bfloat16)
    if col == 0:
        q_locks = locks(0, ['MTq_prod_lock', 'MTq_con_lock', 'MTq_con_lock_2', 'MTq_con_lock_3', 'MTq_con_lock_4'])
        q = buffers('MTq', four_q, 2)
        kv_free = lock(tile_, lock_id=5, init=KV_SLOTS, sym_name='MTk_prod_lock')
        kv_full = lock(tile_, lock_id=6, init=0, sym_name='MTk_con_lock')
        kv = buffers('MTk', array_of(KV_BLOCK * 2, v8bfp16ebs8), KV_SLOTS)
        o_locks = locks(7, ['MTy_prod_lock', 'MTy_prod_lock_2', 'MTy_prod_lock_3', 'MTy_prod_lock_4', 'MTy_con_lock'])
        o = buffers('MTy', four_o, 2)
    else:
        i = col - 1
        q_locks = locks(0, [f'MTq_prod_lock_1_1_{i}', *(f'MTq_con_lock_{n}_1_{i}' for n in range(2, 6))])
        q = buffers('MT1q', four_q, 2, f'_{i}')
        o_locks = locks(7, [*(f'MTy_prod_lock_{n}_1_{i}' for n in range(1, 4)),
                            *(f'MTy_con_lock_{n}_1_{i}' for n in range(4, 6))])
        o = buffers('MT1y', four_o, 2, f'_{i}')

    def define_dma():
        # The locks of Q and of the output form a chain: a buffer passes through all four rows
        # before it is free again.
        channels = [(S2MM, 0, q, q_locks[0], q_locks[1], dict(offset=0, transfer_len=Q_BLOCK * ROWS))]
        for row in range(ROWS):
            channels.append((MM2S, row, q, q_locks[row + 1], q_locks[(row + 2) % 5],
                             dict(offset=Q_BLOCK * row, transfer_len=Q_BLOCK)))
        if col == 0:
            pair = dict(offset=0, transfer_len=KV_BLOCK * 2)
            channels.append((S2MM, 1, kv, kv_free, kv_full, pair))
            channels.append((MM2S, 4, kv, kv_full, kv_free, pair))
        for row in range(ROWS):  # the cores send 8 x 8 tiles, the host reads rows
            channels.append((S2MM, 2 + row, o, o_locks[row], o_locks[row + 1],
                             dict(offset=O_BLOCK * row, transfer_len=O_BLOCK,
                                  sizes=[QUERIES // 8, CHANNELS // 8, 8, 8],
                                  strides=[8 * CHANNELS, 8, CHANNELS, 1])))
        channels.append((MM2S, 5, o, o_locks[4], o_locks[0], dict(offset=0, transfer_len=O_BLOCK * ROWS)))
        memtile_dma(tile_)(lambda block: dma_channels(block, channels))
    return define_dma


class CoreTile:
    """Buffers and locks of one core."""

    def __init__(self, col, row, tile_):
        def make_lock(name, lock_id, init, suffix=f'_{row}_{col}'):
            return lock(tile_, lock_id=lock_id, init=init, sym_name=name + suffix)

        def make_buffer(name, dtype, **options):
            return buffer(tile=tile_, datatype=dtype, name=f'{name}_{row}_{col}', **options)

        self.tile = tile_
        self.q_free, self.q_full = make_lock('inA_CT_prod_lock', 0, 1), make_lock('inA_CT_con_lock', 1, 0)
        self.q = make_buffer('inA_mt_to_ct_0', Q_TY)
        self.kv_free, self.kv_full = make_lock('inB_CT_prod_lock', 4, 2), make_lock('inB_CT_con_lock', 5, 0)
        self.k, self.v = make_buffer('inB_mt_to_ct_0', KV_TY), make_buffer('inB_mt_to_ct_1', KV_TY)
        self.o_free, self.o_full = make_lock('outC_CT_prod_lock', 8, 1), make_lock('outC_CT_con_lock', 9, 0)
        self.o = make_buffer('in_C_ct_to_mt_0', O_SLICE_TY)

        # Written by the host: K/V iterations, valid keys, query groups. The lock starts the core.
        self.config = buffer(tile=tile_, datatype=CONFIG_TY, name=f'rtp0_config{row}_{col}', use_write_rtp=True)
        self.config_ready = lock(tile_, lock_id=2, init=0, sym_name=f'rtp0{row}_{col}_lock')

        # State of the online softmax. m and l alternate between two buffers.
        self.m = [make_buffer('m_left_ct_to_mt_0', ROW_BF16_TY, initial_value=np.array([-1e10], dtype=bfloat16)),
                  make_buffer('m_new_ct_to_mt_0', ROW_BF16_TY)]
        self.rescale_f32 = make_buffer('correction_ct_to_mt_0', ROW_F32_TY)    # exp(old m - new m)
        self.rescale_bf16 = make_buffer('correction_ct_to_mt_1', ROW_BF16_TY)
        self.scores = make_buffer('f_ct_to_mt_0', SCORES_TY)
        self.sums = make_buffer('f_all_ct_to_mt_0', SUMS_TY)
        self.exps = make_buffer('reshape_f_ct_to_mt_0', SCORES_TY)             # exp(scores - m)
        self.l = [make_buffer('l_ct_to_mt_0', ROW_F32_TY), make_buffer('l_new_ct_to_mt_0', ROW_F32_TY)]
        self.y = make_buffer('y_ct_to_mt_0', Y_TY)


def kernel_functions():
    """The functions of atten_bfp.cc."""
    signatures = {
        'matmul_bf16_bfp16_rescale_y': [SCORES_TY, KV_TY, Y_TY, ROW_BF16_TY],
        'initial_m': [ROW_BF16_TY],
        'mask_scores': [SCORES_TY, T.i32(), T.i32()],
        'matmul_bfp16_bfp16_b_col_maj': [Q_TY, KV_TY, SCORES_TY],
        'reduce_max_vector_bfloat16': [SCORES_TY, ROW_BF16_TY, SCORES_TY, ROW_F32_TY, ROW_BF16_TY],
        'reduce_add_matrix': [SCORES_TY, SUMS_TY],
        'update_l': [SUMS_TY, ROW_F32_TY, ROW_F32_TY, ROW_BF16_TY, ROW_F32_TY],
        'div_o_m': [Y_TY, ROW_F32_TY, O_SLICE_TY, T.i32()],
    }
    return {name: external_func(name, inputs=inputs, link_with='atten_bfp.o')
            for name, inputs in signatures.items()}


def core_program(c, kernel):
    """DMA channels and main loop of one core."""
    @mem(c.tile)
    def dma(block):
        dma_channels(block, [
            (S2MM, 0, [c.q], c.q_free, c.q_full, dict(offset=0, transfer_len=Q_BLOCK)),
            (S2MM, 1, [c.k, c.v], c.kv_free, c.kv_full, dict(offset=0, transfer_len=KV_BLOCK)),
            (MM2S, 0, [c.o], c.o_full, c.o_free, {})])

    def attend(block_index, valid_keys, m, new_m, l, new_l):
        """Add 64 keys and values to the running softmax."""
        use_lock(c.kv_full, ACQUIRE, value=1)
        kernel['matmul_bfp16_bfp16_b_col_maj'](c.q, c.k, c.scores)
        use_lock(c.kv_free, RELEASE, value=1)
        kernel['mask_scores'](c.scores, block_index(), valid_keys)
        kernel['reduce_max_vector_bfloat16'](c.scores, m, c.exps, c.rescale_f32, new_m)
        kernel['reduce_add_matrix'](c.exps, c.sums)
        kernel['update_l'](c.sums, l, c.rescale_f32, c.rescale_bf16, new_l)
        use_lock(c.kv_full, ACQUIRE, value=1)
        kernel['matmul_bf16_bfp16_rescale_y'](c.exps, c.v, c.y, c.rescale_bf16)
        use_lock(c.kv_free, RELEASE, value=1)

    @core(c.tile, stack_size=1024 * 8)
    def body():
        i32 = IntegerType.get_signless(32)
        use_lock(c.config_ready, ACQUIRE, value=1)
        iterations, valid_keys = c.config[0], c.config[1]
        for _ in range_(c.config[2]):  # query groups
            use_lock(c.q_full, ACQUIRE, value=1)
            kernel['initial_m'](c.m[0])  # a very low m also clears l and y in the first rescale
            for i in range_(iterations):  # 128 keys each, so the state ends in the first buffers again
                first = arith.index_cast(i, to=i32) * 2
                attend(lambda: first, valid_keys, c.m[0], c.m[1], c.l[0], c.l[1])
                attend(lambda: first + 1, valid_keys, c.m[1], c.m[0], c.l[1], c.l[0])
            for i in range_(QUERIES // 8):  # output y / l, eight rows at a time
                rows = arith.index_cast(i, to=i32)
                use_lock(c.o_free, ACQUIRE, value=1)
                kernel['div_o_m'](c.y, c.l[0], c.o, rows)
                use_lock(c.o_full, RELEASE, value=1)
            use_lock(c.q_free, RELEASE, value=1)


def attention():
    kernel = kernel_functions()

    # Row 0 connects to the host memory, row 1 holds the memory tiles, rows 2 to 5 the cores.
    shim, memory = zip(*[(tile(col, 0), tile(col, 1)) for col in range(COLS)])
    shim_dma_allocation('K_MT_SHM', shim[0], MM2S, 1)
    for col in range(COLS):
        shim_dma_allocation(f'QV_MT_SHM_{col}', shim[col], MM2S, 0)
        shim_dma_allocation(f'O_MT_SHM_{col}', shim[col], S2MM, 0)
    core_tiles = [[tile(col, 2 + row) for row in range(ROWS)] for col in range(COLS)]

    memory_tile_dmas = [memory_tile(col, memory[col]) for col in range(COLS)]
    cores = [[CoreTile(col, row, core_tiles[col][row]) for row in range(ROWS)] for col in range(COLS)]

    def connect(source, source_channel, target, target_channel):
        flow(source, WireBundle.DMA, source_channel, target, WireBundle.DMA, target_channel)

    grid = [(col, row) for col in range(COLS) for row in range(ROWS)]
    for col in range(COLS):
        connect(shim[col], 0, memory[col], 0)                       # Q, 192 queries per column
        if col == 0:
            connect(shim[0], 1, memory[0], 1)                       # K and V
    for col, row in grid:
        connect(memory[col], row, core_tiles[col][row], 0)          # Q, 48 queries per core
    for col, row in grid:
        connect(memory[0], 4, core_tiles[col][row], 1)              # K and V, broadcast to all cores
    for col, row in grid:
        connect(core_tiles[col][row], 0, memory[col], 2 + row)      # output of one core
    for col in range(COLS):
        connect(memory[col], 5, shim[col], 0)                       # output of one column

    for define_dma in memory_tile_dmas:
        define_dma()
    for col, row in grid:
        core_program(cores[col][row], kernel)

    # Host buffers. Q and the output are [query][head][channel]. K and V are [head], then blocks of
    # 64 tokens in the order K, V, K, V.
    group_queries = COLS * ROWS * QUERIES
    kv_bytes = KV_BLOCK * 9

    @runtime_sequence(array_of(group_queries * HEADS * BFP_ROW, np.uint8),
                      array_of(HEADS * 4 * kv_bytes, np.uint8),
                      array_of(group_queries * HEADS * CHANNELS, bfloat16))
    def sequence(q, kv, output):
        for row in range(ROWS):
            for col in range(COLS):
                for word, marker in enumerate(MARKERS):
                    cores[col][row].config[word] = marker
                set_lock_value(cores[col][row].config_ready, 1)

        def start_group(head):
            """Move 1536 queries of one head, with 128 keys and values."""
            kv_task = shim_dma_single_bd_task(
                alloc='K_MT_SHM', mem=kv, offset=head * 4 * kv_bytes,
                sizes=[1, 4, KEYS, BFP_ROW], strides=[4 * kv_bytes, kv_bytes, BFP_ROW, 1])
            q_tasks, output_tasks = [], []
            queries = ROWS * QUERIES
            for col in range(COLS):
                first_row = col * queries * HEADS + head  # in rows of one head
                q_tasks.append(shim_dma_single_bd_task(
                    alloc=f'QV_MT_SHM_{col}', mem=q, offset=first_row * BFP_ROW,
                    sizes=[1, 1, queries, BFP_ROW], strides=[0, 0, HEADS * BFP_ROW, 1]))
                output_tasks.append(shim_dma_single_bd_task(
                    alloc=f'O_MT_SHM_{col}', mem=output, offset=first_row * CHANNELS,
                    sizes=[1, 1, queries, CHANNELS], strides=[0, 0, HEADS * CHANNELS, 1], issue_token=True))
            dma_start_task(kv_task, *q_tasks, *output_tasks)
            return [kv_task, *q_tasks], output_tasks

        # Two groups are always in flight, so the cores do not wait for the host.
        for input_tasks, output_tasks in [start_group(0), start_group(1)]:
            dma_await_task(*output_tasks)
            dma_free_task(*input_tasks, *output_tasks)


if __name__ == '__main__':
    with mlir_mod_ctx() as ctx:
        device(AIEDevice.npu2)(attention)
        print(ctx.module)
