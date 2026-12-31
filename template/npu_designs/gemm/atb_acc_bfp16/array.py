"""BFP16 GEMM with asymmetric tile buffering (ATB): C = A x B on 8 columns x 4 rows of cores.

    python3 array.py resident_M4608_K3072_N18432 > design.mlir
    python3 array.py streamed_M4608_K12288_N3072 > design.mlir

One core computes a 192 x 128 x 96 tile. It keeps the whole 192-row C tile but receives A
in chunks of 32 rows. C stays in BFP16 while it accumulates.

One pass computes a block: 768 rows (4 cores x 192) by 768 columns (8 cores x 96). A group
is one set of 768 columns. The loop order is group, then rows, so every row block of a group
needs the same B. The two modes differ in where that B comes from:

resident  Each memory tile keeps most of its B column and sends it again for every row
          block: 20 of the 24 K tiles in columns 0-3, and 22 in columns 4-7, which hold no A.
          The other K tiles come from DDR for every block. The program is built for K = 3072.
streamed  All of B comes from DDR for every block. One program runs any K.

M and N only change the runtime sequence. Limits: M and N are multiples of 768, and M is at
most 256 blocks. resident needs K = 3072 and at least two blocks of M. streamed needs K to be
a multiple of 512.

How resident reuses B. Each resident buffer is split into chunks. A chunk has two locks:
ready (R) and may be refilled (G).
    fill         takes G, gives R
    replay       takes R, gives R
    last replay  takes R, gives G
So a fill cannot start before the last replay has read the chunk, and the next group can
start reading a chunk as soon as it is filled. The runtime sequence queues these transfers.
Each run ends by queuing the first fill and the first replay of the next run.
"""
import re
import sys

import numpy as np
from ml_dtypes import bfloat16

from aie.dialects.aie import *
from aie.dialects.aiex import *
from aie.extras.context import mlir_mod_ctx
from aie.extras.dialects import arith
from aie.helpers.dialects.scf import _for as range_

COLS, ROWS = 8, 4
TILE_M, TILE_K, TILE_N = 192, 128, 96     # must match DIM_M, DIM_K, DIM_N of the kernel
A_ROWS = 32                               # rows of A in one chunk
A_STAGE_K = 256                           # K span of one A buffer in a memory tile
BLOCK_M = ROWS * TILE_M
BLOCK_N = COLS * TILE_N

# Sizes in BFP16 blocks of eight values.
A_CHUNK = A_ROWS * TILE_K // 8
A_SLAB_STAGE = TILE_M * A_STAGE_K // 8
B_TILE = TILE_K * TILE_N // 8
C_TILE = TILE_M * TILE_N // 8
C_WORDS = TILE_M * TILE_N * 9 // 16       # the same C tile counted in BF16 words

# resident mode
RESIDENT_K = 3072
RESIDENT_CHUNKS = 4
# streamed mode
STREAM_STAGE_TILES = 4                    # B tiles in one of the two buffers of a memory tile


def shape(variant):
    match = re.fullmatch(r'(resident|streamed)_M(\d+)_K(\d+)_N(\d+)', variant)
    if not match:
        raise ValueError(f'Expected resident_M<rows>_K<inner>_N<columns> or streamed_..., got {variant}')
    resident = match[1] == 'resident'
    M, K, N = map(int, match.groups()[1:])
    if M <= 0 or M % BLOCK_M or M > 256 * BLOCK_M:
        raise ValueError(f'M must be a multiple of {BLOCK_M}, at most {256 * BLOCK_M}')
    if N <= 0 or N % BLOCK_N:
        raise ValueError(f'N must be a multiple of {BLOCK_N}')
    if resident and (K != RESIDENT_K or M < 2 * BLOCK_M):
        raise ValueError(f'resident needs K = {RESIDENT_K} and M of at least {2 * BLOCK_M}')
    if not resident and (K <= 0 or K % (TILE_K * STREAM_STAGE_TILES)):
        raise ValueError(f'streamed needs K to be a multiple of {TILE_K * STREAM_STAGE_TILES}')
    return resident, M, K, N


def resident_tiles(col):
    """B tiles that stay in the memory tile of this column."""
    return 22 if col >= ROWS else 20


def streamed_stages(col):
    """B tiles that come from DDR for every block, one per stage. Must be even: the two
    buffers alternate by stage and share their locks."""
    return RESIDENT_K // TILE_K - resident_tiles(col)


def chunk_tiles(col):
    """Resident B tiles of each chunk."""
    each, extra = divmod(resident_tiles(col), RESIDENT_CHUNKS)
    return [each + (chunk < extra) for chunk in range(RESIDENT_CHUNKS)]


# Fixed buffer descriptors of the resident mode, on the odd channels (24-47). The runtime
# sequence starts them by number.
MAX_STAGES = max(streamed_stages(col) for col in range(COLS))
BD_FILL = 24                                  # DDR -> resident chunks
BD_STREAM_IN = BD_FILL + RESIDENT_CHUNKS      # DDR -> stream buffers
BD_REPLAY = BD_STREAM_IN + MAX_STAGES         # resident chunks -> cores
BD_STREAM_OUT = BD_REPLAY + RESIDENT_CHUNKS   # stream buffers -> cores
BD_LAST_REPLAY = BD_STREAM_OUT + MAX_STAGES   # resident chunks -> cores, then allow a refill


def make_array(variant):
    resident, M_size, K_size, N_size = shape(variant)
    K_tiles = K_size // TILE_K
    blocks = M_size // BLOCK_M
    groups = N_size // BLOCK_N

    bf16 = np.dtype[bfloat16]
    bfp16 = np.dtype[v8bfp16ebs8]

    @device(AIEDevice.npu2)
    def device_body():
        A_ty = np.ndarray[(A_CHUNK,), bfp16]
        B_ty = np.ndarray[(B_TILE,), bfp16]
        C_ty = np.ndarray[(C_WORDS,), bf16]
        MT_A_ty = np.ndarray[(A_SLAB_STAGE,), bfp16]
        MT_C_ty = np.ndarray[(C_TILE * ROWS,), bfp16]
        rtp_ty = np.ndarray[(32,), np.dtype[np.int32]]

        matmul = external_func('matmul_bf16_f32', inputs=[A_ty, B_ty, C_ty, T.i32()], link_with='mm_bfp.o')
        zero = external_func('zero_m_float', inputs=[C_ty], link_with='mm_bfp.o')

        tiles = [[tile(col, row) for col in range(COLS)] for row in range(6)]
        shim_tiles, mem_tiles, core_tiles = tiles[0], tiles[1], tiles[2:]

        for row in range(ROWS):
            shim_dma_allocation(f'A{row}_SHM_CT', shim_tiles[row], DMAChannelDir.MM2S, 0)
        for col in range(COLS):
            shim_dma_allocation(f'B{col}_SHM_CT', shim_tiles[col], DMAChannelDir.MM2S, 1)
            shim_dma_allocation(f'C{col}_CT_SHM', shim_tiles[col], DMAChannelDir.S2MM, 0)

        # ---- Memory tiles: locks and buffers ----
        # Columns 0-3 also hold A, one core row each.
        MTA_prod_lock, MTA_con_lock, MTA_buffers = [], [], []
        for row in range(ROWS):
            mt = mem_tiles[row]
            MTA_prod_lock.append(lock(mt, lock_id=9, init=2, sym_name=f'MTA_prod_{row}_lock'))
            MTA_con_lock.append(lock(mt, lock_id=10, init=0, sym_name=f'MTA_con_{row}_lock'))
            MTA_buffers.append([buffer(tile=mt, datatype=MT_A_ty, name=f'MTA_{row}_{i}') for i in range(2)])

        ready_locks, refill_locks, never_lock, Bres_buffer = {}, {}, {}, {}   # resident mode only
        Bs_free_lock, Bs_ready_lock, Bs_buffers, Bs_size = [], [], [], []
        MTC_prod_lock, MTC_con_lock, MTC_buffer = [], [], []
        for col in range(COLS):
            mt = mem_tiles[col]
            if resident:
                ready_locks[col] = [lock(mt, lock_id=0, init=0, sym_name=f'Bres_ready_{col}_0_lock')]
                refill_locks[col] = [lock(mt, lock_id=3, init=1, sym_name=f'Bres_fill_gate_{col}_0_lock')]
                ready_locks[col] += [lock(mt, lock_id=30 + j, init=0, sym_name=f'Bres_ready_{col}_c{j}_lock')
                                     for j in range(1, RESIDENT_CHUNKS)]
                refill_locks[col] += [lock(mt, lock_id=40 + j, init=1, sym_name=f'Bres_fill_gate_{col}_c{j}_lock')
                                      for j in range(1, RESIDENT_CHUNKS)]
            Bs_free_lock.append(lock(mt, lock_id=1, init=2, sym_name=f'Bs_free_{col}_lock'))
            if resident:
                never_lock[col] = lock(mt, lock_id=6, init=0, sym_name=f'never_{col}_lock')
            Bs_ready_lock.append(lock(mt, lock_id=2, init=0, sym_name=f'Bs_ready_{col}_lock'))
            if resident:
                Bres_buffer[col] = buffer(tile=mt, name=f'Bres_{col}_0',
                                          datatype=np.ndarray[(resident_tiles(col) * B_TILE,), bfp16])
            Bs_size.append(B_TILE if resident else STREAM_STAGE_TILES * B_TILE)
            Bs_buffers.append([buffer(tile=mt, datatype=np.ndarray[(Bs_size[col],), bfp16], name=f'Bs_{col}_{i}')
                               for i in range(2)])
            MTC_prod_lock.append([lock(mt, lock_id=lock_id, init=1, sym_name=f'MTC0_prod_{col}_{row}_lock')
                                  for row, lock_id in enumerate((18, 19, 21, 22))])
            MTC_con_lock.append([lock(mt, lock_id=23 + row, init=0, sym_name=f'MTC0_con_{col}_{row}_lock')
                                 for row in range(ROWS)])
            MTC_buffer.append(buffer(tile=mt, datatype=MT_C_ty, name=f'MTC0_{col}_0'))

        # ---- Cores: locks and buffers ----
        inA_prod, inA_con, inA_buf = {}, {}, {}
        inB_prod, inB_con, inB_buf = {}, {}, {}
        outC_prod, outC_con, outC_buf = {}, {}, {}
        rtp_buf, rtp_lock = {}, {}
        for col in range(COLS):
            for row in range(ROWS):
                ct = core_tiles[row][col]
                inA_prod[col, row] = lock(ct, lock_id=0, init=2, sym_name=f'inA0_CT0_{row}_{col}_prod_lock')
                inA_con[col, row] = lock(ct, lock_id=1, init=0, sym_name=f'inA0_CT0_{row}_{col}_con_lock')
                inA_buf[col, row] = [buffer(tile=ct, datatype=A_ty, name=f'inA0_mt_to_ct0_{row}_{col}_{i}')
                                     for i in range(2)]
                inB_prod[col, row] = lock(ct, lock_id=2, init=2, sym_name=f'inB0_CT0_{row}_{col}_prod_lock')
                inB_con[col, row] = lock(ct, lock_id=3, init=0, sym_name=f'inB0_CT0_{row}_{col}_con_lock')
                inB_buf[col, row] = [buffer(tile=ct, datatype=B_ty, name=f'inB0_mt_to_ct0_{row}_{col}_{i}')
                                     for i in range(2)]
                outC_prod[col, row] = lock(ct, lock_id=4, init=1, sym_name=f'outC0_CT0_{row}_{col}_prod_lock')
                outC_con[col, row] = lock(ct, lock_id=5, init=0, sym_name=f'outC0_CT0_{row}_{col}_con_lock')
                outC_buf[col, row] = buffer(tile=ct, datatype=C_ty, name=f'outC0_ct0_to_mt_{row}_{col}_0')
                rtp_buf[col, row] = buffer(tile=ct, datatype=rtp_ty, initial_value=np.array([1], dtype=np.int32),
                                           name=f'rtp0_config{row}_{col}', use_write_rtp=True)
                rtp_lock[col, row] = lock(ct, lock_id=6, init=0, sym_name=f'rtp0{row}_{col}_lock')

        # ---- Flows ----
        # A: one memory tile per core row, broadcast to the eight columns.
        # B: one memory tile per column, broadcast to its four cores. C: back through the same tile.
        for row in range(ROWS):
            flow(shim_tiles[row], WireBundle.DMA, 0, mem_tiles[row], WireBundle.DMA, 0)
            for col in range(COLS):
                flow(mem_tiles[row], WireBundle.DMA, 0, core_tiles[row][col], WireBundle.DMA, 0)
        for col in range(COLS):
            flow(shim_tiles[col], WireBundle.DMA, 1, mem_tiles[col], WireBundle.DMA, 1)
            for row in range(ROWS):
                flow(mem_tiles[col], WireBundle.DMA, 1, core_tiles[row][col], WireBundle.DMA, 1)
                flow(core_tiles[row][col], WireBundle.DMA, 0, mem_tiles[col], WireBundle.DMA, 2 + row)
            flow(mem_tiles[col], WireBundle.DMA, 2, shim_tiles[col], WireBundle.DMA, 0)

        # ---- Memory tiles: DMA programs ----
        def transfer(acquire, buf, release, size, offset=0, **bd):
            use_lock(acquire, LockAction.AcquireGreaterEqual, value=1)
            dma_bd(buf, offset=offset, transfer_len=size, **bd)
            use_lock(release, LockAction.Release, value=1)

        def ping_pong(block, first, acquire, buffers, release, size):
            """Two buffers in turn, forever, in blocks first and first + 1."""
            for i in range(2):
                with block[first + i]:
                    transfer(acquire, buffers[i], release, size)
                    next_bd(block[first + (i + 1) % 2])

        def program_a(block, row):
            """A in and out of the memory tile. Blocks 0-5, then block 6."""
            dma_start(DMAChannelDir.S2MM, 0, dest=block[1], chain=block[3])
            ping_pong(block, 1, MTA_prod_lock[row], MTA_buffers[row], MTA_con_lock[row], A_SLAB_STAGE)
            with block[3]:
                dma_start(DMAChannelDir.MM2S, 0, dest=block[4], chain=block[6])
            ping_pong(block, 4, MTA_con_lock[row], MTA_buffers[row], MTA_prod_lock[row], A_SLAB_STAGE)

        def program_c(block, col, base):
            """C: one input channel per core row, then all four to the shim. Blocks base to
            base + 12, then block base + 13."""
            for row in range(ROWS):
                start, bd = base + 2 * row, base + 2 * row + 1
                with block[start]:
                    dma_start(DMAChannelDir.S2MM, 2 + row, dest=block[bd], chain=block[bd + 1])
                with block[bd]:
                    transfer(MTC_prod_lock[col][row], MTC_buffer[col], MTC_con_lock[col][row], C_TILE, C_TILE * row)
                    next_bd(block[bd])
            with block[base + 8]:
                dma_start(DMAChannelDir.MM2S, 2, dest=block[base + 9], chain=block[base + 13])
            for row in range(ROWS):
                with block[base + 9 + row]:
                    transfer(MTC_con_lock[col][row], MTC_buffer[col], MTC_prod_lock[col][row], C_TILE, C_TILE * row)
                    next_bd(block[base + 9 + (row + 1) % ROWS])

        def start_b_in(block, col, chain):
            """Block 6 follows the A program. Columns 4-7 have no A and start here."""
            if col < ROWS:
                program_a(block, col)
                with block[6]:
                    dma_start(DMAChannelDir.S2MM, 1, dest=block[7], chain=block[chain])
            else:
                dma_start(DMAChannelDir.S2MM, 1, dest=block[7], chain=block[chain])

        def resident_chain(block, col, first, more, first_bd, acquire, release, then):
            """Move the resident chunks in order, then continue at block `then`. Chunk 0 is in
            block `first`, chunk j in block more + j."""
            offset, sizes = 0, chunk_tiles(col)
            for j, size in enumerate(sizes):
                with block[first if j == 0 else more + j]:
                    transfer(acquire[j], Bres_buffer[col], release[j], size * B_TILE, offset * B_TILE,
                             bd_id=first_bd + j)
                    next_bd(block[then if j + 1 == len(sizes) else more + j + 1])
                offset += size

        def stream_chain(block, col, first, first_bd, acquire, release):
            """Move the streamed B tiles of one row block, then stop."""
            stages = streamed_stages(col)
            for k in range(stages):
                with block[first + k]:
                    transfer(acquire, Bs_buffers[col][k % 2], release, B_TILE, bd_id=first_bd + k)
                    if k + 1 < stages:
                        next_bd(block[first + k + 1])
                    else:
                        EndOp()

        def streamed_program(block, col):
            start_b_in(block, col, chain=9)
            ping_pong(block, 7, Bs_free_lock[col], Bs_buffers[col], Bs_ready_lock[col], Bs_size[col])
            with block[9]:
                dma_start(DMAChannelDir.MM2S, 1, dest=block[10], chain=block[12])
            ping_pong(block, 10, Bs_ready_lock[col], Bs_buffers[col], Bs_free_lock[col], Bs_size[col])
            program_c(block, col, 12)
            with block[25]:
                EndOp()

        def resident_program(block, col):
            ready, refill = ready_locks[col], refill_locks[col]
            start_b_in(block, col, chain=15)
            # B in: fill the resident chunks, then the streamed tiles of the first row block.
            resident_chain(block, col, 7, 80, BD_FILL, refill, ready, then=9)
            stream_chain(block, col, 9, BD_STREAM_IN, Bs_free_lock[col], Bs_ready_lock[col])
            # B out: the resident chunks, then the streamed tiles.
            with block[15]:
                dma_start(DMAChannelDir.MM2S, 1, dest=block[16], chain=block[24])
            resident_chain(block, col, 16, 90, BD_REPLAY, ready, ready, then=18)
            stream_chain(block, col, 18, BD_STREAM_OUT, Bs_ready_lock[col], Bs_free_lock[col])
            program_c(block, col, 24)
            # Only the runtime sequence starts the last replay. The configuration skips
            # descriptors that no channel reaches, so link it to an unused channel, behind a
            # transfer that waits forever.
            with block[37]:
                dma_start(DMAChannelDir.MM2S, 3, dest=block[61], chain=block[63])
            with block[61]:
                transfer(never_lock[col], Bs_buffers[col][0], never_lock[col], 4)
                next_bd(block[60])
            resident_chain(block, col, 60, 100, BD_LAST_REPLAY, ready, refill, then=18)
            with block[63]:
                EndOp()

        for col in range(COLS):
            @memtile_dma(mem_tiles[col])
            def m(block):
                (resident_program if resident else streamed_program)(block, col)

        # ---- Cores ----
        for col in range(COLS):
            for row in range(ROWS):
                @mem(core_tiles[row][col])
                def m(block):
                    dma_start(DMAChannelDir.S2MM, 0, dest=block[1], chain=block[3])
                    ping_pong(block, 1, inA_prod[col, row], inA_buf[col, row], inA_con[col, row], A_CHUNK)
                    with block[3]:
                        dma_start(DMAChannelDir.S2MM, 1, dest=block[4], chain=block[6])
                    ping_pong(block, 4, inB_prod[col, row], inB_buf[col, row], inB_con[col, row], B_TILE)
                    with block[6]:
                        dma_start(DMAChannelDir.MM2S, 0, dest=block[7], chain=block[8])
                    with block[7]:
                        transfer(outC_con[col, row], outC_buf[col, row], outC_prod[col, row], C_WORDS)
                        next_bd(block[7])
                    with block[8]:
                        EndOp()

            for row in range(ROWS):
                @core(core_tiles[row][col], stack_size=3072)
                def core_body():
                    def multiply_b_tile(index, output):
                        """One B tile with all 192 rows of A, two 32-row chunks at a time."""
                        use_lock(inB_con[col, row], LockAction.AcquireGreaterEqual, value=1)
                        b = inB_buf[col, row][index]
                        for j in range_(0, TILE_M // A_ROWS, 2):
                            i32 = IntegerType.get_signless(32)
                            offset = arith.index_cast(j, to=i32)
                            for i in range(2):
                                use_lock(inA_con[col, row], LockAction.AcquireGreaterEqual, value=1)
                                matmul(inA_buf[col, row][i], b, output,
                                       offset if i == 0 else arith.addi(offset, arith.constant(1, i32)))
                                use_lock(inA_prod[col, row], LockAction.Release, value=1)
                        use_lock(inB_prod[col, row], LockAction.Release, value=1)

                    for _ in range_(sys.maxsize):
                        use_lock(rtp_lock[col, row], LockAction.AcquireGreaterEqual, value=1)
                        b_tile_pairs = rtp_buf[col, row][0]
                        c_tiles = rtp_buf[col, row][1]
                        for _tile in range_(c_tiles):
                            use_lock(outC_prod[col, row], LockAction.AcquireGreaterEqual, value=1)
                            c = outC_buf[col, row]
                            zero(c)
                            for _pair in range_(0, b_tile_pairs):
                                multiply_b_tile(0, c)
                                multiply_b_tile(1, c)
                            use_lock(outC_con[col, row], LockAction.Release, value=1)

        # ---- Runtime sequence ----
        # A: slabs of 192 rows. B: one AIE column after another, each with all its groups.
        # C: tiles of 192 x 96, all rows of one tile column first.
        @runtime_sequence(np.ndarray[(M_size * K_size // 8,), bfp16],
                          np.ndarray[(K_size * N_size // 8,), bfp16],
                          np.ndarray[(M_size * N_size // 8,), bfp16])
        def sequence(A, B, C):
            for col in range(COLS):
                for row in range(ROWS):
                    rtp_buf[col, row][0] = K_tiles // 2
                    rtp_buf[col, row][1] = blocks * groups
                    set_lock_value(rtp_lock[col, row], 1)

            A_slab = TILE_M * K_size // 8
            B_column = K_size * N_size // 8 // COLS       # all groups of one AIE column
            B_group = K_tiles * B_TILE                    # one group of one AIE column
            C_tile_rows = M_size // TILE_M

            steps = [(group, i) for group in range(groups) for i in range(blocks)]
            A_tasks, B_tasks, C_tasks = {}, {}, {}
            finished = 0

            def start(name, memory, offset, size, repeat=1, **options):
                task = shim_dma_single_bd_task(alloc=name, mem=memory, offset=offset,
                                               sizes=[repeat, 1, 1, size], strides=[0, 0, 0, 1], **options)
                dma_start_task(task)
                return task

            def start_a_and_c(step):
                group, i = steps[step]
                for col in range(COLS):
                    if col < ROWS:
                        A_tasks[step, col] = start(f'A{col}_SHM_CT', A, (i * ROWS + col) * A_slab, A_slab)
                    tile_column = group * COLS + col
                    C_tasks[step, col] = start(f'C{col}_CT_SHM', C, (tile_column * C_tile_rows + i * ROWS) * C_TILE,
                                               ROWS * C_TILE, issue_token=True)

            def finish(last):
                """Wait for every step up to `last`. A channel counts finished tasks without
                saying which one it was, so the waits must follow the order of the starts."""
                nonlocal finished
                while finished <= last:
                    group, i = steps[finished]
                    for col in range(COLS):
                        dma_await_task(C_tasks[finished, col])
                    for col in range(COLS):
                        if col < ROWS:
                            dma_free_task(A_tasks[finished, col], C_tasks[finished, col])
                        else:
                            dma_free_task(C_tasks[finished, col])
                    if i == blocks - 1:
                        dma_free_task(*B_tasks[group])
                    finished += 1

            def queue(col, direction, bd, count=1):
                """Queue `count` runs of a descriptor chain on B channel 1 of a memory tile."""
                if count:
                    npu_push_queue(column=col, row=1, direction=direction, channel=1,
                                   issue_token=False, repeat_count=count - 1, bd_id=bd)

            to_memory_tile, to_cores = 0, 1

            def start_resident_b(group):
                base = [B_column * col + B_group * group for col in range(COLS)]
                kept = [resident_tiles(col) * B_TILE for col in range(COLS)]
                B_tasks[group] = [start(f'B{col}_SHM_CT', B, base[col], kept[col]) for col in range(COLS)]
                B_tasks[group] += [start(f'B{col}_SHM_CT', B, base[col] + kept[col], B_group - kept[col], blocks)
                                   for col in range(COLS)]
                # The previous run, or the configuration, queued the first fill and replay.
                queued = group == 0
                for col in range(COLS):
                    if not queued:
                        queue(col, to_memory_tile, BD_FILL)
                    queue(col, to_memory_tile, BD_STREAM_IN, blocks - 1)
                    queue(col, to_cores, BD_REPLAY, blocks - 1 - queued)
                    queue(col, to_cores, BD_LAST_REPLAY)

            def start_streamed_b(group):
                B_tasks[group] = [start(f'B{col}_SHM_CT', B, B_column * col + B_group * group, B_group, blocks)
                                  for col in range(COLS)]

            if resident:
                start_resident_b(0)
            for step, (group, i) in enumerate(steps):
                if not resident and i == 0:
                    start_streamed_b(group)
                start_a_and_c(step)
                if resident and i == blocks - 1 and group + 1 < groups:
                    # By now the replays of this group have left the queue, so no queue
                    # holds more than three entries. The hardware limit is four.
                    finish(step - 1)
                    start_resident_b(group + 1)
                finish(step - 2)
            finish(len(steps) - 1)

            if resident:
                for col in range(COLS):
                    for ready, refill in zip(ready_locks[col], refill_locks[col]):
                        set_lock_value(ready, 0)      # already so, kept explicit
                        set_lock_value(refill, 1)
                    queue(col, to_memory_tile, BD_FILL)
                    queue(col, to_cores, BD_REPLAY)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    with mlir_mod_ctx() as ctx:
        make_array(sys.argv[1])
        ctx.module.operation.verify()
        print(ctx.module)
