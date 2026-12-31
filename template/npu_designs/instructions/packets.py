"""FLUX.1 BF16 packet GEMV schedules for the two embedding MLPs."""

PROGRAMS = {
    'mv_clip': {'mvb16_first_clip': 768, 'mvb16_clip': 3072},
    'mv_num': {'mvb16_first_num': 256, 'mvb16_num': 3072},
}


def emit(tx, family, name):
    k = PROGRAMS[family][name]
    # Two channels split 3072 outputs. Each weight packet adds one
    # 32-bit header to 4096 BF16 values.
    clip = family == 'mv_clip'
    columns = 1 if clip else 4
    first_id = 0 if k != 3072 else (4 if clip else 2)
    half_words = (k * 3072 // 2) // 4096 * 2049
    for col in range(columns):
        for channel in range(2):
            tx.dma(col, 1 + channel, 1, col * 8192, 2048, channel=channel,
                   packet=first_id + channel)
        for channel in range(2):
            tx.dma(col, 3 + channel, 0, channel * half_words * 4, half_words,
                   channel=channel)
        tx.dma(col, 0, 2, col * 6144, 1536, width=32, height=48, row_stride=32)
    tx.wait(columns)
