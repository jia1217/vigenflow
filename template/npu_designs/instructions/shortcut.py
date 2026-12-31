"""Keep the two-dimensional DMA descriptors of the 256 -> 128 shortcut."""
import struct


def keep_rows(raw):
    """Restore ND wrap and stride for contiguous skip_128 shim descriptors.

    MLIR-AIE folds these into linear transfers. The original BD describes
    128 rows of 256 BF16 inputs, or 512 rows of 128 BF16 outputs/residuals.
    The patch following each BD identifies its argument. Leave the small
    bias loads, B weights, offsets, locks and queues alone.
    """
    result = bytearray(raw)
    _, _, count, size = struct.unpack_from('<4I', raw)
    if size != len(raw):
        raise ValueError('Invalid shortcut transaction size')
    lengths = {0: 24, 1: 48, 3: 28, 128: 16, 129: 48}
    pos = 16
    for _ in range(count):
        op, = struct.unpack_from('<I', raw, pos)
        if op == 1:
            bd = struct.unpack_from('<12I', raw, pos)
            patch = struct.unpack_from('<12I', raw, pos + 48)
            if bd[3] != 48 or patch[:2] != (129, 48) or patch[6] != bd[2] + 4:
                raise ValueError('Unexpected shortcut descriptor or relocation')
            arg = patch[8]
            if arg in (2, 3) or (arg == 0 and bd[4] != 1024):
                rows, width = (128, 256 // 2) if arg == 0 else (512, 128 // 2)
                dims = (width << 20, 0xC0000000 | (rows << 20) | (width - 1))
                if bd[4] != rows * width or bd[7:9] not in ((0, 0xC0000000), dims):
                    raise ValueError('Unexpected shortcut tile dimensions')
                struct.pack_into('<II', result, pos + 28, *dims)
        pos += lengths[op]
    if pos != size:
        raise ValueError('Invalid shortcut transaction length')
    return bytes(result)
