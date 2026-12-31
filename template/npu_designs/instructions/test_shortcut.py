"""CPU-only checks for shortcut.py."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from instructions.shortcut import keep_rows
from instructions.transaction import Transaction


class ShortcutTest(unittest.TestCase):
    def test_descriptors(self):
        def sequence(nd):
            tx = Transaction('skip')
            tx.dma(4, 1, 0, 0, 1024)   # bias
            tx.dma(0, 2, 1, 0, 9216)   # packed B
            for arg, width, rows in [(0, 128, 128), (2, 64, 512), (3, 64, 512)]:
                # The shortcut has a fourth buffer beyond the usual GEMM A, B, C.
                addr = 0x1D000 + 32 * (3 + arg)
                d0, d1 = ((0x08000000, 0xC800007F) if arg == 0 else (0x04000000, 0xE000003F))
                tx.op(1, 0, addr, 48, width * rows, 4096, 0, d0 if nd else 0,
                      d1 if nd else 0xC0000000, 0x02000000, 0, 0x02000000)
                tx.op(129, 48, 0, 0, 0, 0, addr + 4, 0, arg, 0, 4096, 0)
            tx.wait()
            return tx.binary()

        expected = sequence(True)
        self.assertEqual(keep_rows(sequence(False)), expected)
        self.assertEqual(keep_rows(expected), expected)
        with self.assertRaises(ValueError):
            keep_rows(expected[:-4])

    def test_wrong_shape(self):
        tx = Transaction('skip')
        tx.dma(0, 1, 0, 0, 8192)
        with self.assertRaises(ValueError):
            keep_rows(tx.binary())


if __name__ == '__main__':
    unittest.main()
