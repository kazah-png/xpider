"""PE base relocation tests built entirely from synthetic image bytes."""

import struct
import unittest

from pe_loader import PEFormatError, parse_pe
from tests.test_pe_loader import make_pe


def make_reloc_pe():
    data = make_pe()
    # A 12-byte block: one DIR64 fixup at RVA 0x1040 and ABSOLUTE padding.
    struct.pack_into("<II", data, 0x98 + 112 + 5 * 8, 0x1100, 12)
    struct.pack_into("<IIHH", data, 0x300, 0x1000, 12, 0xA040, 0)
    struct.pack_into("<Q", data, 0x240, 0x140001234)
    return data


class PERelocationTests(unittest.TestCase):
    def test_applies_positive_and_negative_delta_without_mutating_source(self):
        image = parse_pe(make_reloc_pe())
        self.assertEqual(image.relocations(), (0x1040,))
        for base in (0x140000000, 0x150000000, 0x130000000):
            with self.subTest(base=base):
                mapped = image.map_image(base)
                self.assertEqual(struct.unpack_from("<Q", mapped, 0x1040)[0], base + 0x1234)
        self.assertEqual(struct.unpack_from("<Q", image.map_image(), 0x1040)[0], 0x140001234)

    def test_absent_directory_and_invalid_bases(self):
        image = parse_pe(make_pe())
        self.assertEqual(image.relocations(), ())
        image.map_image()  # The preferred address needs no relocation table.
        with self.assertRaisesRegex(PEFormatError, "without relocation directory"):
            image.map_image(0x150000000)
        for base in (-1, True, 1 << 64, (1 << 64) - image.size_of_image + 1):
            with self.subTest(base=base), self.assertRaises(PEFormatError):
                image.map_image(base)

    def test_rejects_unsupported_types_and_overlap(self):
        data = make_reloc_pe()
        struct.pack_into("<H", data, 0x308, 0x3040)
        with self.assertRaisesRegex(PEFormatError, "unsupported relocation"):
            parse_pe(data).relocations()
        data = make_reloc_pe()
        struct.pack_into("<HH", data, 0x308, 0xA040, 0xA044)
        with self.assertRaisesRegex(PEFormatError, "overlapping relocation"):
            parse_pe(data).relocations()

    def test_rejects_malformed_block_and_directory(self):
        for page, block_size in ((0x1001, 12), (0x1000, 7), (0x1000, 10), (0x1000, 16)):
            data = make_reloc_pe()
            struct.pack_into("<II", data, 0x300, page, block_size)
            with self.subTest(page=page, size=block_size), self.assertRaises(PEFormatError):
                parse_pe(data).relocations()
        data = make_reloc_pe()
        struct.pack_into("<II", data, 0x98 + 112 + 5 * 8, 0x11fc, 12)
        with self.assertRaises(PEFormatError):
            parse_pe(data).relocations()

    def test_target_must_fit_one_mapped_region(self):
        for offset in (0x2fc, 0x400):
            data = make_reloc_pe()
            struct.pack_into("<H", data, 0x308, 0xA000 | offset)
            with self.subTest(offset=offset), self.assertRaisesRegex(PEFormatError, "mapped region"):
                parse_pe(data).relocations()
        # Zero-filled section tails are mapped and can be relocation targets.
        data = make_reloc_pe()
        struct.pack_into("<H", data, 0x308, 0xA220)
        mapped = parse_pe(data).map_image(0x140010000)
        self.assertEqual(struct.unpack_from("<Q", mapped, 0x1220)[0], 0x10000)


if __name__ == "__main__":
    unittest.main()
