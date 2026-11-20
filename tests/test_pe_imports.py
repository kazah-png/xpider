import struct
import unittest

from pe_loader import PEFormatError, parse_pe
from tests.test_pe_loader import make_pe


def make_import_pe():
    data = make_pe()
    # Directory and referenced structures all reside in the fixture section.
    struct.pack_into("<II", data, 0x98 + 112 + 8, 0x1040, 40)
    struct.pack_into("<IIIII", data, 0x240, 0x1080, 0, 0, 0x10c0, 0x10a0)
    struct.pack_into("<QQQ", data, 0x280, 0x10d0, (1 << 63) | 17, 0)
    struct.pack_into("<QQQ", data, 0x2a0, 0x10d0, (1 << 63) | 17, 0)
    data[0x2c0:0x2c9] = b"test.dll\0"
    struct.pack_into("<H", data, 0x2d0, 0)
    data[0x2d2:0x2d7] = b"Ping\0"
    return data


class PEImportsTests(unittest.TestCase):
    def test_named_and_ordinal_imports(self):
        modules = parse_pe(make_import_pe()).imports()
        self.assertEqual(len(modules), 1)
        self.assertEqual(modules[0].name, "test.dll")
        name, ordinal = modules[0].symbols
        self.assertEqual((name.name, name.ordinal, name.iat_rva), ("Ping", None, 0x10a0))
        self.assertEqual((ordinal.name, ordinal.ordinal, ordinal.iat_rva), (None, 17, 0x10a8))

    def test_lookup_table_may_be_the_iat(self):
        data = make_import_pe()
        struct.pack_into("<I", data, 0x240, 0)
        imports = parse_pe(data).imports()
        self.assertEqual(imports[0].symbols[0].name, "Ping")

    def test_empty_directory(self):
        self.assertEqual(parse_pe(make_pe()).imports(), ())

    def test_rejects_an_iat_entry_overlapping_another_table_terminator(self):
        data = make_import_pe()
        # Two import descriptors followed by a null descriptor. The second
        # lookup table has one named entry; its IAT slot aliases the first
        # table's required null terminator at RVA 0x10b0.
        struct.pack_into("<II", data, 0x98 + 112 + 8, 0x1040, 60)
        struct.pack_into("<IIIII", data, 0x254, 0x10e0, 0, 0, 0x10c0, 0x10b0)
        struct.pack_into("<QQ", data, 0x2e0, 0x10d0, 0)
        with self.assertRaisesRegex(PEFormatError, "overlapping import IAT"):
            parse_pe(data).imports()

        # A separate slot range is accepted, even when the same symbol and
        # library name appear in both descriptors.
        struct.pack_into("<I", data, 0x254 + 16, 0x10f0)
        self.assertEqual(len(parse_pe(data).imports()), 2)

    def test_iat_directory_encloses_entries_and_terminator(self):
        data = make_import_pe()
        struct.pack_into("<II", data, 0x98 + 112 + 12 * 8, 0x10a0, 24)
        imports = parse_pe(data).imports()
        self.assertEqual([symbol.iat_rva for symbol in imports[0].symbols], [0x10a0, 0x10a8])

        # A range covering both symbols but not their null terminator is invalid.
        struct.pack_into("<II", data, 0x98 + 112 + 12 * 8, 0x10a0, 16)
        with self.assertRaisesRegex(PEFormatError, "outside IAT directory"):
            parse_pe(data).imports()

    def test_rejects_invalid_or_unbacked_iat_directory(self):
        for start, size in ((0, 24), (0x10a0, 0), (0x1ff0, 32)):
            data = make_import_pe()
            struct.pack_into("<II", data, 0x98 + 112 + 12 * 8, start, size)
            with self.subTest(start=start, size=size), self.assertRaisesRegex(PEFormatError, "IAT directory range"):
                parse_pe(data).imports()
        data = make_import_pe()
        struct.pack_into("<II", data, 0x98 + 112 + 12 * 8, 0x1200, 8)
        with self.assertRaisesRegex(PEFormatError, "not file-backed"):
            parse_pe(data).imports()

    def test_rejects_iat_directory_without_imports(self):
        data = make_pe()
        struct.pack_into("<II", data, 0x98 + 112 + 12 * 8, 0x10a0, 24)
        with self.assertRaisesRegex(PEFormatError, "without import directory"):
            parse_pe(data).imports()

    def test_rejects_bad_directory_and_unterminated_descriptor(self):
        data = make_import_pe()
        struct.pack_into("<II", data, 0x98 + 112 + 8, 0x1040, 20)
        with self.assertRaisesRegex(PEFormatError, "unterminated import directory"):
            parse_pe(data).imports()
        data = make_import_pe()
        struct.pack_into("<II", data, 0x98 + 112 + 8, 0x1ff0, 40)
        with self.assertRaisesRegex(PEFormatError, "invalid import directory"):
            parse_pe(data).imports()

    def test_rejects_unbacked_thunks_and_unterminated_name(self):
        data = make_import_pe()
        struct.pack_into("<I", data, 0x240, 0x1200)  # zero-filled, not in file
        with self.assertRaisesRegex(PEFormatError, "not file-backed"):
            parse_pe(data).imports()
        data = make_import_pe()
        struct.pack_into("<I", data, 0x240 + 12, 0x11fc)
        data[0x3fc:0x400] = b"bad!"
        with self.assertRaisesRegex(PEFormatError, "unterminated"):
            parse_pe(data).imports()

    def test_rejects_invalid_ordinal_and_partial_iat(self):
        data = make_import_pe()
        struct.pack_into("<Q", data, 0x280, (1 << 63) | 0x10000)
        with self.assertRaisesRegex(PEFormatError, "ordinal"):
            parse_pe(data).imports()
        data = make_import_pe()
        struct.pack_into("<I", data, 0x240 + 16, 0x11fc)
        with self.assertRaisesRegex(PEFormatError, "truncated"):
            parse_pe(data).imports()


if __name__ == "__main__":
    unittest.main()
