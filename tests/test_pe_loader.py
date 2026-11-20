import struct
import unittest

from pe_loader import MAX_IMAGE_SIZE, PEFormatError, parse_pe


def make_pe():
    """Build a tiny self-contained PE32+ fixture, not a real application."""
    data = bytearray(0x400)
    data[:2] = b"MZ"
    struct.pack_into("<I", data, 0x3c, 0x80)
    data[0x80:0x84] = b"PE\0\0"
    struct.pack_into("<HHIIIHH", data, 0x84, 0x8664, 1, 0, 0, 0, 0xf0, 0x22)
    opt = 0x98
    struct.pack_into("<H", data, opt, 0x20b)
    struct.pack_into("<I", data, opt + 16, 0x1000)
    struct.pack_into("<Q", data, opt + 24, 0x140000000)
    struct.pack_into("<II", data, opt + 32, 0x1000, 0x200)
    struct.pack_into("<II", data, opt + 56, 0x2000, 0x200)
    struct.pack_into("<I", data, opt + 108, 16)
    section = opt + 0xf0
    data[section:section + 8] = b".text\0\0\0"
    struct.pack_into("<IIII", data, section + 8, 0x300, 0x1000, 0x200, 0x200)
    struct.pack_into("<I", data, section + 36, 0x60000020)
    data[0x200:0x204] = b"\x90\x90\xcc\xc3"
    return data


class PEReaderTests(unittest.TestCase):
    def test_maps_section_at_rva_and_zero_fills_tail(self):
        pe = parse_pe(make_pe())
        image = pe.map_image()
        self.assertEqual(pe.entry_point, 0x140001000)
        self.assertEqual(pe.sections[0].name, ".text")
        self.assertTrue(pe.sections[0].executable)
        self.assertEqual(image[:2], b"MZ")
        self.assertEqual(image[0x1000:0x1004], b"\x90\x90\xcc\xc3")
        self.assertEqual(image[0x1200:0x1300], bytes(0x100))
        image[0] = 0
        self.assertEqual(pe.map_image()[0], ord("M"))

    def test_rejects_truncation_and_wrong_architecture(self):
        data = make_pe()
        for cut in (0, 63, 0x97, 0x180, 0x3ff):
            with self.subTest(cut=cut), self.assertRaises(PEFormatError):
                parse_pe(data[:cut])
        struct.pack_into("<H", data, 0x84, 0x14c)
        with self.assertRaises(PEFormatError):
            parse_pe(data)

    def test_rejects_pe_header_overlapping_dos_header(self):
        data = make_pe()
        header = data[0x80:0x1b0]
        # Keep MZ and all currently inspected PE fields valid while moving
        # the PE signature into the DOS header itself.
        data[4:4 + len(header)] = header
        struct.pack_into("<I", data, 0x3c, 4)
        with self.assertRaisesRegex(PEFormatError, "overlaps the DOS header"):
            parse_pe(data)

    def test_rejects_oversized_image_and_section_outside_image(self):
        data = make_pe()
        struct.pack_into("<I", data, 0x98 + 56, MAX_IMAGE_SIZE + 1)
        with self.assertRaises(PEFormatError):
            parse_pe(data)
        data = make_pe()
        struct.pack_into("<I", data, 0x188 + 12, 0x1f00)
        with self.assertRaises(PEFormatError):
            parse_pe(data)

    def test_rejects_section_raw_data_in_headers(self):
        data = make_pe()
        struct.pack_into("<I", data, 0x188 + 20, 0x100)
        with self.assertRaises(PEFormatError):
            parse_pe(data)

    def test_rejects_excess_data_directory_count(self):
        data = make_pe()
        struct.pack_into("<I", data, 0x98 + 108, 17)
        with self.assertRaises(PEFormatError):
            parse_pe(data)

    def test_rejects_overlapping_sections(self):
        data = make_pe()
        struct.pack_into("<H", data, 0x86, 2)
        section = 0x188 + 40
        data[section:section + 8] = b".data\0\0\0"
        struct.pack_into("<IIII", data, section + 8, 0x100, 0x1100, 0, 0)
        with self.assertRaises(PEFormatError):
            parse_pe(data)

    def test_rejects_sections_sharing_file_bytes(self):
        data = make_pe()
        struct.pack_into("<H", data, 0x86, 2)
        section = 0x188 + 40
        data[section:section + 8] = b".data\0\0\0"
        # Distinct, section-aligned virtual ranges must not alias the same
        # aligned raw file bytes.
        struct.pack_into("<I", data, 0x98 + 56, 0x3000)
        struct.pack_into("<IIII", data, section + 8, 0x100, 0x2000, 0x200, 0x200)
        with self.assertRaisesRegex(PEFormatError, "overlapping section raw data"):
            parse_pe(data)


    def test_rejects_invalid_alignment_fields(self):
        for section_alignment, file_alignment, pattern in (
            (0, 0x200, "section alignment"),
            (0x1800, 0x200, "section alignment"),
            (0x1000, 0x100, "file alignment"),
            (0x1000, 0x300, "file alignment"),
            (0x200, 0x1000, "smaller"),
            (0x800, 0x200, "sub-page"),
        ):
            with self.subTest(section_alignment=section_alignment,
                              file_alignment=file_alignment), self.assertRaisesRegex(
                    PEFormatError, pattern):
                data = make_pe()
                struct.pack_into("<II", data, 0x98 + 32,
                                 section_alignment, file_alignment)
                parse_pe(data)

    def test_accepts_matching_subpage_alignments(self):
        data = make_pe()
        struct.pack_into("<II", data, 0x98 + 32, 0x200, 0x200)
        image = parse_pe(data)
        self.assertEqual(image.entry_point, 0x140001000)

    def test_rejects_misaligned_image_headers_and_sections(self):
        data = make_pe()
        struct.pack_into("<I", data, 0x98 + 56, 0x2100)
        with self.assertRaisesRegex(PEFormatError, "image size"):
            parse_pe(data)

        data = make_pe()
        struct.pack_into("<I", data, 0x98 + 60, 0x300)
        with self.assertRaisesRegex(PEFormatError, "header size"):
            parse_pe(data)

        data = make_pe()
        struct.pack_into("<I", data, 0x188 + 12, 0x1100)
        with self.assertRaisesRegex(PEFormatError, "virtual address"):
            parse_pe(data)

    def test_rejects_misaligned_section_raw_data(self):
        data = make_pe()
        struct.pack_into("<I", data, 0x188 + 16, 0x180)
        with self.assertRaisesRegex(PEFormatError, "raw data"):
            parse_pe(data)

        data = make_pe()
        data.extend(b"\0" * 16)
        struct.pack_into("<I", data, 0x188 + 20, 0x210)
        with self.assertRaisesRegex(PEFormatError, "raw data"):
            parse_pe(data)

    def test_rejects_nonzero_iat_terminator_but_allows_bound_entries(self):
        from tests.test_pe_imports import make_import_pe

        # Bound symbol entries may differ from the lookup table, but the
        # corresponding terminator must remain zero.
        data = make_import_pe()
        struct.pack_into("<QQ", data, 0x2a0, 0x7fff12345678, 0x7fff87654321)
        self.assertEqual(len(parse_pe(data).imports()[0].symbols), 2)
        struct.pack_into("<Q", data, 0x2b0, 0x7fff11111111)
        with self.assertRaisesRegex(PEFormatError, "nonzero import IAT terminator"):
            parse_pe(data).imports()

    def test_relocations_stripped_flag_restricts_load_base(self):
        data = make_pe()
        # Even a contradictory relocation directory must not override the
        # COFF flag requiring the image to load at its preferred address.
        struct.pack_into("<H", data, 0x84 + 18, 0x23)
        struct.pack_into("<II", data, 0x98 + 112 + 5 * 8, 0x1100, 12)
        struct.pack_into("<IIHH", data, 0x300, 0x1000, 12, 0xA040, 0)
        struct.pack_into("<Q", data, 0x240, 0x140001234)
        image = parse_pe(data)
        self.assertTrue(image.relocations_stripped)
        self.assertEqual(struct.unpack_from("<Q", image.map_image(), 0x1040)[0], 0x140001234)
        with self.assertRaisesRegex(PEFormatError, "relocations stripped"):
            image.map_image(0x150000000)

        struct.pack_into("<H", data, 0x84 + 18, 0x22)
        image = parse_pe(data)
        self.assertFalse(image.relocations_stripped)
        self.assertEqual(struct.unpack_from("<Q", image.map_image(0x150000000), 0x1040)[0], 0x150001234)


if __name__ == "__main__":
    unittest.main()
