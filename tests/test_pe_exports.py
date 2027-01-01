import struct
import tempfile
import unittest
from pathlib import Path

from pe_loader import PEFormatError, parse_pe
from tests.test_cli import run_cli
from tests.test_pe_loader import make_pe
from xpider_emu.preflight import preflight


def _text(value):
    """Return an ASCII name with its NUL terminator, built without escapes."""
    return value.encode("ascii") + bytes(1)


def make_export_pe(name_entries=(("Exported", 0),), addresses=(0x1000, 0x1180),
                   ordinal_base=5, module="fixture.dll",
                   forwarder="other.dll!Target", directory_size=0x100,
                   names_count=None, name_rva_override=None):
    """Build a fixture with an export directory inside its only section."""
    data = make_pe()
    struct.pack_into("<II", data, 0x98 + 112, 0x1100, directory_size)
    names = len(name_entries) if names_count is None else names_count
    struct.pack_into("<IIHHIIIIIII", data, 0x300,
                     0, 0, 0, 0, 0x1160, ordinal_base, len(addresses),
                     names, 0x1140, 0x1148, 0x1150)
    struct.pack_into("<%dI" % len(addresses), data, 0x340, *addresses)
    name_rvas = [0x11A0 + 0x10 * index for index in range(len(name_entries))]
    if name_entries:
        struct.pack_into("<%dI" % len(name_entries), data, 0x348,
                         *(name_rva_override or name_rvas))
        struct.pack_into("<%dH" % len(name_entries), data, 0x350,
                         *(entry[1] for entry in name_entries))
    data[0x360:0x360 + len(_text(module))] = _text(module)
    for index, (name, _ordinal) in enumerate(name_entries):
        offset = 0x3A0 + 0x10 * index
        data[offset:offset + len(_text(name))] = _text(name)
    data[0x380:0x380 + len(_text(forwarder))] = _text(forwarder)
    return data


class ExportTests(unittest.TestCase):
    def test_named_export_and_forwarder(self):
        table = parse_pe(make_export_pe()).exports()
        self.assertEqual(table.module, "fixture.dll")
        self.assertEqual(len(table.symbols), 2)
        first, second = table.symbols
        self.assertEqual((first.name, first.ordinal, first.rva),
                         ("Exported", 5, 0x1000))
        self.assertIsNone(first.forwarder)
        self.assertIsNone(second.name)
        self.assertEqual((second.ordinal, second.rva), (6, 0x1180))
        self.assertEqual(second.forwarder, "other.dll!Target")

    def test_images_without_exports_are_empty(self):
        table = parse_pe(make_pe()).exports()
        self.assertIsNone(table.module)
        self.assertEqual(table.symbols, ())

    def test_two_named_exports_keep_their_ordinals(self):
        table = parse_pe(make_export_pe(
            name_entries=(("First", 0), ("Second", 1)))).exports()
        self.assertEqual([(symbol.name, symbol.ordinal) for symbol in table.symbols],
                         [("First", 5), ("Second", 6)])

    def test_lexical_names_can_have_nonmonotonic_storage_addresses(self):
        image = parse_pe(make_export_pe(name_entries=(("b", 0), ("a", 1)),
                                        name_rva_override=[0x11B0, 0x11A0]))
        self.assertEqual([(s.name,s.ordinal) for s in image.exports().symbols],
                         [("a",5),("b",6)])

    def test_malformed_export_tables_are_rejected(self):
        cases = {
            "range": make_export_pe(directory_size=0x10),
            "outside image": make_export_pe(addresses=(0x9000,)),
            "ordinal": make_export_pe(name_entries=(("Bad", 9),)),
            "unsorted": make_export_pe(name_entries=(("b", 0), ("a", 1))),
            "duplicate name": make_export_pe(name_entries=(("a", 0), ("a", 1))),
            "ordinal overflow": make_export_pe(ordinal_base=0xffffffff),
            "duplicate ordinal": make_export_pe(name_entries=(("a", 0), ("b", 0))),
            "more names": make_export_pe(names_count=9),
            "name rva": make_export_pe(name_rva_override=[0x1300]),
        }
        for name, data in cases.items():
            with self.subTest(name):
                self.assertRaises(PEFormatError, parse_pe(data).exports)

    def test_preflight_accepts_an_export_directory(self):
        report = preflight(parse_pe(make_export_pe()))
        codes = [issue.code for issue in report.issues]
        self.assertNotIn("unsupported_directory", codes)

    def test_inspect_pe_lists_exports(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "exports.exe"
            path.write_bytes(make_export_pe())
            result = run_cli("inspect-pe", str(path), "--exports")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Export module: fixture.dll", result.stdout)
        self.assertIn("Exported", result.stdout)
        self.assertIn("other.dll!Target", result.stdout)


if __name__ == "__main__":
    unittest.main()
