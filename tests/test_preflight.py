"""Preflight detects independent restrictions without executing guest code."""

import struct
import unittest

from pe_loader import parse_pe
from xpider_emu.memory import MemoryFault
from xpider_emu.pe_runner import ENTRY_RETURN_ADDRESS, SERVICE_BASE, STACK_BASE, create_pe_cpu
from xpider_emu.preflight import preflight
from tests.test_pe_imports import make_import_pe
from tests.test_pe_loader import make_pe
from tests.test_pe_relocations import make_reloc_pe


class PreflightTests(unittest.TestCase):
    def test_collects_multiple_blockers_and_all_unresolved_symbols(self):
        data = make_import_pe()
        struct.pack_into("<II", data, 0x98 + 112 + 2 * 8, 0x1100, 4)
        struct.pack_into("<II", data, 0x98 + 112 + 9 * 8, 0x1110, 4)
        struct.pack_into("<II", data, 0x98 + 112 + 4 * 8, 0x1120, 4)
        struct.pack_into("<I", data, 0x98 + 16, 0)
        report = preflight(parse_pe(data), load_base=0x150000000)
        self.assertEqual(len(report.imports), 1)
        codes = [issue.code for issue in report.issues]
        self.assertEqual(codes.count("resource_directory"), 1)
        self.assertEqual(codes.count("unsupported_directory"), 1)
        self.assertIn("tls_directory", codes)
        self.assertIn("entry_point", codes)
        self.assertIn("relocations", codes)
        self.assertEqual(codes.count("unresolved_import"), 2)
        self.assertTrue(any("resource" in issue.message for issue in report.issues))
        self.assertTrue(any("TLS" in issue.message for issue in report.issues))

    def test_resolved_imports_accept_case_insensitive_dll_and_ordinal(self):
        services = {("TEST.DLL", "Ping"): lambda a, b, c, d: 0,
                    ("test.dll", 17): lambda a, b, c, d: 0}
        report = preflight(parse_pe(make_import_pe()), services)
        self.assertEqual(report.issues, ())
        self.assertEqual(report.load_base, 0x140000000)
        # A clean report is a partial diagnostic, not a compatibility claim.
        self.assertIn("does not imply compatibility", type(report).__doc__)

    def test_noncallable_and_case_sensitive_symbols_are_reported(self):
        services = {("test.dll", "ping"): lambda a, b, c, d: 0,
                    ("test.dll", 17): 42}
        report = preflight(parse_pe(make_import_pe()), services)
        self.assertEqual([i.code for i in report.issues], ["unresolved_import", "invalid_service"])

    def test_invalid_metadata_does_not_hide_other_findings(self):
        data = make_import_pe()
        struct.pack_into("<II", data, 0x98 + 112 + 1 * 8, 0x1040, 20)
        struct.pack_into("<II", data, 0x98 + 112 + 5 * 8, 0x11fc, 12)
        report = preflight(parse_pe(data))
        self.assertEqual({i.code for i in report.issues}, {"imports", "relocations"})
        self.assertEqual(report.imports, ())

    def test_load_base_and_fixed_region_collisions(self):
        image = parse_pe(make_pe())
        for base in (-1, True, 1 << 64, "bad"):
            with self.subTest(base=base):
                report = preflight(image, load_base=base)
                self.assertIsNone(report.load_base)
                self.assertIn("load_base", [i.code for i in report.issues])
        report = preflight(image, load_base=STACK_BASE)
        self.assertIn("stack_overlap", [i.code for i in report.issues])
        imported = parse_pe(make_import_pe())
        report = preflight(imported, load_base=SERVICE_BASE)
        self.assertIn("service_overlap", [i.code for i in report.issues])

    def test_reports_entry_return_sentinel_collision(self):
        image = parse_pe(make_reloc_pe())
        report = preflight(image, load_base=ENTRY_RETURN_ADDRESS, return_from_entry=True)
        self.assertIn("entry_return", [i.code for i in report.issues])

    def test_relocation_directory_allows_alternate_base(self):
        report = preflight(parse_pe(make_reloc_pe()), load_base=0x150000000)
        self.assertEqual(report.issues, ())

    def test_relocation_flag_rejects_alternate_base(self):
        data = make_reloc_pe()
        struct.pack_into("<H", data, 0x84 + 18, 0x23)
        report = preflight(parse_pe(data), load_base=0x150000000)
        self.assertTrue(any("RELOCS_STRIPPED" in issue.message for issue in report.issues))

    def test_execute_only_iat_is_reported_even_when_imports_resolve(self):
        data = make_import_pe()
        # Reserve shadow space and call the first IAT entry indirectly.
        code = bytes.fromhex("48 83 ec 28 ff 15 96 00 00 00 f4")
        data[0x200:0x200 + len(code)] = code
        struct.pack_into("<I", data, 0x188 + 36, 0x20000020)
        image = parse_pe(data)
        services = {("test.dll", "Ping"): lambda a, b, c, d: 0,
                    ("test.dll", 17): lambda a, b, c, d: 0}
        report = preflight(image, services)
        self.assertEqual([issue.code for issue in report.issues], ["iat_unreadable"] * 2)
        cpu = create_pe_cpu(image, services)
        with self.assertRaisesRegex(MemoryFault, "permission denied"):
            cpu.run()


if __name__ == "__main__":
    unittest.main()
