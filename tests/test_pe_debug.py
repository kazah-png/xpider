"""Opt-in structural debug-directory inspection of self-authored PE fixtures."""
import struct
import tempfile
import unittest
from pathlib import Path

from pe_loader import DebugEntry, PEFormatError, parse_pe
from tests.test_cli import run_cli
from tests.test_pe_loader import make_pe
from xpider_emu.pe_runner import create_pe_cpu

DIR = 0x98+112+6*8
TABLE = 0x240
RVA = 0x1040
WIDTH = 28


def row(data, index, *, reserved=0, stamp=0, major=0, minor=0, kind=0,
        length=0, address=0, offset=0):
    struct.pack_into("<IIHHIIII",data,TABLE+index*WIDTH,
                     reserved,stamp,major,minor,kind,length,address,offset)


def authored():
    data = make_pe()
    data[0x200:0x206] = bytes.fromhex("b8 2a 00 00 00 c3")
    opaque = b"INERT-DEBUG-BYTE"
    data.extend(opaque)
    data[0x380:0x384] = b"DEMO"
    struct.pack_into("<II",data,DIR,RVA,3*WIDTH)
    row(data,0,stamp=0x9abcdef0,major=4,minor=7,kind=2,
        length=4,address=0x1180,offset=0x380)
    row(data,1,kind=0xffffffff,length=len(opaque),offset=0x400)
    row(data,2,kind=16)
    return data


class DebugDirectoryTests(unittest.TestCase):
    def test_numeric_metadata_in_order_empty_mapped_and_file_only(self):
        self.assertEqual(parse_pe(make_pe()).debug_entries(),())
        data = make_pe()
        struct.pack_into("<I",data,0x98+108,6)
        self.assertEqual(parse_pe(data).debug_entries(),())
        data = authored()
        before = bytes(data)
        image = parse_pe(data)
        expected = (DebugEntry(0x9abcdef0,4,7,2,4,0x1180,0x380),
                    DebugEntry(0,0,0,0xffffffff,16,0,0x400),
                    DebugEntry(0,0,0,16,0,0,0))
        self.assertEqual(image.debug_entries(),expected)
        self.assertEqual(image.debug_entries(),expected)
        # Changing opaque payload bytes changes no descriptor.
        data[0x380:0x384] = b"TEST"
        data[0x400:] = b"?"*16
        self.assertEqual(parse_pe(data).debug_entries(),expected)
        self.assertNotEqual(bytes(data),before)

    def test_bad_directory_table_has_no_partial_report(self):
        for rva,size in ((0,28),(RVA,0),(RVA+1,28),(RVA,27),
                         (RVA,29),(0x11f0,28),(0x1200,28),
                         (0x1ffc,28),(RVA,1025*28),(0xfffffffc,28)):
            with self.subTest(rva=rva,size=size):
                data = authored()
                struct.pack_into("<II",data,DIR,rva,size)
                with self.assertRaises(PEFormatError):
                    parse_pe(data).debug_entries()

    def test_bad_record_locations_reserved_and_complete_spans(self):
        changes = (
            dict(reserved=1), dict(length=0,address=0x1180),
            dict(length=0,offset=0x380),dict(length=1,offset=0),
            dict(length=4,address=0x1180,offset=0x381),
            dict(length=2,address=0x11ff,offset=0x3ff),
            dict(length=1,address=0x1200,offset=0x400),
            dict(length=1,address=0x2000,offset=0x400),
            dict(length=2,offset=0x3ff),dict(length=1,offset=0x100),
            dict(length=17,offset=0x400),
            dict(length=0xffffffff,offset=0xffffffff),
        )
        for fields in changes:
            with self.subTest(fields=fields):
                data = authored()
                row(data,2,**fields)
                with self.assertRaises(PEFormatError):
                    parse_pe(data).debug_entries()
        # Last file-backed byte and the last byte of the file are valid.
        data = authored()
        row(data,0,length=1,address=0x11ff,offset=0x3ff)
        row(data,1,length=1,offset=len(data)-1)
        result = parse_pe(data).debug_entries()
        self.assertEqual((result[0].size,result[1].size),(1,1))

    def test_exact_record_limit_and_cli_row_cap(self):
        data = make_pe()
        raw = 0x7400
        data.extend(bytes(raw-0x200))
        struct.pack_into("<I",data,0x98+56,0x9000)
        struct.pack_into("<IIII",data,0x188+8,raw,0x1000,raw,0x200)
        struct.pack_into("<II",data,DIR,RVA,1024*WIDTH)
        for i in range(1025):
            row(data,i,kind=i,stamp=i*17)
        parsed = parse_pe(data).debug_entries()
        self.assertEqual(len(parsed),1024)
        self.assertEqual(parsed[-1],DebugEntry(1023*17,0,0,1023,0,0,0))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"authored.exe"
            p.write_bytes(data)
            result = run_cli("inspect-pe",str(p),"--debug")
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertIn("Debug directory entries: 1024",result.stdout)
            self.assertEqual(result.stdout.count("  type "),64)
            self.assertIn("... 960 more",result.stdout)
        struct.pack_into("<II",data,DIR,RVA,1025*WIDTH)
        with self.assertRaisesRegex(PEFormatError,"range"):
            parse_pe(data).debug_entries()

    def test_cli_no_payload_output_and_legacy_runtime_ignores_debug(self):
        data = authored()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"authored.exe"
            p.write_bytes(data)
            result = run_cli("inspect-pe",str(p),"--debug")
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertIn("Debug directory entries: 3",result.stdout)
            self.assertIn("4 bytes, RVA 0x1180, file offset 0x380",result.stdout)
            self.assertIn("16 bytes, unmapped, file offset 0x400",result.stdout)
            self.assertIn("0 bytes, empty, file offset 0x0",result.stdout)
            self.assertNotIn("INERT-DEBUG-BYTE",result.stdout)
            self.assertNotIn("DEMO",result.stdout)
            row(data,2,reserved=1)
            p.write_bytes(data)
            result = run_cli("inspect-pe",str(p),"--debug")
            self.assertNotEqual(result.returncode,0)
            self.assertNotIn("PE32+ AMD64 valid",result.stdout)
            result = run_cli("inspect-pe",str(p))
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertNotIn("Debug directory entries",result.stdout)
        # The existing runner still does not interpret opaque debug metadata.
        cpu = create_pe_cpu(parse_pe(data),return_from_entry=True)
        cpu.run(100)
        self.assertEqual(cpu.regs["rax"],42)
