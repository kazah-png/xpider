"""64-bit file IDs in FILE_ID_BOTH_DIR_INFO records, with no short-name aliases."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_sse41_extrema import backends
from tests.test_tls import build_image, IMAGE_BASE
from tests.test_vfs_directory_batches import (
    FILES, ROOT_ENTRIES, B_ENTRIES, PATH, FULL, RESTART, LIST, ATTR, BACKUP, expected,
)
from tests.test_vfs_identity_batches import ROOT_IDS, B_IDS, EXTD, EXTD_RESTART, extended
from tests.test_vfs_time import STAMP
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.vfs import INVALID_HANDLE, VirtualFiles, file_services

BOTH, BOTH_RESTART = 10, 11
OUT = 0x4000
LIMIT = 1 << 64


def both_records(entries, ids):
    data = bytearray()
    for i, ((name, size, attr), index) in enumerate(zip(entries, ids)):
        raw = name.encode("utf-16-le")
        length = 104 + len(raw)
        stride = (length+7)//8*8 if i+1 < len(entries) else length
        data += struct.pack("<II", stride if i+1 < len(entries) else 0, 0)
        data += STAMP*4 + struct.pack("<QQIII", size, size, attr, len(raw), 0)
        data += bytes(1) + bytes(1) + bytes(24) + bytes(2)
        data += struct.pack("<Q", index) + raw + bytes(stride-length)
    return bytes(data)


class BothDirectoryTests(unittest.TestCase):
    def setUp(self):
        self.table = VirtualFiles(FILES, tree=True)
        self.mem = Memory()
        self.mem.map(PATH, 8192, "rw")
        self.mem.map(OUT, 8192, "rw", b"!"*8192)
        self.mem.map(0x8000, 512, "r")
        self.errors = [123]
        self.api = file_services(self.table, self.mem, set_last_error=self.errors.append)

    def call(self, name, *args):
        return self.api["kernel32.dll", name](*args)

    def open(self, path, access=LIST, flags=BACKUP):
        self.mem.write(PATH, path.encode("utf-16-le") + bytes(2))
        h = self.call("CreateFileW", PATH, access, 7, 0, 3, flags, 0)
        self.assertNotEqual(h, INVALID_HANDLE)
        return h

    def query(self, h, cls=BOTH, capacity=8192, ptr=OUT):
        return self.call("GetFileInformationByHandleEx", h, cls, ptr, capacity)

    def batch(self, h, cls, record, capacity=None):
        self.mem.write(OUT, b"!"*8192)
        self.assertEqual(self.query(h, cls, len(record) if capacity is None else capacity, OUT+1), 1)
        self.assertEqual(self.mem.read(OUT, 8192), b"!" + record + b"!"*(8191-len(record)))

    def test_exact_records_switch_layouts_and_duplicate_continuation(self):
        h = self.open("b")
        alias, error = self.table.duplicate(h)
        self.assertEqual(error, 0)
        independent = self.open("B")
        self.batch(h, BOTH, both_records(B_ENTRIES[:1], B_IDS[:1]))
        self.batch(alias, FULL, expected(B_ENTRIES[1:2]))
        self.batch(h, EXTD, extended(B_ENTRIES[2:3], B_IDS[2:3]))
        self.batch(alias, BOTH, both_records(B_ENTRIES[3:], B_IDS[3:]))
        self.assertEqual(self.query(h), 0)
        self.assertEqual(self.errors[-1], 18)
        self.batch(independent, BOTH, both_records(B_ENTRIES, B_IDS), 0xffffffff)
        self.batch(alias, BOTH_RESTART | (1 << 40), both_records(B_ENTRIES[:1], B_IDS[:1]),
                   (1 << 40) + len(both_records(B_ENTRIES[:1], B_IDS[:1])))
        self.batch(h, EXTD, extended(B_ENTRIES[1:2], B_IDS[1:2]))
        self.batch(h, RESTART, expected(B_ENTRIES[:1]))
        self.batch(alias, BOTH, both_records(B_ENTRIES[1:2], B_IDS[1:2]))
        self.batch(h, EXTD_RESTART, extended(B_ENTRIES[:1], B_IDS[:1]))
        self.assertEqual(self.call("CloseHandle", h), 1)
        self.batch(alias, BOTH, both_records(B_ENTRIES[1:], B_IDS[1:]))

    def test_all_capacities_and_late_record_boundaries(self):
        h = self.open("b")
        for capacity in range(len(both_records(B_ENTRIES, B_IDS))+8):
            n = max(i for i in range(len(B_ENTRIES)+1)
                    if len(both_records(B_ENTRIES[:i], B_IDS[:i])) <= capacity)
            self.mem.write(OUT, b"!"*8192)
            if not n:
                self.assertEqual(self.query(h, BOTH_RESTART, capacity), 0)
                self.assertEqual(self.errors[-1], 122)
                self.assertEqual(self.mem.read(OUT, 8192), b"!"*8192)
            else:
                self.batch(h, BOTH_RESTART, both_records(B_ENTRIES[:n], B_IDS[:n]), capacity)
                if n < len(B_ENTRIES):
                    self.batch(h, BOTH, both_records(B_ENTRIES[n:], B_IDS[n:]))

    def test_invalid_spans_and_failed_restart_leave_shared_cursor(self):
        h = self.open("b")
        alias, _ = self.table.duplicate(h)
        first = both_records(B_ENTRIES[:1], B_IDS[:1])
        address = LIMIT-len(first)
        self.mem.map(address, len(first), "rw")
        self.mem.map(0x9000, len(first)-1, "rw", b"!"*(len(first)-1))
        self.mem.map(0xa000, len(first)//2, "rw", b"!"*(len(first)//2))
        self.mem.map(0xa000+len(first)//2, len(first)-len(first)//2, "rw",
                     b"!"*(len(first)-len(first)//2))
        self.assertEqual(self.query(h, BOTH, len(first), address), 1)
        self.assertEqual(self.mem.read(address, len(first)), first)
        before = self.mem.read(OUT, 8192)
        for capacity, ptr, error in ((1, OUT, 122), (len(first), 0, 87),
                                      (len(first), address+1, 87), (len(first), 0x8000, 87),
                                      (len(first), 0x9000, 87), (len(first), 0xa000, 87)):
            self.assertEqual(self.query(alias, BOTH_RESTART, capacity, ptr), 0)
            self.assertEqual(self.errors[-1], error)
            self.assertEqual(self.mem.read(OUT, 8192), before)
        self.assertEqual(self.mem.read(0x9000, len(first)-1), b"!"*(len(first)-1))
        self.batch(h, BOTH, both_records(B_ENTRIES[1:], B_IDS[1:]))
        self.mem.map(0xc000, len(first), "w")
        self.assertEqual(self.query(alias, BOTH_RESTART, len(first), 0xc000), 1)
        self.batch(h, BOTH, both_records(B_ENTRIES[1:], B_IDS[1:]))

    def test_shuffled_unicode_long_names_match_handle_identities(self):
        rng = random.Random(0x10b07)
        names = [f"d/f{i:02}" for i in range(28)] + ["d/"+"x"*259, "d/😀", "d/A/sub", "d/b/sub"]
        filekeys = sorted(n.casefold().replace("/", "\\") for n in names)
        dirkeys = ["", "d", "d\\a", "d\\b"]
        entries = tuple(sorted((n.split("/")[1].casefold(), int(n.count("/") == 1),
                                1 if n.count("/") == 1 else 16) for n in names))
        ids = tuple((dirkeys.index("d\\"+n)+len(filekeys)+1 if attr == 16 else
                     filekeys.index("d\\"+n)+1) for n, _, attr in entries)
        for _ in range(16):
            order = names[:]
            rng.shuffle(order)
            self.table = VirtualFiles(dict.fromkeys(order, b"x"), tree=True)
            self.api = file_services(self.table, self.mem, set_last_error=self.errors.append)
            h = self.open("D")
            cursor = 0
            while cursor < len(entries):
                batch = entries[cursor:cursor+rng.randrange(1,5)]
                self.batch(h, BOTH, both_records(batch, ids[cursor:cursor+len(batch)]))
                cursor += len(batch)
            for (name, _, attr), index in zip(entries, ids):
                child = self.open("C:/Xpider/D/"+name, 0, BACKUP if attr == 16 else 0)
                self.assertEqual(self.query(child, 18, 24), 1)
                self.assertEqual(self.mem.read(OUT, 24), struct.pack("<QQQ", 1, index, 0))
                self.assertEqual(self.call("GetFileInformationByHandle", child, OUT), 1)
                legacy = self.mem.read(OUT, 52)
                self.assertEqual(struct.unpack_from("<I", legacy, 28), (1,))
                self.assertEqual(struct.unpack_from("<II", legacy, 44), (0, index))
                self.assertEqual(self.query(child, 9, 8), 1)
                self.assertEqual(self.mem.read(OUT, 8), struct.pack("<II", attr, 0))
                self.assertEqual(self.call("CloseHandle", child), 1)

    def test_access_type_isolation_and_empty_tree(self):
        meta = self.open("b", ATTR)
        file = self.open("a", 0, 0)
        search, _ = self.table.find_first("b/*")
        mapping, error = self.table.create_mapping(self.table.open("a"), 0)
        self.assertEqual(error, 0)
        closed = self.open("b")
        self.assertEqual(self.table.close(closed), 1)
        for h, error in ((meta, 5), (file, 87), (search, 6), (mapping, 6), (closed, 6), (0, 6)):
            for cls in (BOTH, BOTH_RESTART):
                self.assertEqual(self.query(h, cls), 0)
                self.assertEqual(self.errors[-1], error)
                self.assertEqual(self.mem.read(OUT, 8192), b"!"*8192)
        self.table = VirtualFiles({}, tree=True)
        self.api = file_services(self.table, self.mem, set_last_error=self.errors.append)
        root = self.open(".")
        for cls in (BOTH, BOTH_RESTART):
            self.assertEqual(self.query(root, cls), 0)
            self.assertEqual(self.errors[-1], 18)
        self.table = VirtualFiles({"a": b"x"})
        self.api = file_services(self.table, self.mem, set_last_error=self.errors.append)
        self.assertEqual(self.query(self.table.open("a")), 0)
        self.assertEqual(self.errors[-1], 87)


def guest():
    names = ("CreateFileW", "GetFileInformationByHandleEx",
             "GetFileInformationByHandleEx", "CloseHandle")
    code = bytearray.fromhex("48 83 ec 38")

    def emit(s): code.extend(bytes.fromhex(s))
    def rel(s, target):
        emit(s)
        code.extend(struct.pack("<i", target-(0x1000+len(code)+4)))
    def call(i): rel("ff 15", 0x2200+8*i)

    rel("48 8d 0d", 0x2580)
    emit("ba 01 00 00 00 45 31 c0 45 31 c9")
    emit("48 c7 44 24 20 03 00 00 00 48 c7 44 24 28 00 00 00 02 48 c7 44 24 30 00 00 00 00")
    call(0)
    emit("48 89 c3")
    for cls, addr, size, iat, status in (
        (BOTH, 0x3000, 106, 1, 0x31c0), (EXTD, 0x3070, 200, 2, 0x31c4),
        (BOTH, 0x3140, 106, 1, 0x31c8), (BOTH_RESTART, 0x3140, 106, 2, 0x31cc),
    ):
        emit("48 89 d9 48 ba")
        code.extend(struct.pack("<Q", 0xdeadbeef00000000 | cls))
        rel("4c 8d 05", addr)
        emit("49 b9")
        code.extend(struct.pack("<Q", 0xabad1dea00000000 | size))
        call(iat)
        rel("89 05", status)
    emit("48 89 d9"); call(3); rel("89 05", 0x31d0)
    emit("48 83 c4 38 31 c0 c3")

    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98+112+8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2100, 0, 0, 0x2300, 0x2200)
    struct.pack_into("<IIIII", data, 0x454, 0, 0, 0, 0, 0)
    data[0x700:0x70d] = b"kernel32.dll\0"
    for i, name in enumerate(names):
        rva = 0x2340+0x40*i
        struct.pack_into("<Q", data, 0x500+i*8, rva)
        struct.pack_into("<Q", data, 0x600+i*8, rva)
        raw = b"\0\0" + name.encode("ascii") + b"\0"
        at = 0x400+rva-0x2000
        data[at:at+len(raw)] = raw
    data[0x980:0x984] = b".\0\0\0"
    return parse_pe(data)


class BothDirectoryGuestTests(unittest.TestCase):
    def test_authored_guest_switch_and_restart_all_engines(self):
        image = guest()
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image, return_from_entry=True)
        for backend in backends():
            cpu = create_pe_cpu(image, return_from_entry=True, backend=backend,
                                files=FILES, file_tree=True)
            try:
                cpu.memory.write(IMAGE_BASE+0x3000, b"!"*0x1c0)
                cpu.run(1000)
                for addr, raw, capacity in (
                    (0x3000, both_records(ROOT_ENTRIES[:1], ROOT_IDS[:1]), 112),
                    (0x3070, extended(ROOT_ENTRIES[1:], ROOT_IDS[1:]), 200),
                    (0x3140, both_records(ROOT_ENTRIES[:1], ROOT_IDS[:1]), 112),
                ):
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+addr, capacity),
                                     raw + b"!"*(capacity-len(raw)))
                self.assertEqual(struct.unpack("<5I", cpu.memory.read(IMAGE_BASE+0x31c0, 20)),
                                 (1, 1, 0, 1, 1))
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()
