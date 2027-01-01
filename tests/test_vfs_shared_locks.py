"""Nonblocking shared and exclusive byte range arbitration."""
import random
import struct
import unittest

from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.vfs import VirtualFiles, file_services, MAX_RANGE_LOCKS, MAX_FILE_POSITION

HIGH = 0xa123456700000000
REC = 0x1100


class SharedLocks(unittest.TestCase):
    def setUp(self):
        self.table = VirtualFiles({"a": bytes(range(64)), "b": bytes(range(64))})
        self.h = self.table.open("a")
        self.other = self.table.open("A")
        self.alias, _ = self.table.duplicate(self.h)
        self.b = self.table.open("b")
        self.mem = Memory()
        self.mem.map(0x1000, 0x1000, "rw")
        self.errors = [123]
        self.api = file_services(self.table, self.mem, set_last_error=self.errors.append)

    def change(self, owner, start, size, mode=1, *, unlock=False):
        raw = struct.pack("<4Q", 0x1234, 0xabcd, start, 0)
        self.mem.write(REC, raw)
        args = (owner, HIGH, HIGH | (size & 0xffffffff), HIGH | (size >> 32), REC)
        if unlock:
            ret = self.api["kernel32.dll", "UnlockFileEx"](*args)
        else:
            ret = self.api["kernel32.dll", "LockFileEx"](owner, HIGH | mode, *args[1:])
        self.assertEqual(self.mem.read(REC, 32), raw)
        return 0 if ret else self.errors[-1]

    def test_overlap_release_order_and_reader_lifetime(self):
        self.assertEqual(self.change(self.h, 8, 8, 3), 0)
        self.assertEqual(self.change(self.alias, 8, 8), 0)
        self.assertEqual(self.change(self.alias, 8, 8), 0)
        self.assertEqual(self.change(self.other, 8, 8), 33)
        self.assertEqual(self.table.read_checked(self.other, 8, position=8), (None, 33))
        self.assertEqual(self.table.read_checked(self.alias, 8, position=8), (bytes(range(8,16)), 0))
        self.assertEqual(self.change(self.alias, 8, 8, unlock=True), 0)
        # Exact unlock releases exclusive before either shared overlay.
        self.assertEqual(self.table.read_checked(self.other, 8, position=8), (bytes(range(8,16)), 0))
        self.assertEqual(self.change(self.other, 7, 9), 0)
        self.assertEqual(self.change(self.b, 8, 8, 3), 0)
        self.assertEqual(self.change(self.h, 8, 8, 3), 33)
        self.assertEqual(self.change(self.other, 8, 8, unlock=True), 158)
        self.assertEqual(self.change(self.alias, 8, 8, unlock=True), 0)
        self.assertEqual(self.table.close(self.other), 1)
        self.assertEqual(self.table.close(self.h), 1)
        independent = self.table.open("a")
        self.assertEqual(self.change(independent, 8, 8, 3), 33)
        self.assertEqual(self.table.close(self.alias), 1)
        self.assertEqual(self.change(independent, 8, 8, 3), 0)

    def test_shared_ranges_do_not_block_guest_read_publication(self):
        self.assertEqual(self.change(self.h, 2, 8), 0)
        self.assertEqual(self.change(self.other, 5, 4), 0)
        self.assertEqual(self.change(self.h, 10, 4, 3), 0)
        read = self.api["kernel32.dll", "ReadFile"]
        self.table.seek(self.other, 4)
        self.mem.write(0x1200, b"!"*16)
        self.mem.write(0x1300, b"?"*8)
        self.assertEqual(read(self.other, 0x1200, 6, 0x1300, 0), 1)
        self.assertEqual(self.mem.read(0x1200,16), bytes(range(4,10))+b"!"*10)
        self.assertEqual(self.mem.read(0x1300,8), struct.pack("<I",6)+b"?"*4)
        before = self.mem.read(0x1000,0x1000)
        self.assertEqual(read(self.other,0x1200,1,0x1300,0),0)
        self.assertEqual(self.errors[-1],33)
        self.assertEqual(self.mem.read(0x1000,0x1000),before)
        self.assertEqual(self.table.seek(self.other,0,1),10)
        self.assertEqual(self.table.read_io_counters(),(1,6))
        self.assertEqual(self.change(self.alias,10,4,unlock=True),0)
        self.assertEqual(read(self.other,0x1200,4,0x1300,0),1)
        self.assertEqual(self.mem.read(0x1200,4),bytes(range(10,14)))
        self.assertEqual(self.table.read_io_counters(),(2,10))

    def test_random_per_byte_ledger(self):
        rng = random.Random(420021)
        handles = (self.h, self.alias, self.other, self.b)
        identity = {self.h: 0, self.alias: 0, self.other: 1, self.b: 2}
        records = []
        for i in range(4096):
            handle = rng.choice(handles)
            owner = identity[handle]
            start = rng.randrange(64)
            size = rng.randrange(1, 17)
            span = set(range(start, start + size))
            if i % 4 == 0:
                if records and rng.randrange(2):
                    owner, start, size, _ = rng.choice(records)
                    handle = rng.choice([h for h in handles if identity[h] == owner])
                matches = [(not mode, j) for j, (o, a, n, mode) in enumerate(records)
                           if (o, a, n) == (owner, start, size)]
                self.assertEqual(self.change(handle, start, size, unlock=True), 0 if matches else 158)
                if matches:
                    records.pop(min(matches)[1])
            elif i % 4 in (1, 2):
                exclusive = rng.randrange(2) == 1
                conflict = any((o == 2) == (owner == 2) and span.intersection(range(a, a+n))
                               and (exclusive or (mode and o != owner))
                               for o, a, n, mode in records)
                expected = 33 if conflict else 8 if len(records) == MAX_RANGE_LOCKS else 0
                self.assertEqual(self.change(handle, start, size, 1+2*exclusive), expected)
                if not expected:
                    records.append((owner,start,size,exclusive))
            else:
                wanted = bytes(range(64))[start:start+size]
                conflict = any((o == 2) == (owner == 2) and o != owner and mode
                               and set(range(start,start+len(wanted))).intersection(range(a,a+n))
                               for o,a,n,mode in records)
                self.assertEqual(self.table.read_checked(handle, size, advance=False, position=start),
                                 (None,33) if conflict else (wanted,0))

    def test_bounds_quota_and_legacy_interop(self):
        self.assertEqual(self.change(self.h, MAX_FILE_POSITION, 1), 0)
        self.assertEqual(self.change(self.other, MAX_FILE_POSITION, 1), 0)
        self.assertEqual(self.change(self.other, MAX_FILE_POSITION, 2), 87)
        self.assertEqual(self.change(self.h, 2**63, 1), 87)
        self.assertEqual(self.change(self.h, 0, 0), 87)
        self.assertEqual(self.change(self.h, 0, 2**32+1, 3), 0)
        # Legacy exact unlock and exclusive acquisition share the ledger.
        self.assertEqual(self.api["kernel32.dll","UnlockFile"](self.alias,0,0,1,1), 1)
        self.assertEqual(self.api["kernel32.dll","LockFile"](self.other,0,0,1,0), 1)
        self.assertEqual(self.change(self.other,0,1,unlock=True), 0)
        for _ in range(MAX_RANGE_LOCKS-2):
            self.assertEqual(self.change(self.h, 0, 1), 0)
        self.assertEqual(self.change(self.other, 0, 1), 8)
        self.assertEqual(self.change(self.other, 0, 1, 3), 33)
        self.assertEqual(self.change(self.h, 0, 1, unlock=True), 0)
        self.assertEqual(self.change(self.other, 0, 1), 0)

    def test_malformed_records_are_nonmutating(self):
        self.assertEqual(self.change(self.h, 7, 2), 0)
        self.mem.map(0x3000, 32, "w")
        self.mem.map(0x4000, 16, "r")
        self.mem.map(0x4010, 16, "r")
        self.mem.write(REC, struct.pack("<4Q", 7, 8, 7, 1))
        lock = self.api["kernel32.dll","LockFileEx"]
        unlock = self.api["kernel32.dll","UnlockFileEx"]
        for flags, reserved, pointer in ((1,0,REC),(0,0,REC),(2,0,REC),(7,0,REC),
                                         (1,1,REC),(1,0,0),(1,0,0x3000),(1,0,0x4000),
                                         (1,0,0x1ff0),(1,0,2**64-16)):
            self.assertEqual(lock(self.h,flags,reserved,2,0,pointer),0)
            self.assertEqual(self.errors[-1],87)
            self.assertEqual(unlock(self.h,reserved,2,0,pointer),0)
            self.assertEqual(self.errors[-1],87)
        self.mem.write(REC, struct.pack("<4Q", 7, 8, 7, 0))
        meta = self.table.open("a", readable=False)
        self.assertEqual(lock(meta,1,0,2,0,REC),0)
        self.assertEqual(self.errors[-1],5)
        self.assertEqual(lock(0,1,0,2,0,REC),0)
        self.assertEqual(self.errors[-1],6)
        self.assertEqual(self.change(self.other,7,2,3),33)
        self.assertEqual(self.change(self.h,7,2,unlock=True),0)
        self.assertEqual(self.change(self.other,7,2,3),0)

    def test_authored_fifth_and_sixth_slots_all_engines(self):
        code = bytearray.fromhex("48 83 ec 38")
        def rel(op,target):
            code.extend(bytes.fromhex(op))
            code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        for i,(h,flags,is_unlock) in enumerate(((0x20000,1,False),(0x20001,3,False),
                                                 (0x20001,1,False),(0x20000,0,True),
                                                 (0x20001,0,True),(0x20001,3,False))):
            code.extend(b"\xb9"+struct.pack("<I",h))
            if is_unlock:
                code.extend(bytes.fromhex("31 d2 41 b8 02 00 00 00 45 31 c9"))
                rel("48 8d 05",0x3140)
                code.extend(bytes.fromhex("48 89 44 24 20"))
                rel("ff 15",0x2208)
            else:
                code.extend(b"\xba"+struct.pack("<I",flags))
                code.extend(bytes.fromhex("45 31 c0 41 b9 02 00 00 00 c7 44 24 20 00 00 00 00"))
                rel("48 8d 05",0x3140)
                code.extend(bytes.fromhex("48 89 44 24 28"))
                rel("ff 15",0x2200)
            rel("89 05",0x3100+4*i)
        code.extend(bytes.fromhex("48 83 c4 38 31 c0 c3"))
        image,_ = fixture("kernel32.dll", ("LockFileEx","UnlockFileEx"),bytes(code))
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image)
        for backend in backends():
            cpu = create_pe_cpu(image, files={"a":b"abc"},return_from_entry=True,backend=backend)
            try:
                self.assertEqual(cpu.files.open("a"),0x20000)
                self.assertEqual(cpu.files.open("a"),0x20001)
                raw = struct.pack("<4Q",1,2,2**32+7,0)
                cpu.memory.write(IMAGE_BASE+0x3140,raw)
                cpu.run(1000)
                self.assertEqual(struct.unpack("<6I",cpu.memory.read(IMAGE_BASE+0x3100,24)),
                                 (1,0,1,1,1,1))
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3140,32),raw)
                self.assertEqual(cpu.files.range_lock(0x20000,2**32+7,2),33)
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()
