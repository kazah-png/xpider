"""Exclusive byte ranges on explicitly authored immutable virtual files."""
import random
import struct
import unittest

from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.vfs import (VirtualFiles, file_services, MAX_RANGE_LOCKS,
                            MAX_FILE_POSITION, FILE_MAP_READ)

HIGH = 0xabad1dea00000000


class RangeLocks(unittest.TestCase):
    def setUp(self):
        self.table = VirtualFiles({"d/a": bytes(range(64)), "d/b": bytes(range(64))}, tree=True)
        self.h = self.table.open("d/a")
        self.other = self.table.open("D/A")
        self.alias, _ = self.table.duplicate(self.h)
        self.b = self.table.open("d/b")
        self.mem = Memory()
        self.mem.map(0x1000, 0x1000, "rw")
        self.errors = [123]
        self.api = file_services(self.table, self.mem, set_last_error=self.errors.append)

    def call(self, name, *args):
        return self.api["kernel32.dll", name](*args)

    def change(self, handle, offset, length, unlock=False):
        result = self.call("UnlockFile" if unlock else "LockFile", handle,
                           HIGH | (offset & 0xffffffff), HIGH | (offset >> 32),
                           HIGH | (length & 0xffffffff), HIGH | (length >> 32))
        return 0 if result else self.errors[-1]

    def read_at(self, handle, offset, size):
        self.mem.write(0x1100, b"!"*128)
        self.mem.write(0x1200, b"?"*8)
        self.mem.write(0x1300, struct.pack("<4Q", 1, 2, offset, 0))
        before = self.mem.read(0x1000, 0x1000)
        pos = self.table.seek(handle, 0, 1, allow_past_end=True)
        counters = self.table.read_io_counters()
        ret = self.call("ReadFile", handle, 0x1100, HIGH|size, 0x1200, 0x1300)
        if not ret:
            self.assertEqual(self.mem.read(0x1000, 0x1000), before)
            self.assertEqual(self.table.seek(handle, 0, 1, allow_past_end=True), pos)
            self.assertEqual(self.table.read_io_counters(), counters)
            return self.errors[-1]
        data = bytes(range(64))[offset:offset+size]
        self.assertEqual(self.mem.read(0x1100, 128), data+b"!"*(128-len(data)))
        self.assertEqual(self.mem.read(0x1200, 8), struct.pack("<I", len(data))+b"?"*4)
        self.assertEqual(self.mem.read(0x1300, 32), struct.pack("<4Q", 0,len(data),offset+len(data),0))
        self.assertEqual(self.table.read_io_counters(), (counters[0]+1,counters[1]+len(data)))
        return 0

    def test_exact_ranges_and_read_lifetime(self):
        self.assertEqual(self.change(self.h, 8, 8), 0)
        self.assertEqual(self.change(self.alias, 16, 8), 0)
        self.assertEqual(self.change(self.other, 7, 2), 33)
        self.assertEqual(self.change(self.alias, 9, 1), 33)
        self.assertEqual(self.change(self.other, 24, 8), 0)
        self.assertEqual(self.change(self.alias, 8, 16, True), 158)
        self.assertEqual(self.change(self.other, 8, 8, True), 158)
        self.assertEqual(self.read_at(self.alias, 8, 16), 0)
        self.assertEqual(self.read_at(self.alias, 23, 2), 33)
        self.assertEqual(self.read_at(self.other, 7, 2), 33)
        self.assertEqual(self.read_at(self.other, 0, 8), 0)
        self.assertEqual(self.read_at(self.other, 8, 0), 0)
        self.assertEqual(self.read_at(self.b, 8, 32), 0)
        # Reopening gives an independent identity even though the bytes
        # and path are identical. Closing a numeric alias retains locks.
        reopen, err = self.table.reopen_file(self.h, readable=True, read_attributes=True, share=7)
        self.assertEqual(err, 0)
        self.assertEqual(self.table.close(self.h), 1)
        self.assertEqual(self.read_at(reopen, 8, 1), 33)
        self.assertEqual(self.change(self.alias, 8, 8, True), 0)
        self.assertEqual(self.read_at(reopen, 8, 8), 0)
        self.assertEqual(self.table.close(self.alias), 1)
        self.assertEqual(self.read_at(reopen, 16, 8), 0)
        self.assertEqual(self.read_at(reopen, 24, 1), 33)
        self.assertEqual(self.table.close(self.other), 1)
        self.assertEqual(self.read_at(reopen, 24, 1), 0)

    def test_errors_quota_wide_offsets_and_mapping(self):
        meta = self.table.open("d/a", readable=False)
        directory, _ = self.table.open_directory("d", list_directory=True)
        mapping, _ = self.table.create_mapping(self.h, 0)
        for h, error in ((0,6),(meta,5),(directory,5),(mapping,6)):
            self.assertEqual(self.change(h, 0, 1), error)
            self.assertEqual(self.change(h, 0, 1, True), error)
        for offset, length in ((0,0),(2**63,1),(MAX_FILE_POSITION,2),(0,2**64-1)):
            self.assertEqual(self.change(self.h, offset,length),87)
        self.assertEqual(self.change(self.h, MAX_FILE_POSITION, 1),0)
        self.assertEqual(self.change(self.other, MAX_FILE_POSITION, 1),33)
        self.assertEqual(self.change(self.alias, MAX_FILE_POSITION, 1, True),0)
        self.assertEqual(self.change(self.h, 2**32-1, 2**32+3),0)
        self.assertEqual(self.change(self.other, 2**33, 1),33)
        self.assertEqual(self.change(self.alias, 2**32-1, 2**32+3, True),0)
        self.assertEqual(self.change(self.h, 0, 64),0)
        # Already immutable views remain independent of synchronous locks.
        view, error = self.table.map_view(self.mem, mapping, 0, 0, access=FILE_MAP_READ)
        self.assertEqual(error,0)
        self.assertEqual(self.mem.read(view,64),bytes(range(64)))
        for i in range(MAX_RANGE_LOCKS-1):
            self.assertEqual(self.change(self.h, 128+2*i, 1),0)
        self.assertEqual(self.change(self.other, 2000,1),8)
        self.assertEqual(self.change(self.other, 0,1),33)
        self.assertEqual(self.change(self.alias,128,1,True),0)
        self.assertEqual(self.change(self.other,2000,1),0)
        self.assertEqual(self.table.close(self.h),1)
        self.assertEqual(self.change(self.alias,2001,1),8)
        self.assertEqual(self.table.close(self.alias),1)
        self.assertEqual(self.change(self.other,0,64),0)
        self.assertEqual(self.read_at(self.b,0,64),0)
        self.assertEqual(self.mem.read(view,64),bytes(range(64)))

    def test_seeded_interval_ledger(self):
        rng = random.Random(14714)
        owners = (self.h, self.other, self.b)
        keys = {self.h:0, self.other:0,self.b:1}
        locks = []
        for i in range(4096):
            owner = rng.choice(owners)
            offset = rng.randrange(80)
            n = rng.randrange(1,16)
            if i%4 == 0:
                if locks and rng.randrange(2):
                    owner, offset, n = rng.choice(locks)
                target = (owner,offset,n)
                result = 0 if target in locks else 158
                self.assertEqual(self.change(owner,offset,n,True),result)
                if not result: locks.remove(target)
            elif i%4 == 1:
                conflict = any(keys[h]==keys[owner] and a<offset+n and offset<a+w for h,a,w in locks)
                self.assertEqual(self.change(owner,offset,n),33 if conflict else 0)
                if not conflict: locks.append((owner,offset,n))
            else:
                end = min(offset+n,64)
                conflict = end>offset and any(h!=owner and keys[h]==keys[owner]
                                             and a<end and offset<a+w for h,a,w in locks)
                expected = 33 if conflict else 38 if offset>=64 else 0
                self.assertEqual(self.read_at(owner,offset,n),expected)
        for h,a,w in locks:
            self.assertEqual(self.change(h,a,w,True),0)

    def test_sequential_rejection_has_no_publication(self):
        self.assertEqual(self.change(self.h,4,4),0)
        self.table.seek(self.other,3)
        self.mem.write(0x1100,b"!"*16)
        self.mem.write(0x1200,b"?"*8)
        self.assertEqual(self.call("ReadFile",self.other,0x1100,2,0x1200,0),0)
        self.assertEqual(self.errors[-1],33)
        self.assertEqual(self.table.read(self.other,2),None)
        self.assertEqual(self.table.seek(self.other,0,1),3)
        self.assertEqual(self.table.read_io_counters(),(0,0))
        self.assertEqual(self.mem.read(0x1100,16),b"!"*16)
        self.assertEqual(self.mem.read(0x1200,8),b"?"*8)
        self.assertEqual(self.call("ReadFile",self.other,0x1100,1,0x1200,0),1)
        self.assertEqual(self.table.seek(self.other,0,1),4)
        self.assertEqual(self.mem.read(0x1100,1),b"\x03")

    def test_flat_aliases_and_unrelated_paths(self):
        table = VirtualFiles({"a": b"abcdef", "b": b"abcdef"})
        h = table.open("folder/A")
        other = table.open("a")
        alias, _ = table.duplicate(h)
        b = table.open("b")
        self.assertEqual(table.range_lock(h, 2, 4), 0)
        self.assertEqual(table.read_checked(other, 3), (None, 33))
        self.assertEqual(table.read_checked(b, 6), (b"abcdef", 0))
        self.assertEqual(table.read_checked(alias, 6), (b"abcdef", 0))
        self.assertEqual(table.close(h), 1)
        self.assertEqual(table.read_checked(other, 6), (None, 33))
        self.assertEqual(table.close(alias), 1)
        self.assertEqual(table.read_checked(other, 6), (b"abcdef", 0))

    def test_authored_fifth_slot_and_repeated_imports(self):
        code=bytearray.fromhex("48 83 ec 28")
        def rel(op,target):
            code.extend(bytes.fromhex(op))
            code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        # Lock an entire range above 2^32 using the fifth argument,
        # reject overlap through a second open; then exact unlock.
        for i,(h,thunk) in enumerate(((0x20000,0x2200),(0x20001,0x2240),
                                      (0x20000,0x2208),(0x20001,0x2240),
                                      (0x20001,0x2248))):
            code.extend(b"\xb9"+struct.pack("<I",h))
            code.extend(bytes.fromhex("ba 01 00 00 00 45 31 c0 45 31 c9"
                                      " c7 44 24 20 01 00 00 00"))
            rel("ff 15",thunk)
            rel("89 05",0x3100+4*i)
        code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
        image,_=fixture("kernel32.dll",("LockFile","UnlockFile"),bytes(code))
        with self.assertRaises(PEExecutionError): create_pe_cpu(image)
        for backend in backends():
            cpu=create_pe_cpu(image, files={"a":b"abc"},return_from_entry=True,backend=backend)
            try:
                self.assertEqual(cpu.files.open("a"),0x20000)
                self.assertEqual(cpu.files.open("a"),0x20001)
                cpu.run(1000)
                self.assertEqual(struct.unpack("<5I",cpu.memory.read(IMAGE_BASE+0x3100,20)),
                                 (1,0,1,1,1))
                self.assertEqual(cpu.files.range_lock(0x20000,1,2**32),0)
            finally:
                if cpu.native_runner is not None: cpu.native_runner.close()
