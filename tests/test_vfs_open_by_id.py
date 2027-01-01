"""Fresh immutable manifest opens using the published 64/128-bit identities."""
import itertools
import struct
import unittest

from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.vfs import (VirtualFiles, file_services, INVALID_HANDLE,
                            MAX_FILE_HANDLES, MAX_DIRECTORY_HANDLES, FILE_FLAG_BACKUP_SEMANTICS)

READ, DATA, ATTR = 0x80000000, 1, 0x80
BACKUP = FILE_FLAG_BACKUP_SEMANTICS
OUT, HIGH = 0x10000, 0xfacebeef00000000
NAME = "OpenFileById"


def descriptor(index, kind=2, size=24):
    return struct.pack("<II", size, kind) + index.to_bytes(16, "little")


class OpenByIdTests(unittest.TestCase):
    def make(self, tree=False):
        self.table = VirtualFiles({"d/a": b"abcdef", "other/a": b"abcdef", "z": b""} if tree
                                  else {"a": b"abcdef", "b": b"abcdef", "z": b""},
                                  tree=tree, directories=("empty",) if tree else ())
        self.mem = Memory()
        self.mem.map(OUT, 512, "rw", b"!"*512)
        self.errors = []
        self.api = file_services(self.table, self.mem, set_last_error=self.errors.append)

    def call(self, name, *args):
        return self.api["kernel32.dll", name](*args)

    def index(self, handle):
        self.assertEqual(self.call("GetFileInformationByHandleEx", handle, 18, OUT+128, 24), 1)
        return int.from_bytes(self.mem.read(OUT+136, 16), "little")

    def by_id(self, hint, index, access=READ, share=1, flags=0, kind=2):
        self.mem.write(OUT+1, descriptor(index, kind))
        return self.call(NAME, hint, OUT+1, HIGH|access, HIGH|share, 0, HIGH|flags)

    def test_roundtrip_file_ids_independent_cursor_and_cwd(self):
        for tree in (False, True):
            self.make(tree)
            a = self.table.open("d/a" if tree else "a")
            b = self.table.open("other/a" if tree else "b")
            z = self.table.open("z")
            ids = [self.index(h) for h in (a, b, z)]
            self.assertEqual(len(set(ids)), 3)
            self.assertEqual(self.table.read(a, 2), b"ab")
            if tree:
                self.assertEqual(self.table.change_directory("other"), 0)
                hint, err = self.table.open_directory(".")
                self.assertEqual(err, 0)
            else:
                hint = b
            self.assertEqual(self.table.close(a), 1)
            for i, index in enumerate(ids):
                for kind in (0, 2):
                    # FileIdType ignores the unused eight-byte union tail.
                    encoded = index | ((0xdecafbad << 64) if kind == 0 else 0)
                    handle = self.by_id(hint, encoded, kind=kind)
                    self.assertNotEqual(handle, INVALID_HANDLE)
                    self.assertEqual(self.index(handle), index)
                    self.assertEqual(self.table.read(handle, 100), b"abcdef" if i < 2 else b"")
                    self.assertEqual(self.table.close(handle), 1)
            self.assertEqual(self.table.read(b, 3), b"abc")
            self.assertEqual(self.table.read(z, 3), b"")
            self.assertEqual(self.errors, [])

    def test_all_two_way_share_masks_and_independent_metadata_rights(self):
        self.make()
        for old, new, old_share, new_share in itertools.product((0, DATA, ATTR, READ),
                              (0, DATA, ATTR, READ), range(8), range(8)):
            old_data = bool(old & (DATA|READ))
            old_attr = bool(old & (ATTR|READ))
            wanted = bool(new & (DATA|READ))
            h, error = self.table.open_checked("a", readable=old_data,
                read_attributes=old_attr, share=old_share)
            self.assertEqual(error, 0)
            hint = self.table.open("b", readable=False)
            idx = self.index(h)
            before, errors = self.table._next_handle, len(self.errors)
            result = self.by_id(hint, idx, new, new_share)
            if ((wanted and not old_share&1 and old_data)
                    or (old_data and not new_share&1 and wanted)):
                self.assertEqual(result, INVALID_HANDLE)
                self.assertEqual(self.errors[errors:], [32])
                self.assertEqual(self.table._next_handle, before)
            else:
                self.assertEqual(result, before)
                self.assertEqual(self.index(result), idx)
                self.assertEqual(self.table.read(result, 1), b"a" if wanted else None)
                self.assertEqual(len(self.errors), errors)
                self.assertEqual(self.table.close(result), 1)
            self.assertEqual(self.table.close(h), 1)
            self.assertEqual(self.table.close(hint), 1)

    def test_directory_id_root_empty_and_independent_enumeration(self):
        self.make(True)
        root, err = self.table.open_directory(".", list_directory=True)
        self.assertEqual(err, 0)
        empty, err = self.table.open_directory("empty", read_attributes=True)
        self.assertEqual(err, 0)
        d, err = self.table.open_directory("d", list_directory=True)
        self.assertEqual(err, 0)
        root_id, empty_id, d_id = [self.index(x) for x in (root, empty, d)]
        self.assertNotEqual(root_id, empty_id)
        self.assertNotEqual(self.by_id(root, d_id, flags=BACKUP), INVALID_HANDLE)
        from xpider_emu.vfs import FILE_FULL_DIRECTORY_INFO
        def read(h):
            return self.call("GetFileInformationByHandleEx", h, FILE_FULL_DIRECTORY_INFO,
                             OUT+200, 300)
        self.assertEqual(read(d), 1)
        self.assertEqual(read(d), 0)
        fresh = self.by_id(empty, d_id, flags=BACKUP)
        self.assertEqual(read(fresh), 1)
        self.assertEqual(read(fresh), 0)
        self.assertEqual(self.table.read(fresh, 1), None)
        self.assertEqual(self.by_id(root, d_id), INVALID_HANDLE)
        self.assertEqual(self.errors[-1], 5)
        for i in (root_id, empty_id):
            opened = self.by_id(d, i, ATTR, 0, BACKUP, kind=0)
            self.assertNotEqual(opened, INVALID_HANDLE)
            self.assertEqual(self.index(opened), i)
            self.assertEqual(self.table.close(opened), 1)
        self.assertEqual(self.table.close(fresh), 1)

    def test_malformed_descriptors_wrong_hints_and_no_allocation(self):
        self.make(True)
        h = self.table.open("d/a")
        idx = self.index(h)
        mapping, err = self.table.create_mapping(h, 0)
        self.assertEqual(err, 0)
        closed = self.table.open("z")
        self.table.close(closed)
        before = self.table._next_handle
        self.mem.map(0x20000, 23, "r", descriptor(idx)[:23])
        self.mem.map((1<<64)-24, 24, "r", descriptor(idx))
        for ptr in (0, 0x20000, (1<<64)-23):
            self.assertEqual(self.call(NAME,h,ptr,READ,1,0,0), INVALID_HANDLE)
            self.assertEqual(self.errors[-1], 87)
        for kind, size, number, expected in ((1,24,idx,87),(3,24,idx,87),(2,23,idx,87),
                                   (2,25,idx,87),(2,24,0,87),(2,24,1<<64|idx,2)):
            self.mem.write(OUT, descriptor(number,kind,size))
            self.assertEqual(self.call(NAME,h,OUT,READ,1,0,0), INVALID_HANDLE)
            self.assertEqual(self.errors[-1], expected)
        for hint in (0, mapping, closed, INVALID_HANDLE, h|HIGH):
            self.assertEqual(self.by_id(hint,idx), INVALID_HANDLE)
            self.assertEqual(self.errors[-1], 6)
        for access, share, security, flags in ((0x40000000,1,0,0),(READ,8,0,0),
                                                (READ,1,1,0),(READ,1,0,1),(READ,1,0,BACKUP)):
            self.mem.write(OUT,descriptor(idx))
            self.assertEqual(self.call(NAME,h,OUT,access,share,security,flags),INVALID_HANDLE)
            self.assertEqual(self.errors[-1],87)
        self.assertEqual(self.table._next_handle,before)
        self.assertEqual(self.table.seek(h,0,1),0)
        valid = self.call(NAME,h,(1<<64)-24,READ,1,0,0)
        self.assertEqual(valid,before)

    def test_quotas_duplicates_and_range_lock_identity(self):
        self.make()
        h = self.table.open("a")
        idx = self.index(h)
        self.assertEqual(self.table.range_lock(h,0,3),0)
        opened = self.by_id(h,idx)
        self.assertEqual(self.table.read(opened,2),None)
        alias,error = self.table.duplicate(h)
        self.assertEqual(error,0)
        self.table.close(h)
        self.assertEqual(self.table.read(opened,2),None)
        self.table.close(alias)
        self.assertEqual(self.table.read(opened,2),b"ab")
        more = [self.by_id(opened,idx,0,0) for _ in range(MAX_FILE_HANDLES-1)]
        self.assertNotIn(INVALID_HANDLE,more)
        before = self.table._next_handle
        self.assertEqual(self.by_id(opened,idx,0,0),INVALID_HANDLE)
        self.assertEqual(self.errors[-1],8)
        self.assertEqual(self.table._next_handle,before)
        self.table.close(more.pop())
        self.assertEqual(self.by_id(opened,idx,0,0),before)
        self.make(True)
        root,error = self.table.open_directory(".")
        self.assertEqual(error,0)
        idx = self.index(root)
        more = [self.by_id(root,idx,0,0,BACKUP) for _ in range(MAX_DIRECTORY_HANDLES-1)]
        self.assertNotIn(INVALID_HANDLE,more)
        before = self.table._next_handle
        self.assertEqual(self.by_id(root,idx,0,0,BACKUP),INVALID_HANDLE)
        self.assertEqual(self.errors[-1],4)
        self.assertEqual(self.table._next_handle,before)

    def test_authored_six_arguments_repeat_and_rejected_security_slot(self):
        code=bytearray.fromhex("48 83 ec 38")
        def rel(op,target):
            code.extend(bytes.fromhex(op))
            code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        def emit(s):code.extend(bytes.fromhex(s))
        def slot(off,n):emit("48 c7 44 24 "+f"{off:02x} "+struct.pack("<I",n).hex())
        # Second stack slot selects directory, first must be null.
        for i,(security,flags) in enumerate(((1,0),(0,0),(0,BACKUP))):
            emit("b9 00 00 02 00")
            rel("48 8d 15",0x3100 if i<2 else 0x3120)
            emit("41 b8 00 00 00 80 41 b9 01 00 00 00")
            slot(0x20,security);slot(0x28,flags)
            rel("ff 15",0x2200 if i<2 else 0x2240)
            rel("48 89 05",0x3180+8*i)
        emit("48 83 c4 38 31 c0 c3")
        image,_=fixture("kernel32.dll",(NAME,),bytes(code))
        with self.assertRaises(PEExecutionError):create_pe_cpu(image)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,backend=backend,
                              files={"d/a":b"abc"},file_tree=True)
            try:
                h=cpu.files.open("d/a")
                self.assertEqual(h,0x20000)
                file_id=int.from_bytes(cpu.files.information(h,18)[0][8:],"little")
                root,error=cpu.files.open_directory(".")
                self.assertEqual(error,0)
                dir_id=int.from_bytes(cpu.files.information(root,18)[0][8:],"little")
                cpu.memory.write(IMAGE_BASE+0x3100,descriptor(file_id))
                cpu.memory.write(IMAGE_BASE+0x3120,descriptor(dir_id,0))
                cpu.run(1000)
                expected=(INVALID_HANDLE,0x20002,0x20003)
                self.assertEqual(struct.unpack("<3Q",cpu.memory.read(IMAGE_BASE+0x3180,24)),expected)
                self.assertEqual(cpu.files.read(expected[1],3),b"abc")
                self.assertEqual(cpu.files.information(expected[2],18),cpu.files.information(root,18))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
