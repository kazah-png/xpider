"""Checked lexical paths on the fixed synthetic C: drive."""
import struct
import unittest

from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.heap import GuestHeap, memory_services, memory_service_placeholders
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

OUT = 0x51000000
HIGH = 0xfedcba9800000000
PATHS = (
    ("GetWindowsDirectory", r"C:\Windows"),
    ("GetSystemWindowsDirectory", r"C:\Windows"),
    ("GetSystemDirectory", r"C:\Windows\System32"),
)


class SystemDirectoryTests(unittest.TestCase):
    def setUp(self):
        self.mem = Memory()
        self.mem.map(OUT, 256, "rw", b"!" * 256)
        self.errors = [42]
        self.api = memory_services(GuestHeap(self.mem), set_last_error=self.errors.append)

    def test_exact_sizes_and_shortage_preserve_outputs(self):
        for name, path in PATHS:
            for suffix in ("A", "W"):
                call = self.api["kernel32.dll", name + suffix]
                width = 2 if suffix == "W" else 1
                expected = path.encode("utf-16-le" if width == 2 else "ascii") + bytes(width)
                required = len(path) + 1
                for n in range(required):
                    self.mem.write(OUT, b"!" * 256)
                    self.assertEqual(call(OUT + 1, n), required)
                    self.assertEqual(call(0, HIGH | n), required)
                    self.assertEqual(self.mem.read(OUT, 256), b"!" * 256)
                    self.assertEqual(self.errors, [42])
                for n in (required, required + 1, 0xffffffff, HIGH | required):
                    self.mem.write(OUT, b"!" * 256)
                    self.assertEqual(call(OUT + 1, n), required-1)
                    self.assertEqual(self.mem.read(OUT, 256), b"!" + expected + b"!"*(255-len(expected)))
                    self.assertEqual(self.errors, [42])

    def test_invalid_span_and_type_never_partially_write(self):
        self.mem.map(0x60000000, 256, "r", b"?" * 256)
        self.mem.map(0x61000000, 8, "rw", b"?" * 8)
        self.mem.map(0x61000008, 64, "rw", b"?" * 64)
        for name, path in PATHS:
            for suffix in ("A", "W"):
                call = self.api["kernel32.dll", name + suffix]
                size = (len(path)+1) * (2 if suffix == "W" else 1)
                for pointer in (0, -1, True, 1<<64, 0x60000000, 0x61000000,
                                OUT+256-size+1, 2**64-size+1, []):
                    self.assertEqual(call(pointer, len(path)+1), 0)
                    self.assertEqual(self.errors[-1], 87)
                for capacity in (True, -1, 1<<64, None, []):
                    self.assertEqual(call(OUT, capacity), 0)
                    self.assertEqual(self.errors[-1], 87)
                self.assertEqual(self.mem.read(OUT, 256), b"!" * 256)
                self.assertEqual(self.mem.read(0x61000000, 8), b"?" * 8)
                self.assertEqual(self.mem.read(0x61000008, 64), b"?" * 64)

    def test_last_byte_and_write_only_regions(self):
        writes = []
        self.mem.add_write_hook(lambda addr, size: writes.append((addr, size)))
        for i, (name, path) in enumerate(PATHS):
            for wide in (False, True):
                payload = path.encode("utf-16-le" if wide else "ascii") + bytes(2 if wide else 1)
                ptr = 0x70000000 + 0x1000*(2*i + int(wide))
                self.mem.map(ptr, len(payload), "w", b"!"*len(payload))
                call = self.api["kernel32.dll", name+("W" if wide else "A")]
                self.assertEqual(call(ptr, 0xffffffff), len(path))
                self.assertEqual(writes[-1], (ptr, len(payload)))
                self.assertEqual(self.mem.permissions_at(ptr), "w")
        path = PATHS[-1][1]
        data = path.encode("utf-16-le")+b"\0\0"
        top = 2**64-len(data)
        self.mem.map(top, len(data), "rw")
        self.assertEqual(self.api["kernel32.dll", "GetSystemDirectoryW"](top,len(path)+1),len(path))
        self.assertEqual(self.mem.read(top,len(data)),data)

    def test_independent_mapping_and_placeholder_registry(self):
        other = Memory()
        other.map(OUT, 256, "rw")
        other.map(0x7ff000000000, 4096, "r")
        alternate = memory_services(GuestHeap(other))
        for name, path in PATHS:
            for suffix in ("A", "W"):
                key = "kernel32.dll", name+suffix
                self.assertIn(key, memory_service_placeholders())
                self.assertEqual(self.api[key](OUT, 256), len(path))
                self.assertEqual(alternate[key](OUT, 256), len(path))
                n = (len(path)+1)*(2 if suffix == "W" else 1)
                self.assertEqual(self.mem.read(OUT,n), other.read(OUT,n))

    def test_repeated_named_guest_imports_all_engines(self):
        for suffix, width in (("A",1),("W",2)):
            names = tuple(name+suffix for name,_ in PATHS)
            code = bytearray.fromhex("48 83 ec 28")
            def emit(s): code.extend(bytes.fromhex(s))
            def rel(op,target):
                emit(op)
                code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
            for group in range(2):
                for i, (_, path) in enumerate(PATHS):
                    if group:
                        rel("48 8d 0d",0x3400+i*64)
                        emit("ba")
                        code.extend(struct.pack("<I",len(path)+1))
                    else:
                        emit("31 c9 31 d2")
                    rel("ff 15",0x2200+group*0x40+i*8)
                    rel("89 05",0x3100+(group*3+i)*4)
            emit("48 83 c4 28 31 c0 c3")
            image,_ = fixture("kernel32.dll", names, bytes(code))
            with self.assertRaises(PEExecutionError):
                create_pe_cpu(image)
            for backend in backends():
                cpu=create_pe_cpu(image,return_from_entry=True,win32_memory=True,
                                  backend=backend, services=memory_service_placeholders())
                try:
                    for i in range(3):
                        cpu.memory.map(IMAGE_BASE+0x3400+i*64,64,"rw",b"!"*64)
                    cpu.run(1000)
                    expected = tuple(len(path)+1 for _,path in PATHS)+tuple(len(path) for _,path in PATHS)
                    self.assertEqual(struct.unpack("<6I",cpu.memory.read(IMAGE_BASE+0x3100,24)),expected)
                    for i,(_,path) in enumerate(PATHS):
                        data=path.encode("ascii" if width==1 else "utf-16-le")+bytes(width)
                        self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3400+i*64,64),data+b"!"*(64-len(data)))
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()
