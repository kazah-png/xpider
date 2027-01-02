"""One descriptive CPU set for the fixed, cooperative guest topology."""
import random
import struct
import unittest

from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.heap import GuestHeap, memory_services, memory_service_placeholders
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

KEY = ("kernel32.dll", "GetSystemCpuSetInformation")
OUT, LENGTH = 0x51000000, 0x51000080
HIGH, CURRENT = 0xfacebeef00000000, (1 << 64)-1
# Header DWORDs: size, kind, ID; all remaining group/index/flag/tag bytes zero.
RECORD = struct.pack("<III", 32, 0, 0x100) + bytes(20)


class CpuSetInformationTests(unittest.TestCase):
    def setUp(self):
        self.mem = Memory()
        self.mem.map(OUT, 256, "rw", b"!" * 256)
        self.errors = [42]
        self.api = memory_services(GuestHeap(self.mem), set_last_error=self.errors.append)
        self.call = self.api[KEY]
        self.assertEqual(set(self.api), set(memory_service_placeholders()))

    def test_exact_record_matches_synthetic_topology(self):
        for handle in (0, CURRENT):
            self.mem.write(OUT, b"!" * 256)
            self.assertEqual(self.call(OUT+1, 0xffffffff, LENGTH, handle, HIGH), 1)
            self.assertEqual(self.mem.read(OUT, 34), b"!" + RECORD + b"!")
            self.assertEqual(self.mem.read(LENGTH, 5), b"\x20\0\0\0!")
        self.api["kernel32.dll", "GetCurrentProcessorNumberEx"](OUT+64)
        self.assertEqual(self.mem.read(OUT+65, 4), bytes(3)+b"!")
        self.assertEqual(self.api["kernel32.dll", "GetActiveProcessorCount"](0), 1)
        self.assertEqual(self.errors, [42])

    def test_null_short_and_exact_capacity_seeded(self):
        rng = random.Random(0x435055)
        capacities = list(range(65)) + [rng.randrange(1 << 32) for _ in range(1024)]
        for cap in capacities:
            for dest in (0, OUT+1):
                self.mem.write(OUT, b"!" * 256)
                previous = len(self.errors)
                success = bool(dest and cap >= 32)
                self.assertEqual(self.call(dest, HIGH | cap, LENGTH, CURRENT, HIGH), int(success))
                self.assertEqual(self.mem.read(OUT, 34), b"!" + RECORD + b"!" if success else b"!"*34)
                self.assertEqual(self.mem.read(LENGTH, 5), b"\x20\0\0\0!")
                self.assertEqual(self.errors[previous:], [] if success else [122])

    def test_invalid_args_and_no_partial_publication(self):
        cases = [(OUT,32,LENGTH,bad,0,6) for bad in (1, 0xffffffff, -1, True, 1<<64, [])]
        for bad in (1, 0xffffffff, True, -1, 1<<64, []):
            cases.append((OUT,32,LENGTH,0,bad,87))
        for bad in (True,-1,1<<64,[]):
            cases.extend([(OUT,bad,LENGTH,0,0,87),(bad,32,LENGTH,0,0,87)])
        for out, cap, length in ((OUT,32,0),(OUT,32,True),(OUT,32,LENGTH+125),
                                 (LENGTH-31,32,LENGTH),(LENGTH-1,2,LENGTH),
                                 (OUT+225,32,LENGTH),(OUT+253,4,LENGTH),
                                 ((1<<64)-31,32,LENGTH)):
            cases.append((out,cap,length,0,0,87))
        for out,cap,length,handle,flags,error in cases:
            before = self.mem.read(OUT,256)
            self.assertEqual(self.call(out,cap,length,handle,flags),0)
            self.assertEqual(self.errors[-1],error)
            self.assertEqual(self.mem.read(OUT,256),before)

    def test_write_only_records_and_exact_adjacent_extents(self):
        self.mem.map(OUT+0x1000,32,"w")
        self.mem.map(OUT+0x2000,4,"w")
        self.mem.map(OUT+0x3000,32,"r",b"!"*32)
        self.mem.map(OUT+0x4000,4,"r",b"!"*4)
        top = (1<<64)-32
        self.mem.map(top,32,"rw")
        self.assertEqual(self.call(OUT+0x1000,32,OUT+0x2000),1)
        self.assertEqual(self.call(top,32,LENGTH),1)
        self.assertEqual(self.mem.read(top,32),RECORD)
        self.assertEqual(self.call(LENGTH-32,32,LENGTH),1)
        self.assertEqual(self.mem.read(LENGTH-32,36),RECORD+struct.pack("<I",32))
        for out,cap,length in ((OUT+0x3000,32,LENGTH),(OUT+0x3000,1,LENGTH),
                                (OUT,32,OUT+0x4000),(0,0,OUT+0x4000)):
            before=self.mem.read(OUT,256)
            self.assertEqual(self.call(out,cap,length),0)
            self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.mem.read(OUT,256),before)

    def test_repeated_named_imports_fifth_argument_all_engines(self):
        code=bytearray.fromhex("48 83 ec 28")
        def emit(s):code.extend(bytes.fromhex(s))
        def rel(op,target):
            emit(op);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        def imm(op,value):
            emit(op);code.extend(struct.pack("<I",value))
        for g in range(2):
            for i,(cap,flag) in enumerate(((0,0),(32,1),(32,0))):
                rel("48 8d 0d",0x3100+g*32)
                imm("ba",cap)
                rel("4c 8d 05",0x3140+g*12+i*4)
                emit("49 c7 c1 ff ff ff ff")
                imm("c7 44 24 20",flag)
                rel("ff 15",0x2200+0x40*g)
                rel("89 05",0x3160+g*12+i*4)
        emit("48 83 c4 28 31 c0 c3")
        image,_=fixture(KEY[0],(KEY[1],),bytes(code))
        self.assertIn(KEY,memory_service_placeholders())
        with self.assertRaises(PEExecutionError):create_pe_cpu(image)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,win32_memory=True,backend=backend)
            try:
                cpu.memory.write(IMAGE_BASE+0x3100,b"!"*128)
                cpu.run(1000)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3100,64),RECORD*2)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3140,24), (struct.pack("<I",32)+b"!!!!"+struct.pack("<I",32))*2)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3160,24),struct.pack("<6I",0,0,1,0,0,1))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
