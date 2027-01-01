"""ANSI views of the same single synthetic PE module; no host code page."""
import random
import struct
import tempfile
import unittest
from pathlib import Path

from pe_loader import parse_pe
from tests.test_cli import run_cli
from tests.test_module_info import BASE, SIZE, PATH, guest, wide
from tests.test_sse41_extrema import backends
from xpider_emu.memory import Memory
from xpider_emu.module_info import module_services, module_service_placeholders
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError, PEB_BASE, LDR_BASE, LDR_ENTRY_OFFSET
from xpider_emu.toolhelp import ToolhelpTable

HANDLE, EXT, FILENAME = "GetModuleHandleA", "GetModuleHandleExA", "GetModuleFileNameA"
RAW = PATH.encode("ascii")
HIGH = 0xfacebeef00000000


class ModuleAnsiTests(unittest.TestCase):
    def setUp(self):
        self.mem = Memory()
        self.mem.map(0x1000, 1024, "rw", b"!"*1024)
        self.mem.map(0x2000, 128, "rw", b"!"*128)
        self.mem.map(0x3000, 64, "r")
        self.errors = [42]
        self.api = module_services(self.mem, BASE, SIZE, set_last_error=self.errors.append)

    def call(self, name, *args):
        return self.api["kernel32.dll",name](*args)

    def name(self, value):
        self.mem.write(0x1000, value+bytes(1))
        return 0x1000

    def test_seeded_case_variants_and_unknown_byte_names(self):
        rng = random.Random(63201)
        for i in range(2048):
            variant = RAW if i%2 else b"fixture.exe"
            mixed = bytes(c-32 if 97<=c<=122 and rng.getrandbits(1) else c+32
                          if 65<=c<=90 and rng.getrandbits(1) else c for c in variant)
            self.assertEqual(self.call(HANDLE, self.name(mixed)), BASE)
            self.assertEqual(self.call("GetModuleHandleW", 0), BASE)
        self.assertEqual(self.call(HANDLE, 0), BASE)
        self.assertEqual(self.errors, [42])
        for bad in (b"", b"fixture", b"fixture.exe.", b"kernel32.dll",
                    b"Xpider/fixture.exe", b"D:\\Xpider\\fixture.exe",
                    b"fixture.ex\xff", b"\x80", b"\xfffixture.exe"):
            self.assertEqual(self.call(HANDLE, self.name(bad)), 0)
            self.assertEqual(self.errors[-1], 126)

    def test_name_bounds_and_exact_single_byte_terminator(self):
        valid = b"fixture.exe\0"
        self.mem.map(0x5000, len(valid), "r", valid)
        self.assertEqual(self.call(HANDLE, 0x5000), BASE)
        self.mem.map((1<<64)-len(valid), len(valid), "r", valid)
        self.assertEqual(self.call(HANDLE, (1<<64)-len(valid)), BASE)
        self.mem.map(0x6000, len(valid)-1, "r", valid[:-1])
        self.mem.map(0x7000, len(valid), "w", valid)
        for pointer in (0x6000, 0x7000, 0x4000, 0x13ff, 1<<64, -1):
            self.assertEqual(self.call(HANDLE, pointer), 0)
            self.assertEqual(self.errors[-1], 87)
        self.assertEqual(self.call(HANDLE, self.name(b"x"*259)), 0)
        self.assertEqual(self.errors[-1], 126)
        self.assertEqual(self.call(HANDLE, self.name(b"x"*260)), 0)
        self.assertEqual(self.errors[-1], 87)

    def test_filename_all_capacities_and_exact_actual_span(self):
        for handle in (0, BASE):
            for cap in range(1,len(RAW)+6):
                self.mem.write(0x2000,b"!"*128)
                self.errors[:] = [42]
                self.assertEqual(self.call(FILENAME,handle,0x2001,HIGH|cap),
                                 cap if cap<=len(RAW) else len(RAW))
                out=RAW[:cap-1]+bytes(1)
                self.assertEqual(self.mem.read(0x2000,128),b"!"+out+b"!"*(127-len(out)))
                self.assertEqual(self.errors,[42,122] if cap<=len(RAW) else [42])
        # Exact byte extent at top of guest memory. An oversized declared
        # capacity does not require unused bytes to be writable.
        exact=(1<<64)-len(RAW)-1
        self.mem.map(exact,len(RAW)+1,"rw")
        self.assertEqual(self.call(FILENAME,BASE,exact,MAX_DWORD),len(RAW))
        self.assertEqual(self.mem.read(exact,len(RAW)+1),RAW+b"\0")
        for handle,pointer,capacity,error in ((BASE+1,0x2000,40,126),(0,0,20,87),
                                             (0,0x3000,20,87),(0,0x207f,2,87),
                                             (0,0x2000,HIGH,122)):
            before=self.mem.read(0x2000,128)
            self.assertEqual(self.call(FILENAME,handle,pointer,capacity),0)
            self.assertEqual(self.errors[-1],error)
            self.assertEqual(self.mem.read(0x2000,128),before)
        self.assertEqual(self.call(FILENAME,0,0x207f,1),1)
        self.assertEqual(self.mem.read(0x207f,1),b"\0")
        self.assertEqual(self.errors[-1],122)

    def test_nonowning_ex_output_camouflaged_high_dword_and_alias(self):
        for flags,src in ((2,0),(2,self.name(b"FIXTURE.EXE")),(6,BASE),(6,BASE+SIZE-1)):
            self.assertEqual(self.call(EXT,HIGH|flags,src,0x2001),1)
            self.assertEqual(self.mem.read(0x2001,8),BASE.to_bytes(8,"little"))
        self.assertEqual(self.errors,[42])
        for flags,src,error in ((0,0,87),(1,0,87),(4,BASE,87),(7,BASE,87),
                               (6,BASE-1,126),(6,BASE+SIZE,126),(2,0x4000,87),
                               (2,self.name(b"\xff"),126)):
            self.mem.write(0x2000,b"!"*128)
            self.assertEqual(self.call(EXT,flags,src,0x2001),0)
            self.assertEqual(self.errors[-1],error)
            self.assertEqual(self.mem.read(0x2000,128),b"!"+bytes(8)+b"!"*119)
        for output in (0,0x3000,0x2079,0x4000):
            before=self.mem.read(0x2000,128)
            self.assertEqual(self.call(EXT,2,0,output),0)
            self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.mem.read(0x2000,128),before)
        address=self.name(b"fixture.exe")
        self.assertEqual(self.call(EXT,2,address,address+1),1)
        self.assertEqual(self.mem.read(address+1,8),BASE.to_bytes(8,"little"))
        address=self.name(b"not-a-module")
        self.assertEqual(self.call(EXT,2,address,address+1),0)
        self.assertEqual(self.mem.read(address+1,8),bytes(8))
        # Toolhelp's module inventory represents the very same ASCII path.
        record=ToolhelpTable.module_record((BASE,SIZE),False)
        self.assertEqual(record[304:564],RAW+bytes(260-len(RAW)))


MAX_DWORD=0xffffffff


class ModuleAnsiGuestTests(unittest.TestCase):
    def test_authored_guest_preferred_and_relocated_with_and_without_threads(self):
        self.assertTrue(all(("kernel32.dll",name) in module_service_placeholders()
                            for name in (HANDLE,EXT,FILENAME)))
        for threads in (False,True):
            image=parse_pe(guest(thread_services=threads,ansi=True))
            with self.assertRaisesRegex(PEExecutionError,"unresolved import"):
                create_pe_cpu(image,win32_threads=threads)
            for backend in backends():
                for base in (image.image_base,BASE):
                    cpu=create_pe_cpu(image,load_base=base,return_from_entry=True,
                                      win32_threads=threads,win32_module=True,
                                      command_line="arbitrary --different",backend=backend)
                    try:
                        cpu.memory.write(base+0x3000,b"!"*0x140)
                        if not threads:
                            # The fixture does not write GetLastError slots without
                            # the explicit thread opt-in.
                            for off in (0x3120,0x3128,0x3130):
                                cpu.memory.write(base+off,bytes(4))
                        cpu.run(1000)
                        self.assertEqual(cpu.memory.read(base+0x3000,64),RAW+b"\0"+b"!"*(63-len(RAW)))
                        self.assertEqual(cpu.memory.read(base+0x3080,16),RAW[:3]+b"\0"+b"!"*12)
                        self.assertEqual(struct.unpack("<3Q",cpu.memory.read(base+0x3100,24)),
                                         (base,base,0))
                        self.assertEqual(struct.unpack("<7I",cpu.memory.read(base+0x3118,28)),
                                         (1,len(RAW),42 if threads else 0,4,
                                          122 if threads else 0,0,126 if threads else 0))
                        self.assertEqual(cpu.memory.read(PEB_BASE+0x10,8),base.to_bytes(8,"little"))
                        ptr=int.from_bytes(cpu.memory.read(LDR_BASE+LDR_ENTRY_OFFSET+0x50,8),"little")
                        self.assertEqual(cpu.memory.read(ptr,len(wide(PATH))),wide(PATH))
                    finally:
                        if cpu.native_runner is not None:cpu.native_runner.close()

    def test_cli_preflight_and_aggregate_opt_in(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/"guest.exe"
            path.write_bytes(guest(ansi=True))
            self.assertNotEqual(run_cli("check-pe",str(path),"--win32-threads").returncode,0)
            for flags in (("--win32-module","--win32-threads"),("--win32-all",)):
                for command in ("check-pe","run-pe"):
                    result=run_cli(command,str(path),"--return-from-entry",*flags)
                    self.assertEqual(result.returncode,0,result.stdout+result.stderr)
