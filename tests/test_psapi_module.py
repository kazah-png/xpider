"""Checked guest-only PSAPI module inventory and immutable PE information."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image
from tests.test_module_info import BASE, SIZE
from tests.test_sse41_extrema import backends
from xpider_emu.memory import Memory
from xpider_emu.module_info import module_services, module_service_placeholders
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError, LDR_BASE, LDR_ENTRY_OFFSET
from xpider_emu.threads import CURRENT_PROCESS, CURRENT_THREAD

OUT, NEEDED = 0x1000, 0x1100
HIGH = 0xfacebeef00000000
ENTRY = 0x1000
NAMES = ("GetModuleInformation", "EnumProcessModules", "EnumProcessModulesEx")


def aliases(name):
    return (("kernel32.dll", "K32"+name), ("psapi.dll", name))


class PsapiTests(unittest.TestCase):
    def setUp(self):
        self.mem = Memory()
        self.mem.map(OUT, 64, "rw", b"!"*64)
        self.mem.map(NEEDED, 8, "rw", b"!"*8)
        self.errors = [42]
        self.api = module_services(self.mem, BASE, SIZE, entry_rva=ENTRY,
                                   set_last_error=self.errors.append)

    def reset(self):
        self.mem.write(OUT,b"!"*64)
        self.mem.write(NEEDED,b"!"*8)
        self.errors[:] = [42]

    def test_module_info_exact_record_and_capacity(self):
        for key in aliases(NAMES[0]):
            for cap in (0,1,23,24,25,0xffffffff):
                self.reset()
                result = self.api[key](CURRENT_PROCESS,BASE,OUT+1,HIGH|cap)
                self.assertEqual(result,int(cap>=24))
                record = struct.pack("<QI4xQ",BASE,SIZE,BASE+ENTRY) if cap>=24 else b"!"*24
                self.assertEqual(self.mem.read(OUT,64),b"!"+record+b"!"*39)
                self.assertEqual(self.errors,[42] if cap>=24 else [42,122])
        # Exact boundary and complete output only; unused capacity is not probed.
        top=(1<<64)-24
        self.mem.map(top,24,"rw")
        self.assertEqual(self.api[aliases(NAMES[0])[0]](CURRENT_PROCESS,BASE,top,0xffffffff),1)
        self.assertEqual(self.mem.read(top,24),struct.pack("<QI4xQ",BASE,SIZE,BASE+ENTRY))

    def test_complete_inventory_and_filter_capacity(self):
        for name in NAMES[1:]:
            flags = (0,) if name==NAMES[1] else (0,1,2,3)
            for key in aliases(name):
                for flag in flags:
                    for cap in range(17):
                        self.reset()
                        args = (CURRENT_PROCESS,OUT+1,HIGH|cap,NEEDED+1)
                        if name==NAMES[2]: args += (HIGH|flag,)
                        self.assertEqual(self.api[key](*args),1)
                        needed = 0 if flag==1 else 8
                        written = struct.pack("<Q",BASE) if needed and cap>=8 else b"!"*8
                        self.assertEqual(self.mem.read(NEEDED,8),b"!"+struct.pack("<I",needed)+b"!"*3)
                        self.assertEqual(self.mem.read(OUT,64),b"!"+written+b"!"*55)
                        self.assertEqual(self.errors,[42])
        # Size-only probes never touch the array, even if its address is unmapped.
        for cap in range(8):
            self.assertEqual(self.api[aliases(NAMES[1])[1]](CURRENT_PROCESS,0,cap,NEEDED),1)
            self.assertEqual(self.mem.read(NEEDED,4),struct.pack("<I",8))
        self.assertEqual(self.api[aliases(NAMES[2])[1]](CURRENT_PROCESS,0,0xffffffff,NEEDED,1),1)
        self.assertEqual(self.mem.read(NEEDED,4),bytes(4))

    def test_bad_process_module_and_strict_dword_arguments(self):
        for name in NAMES:
            for key in aliases(name):
                call = self.api[key]
                valid = (CURRENT_PROCESS,BASE,OUT,24) if name==NAMES[0] else (CURRENT_PROCESS,OUT,8,NEEDED)
                if name==NAMES[2]: valid += (3,)
                for process in (0,CURRENT_THREAD,BASE,0x1234,True,-1,1<<64,[],4.5):
                    self.reset()
                    self.assertEqual(call(process,*valid[1:]),0)
                    self.assertEqual(self.errors,[42,6])
                    self.assertEqual(self.mem.read(OUT,64),b"!"*64)
                    self.assertEqual(self.mem.read(NEEDED,8),b"!"*8)
                for bad in (-1,1<<64,True,8.0,[]):
                    args=list(valid);args[3 if name==NAMES[0] else 2]=bad
                    self.reset()
                    self.assertEqual(call(*args),0)
                    self.assertEqual(self.errors,[42,87])
        for key in aliases(NAMES[0]):
            for module in (0,BASE+1,BASE-1,BASE+SIZE,True,[],1<<64):
                self.reset()
                self.assertEqual(self.api[key](CURRENT_PROCESS,module,OUT,24),0)
                self.assertEqual(self.errors,[42,126])
                self.assertEqual(self.mem.read(OUT,64),b"!"*64)
        for key in aliases(NAMES[2]):
            for flag in (4,0xffffffff,-1,1<<64,True,[],1.0):
                self.reset()
                self.assertEqual(self.api[key](CURRENT_PROCESS,OUT,8,NEEDED,flag),0)
                self.assertEqual(self.errors,[42,87])
                self.assertEqual(self.mem.read(NEEDED,8),b"!"*8)

    def test_bad_spans_and_atomic_dual_outputs(self):
        self.mem.map(0x2000,12,"rw",b"!"*12)
        self.mem.map(0x200c,12,"rw",b"!"*12)
        self.mem.map(0x3000,24,"r",b"!"*24)
        self.mem.map(0x4000,4,"rw",b"!"*4)
        self.mem.map(0x4004,4,"rw",b"!"*4)
        self.mem.map(0x5000,2,"rw",b"!"*2)
        self.mem.map(0x5002,2,"rw",b"!"*2)
        info = self.api[aliases(NAMES[0])[0]]
        enum = self.api[aliases(NAMES[1])[1]]
        for output in (0,-1,1<<64,True,[],OUT+41,0x2000,0x3000):
            self.reset()
            self.assertEqual(info(CURRENT_PROCESS,BASE,output,24),0)
            self.assertEqual(self.errors,[42,87])
            self.assertEqual(self.mem.read(OUT,64),b"!"*64)
        for output,needed in ((OUT,0),(OUT,0x5000),(OUT,0x3000),(OUT,NEEDED+5),
                              (0,NEEDED),(OUT+57,NEEDED),(0x4000,NEEDED),
                              (0x3000,NEEDED),(OUT,OUT),(OUT,OUT+7),(OUT+3,OUT)):
            self.reset()
            self.assertEqual(enum(CURRENT_PROCESS,output,8,needed),0)
            self.assertEqual(self.errors,[42,87])
            self.assertEqual(self.mem.read(OUT,64),b"!"*64)
            self.assertEqual(self.mem.read(NEEDED,8),b"!"*8)
        # Exact adjacent output fields do not overlap.
        self.assertEqual(enum(CURRENT_PROCESS,OUT,8,OUT+8),1)
        self.assertEqual(self.mem.read(OUT,12),struct.pack("<QI",BASE,8))

    def test_seeded_independent_bound_image_metadata(self):
        rng=random.Random(92187)
        for _ in range(4096):
            size=rng.randrange(1,1<<32)
            base=rng.randrange(1,(1<<64)-size+1)
            entry=rng.randrange(size)
            api=module_services(self.mem,base,size,entry_rva=entry)
            info_key=rng.choice(aliases(NAMES[0]))
            enum_key=rng.choice(aliases(NAMES[2]))
            self.assertEqual(api[info_key](CURRENT_PROCESS,base,OUT,24),1)
            self.assertEqual(self.mem.read(OUT,24),struct.pack("<QI4xQ",base,size,base+entry if entry else 0))
            flag=rng.randrange(4)
            self.assertEqual(api[enum_key](CURRENT_PROCESS,OUT+24,8,NEEDED,flag),1)
            self.assertEqual(self.mem.read(NEEDED,4),struct.pack("<I",0 if flag==1 else 8))
            if flag!=1:self.assertEqual(self.mem.read(OUT+24,8),struct.pack("<Q",base))
        for size,entry in ((0,0),(1<<32,0),(1,1),(24,-1),(24,True),(24,1.0)):
            with self.assertRaises(ValueError):
                module_services(self.mem,BASE,size,entry_rva=entry)


def guest(threads=True):
    groups = (("kernel32.dll", tuple("K32"+n for n in NAMES)
               + (("SetLastError","GetLastError") if threads else ())),
              ("psapi.dll",NAMES))
    slots = {name:0x2200+0x40*g+i*8 for g,(_,names) in enumerate(groups)
             for i,name in enumerate(names)}
    code = bytearray.fromhex("48 83 ec 38")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(name):rel("ff 15",slots[name])
    def save(i):rel("89 05",0x3100+4*i)
    def process():emit("48 c7 c1 ff ff ff ff")
    def enum(name,out,needed,cap,flag=None):
        process()
        rel("48 8d 15",out)
        emit("49 b8 "+(HIGH|cap).to_bytes(8,"little").hex())
        rel("4c 8d 0d",needed)
        if flag is not None:
            emit("48 b8 "+(HIGH|flag).to_bytes(8,"little").hex()+" 48 89 44 24 20")
        call(name)
    def info(name,out):
        process();rel("48 8d 15",0);rel("4c 8d 05",out)
        emit("49 b9 "+(HIGH|24).to_bytes(8,"little").hex());call(name)
    if threads:
        emit("b9 2a 00 00 00");call("SetLastError")
    enum("K32EnumProcessModules",0x3010,0x3000,7);save(0)
    enum("EnumProcessModules",0x3018,0x3004,8);save(1)
    enum("K32EnumProcessModulesEx",0x3020,0x3008,8,1);save(2)
    enum("EnumProcessModulesEx",0x3028,0x300c,8,2);save(3)
    info("K32GetModuleInformation",0x3040);save(4)
    info("GetModuleInformation",0x3060);save(5)
    enum("K32EnumProcessModulesEx",0x3030,0x3008,8,3);save(6)
    enum("EnumProcessModulesEx",0x3038,0x300c,8,1);save(7)
    if threads:call("GetLastError");save(8)
    emit("48 83 c4 38 31 c0 c3")
    assert len(code)<=0x200
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,60)
    data[0x440:0x47c]=bytes(60)
    symbol_index=0
    for g,(dll,names) in enumerate(groups):
        ilt,iat,dll_rva=0x2100+0x40*g,0x2200+0x40*g,0x2300+0x20*g
        struct.pack_into("<IIIII",data,0x440+20*g,ilt,0,0,dll_rva,iat)
        raw=dll.encode("ascii")+bytes(1)
        data[0x400+dll_rva-0x2000:0x400+dll_rva-0x2000+len(raw)]=raw
        for i,name in enumerate(names):
            rva=0x2340+0x30*symbol_index;symbol_index+=1
            struct.pack_into("<Q",data,0x400+ilt-0x2000+8*i,rva)
            struct.pack_into("<Q",data,0x400+iat-0x2000+8*i,rva)
            raw=bytes(2)+name.encode("ascii")+bytes(1)
            data[0x400+rva-0x2000:0x400+rva-0x2000+len(raw)]=raw
    struct.pack_into("<II",data,0x98+112+5*8,0x2500,12)
    struct.pack_into("<IIHH",data,0x900,0x3000,12,0xa1f0,0)
    struct.pack_into("<Q",data,0xbf0,0x140001000)
    return parse_pe(data)


class PsapiGuestTests(unittest.TestCase):
    def test_named_aliases_and_relocated_guest_all_engines(self):
        self.assertTrue(all(key in module_service_placeholders()
                            for n in NAMES for key in aliases(n)))
        for threads in (False,True):
            image=guest(threads)
            with self.assertRaisesRegex(PEExecutionError,"unresolved import"):
                create_pe_cpu(image,win32_threads=threads)
            for backend in backends():
                for base in (image.image_base,BASE):
                    cpu=create_pe_cpu(image,load_base=base,return_from_entry=True,
                                      win32_module=True,win32_threads=threads,backend=backend)
                    try:
                        cpu.memory.write(base+0x3000,b"!"*0x140)
                        cpu.run(1000)
                        self.assertEqual(struct.unpack("<4I",cpu.memory.read(base+0x3000,16)),(8,8,8,0))
                        self.assertEqual(cpu.memory.read(base+0x3010,48),
                                         b"!"*8+struct.pack("<Q",base)+b"!"*8+
                                         struct.pack("<2Q",base,base)+b"!"*8)
                        expected=struct.pack("<QI4xQ",base,image.size_of_image,base+image.entry_point_rva)
                        for offset in (0x3040,0x3060):
                            self.assertEqual(cpu.memory.read(base+offset,32),expected+b"!"*8)
                        self.assertEqual(cpu.memory.read(base+0x3100,32),struct.pack("<8I",*([1]*8)))
                        if threads:
                            self.assertEqual(cpu.memory.read(base+0x3120,4),struct.pack("<I",42))
                        else:self.assertEqual(cpu.memory.read(base+0x3120,4),b"!"*4)
                        ldr=LDR_BASE+LDR_ENTRY_OFFSET
                        self.assertEqual(cpu.memory.read(ldr+0x30,20),struct.pack("<QQI",base,base+image.entry_point_rva,image.size_of_image))
                    finally:
                        if cpu.native_runner is not None:cpu.native_runner.close()
