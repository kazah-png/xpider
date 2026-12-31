"""Checked PSAPI names of the single authored guest image, never host paths."""
import struct
import unittest

from pe_loader import parse_pe
from tests.test_module_info import BASE, SIZE
from tests.test_sse41_extrema import backends
from tests.test_tls import build_image
from xpider_emu.memory import Memory
from xpider_emu.module_info import module_service_placeholders, module_services
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.threads import CURRENT_PROCESS, CURRENT_THREAD

OUT = 0x1000
HIGH = 0xfacebeef00000000
NAMES = ("GetModuleBaseNameA", "GetModuleBaseNameW",
         "GetModuleFileNameExA", "GetModuleFileNameExW")


def raw_name(name):
    value = "fixture.exe" if "BaseName" in name else "Xpider\\fixture.exe"
    return value.encode("utf-16-le" if name.endswith("W") else "ascii")


def expected(name, cap):
    width = 2 if name.endswith("W") else 1
    raw = raw_name(name)
    copied = min(len(raw)//width, cap-1)
    return copied, raw[:copied*width] + bytes(width)


class PsapiNameTests(unittest.TestCase):
    def setUp(self):
        self.mem = Memory()
        self.mem.map(OUT, 64, "rw", b"!"*64)
        self.errors = []
        self.api = module_services(self.mem, BASE, SIZE, set_last_error=self.errors.append)

    def test_capacity_prefix_and_aliases(self):
        for name in NAMES:
            for key in (("psapi.dll",name),("kernel32.dll","K32"+name)):
                self.assertIn(key,module_service_placeholders())
                for module in (0,BASE):
                    for cap in (*range(1,25),0xffffffff):
                        self.mem.write(OUT,b"!"*64)
                        self.errors.clear()
                        count,data=expected(name,cap)
                        self.assertEqual(self.api[key](CURRENT_PROCESS,module,OUT+1,HIGH|cap),count)
                        self.assertEqual(self.mem.read(OUT,64),b"!"+data+b"!"*(63-len(data)))
                        self.assertEqual(self.errors,[])

    def test_rejects_bad_handles_capacity_and_output_without_change(self):
        self.mem.map(0x2000,64,"r",b"!"*64)
        self.mem.map(0x3000,16,"rw",b"!"*16)
        self.mem.map(0x3010,64,"rw",b"!"*64)
        for name in NAMES:
            for key in (("psapi.dll",name),("kernel32.dll","K32"+name)):
                call=self.api[key]
                cases=[(h,0,OUT,60,6) for h in (0,CURRENT_THREAD,BASE,-1,True,[])]
                cases += [(CURRENT_PROCESS,h,OUT,60,126) for h in
                          (BASE+1,BASE-1,True,[],1<<64)]
                cases += [(CURRENT_PROCESS,BASE,OUT,n,87) for n in
                          (True,-1,1<<64,[],4.5)]
                cases += [(CURRENT_PROCESS,BASE,p,60,87) for p in
                          (0,True,[],1<<64,OUT+60,0x2000,0x300f)]
                cases += [(CURRENT_PROCESS,BASE,OUT,0,122)]
                for process,module,output,capacity,error in cases:
                    self.errors.clear()
                    self.assertEqual(call(process,module,output,capacity),0)
                    self.assertEqual(self.errors,[error])
                    self.assertEqual(self.mem.read(OUT,64),b"!"*64)
                    self.assertEqual(self.mem.read(0x3000,16),b"!"*16)
                    self.assertEqual(self.mem.read(0x3010,64),b"!"*64)

    def test_exact_span_at_address_ceiling(self):
        for i,name in enumerate(NAMES):
            count,data=expected(name,0xffffffff)
            mem=Memory(); top=(1<<64)-len(data)
            mem.map(top,len(data),"rw",b"!"*len(data))
            api=module_services(mem,BASE,SIZE)
            self.assertEqual(api["psapi.dll",name](CURRENT_PROCESS,0,top,0xffffffff),count)
            self.assertEqual(mem.read(top,len(data)),data)
            self.assertEqual(api["psapi.dll",name](CURRENT_PROCESS,0,top+1,0xffffffff),0)
            self.assertEqual(mem.read(top,len(data)),data)


def guest():
    groups=(("kernel32.dll",tuple("K32"+n for n in NAMES)),("psapi.dll",NAMES))
    code=bytearray.fromhex("48 83 ec 28")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    for g,(_,names) in enumerate(groups):
        for i,name in enumerate(names):
            index=g*4+i
            emit("48 c7 c1 ff ff ff ff")
            if g:emit("31 d2")
            else:rel("48 8d 15",0)
            rel("4c 8d 05",0x3000+48*index)
            cap=5 if g else 30
            emit("49 b9 "+(HIGH|cap).to_bytes(8,"little").hex())
            rel("ff 15",0x2200+0x40*g+i*8)
            rel("89 05",0x3180+4*index)
    emit("48 83 c4 28 31 c0 c3")
    assert len(code)<=0x200
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,60)
    data[0x440:0x47c]=bytes(60)
    for g,(dll,names) in enumerate(groups):
        ilt,iat,dll_rva=0x2100+0x40*g,0x2200+0x40*g,0x2300+0x20*g
        struct.pack_into("<IIIII",data,0x440+20*g,ilt,0,0,dll_rva,iat)
        raw=dll.encode()+bytes(1)
        data[0x400+dll_rva-0x2000:0x400+dll_rva-0x2000+len(raw)]=raw
        for i,name in enumerate(names):
            rva=0x2340+0x30*(g*4+i)
            struct.pack_into("<Q",data,0x400+ilt-0x2000+8*i,rva)
            struct.pack_into("<Q",data,0x400+iat-0x2000+8*i,rva)
            raw=bytes(2)+name.encode()+bytes(1)
            data[0x400+rva-0x2000:0x400+rva-0x2000+len(raw)]=raw
    struct.pack_into("<II",data,0x98+112+5*8,0x2500,12)
    struct.pack_into("<IIHH",data,0x900,0x3000,12,0xa1f0,0)
    struct.pack_into("<Q",data,0xbf0,0x140001000)
    return parse_pe(data)


class PsapiNameGuestTests(unittest.TestCase):
    def test_all_named_imports_preferred_and_relocated(self):
        image=guest()
        with self.assertRaisesRegex(PEExecutionError,"unresolved import"):
            create_pe_cpu(image)
        for backend in backends():
            for base in (image.image_base,BASE):
                cpu=create_pe_cpu(image,load_base=base,return_from_entry=True,
                                  win32_module=True,backend=backend)
                try:
                    cpu.memory.write(base+0x3000,b"!"*0x1a0)
                    cpu.run(1000)
                    for g in range(2):
                        for i,name in enumerate(NAMES):
                            index=4*g+i
                            count,data=expected(name,5 if g else 30)
                            self.assertEqual(cpu.memory.read(base+0x3000+48*index,48),
                                             data+b"!"*(48-len(data)))
                            self.assertEqual(cpu.memory.read(base+0x3180+4*index,4),
                                             struct.pack("<I",count))
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()
