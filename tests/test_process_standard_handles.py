"""Synthetic headless startup records and guest-only standard handle slots."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image
from tests.test_sse41_extrema import backends
from xpider_emu.environment import environment_services
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import PEExecutionError, PROCESS_PARAMS_BASE, create_pe_cpu
from xpider_emu.startup_data import map_startup_data

GET = "GetStdHandle"
SET = "SetStdHandle"
EX = "SetStdHandleEx"
INFO = ("GetStartupInfoW", "GetStartupInfoA")
SELECTORS = (0xfffffff6, 0xfffffff5, 0xfffffff4)
U64 = (1 << 64)-1
TABLE = 0x1000
OUT = 0x4000
RECORD = b"\x68\0\0\0" + bytes(100)


def fixture(*, table=True):
    mem = Memory()
    startup = map_startup_data(mem,0x2000,"fixture",{"MODE":"test"})
    mem.map(TABLE-8,40,"rw",b"!"*8 + bytes(24) + b"?"*8)
    mem.map(OUT,128,"rw",b"*"*128)
    errors = []
    services = environment_services(mem,startup,{"MODE":"test"},set_last_error=errors.append,
                                    standard_handles_address=TABLE if table else None)
    return mem, errors, lambda name,*args: services[("kernel32.dll",name)](*args)


class StandardHandlesTests(unittest.TestCase):
    def test_seeded_replacements_share_process_slots_and_previous_value(self):
        mem,errors,call = fixture()
        ledger = [0,0,0]
        rng = random.Random(104)
        for step in range(1024):
            i = rng.randrange(3)
            selector = SELECTORS[i] | rng.getrandbits(32)<<32
            value = rng.choice((0,U64,1,rng.getrandbits(64)))
            old = ledger[i]
            if step % 3 == 0:
                self.assertEqual(call(SET,selector,value),1)
            else:
                previous = OUT+3 if step%3 == 1 else 0
                self.assertEqual(call(EX,selector,value,previous),1)
                if previous:
                    self.assertEqual(mem.read(previous,8),old.to_bytes(8,"little"))
            ledger[i] = value
            self.assertEqual(tuple(call(GET,n) for n in SELECTORS),tuple(ledger))
            self.assertEqual(mem.read(TABLE-8,40),b"!"*8+struct.pack("<3Q",*ledger)+b"?"*8)
        self.assertEqual(errors,[])

    def test_startup_snapshot_is_independent_of_later_slot_mutation(self):
        mem,errors,call = fixture()
        for i,n in enumerate(SELECTORS):
            self.assertEqual(call(SET,n,0x1234567800000000+i),1)
        for name in INFO:
            mem.write(OUT,b"*"*128)
            self.assertEqual(call(name,OUT+3),0)
            self.assertEqual(mem.read(OUT,128),b"*"*3+RECORD+b"*"*21)
        # Direct synthetic process-parameter writes are the same table,
        # not a second hidden cache. They are never used as host handles.
        mem.write(TABLE+8,U64.to_bytes(8,"little"))
        self.assertEqual(call(GET,SELECTORS[1]),U64)
        self.assertEqual(errors,[])

    def test_invalid_selectors_handles_and_aliases_do_not_publish(self):
        mem,errors,call = fixture()
        self.assertEqual(call(SET,SELECTORS[0],0x1234),1)
        before = mem.read(TABLE-8,40)
        for selector in (0,1,2,0xfffffff3,0xfffffff7,True,-10,1<<64,None):
            self.assertEqual(call(GET,selector),U64)
            self.assertEqual(call(SET,selector,1),0)
            self.assertEqual(call(EX,selector,1,OUT),0)
        for value in (True,-1,1<<64,None,"value"):
            self.assertEqual(call(SET,SELECTORS[0],value),0)
            self.assertEqual(call(EX,SELECTORS[0],value,OUT),0)
        for previous in (True,-1,None,1<<64,OUT+121,TABLE-7,TABLE,TABLE+8,TABLE+23):
            self.assertEqual(call(EX,SELECTORS[0],2,previous),0)
        self.assertEqual(mem.read(OUT,128),b"*"*128)
        self.assertEqual(mem.read(TABLE-8,40),before)
        self.assertTrue(errors and all(value==87 for value in errors))

    def test_exact_record_and_previous_output_permissions(self):
        mem,errors,call = fixture()
        last = (1<<64)-104
        mem.map(last,104,"w")
        self.assertEqual(call(INFO[0],last),0)
        # Use a readable sentinel mapping for fault checks as well.
        for address,size,perms in ((0x5000,103,"rw"),(0x6000,104,"r"),(0x7000,8,"w")):
            mem.map(address,size,perms,b"!"*size)
        for name in INFO:
            for address in (0,True,-1,1<<64,last+1,0x5000,0x6000,OUT+25):
                self.assertEqual(call(name,address),0)
                self.assertEqual(errors[-1],87)
        self.assertEqual(mem.read(0x5000,103),b"!"*103)
        self.assertEqual(mem.read(0x6000,104),b"!"*104)
        self.assertEqual(mem.read(OUT,128),b"*"*128)
        self.assertEqual(call(EX,SELECTORS[2],44,0x7000),1)
        self.assertEqual(call(GET,SELECTORS[2]),44)

    def test_missing_and_readonly_slot_binding(self):
        mem,errors,call = fixture(table=False)
        self.assertEqual(call(GET,SELECTORS[0]),U64)
        self.assertEqual(call(SET,SELECTORS[0],2),0)
        self.assertEqual(call(EX,SELECTORS[0],2,OUT),0)
        self.assertEqual(mem.read(OUT,128),b"*"*128)
        mem,errors,call = fixture()
        mem.unmap(TABLE-8,40)
        mem.map(TABLE,24,"r",struct.pack("<3Q",11,22,33))
        self.assertEqual(tuple(call(GET,n) for n in SELECTORS),(11,22,33))
        self.assertEqual(call(SET,SELECTORS[0],44),0)
        self.assertEqual(call(EX,SELECTORS[1],55,OUT),0)
        self.assertEqual(mem.read(OUT,128),b"*"*128)
        self.assertEqual(mem.read(TABLE,24),struct.pack("<3Q",11,22,33))
        self.assertEqual(errors,[87,87])
        startup=map_startup_data(mem,0x8000)
        for binding in (True,0,-1,None,"bad",1<<64,(1<<64)-23):
            services=environment_services(mem,startup,None,standard_handles_address=binding)
            self.assertEqual(services[("kernel32.dll",GET)](SELECTORS[0]),U64)
            self.assertEqual(services[("kernel32.dll",EX)](SELECTORS[0],0,OUT),0)
        self.assertEqual(mem.read(OUT,128),b"*"*128)


def guest():
    names=(*INFO,GET,SET,EX,"ReadFile","CloseHandle")
    iat={name:0x20d0+i*8 for i,name in enumerate(names)}
    code=bytearray.fromhex("48 83 ec 28")
    def rel(op,target):
        code.extend(bytes.fromhex(op))
        code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def selector():
        code.extend(bytes.fromhex("b9 f6 ff ff ff"))
    rel("48 8d 0d",0x3000)
    rel("ff 15",iat[INFO[0]])
    selector()
    rel("48 8b 15",0x30e0) # Guest file handle supplied by the fixture.
    rel("ff 15",iat[SET])
    selector()
    rel("ff 15",iat[GET])
    # ReadFile redirects to the guest file, not any host standard device.
    code.extend(bytes.fromhex("48 89 c1"))
    rel("48 8d 15",0x3100)
    code.extend(bytes.fromhex("41 b8 08 00 00 00"))
    rel("4c 8d 0d",0x3110)
    code.extend(bytes.fromhex("48 c7 44 24 20 00 00 00 00"))
    rel("ff 15",iat["ReadFile"])
    rel("89 05",0x3118)
    rel("48 8b 0d",0x30e0)
    rel("ff 15",iat["CloseHandle"])
    selector()
    rel("ff 15",iat[GET])
    rel("48 89 05",0x30f0) # Closing the file does not reset the slot.
    selector()
    code.extend(bytes.fromhex("31 d2"))
    rel("4c 8d 05",0x30e8)
    rel("ff 15",iat[EX])
    rel("89 05",0x311c)
    rel("48 8d 0d",0x3070)
    rel("ff 15",iat[INFO[1]])
    code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2120,0x20d0)
    data[0x520:0x52d]=b"kernel32.dll\0"
    for i,name in enumerate(names):
        rva=0x2140+0x40*i
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x4d0+i*8,rva)
        offset=0x400+rva-0x2000
        record=b"\0\0"+name.encode("ascii")+b"\0"
        data[offset:offset+len(record)]=record
    return data


class StandardHandlesGuestTests(unittest.TestCase):
    def test_guest_redirects_input_and_queries_startup_across_engines(self):
        image=parse_pe(guest())
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image,files={"asset":b"example!"})
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,win32_environment=True,
                              files={"asset":b"example!"},backend=backend)
            try:
                base=image.image_base
                handle=cpu.files.open("asset")
                cpu.memory.write(base+0x3000,b"*"*224)
                cpu.memory.write(base+0x30e0,handle.to_bytes(8,"little"))
                self.assertEqual(cpu.memory.read(PROCESS_PARAMS_BASE+0x20,24),bytes(24))
                cpu.run(1000)
                self.assertEqual(cpu.memory.read(base+0x3000,104),RECORD)
                self.assertEqual(cpu.memory.read(base+0x3070,104),RECORD)
                self.assertEqual(cpu.memory.read(base+0x3100,8),b"example!")
                self.assertEqual(struct.unpack("<4I",cpu.memory.read(base+0x3110,16)),(8,0,1,1))
                self.assertEqual(struct.unpack("<3Q",cpu.memory.read(base+0x30e0,24)),
                                 (handle,handle,handle))
                self.assertEqual(cpu.memory.read(PROCESS_PARAMS_BASE+0x20,24),bytes(24))
                self.assertEqual(cpu.files.handle_error(handle),6)
            finally:
                if cpu.native_runner is not None: cpu.native_runner.close()
