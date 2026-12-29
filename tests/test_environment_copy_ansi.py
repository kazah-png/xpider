"""Owned ASCII environment enumeration over the shared synthetic table."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_environment_copies import expected, GET, FREE
from tests.test_environment_mutation import make, pointer, change
from tests.test_environment_ansi import set_a
from tests.test_tls import build_image
from xpider_emu import codegen
from xpider_emu.environment import environment_services, ENVIRONMENT_COPY_BASE as BASE
from xpider_emu.memory import Memory, MemoryFault
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu, PROCESS_PARAMS_BASE
from xpider_emu.startup_data import map_startup_data, MAX_ENVIRONMENT_BYTES as SLOT

GET_A, FREE_A = "GetEnvironmentStringsA", "FreeEnvironmentStringsA"


def raw_ascii(values):
    return ("\0".join(f"{key}={value}" for key,value in sorted(values.items()))
            + "\0\0").encode("ascii")


class AnsiCopyTests(unittest.TestCase):
    def assert_copy(self, memory, address, payload):
        self.assertNotEqual(address, 0)
        self.assertEqual(memory.read(address,len(payload)),payload)
        self.assertEqual(memory.permissions_at(address),"r")
        with self.assertRaises(MemoryFault):
            memory.read(address,len(payload)+1)
        with self.assertRaises(MemoryFault):
            memory.write(address,b"!")

    def test_seeded_ascii_blocks_and_exact_empty_terminator(self):
        rng=random.Random(606)
        for count in range(129):
            values={f"k{i:03d}":rng.choice(("", "a=b", "%Unknown%", "\x01", "xyz"))
                    for i in range(count)}
            entries=list(values.items());rng.shuffle(entries)
            memory,_,errors,call=make(dict(entries))
            a,w=call(GET_A),call(GET)
            self.assertNotEqual(a,w)
            self.assert_copy(memory,a,raw_ascii(values))
            self.assert_copy(memory,w,expected(values))
            self.assertEqual(call(FREE_A,a),1)
            self.assertEqual(call(FREE,w),1)
            self.assertEqual(errors,[])

    def test_shared_slots_encoding_ownership_and_maximum_extent(self):
        values={"X":"a"*(SLOT//2-4)}
        memory,startup,errors,call=make(values)
        addresses=[call(GET_A if i%2 else GET) for i in range(32)]
        self.assertEqual(addresses,[BASE+i*SLOT for i in range(32)])
        payloads=[raw_ascii(values),expected(values)]
        before=memory.mapped_size
        self.assertEqual(call(GET_A),0)
        self.assertEqual(call(GET),0)
        self.assertEqual(errors,[8,8])
        self.assertEqual(memory.mapped_size,before)
        for i,address in enumerate(addresses):
            self.assertEqual(call(FREE if i%2 else FREE_A,address),0)
            self.assertEqual(errors[-1],87)
            self.assert_copy(memory,address,payloads[0 if i%2 else 1])
        self.assertEqual(call(FREE,addresses[12]),1)
        self.assertEqual(call(GET_A),addresses[12])
        self.assertEqual(call(FREE,addresses[12]),0)
        self.assertEqual(call(FREE_A,addresses[12]),1)
        for i,address in enumerate(addresses):
            if i!=12:
                self.assertEqual(call(FREE_A if i%2 else FREE,address),1)
        self.assertEqual(memory.read(startup.environment_address,SLOT),expected(values))

    def test_mixed_mutations_and_frozen_copy_ledger(self):
        rng=random.Random(607)
        memory,_,errors,call=make({"Start":"one"})
        ledger={"Start":"one"}
        frozen=call(GET_A)
        saved={frozen: (FREE_A,raw_ascii(ledger))}
        for step in range(2048):
            name=rng.choice(("Start","NEXT","last","É"))
            alias=name.swapcase() if rng.randrange(2) else name
            use_a=alias.isascii() and bool(rng.randrange(2))
            value=rng.choice((None,"","a=b",str(step),"ascii" if use_a else "😀"))
            old_name=next((k for k in ledger if k.casefold()==alias.casefold()),alias)
            self.assertEqual((set_a if use_a else change)(memory,call,alias,value),1)
            if value is None:
                ledger.pop(old_name,None)
            else:
                ledger[old_name]=value
            self.assertEqual(memory.read(pointer(memory),len(expected(ledger))),expected(ledger))
            wide=call(GET)
            self.assert_copy(memory,wide,expected(ledger))
            saved[wide]=(FREE,expected(ledger))
            before=memory.mapped_size
            narrow=call(GET_A)
            if all(k.isascii() and v.isascii() for k,v in ledger.items()):
                self.assert_copy(memory,narrow,raw_ascii(ledger))
                saved[narrow]=(FREE_A,raw_ascii(ledger))
            else:
                self.assertEqual(narrow,0)
                self.assertEqual(errors[-1],1113)
                self.assertEqual(memory.mapped_size,before)
            while len(saved)>8:
                address=rng.choice([a for a in saved if a!=frozen])
                free,payload=saved.pop(address)
                self.assertEqual(memory.read(address,len(payload)),payload)
                self.assertEqual(call(free,address),1)
        for address,(free,payload) in saved.items():
            self.assert_copy(memory,address,payload)
            self.assertEqual(call(free,address),1)
        self.assertEqual(raw_ascii({"Start":"one"}),b"Start=one\0\0")

    def test_unrepresentable_names_values_do_not_reserve_slot(self):
        for values in ({"é":"x"},{"X":"😀"},{"A":"ok","B":"é"}):
            memory,_,errors,call=make(values)
            before=memory.mapped_size
            for _ in range(33):
                self.assertEqual(call(GET_A),0)
                self.assertEqual(errors[-1],1113)
            self.assertEqual(memory.mapped_size,before)
            self.assertEqual(call(GET),BASE)
            for k in values:
                self.assertEqual(change(memory,call,k,None),1)
            a=call(GET_A)
            self.assertEqual(a,BASE+SLOT)
            self.assert_copy(memory,a,b"\0\0")

    def test_quota_and_replaced_mapping_preserve_foreign_bytes(self):
        memory=Memory(max_region_size=10,max_total_size=10)
        startup=map_startup_data(memory,0x2000,"",{})
        errors=[]
        services=environment_services(memory,startup,{},set_last_error=errors.append)
        call=lambda name,*args: services[("kernel32.dll",name)](*args)
        memory.map(0x6000,3,"rw",b"old")
        self.assertEqual(call(GET_A),0)
        self.assertEqual(errors[-1],8)
        memory.unmap(0x6000,3)
        memory.map(BASE+1,1,"rw",b"!")
        a=call(GET_A)
        self.assertEqual(a,BASE+SLOT)
        for invalid in (None,True,0,a+1,startup.environment_address):
            self.assertEqual(call(FREE_A,invalid),0)
        memory.unmap(a,2)
        memory.map(a,2,"rw",b"ok")
        self.assertEqual(call(FREE_A,a),0)
        self.assertEqual(memory.read(a,2),b"ok")
        self.assertEqual(memory.read(BASE+1,1),b"!")
        self.assertEqual(call(GET),0)
        self.assertEqual(errors[-1],8)

    def test_repeated_authored_imports_on_four_backends(self):
        names=(GET_A,FREE_A,GET,FREE)
        code=bytearray.fromhex("48 83 ec 28")
        def rel(op,target):
            code.extend(bytes.fromhex(op))
            code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        def call(name):
            rel("ff 15",0x20d0+8*names.index(name))
        call(GET_A);rel("48 89 05",0x3100)
        code.extend(bytes.fromhex("8b 00"));rel("89 05",0x3110)
        call(GET);rel("48 89 05",0x3108)
        rel("48 8b 0d",0x3100);call(FREE);rel("89 05",0x3114)
        rel("48 8b 0d",0x3108);call(FREE_A);rel("89 05",0x3118)
        rel("48 8b 0d",0x3108);code.extend(bytes.fromhex("8b 01"));rel("89 05",0x311c)
        rel("48 8b 0d",0x3108);call(FREE);rel("89 05",0x3120)
        rel("48 8b 0d",0x3100);call(FREE_A);rel("89 05",0x3124)
        call(GET_A);rel("48 89 05",0x3128)
        code.extend(bytes.fromhex("48 89 c1"));call(FREE_A)
        code.extend(bytes.fromhex("48 83 c4 28 c3"))
        data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
        struct.pack_into("<II",data,0x98+112+8,0x2040,40)
        struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2120,0x20d0)
        data[0x520:0x52d]=b"kernel32.dll\0"
        for i,name in enumerate(names):
            rva=0x2140+0x40*i
            struct.pack_into("<Q",data,0x480+8*i,rva)
            struct.pack_into("<Q",data,0x4d0+8*i,rva)
            record=b"\0\0"+name.encode("ascii")+b"\0"
            offset=0x400+rva-0x2000
            data[offset:offset+len(record)]=record
        image=parse_pe(data)
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None:continue
            if backend=="block" and not codegen.available():continue
            cpu=create_pe_cpu(image,return_from_entry=True,win32_environment=True,
                              environment={"X":"val"},backend=backend)
            try:
                cpu.run(300)
                base=image.image_base
                self.assertEqual(struct.unpack("<QQ6IQ",cpu.memory.read(base+0x3100,48)),
                                 (BASE,BASE+SLOT,int.from_bytes(b"X=va","little"),0,0,
                                  int.from_bytes(b"X\0=\0","little"),1,1,BASE))
                self.assertEqual(cpu.regs["rax"],1)
                for address in (BASE,BASE+SLOT):
                    with self.assertRaises(MemoryFault):cpu.memory.read(address,1)
                ptr=int.from_bytes(cpu.memory.read(PROCESS_PARAMS_BASE+0x80,8),"little")
                self.assertEqual(cpu.memory.read(ptr,len(expected({"X":"val"}))),expected({"X":"val"}))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
