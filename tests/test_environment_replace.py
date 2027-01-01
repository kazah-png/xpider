"""Transactional whole-block UTF-16 replacement of a synthetic environment."""
import random
import struct
import unittest

from tests.test_environment_copies import expected, GET, FREE
from tests.test_environment_mutation import make, pointer, change, NAME, VALUE, OUT, PTR, BASE, SLOT
from tests.test_process_environment import wide, QUERY, EXPAND
from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.environment import environment_services, environment_service_placeholders
from xpider_emu.memory import Memory, MemoryFault
from xpider_emu.pe_runner import PEExecutionError, create_pe_cpu, PROCESS_PARAMS_BASE

REPLACE="SetEnvironmentStringsW"


def raw_block(entries):
    return ("\0".join(f"{key}={value}" for key,value in entries)+"\0\0").encode("utf-16-le")


class EnvironmentReplaceTests(unittest.TestCase):
    def test_seeded_replacements_preserve_every_view_and_sort_new_spelling(self):
        rng=random.Random(301203)
        mem,startup,errors,call=make({"Old":"value"})
        retained=call(GET)
        old=expected({"Old":"value"})
        current={"Old":"value"}
        for n in range(1024):
            names=["Alpha","Béta","GAMMA","delta"]
            entries=[(key.swapcase() if rng.randrange(2) else key,
                      rng.choice(("","😀","x=y","%literal%",str(n))))
                     for key in names if rng.randrange(2)]
            rng.shuffle(entries)
            raw=raw_block(entries)
            mem.write(VALUE,raw+b"ignored suffix")
            old_ptr=pointer(mem)
            self.assertEqual(call(REPLACE,VALUE),1)
            self.assertEqual(mem.read(VALUE,len(raw)),raw)
            new=dict(entries)
            want=expected(new)
            p=pointer(mem)
            self.assertEqual(mem.read(p,len(want)),want)
            self.assertEqual(mem.permissions_at(p),"r")
            if new==current:
                self.assertEqual(p,old_ptr)
            elif old_ptr != startup.environment_address:
                self.assertNotEqual(p,old_ptr)
                with self.assertRaises(MemoryFault):
                    mem.read(old_ptr,1)
            copy=call(GET)
            self.assertEqual(mem.read(copy,len(want)),want)
            self.assertEqual(call(FREE,copy),1)
            for name in names:
                mem.write(NAME,wide(name))
                value=next((v for k,v in new.items() if k.casefold()==name.casefold()),None)
                count=call(QUERY,NAME,OUT,SLOT//2)
                if value is None:
                    self.assertEqual(count,0)
                    self.assertEqual(errors[-1],203)
                else:
                    self.assertEqual(count,len(wide(value))//2-1)
                    self.assertEqual(mem.read(OUT,len(wide(value))),wide(value))
                mem.write(NAME,wide(f"%{name}%"))
                expansion=wide(f"%{name}%" if value is None else value)
                self.assertEqual(call(EXPAND,NAME,OUT,SLOT//2),len(expansion)//2)
                self.assertEqual(mem.read(OUT,len(expansion)),expansion)
            current=new
        self.assertEqual(mem.read(retained,len(old)),old)
        self.assertEqual(mem.read(startup.environment_address,len(old)),old)
        self.assertEqual(call(FREE,retained),1)

    def test_empty_double_terminator_duplicate_and_bad_spans(self):
        mem,startup,errors,call=make({"A":"old"})
        initial=expected({"A":"old"})
        for raw in (wide("bad")+bytes(2),raw_block([("","v")]),
                    raw_block([("Foo","one"),("fOO","two")]),
                    raw_block([("ß","one"),("SS","two")]),
                    b"A\0=\0\x00\xd8\0\0\0\0",
                    b"\0\0A\0=\0x\0\0\0\0\0"):
            mem.write(VALUE,raw)
            before=mem.mapped_ranges()
            self.assertEqual(call(REPLACE,VALUE),0)
            self.assertEqual(errors[-1],87)
            self.assertEqual(pointer(mem),startup.environment_address)
            self.assertEqual(mem.mapped_ranges(),before)
            self.assertEqual(mem.read(pointer(mem),len(initial)),initial)
        mem.map(0x60000,2,"r",bytes(2))
        mem.map(0x60002,2,"r",bytes(2))
        for p in (0,-1,True,0.0,2**64,0x60000,0x60002,0x70000):
            self.assertEqual(call(REPLACE,p),0)
            self.assertEqual(errors[-1],87)
        mem.write(VALUE,bytes(4))
        self.assertEqual(call(REPLACE,VALUE),1)
        self.assertEqual(mem.read(pointer(mem),4),bytes(4))
        copy = call("GetEnvironmentStringsA")
        self.assertNotEqual(copy,0)
        self.assertEqual(mem.read(copy,2),bytes(2))
        self.assertEqual(call("FreeEnvironmentStringsA",copy),1)

    def test_exact_limits_and_no_partial_publication(self):
        mem,_,errors,call=make({})
        huge={"A":"x"*(SLOT//2-4)}
        raw=expected(huge)
        self.assertEqual(len(raw),SLOT)
        mem.write(VALUE,raw)
        self.assertEqual(call(REPLACE,VALUE),1)
        addr=pointer(mem)
        self.assertEqual(mem.read(addr,SLOT),raw)
        mem.write(VALUE,b"x\0"*(SLOT//2))
        self.assertEqual(call(REPLACE,VALUE),0)
        self.assertEqual(errors[-1],8)
        entries=[(f"K{i:04x}","") for i in range(4096)]
        payload=raw_block(entries)
        mem.write(VALUE,payload)
        self.assertEqual(call(REPLACE,VALUE),1)
        current=pointer(mem)
        self.assertEqual(mem.read(current,len(payload)),payload)
        mem.write(VALUE,raw_block(entries+[("z","")]))
        self.assertEqual(call(REPLACE,VALUE),0)
        self.assertEqual(errors[-1],8)
        self.assertEqual(pointer(mem),current)
        self.assertEqual(mem.read(current,len(payload)),payload)

    def test_source_can_be_owned_copy_or_suffix_of_current_mapping(self):
        mem,startup,errors,call=make({"A":"old"})
        first=call(GET)
        self.assertEqual(change(mem,call,"A","x"),1)
        self.assertEqual(change(mem,call,"B","y"),1)
        current=pointer(mem)
        self.assertEqual(call(REPLACE,current),1)
        self.assertEqual(pointer(mem),current)
        self.assertEqual(call(REPLACE,current+len(wide("A=x"))),1)
        self.assertEqual(mem.read(pointer(mem),len(expected({"B":"y"}))),expected({"B":"y"}))
        with self.assertRaises(MemoryFault):
            mem.read(current,1)
        self.assertEqual(call(REPLACE,first),1)
        self.assertEqual(mem.read(pointer(mem),len(expected({"A":"old"}))),expected({"A":"old"}))
        self.assertEqual(mem.read(first,len(expected({"A":"old"}))),expected({"A":"old"}))
        self.assertEqual(call(FREE,first),1)
        self.assertEqual(errors,[])

    def test_binding_collision_quota_and_mapping_identity_rollback(self):
        mem,startup,errors,call=make({"A":"old"})
        raw=expected({"B":"new"})
        mem.write(VALUE,raw)
        mem.write(PTR,(999).to_bytes(8,"little"))
        self.assertEqual(call(REPLACE,VALUE),0)
        self.assertEqual(errors[-1],87)
        mem.write(PTR,startup.environment_address.to_bytes(8,"little"))
        mem.map(BASE,16,"rw",b"first")
        mem.map(BASE+SLOT,16,"rw",b"second")
        self.assertEqual(call(REPLACE,VALUE),0)
        self.assertEqual(errors[-1],8)
        self.assertEqual(pointer(mem),startup.environment_address)
        mem.unmap(BASE+SLOT,16)
        self.assertEqual(call(REPLACE,VALUE),1)
        addr=pointer(mem)
        mem.unmap(BASE,16)
        mem.unmap(addr,len(raw))
        mem.map(addr,len(raw),"rw",b"!"*len(raw))
        before=mem.mapped_ranges()
        mem.write(VALUE,expected({"C":"newer"}))
        self.assertEqual(call(REPLACE,VALUE),0)
        self.assertEqual(errors[-1],87)
        self.assertEqual(mem.mapped_ranges(),before)
        self.assertEqual(mem.read(addr,len(raw)),b"!"*len(raw))
        self.assertEqual(pointer(mem),addr)
        mem.write(NAME,wide("B"))
        self.assertEqual(call(QUERY,NAME,OUT,100),3)
        self.assertEqual(mem.read(OUT,8),wide("new"))
        mem,startup,errors,call=make({"A":"x"},Memory(max_region_size=SLOT,max_total_size=3*SLOT+80))
        mem.write(VALUE,expected({"B":"y"*100}))
        self.assertEqual(call(REPLACE,VALUE),0)
        self.assertEqual(errors,[8])
        self.assertEqual(pointer(mem),startup.environment_address)
        unbound=environment_services(mem,startup,{"A":"x"})
        self.assertEqual(unbound["kernel32.dll",REPLACE](VALUE),0)

    def test_repeated_named_guest_imports_and_peb_in_all_four_engines(self):
        code=bytearray.fromhex("48 83 ec 28")
        def rel(op,target):
            code.extend(bytes.fromhex(op))
            code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        def emit(s):code.extend(bytes.fromhex(s))
        for group in range(2):
            rel("48 8d 0d",0x3000+group*64)
            rel("ff 15",0x2200+0x40*group);rel("89 05",0x3180+group*8)
            rel("48 8d 0d",0x3080);rel("48 8d 15",0x3100+group*32)
            emit("41 b8 10 00 00 00")
            rel("ff 15",0x2208+0x40*group);rel("89 05",0x3184+group*8)
        emit("48 83 c4 28 31 c0 c3")
        image,_=fixture("kernel32.dll",(REPLACE,QUERY),bytes(code))
        self.assertIn(("kernel32.dll",REPLACE),environment_service_placeholders())
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,win32_environment=True,
                              environment={"Old":"prior"},backend=backend)
            try:
                cpu.memory.write(IMAGE_BASE+0x3000,expected({"Key":"one"}))
                cpu.memory.write(IMAGE_BASE+0x3040,expected({"KEY":"two😀"}))
                cpu.memory.write(IMAGE_BASE+0x3080,wide("key"))
                cpu.run(1000)
                self.assertEqual(struct.unpack("<4I",cpu.memory.read(IMAGE_BASE+0x3180,16)),(1,3,1,5))
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3100,8),wide("one"))
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3120,12),wide("two😀"))
                p=int.from_bytes(cpu.memory.read(PROCESS_PARAMS_BASE+0x80,8),"little")
                final=expected({"KEY":"two😀"})
                self.assertEqual(cpu.memory.read(p,len(final)),final)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
