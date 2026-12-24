"""Synthetic process-only environment mutations and owned snapshot lifetimes."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_environment_copies import expected, GET, FREE
from tests.test_process_environment import wide, QUERY, EXPAND, COMMAND
from tests.test_tls import build_image
from xpider_emu import codegen
from xpider_emu.environment import environment_services, ENVIRONMENT_CURRENT_BASE as BASE
from xpider_emu.memory import Memory, MemoryFault
from xpider_emu.native import load_library
from xpider_emu.pe_runner import PEExecutionError, PROCESS_PARAMS_BASE, create_pe_cpu
from xpider_emu.startup_data import map_startup_data, MAX_ENVIRONMENT_BYTES as SLOT

SET = "SetEnvironmentVariableW"
PTR = 0x1000
STARTUP = 0x2000
NAME = 0x20000
VALUE = 0x30000
OUT = 0x40000


def make(values, memory=None):
    mem = Memory() if memory is None else memory
    startup = map_startup_data(mem,STARTUP,"fixture",values)
    mem.map(PTR,8,"rw",startup.environment_address.to_bytes(8,"little"))
    for address in (NAME,VALUE,OUT):
        mem.map(address,SLOT,"rw")
    errors = []
    services = environment_services(mem,startup,values,environment_pointer=PTR,
                                    set_last_error=errors.append)
    return mem,startup,errors,lambda symbol,*args: services[("kernel32.dll",symbol)](*args)


def pointer(mem):
    return int.from_bytes(mem.read(PTR,8),"little")


def change(mem,call,name,value):
    mem.write(NAME,wide(name))
    if value is not None: mem.write(VALUE,wide(value))
    return call(SET,NAME,0 if value is None else VALUE)


class EnvironmentMutationTests(unittest.TestCase):
    def test_seeded_mutations_keep_queries_expansion_and_peb_in_sync(self):
        rng = random.Random(758)
        mem,startup,errors,call = make({})
        ledger = {}
        for step in range(1024):
            name = rng.choice(("Alpha","Béta","GAMMA","delta"))
            new = rng.choice((None,"","😀","a=b","%literal%",str(step)))
            alias = name.swapcase() if rng.randrange(2) else name
            old_addr = pointer(mem)
            before = dict(ledger)
            spelling = next((k for k in ledger if k.casefold()==alias.casefold()),alias)
            self.assertEqual(change(mem,call,alias,new),1)
            if new is None: ledger.pop(spelling,None)
            else: ledger[spelling] = new
            raw = expected(ledger)
            addr = pointer(mem)
            self.assertEqual(mem.read(addr,len(raw)),raw)
            self.assertEqual(mem.permissions_at(addr),"r")
            if ledger == before: self.assertEqual(addr,old_addr)
            elif old_addr != startup.environment_address:
                self.assertNotEqual(addr,old_addr)
                with self.assertRaises(MemoryFault): mem.read(old_addr,1)
            copy = call(GET)
            self.assertEqual(mem.read(copy,len(raw)),raw)
            self.assertEqual(call(FREE,copy),1)
            mem.write(NAME,wide(alias))
            result = call(QUERY,NAME,OUT,SLOT//2)
            if new is None:
                self.assertEqual(result,0)
                self.assertEqual(errors[-1],203)
            else:
                self.assertEqual(result,len(wide(new))//2-1)
                self.assertEqual(mem.read(OUT,len(wide(new))),wide(new))
                if new == "": self.assertEqual(errors[-1],0)
            text = f"%{alias}%!"
            mem.write(NAME,wide(text))
            expanded = wide(text if new is None else new+"!")
            self.assertEqual(call(EXPAND,NAME,OUT,SLOT//2),len(expanded)//2)
            self.assertEqual(mem.read(OUT,len(expanded)),expanded)
        self.assertEqual(mem.read(startup.environment_address,4),bytes(4))
        self.assertEqual(mem.read(call(COMMAND),len(wide("fixture"))),wide("fixture"))
        self.assertEqual(len([s for s,e in mem.mapped_ranges() if BASE<=s<BASE+2*SLOT]),1)

    def test_older_owned_copies_stay_immutable_and_free_their_exact_lengths(self):
        mem,startup,errors,call = make({"Name":"short"})
        old = call(GET)
        first = expected({"Name":"short"})
        self.assertEqual(change(mem,call,"NAME","longer😀"),1)
        middle = call(GET)
        second = expected({"Name":"longer😀"})
        self.assertEqual(change(mem,call,"Name",None),1)
        last = call(GET)
        self.assertEqual(mem.read(old,len(first)),first)
        self.assertEqual(mem.read(middle,len(second)),second)
        self.assertEqual(mem.read(last,4),bytes(4))
        for address in (middle,old,last):
            self.assertEqual(call(FREE,address),1)
            with self.assertRaises(MemoryFault): mem.read(address,1)
        self.assertEqual(call(FREE,pointer(mem)),0)
        self.assertEqual(errors,[87])
        self.assertEqual(mem.read(startup.environment_address,len(first)),first)

    def test_invalid_inputs_and_pointer_binding_leave_every_view_unchanged(self):
        values={"Name":"value"}
        mem,startup,errors,call=make(values)
        raw=expected(values)
        copy=call(GET)
        mem.write(NAME,wide("Name"))
        mem.write(VALUE,wide("new"))
        before=mem.mapped_ranges()
        for invalid in (0,True,-1,0x50000,NAME+SLOT-1):
            self.assertEqual(call(SET,invalid,VALUE),0)
        for invalid in (True,-1,None,0x50000,VALUE+SLOT-1):
            self.assertEqual(call(SET,NAME,invalid),0)
        for name in ("","X=Y"):
            self.assertEqual(change(mem,call,name,"new"),0)
        mem.write(NAME,wide("Name"))
        mem.write(VALUE,b"\x00\xd8\0\0")
        self.assertEqual(call(SET,NAME,VALUE),0)
        mem.write(VALUE,wide("new"))
        mem.write(PTR,(0x9999).to_bytes(8,"little"))
        self.assertEqual(call(SET,NAME,VALUE),0)
        self.assertEqual(pointer(mem),0x9999)
        mem.write(PTR,startup.environment_address.to_bytes(8,"little"))
        self.assertEqual(mem.mapped_ranges(),before)
        self.assertEqual(mem.read(copy,len(raw)),raw)
        self.assertEqual(call(QUERY,NAME,OUT,100),5)
        self.assertEqual(mem.read(OUT,len(wide("value"))),wide("value"))
        self.assertTrue(all(error==87 for error in errors))
        # An unbound table cannot modify its startup descriptor.
        unbound=environment_services(mem,startup,values)
        self.assertEqual(unbound[("kernel32.dll",SET)](NAME,VALUE),0)

    def test_source_can_belong_to_current_block_and_readonly_pointer_fails(self):
        mem,_,errors,call=make({"A":"old"})
        self.assertEqual(change(mem,call,"A","alias😀"),1)
        addr=pointer(mem)
        mem.write(NAME,wide("B"))
        self.assertEqual(call(SET,NAME,addr+4),1)
        with self.assertRaises(MemoryFault): mem.read(addr,1)
        raw=expected({"A":"alias😀","B":"alias😀"})
        current=pointer(mem)
        self.assertEqual(mem.read(current,len(raw)),raw)
        mem.unmap(PTR,8)
        mem.map(PTR,8,"r",current.to_bytes(8,"little"))
        before=mem.mapped_ranges()
        self.assertEqual(change(mem,call,"A","new"),0)
        self.assertEqual(pointer(mem),current)
        self.assertEqual(mem.read(current,len(raw)),raw)
        self.assertEqual(mem.mapped_ranges(),before)
        self.assertEqual(errors,[87])

    def test_allocation_collision_and_guest_memory_quota_are_transactional(self):
        mem,startup,errors,call=make({"A":"x"})
        raw=expected({"A":"x"})
        mem.map(BASE,16,"rw",b"first")
        mem.map(BASE+SLOT,16,"rw",b"second")
        count=mem.mapped_size
        self.assertEqual(change(mem,call,"A","different"),0)
        self.assertEqual(errors,[8])
        self.assertEqual(pointer(mem),startup.environment_address)
        self.assertEqual(mem.mapped_size,count)
        self.assertEqual(mem.read(BASE,5),b"first")
        mem.unmap(BASE+SLOT,16)
        self.assertEqual(change(mem,call,"A","different"),1)
        self.assertEqual(pointer(mem),BASE+SLOT)
        self.assertEqual(change(mem,call,"A","new"),0)
        self.assertEqual(mem.read(pointer(mem),len(expected({"A":"different"}))),expected({"A":"different"}))
        self.assertEqual(errors,[8,8])
        mem.unmap(BASE,16)
        self.assertEqual(change(mem,call,"A","new"),1)
        self.assertEqual(pointer(mem),BASE)
        self.assertEqual(mem.read(startup.environment_address,len(raw)),raw)
        # Budget includes both old and new exact blocks until publication.
        mem,startup,errors,call=make({"A":"x"},Memory(max_region_size=SLOT,max_total_size=3*SLOT+80))
        before=mem.mapped_size
        self.assertEqual(change(mem,call,"A","y"*100),0)
        self.assertEqual((errors,pointer(mem),mem.mapped_size),([8],startup.environment_address,before))
        self.assertEqual(change(mem,call,"A","y"),1)

    def test_exact_environment_byte_and_entry_limits(self):
        mem,_,errors,call=make({})
        huge="x"*(SLOT//2-4)
        self.assertEqual(change(mem,call,"A",huge),1)
        addr=pointer(mem)
        self.assertEqual(mem.read(addr,SLOT),expected({"A":huge}))
        self.assertEqual(change(mem,call,"B",""),0)
        self.assertEqual(change(mem,call,"A",huge+"x"),0)
        self.assertEqual(errors,[8,8])
        self.assertEqual(pointer(mem),addr)
        self.assertEqual(change(mem,call,"A",None),1)
        self.assertEqual(mem.read(pointer(mem),4),bytes(4))
        values={f"K{i:04x}":"" for i in range(4096)}
        mem,_,errors,call=make(values)
        self.assertEqual(change(mem,call,"extra",""),0)
        self.assertEqual(errors,[8])
        self.assertEqual(change(mem,call,"k0000",None),1)
        self.assertEqual(change(mem,call,"extra",""),1)
        values.pop("K0000"); values["extra"]=""
        raw=expected(values)
        self.assertEqual(mem.read(pointer(mem),len(raw)),raw)

    def test_replaced_mapping_never_released_on_failed_publication(self):
        mem,_,errors,call=make({"A":"x"})
        self.assertEqual(change(mem,call,"A","y"),1)
        addr=pointer(mem)
        raw=expected({"A":"y"})
        mem.unmap(addr,len(raw))
        mem.map(addr,len(raw),"rw",b"!"*len(raw))
        before=mem.mapped_ranges()
        self.assertEqual(change(mem,call,"A","z"),0)
        self.assertEqual(pointer(mem),addr)
        self.assertEqual(mem.read(addr,len(raw)),b"!"*len(raw))
        self.assertEqual(mem.mapped_ranges(),before)
        self.assertEqual(call(QUERY,NAME,OUT,100),1)
        self.assertEqual(mem.read(OUT,4),wide("y"))
        self.assertEqual(errors,[87])


def guest():
    names=(GET,SET,QUERY,FREE)
    iat={name:0x20d0+i*8 for i,name in enumerate(names)}
    code=bytearray.fromhex("48 83 ec 28")
    def rel(op,target):
        code.extend(bytes.fromhex(op))
        code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    rel("ff 15",iat[GET]); rel("48 89 05",0x3100)
    rel("48 8d 0d",0x3000); rel("48 8d 15",0x3020)
    rel("ff 15",iat[SET]); rel("89 05",0x3110)
    rel("48 8b 0d",0x3100)
    code.extend(bytes.fromhex("8b 41 0a"))  # old value's first two UTF-16 units
    rel("89 05",0x3114); rel("ff 15",iat[FREE]); rel("89 05",0x3118)
    rel("48 8d 0d",0x3000); rel("48 8d 15",0x3080)
    code.extend(bytes.fromhex("41 b8 20 00 00 00"))
    rel("ff 15",iat[QUERY]); rel("89 05",0x311c)
    # Read the new value directly through GS->PEB->ProcessParameters.
    code.extend(bytes.fromhex("65 48 8b 04 25 60 00 00 00 48 8b 40 20 48 8b 80 80 00 00 00 8b 40 0a"))
    rel("89 05",0x3120)
    code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2120,0x20d0)
    data[0x520:0x52d]=b"kernel32.dll\0"
    for i,name in enumerate(names):
        rva=0x2140+0x40*i
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x4d0+i*8,rva)
        at=0x400+rva-0x2000
        item=b"\0\0"+name.encode("ascii")+b"\0"
        data[at:at+len(item)]=item
    for at,value in ((0xa00,"MODE"),(0xa20,"new😀")):
        data[at:at+len(wide(value))]=wide(value)
    return data


class EnvironmentMutationGuestTests(unittest.TestCase):
    def test_pe_mutation_and_live_pointer_in_all_four_backends(self):
        image=parse_pe(guest())
        with self.assertRaises(PEExecutionError): create_pe_cpu(image)
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None: continue
            if backend=="block" and not codegen.available(): continue
            with self.subTest(backend=backend):
                cpu=create_pe_cpu(image,return_from_entry=True,win32_environment=True,
                                  environment={"Mode":"old"},backend=backend)
                try:
                    old=int.from_bytes(cpu.memory.read(PROCESS_PARAMS_BASE+0x80,8),"little")
                    cpu.run(200)
                    base=image.image_base
                    self.assertEqual(struct.unpack("<5I",cpu.memory.read(base+0x3110,20)),
                                     (1,int.from_bytes(b"o\0l\0","little"),1,5,
                                      int.from_bytes(b"n\0e\0","little")))
                    self.assertEqual(cpu.memory.read(base+0x3080,len(wide("new😀"))),wide("new😀"))
                    addr=int.from_bytes(cpu.memory.read(PROCESS_PARAMS_BASE+0x80,8),"little")
                    self.assertNotEqual(old,addr)
                    raw=expected({"Mode":"new😀"})
                    self.assertEqual(cpu.memory.read(addr,len(raw)),raw)
                    original=expected({"Mode":"old"})
                    self.assertEqual(cpu.memory.read(old,len(original)),original)
                    snapshot=int.from_bytes(cpu.memory.read(base+0x3100,8),"little")
                    with self.assertRaises(MemoryFault): cpu.memory.read(snapshot,1)
                finally:
                    if cpu.native_runner is not None: cpu.native_runner.close()


if __name__=="__main__": unittest.main()
