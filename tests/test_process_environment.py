"""Checked synthetic startup environment: no host inheritance or mutation."""
import random
import struct
import tempfile
import unittest
from pathlib import Path

from pe_loader import parse_pe
from tests.test_cli import run_cli
from tests.test_tls import build_image
from xpider_emu import codegen
from xpider_emu.environment import environment_services, explicit_environment
from xpider_emu.memory import Memory, MemoryFault
from xpider_emu.native import load_library
from xpider_emu.pe_runner import (PEExecutionError, PROCESS_PARAMS_BASE, create_pe_cpu)
from xpider_emu.startup_data import map_startup_data

QUERY = "GetEnvironmentVariableW"
EXPAND = "ExpandEnvironmentStringsW"
COMMAND = "GetCommandLineW"
SRC = 0x3000
OUT = 0x4000
VALUES = {"TestName": "café😀", "Empty": "", "Nested": "%TestName%", "X": "12"}


def wide(value):
    return value.encode("utf-16-le")+bytes(2)


class ProcessEnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.mem = Memory()
        self.mem.map(SRC, 4096, "rw")
        self.mem.map(OUT, 4096, "rw", b"!"*4096)
        self.startup = map_startup_data(self.mem, 0x2000, 'demo "arg"', VALUES)
        self.errors = []
        values = dict(VALUES)
        self.services = environment_services(self.mem,self.startup,values,
                                             set_last_error=self.errors.append)
        values["TestName"] = "changed"

    def call(self, name, *args):
        return self.services[("kernel32.dll",name)](*args)

    def source(self, text):
        self.mem.write(SRC,wide(text))

    def test_query_size_utf16_and_empty_missing_distinction(self):
        self.source("tEsTnAmE")
        payload=wide(VALUES["TestName"])
        size=len(payload)//2
        for capacity in (0,1,size-1):
            self.assertEqual(self.call(QUERY,SRC,0,capacity),size)
            self.assertEqual(self.call(QUERY,SRC,OUT,capacity),size)
            self.assertEqual(self.mem.read(OUT,4096),b"!"*4096)
        self.assertEqual(self.call(QUERY,SRC,OUT,(1<<32)+size),size-1)
        self.assertEqual(self.mem.read(OUT,20),payload+b"!"*(20-len(payload)))
        self.source("empty")
        self.assertEqual(self.call(QUERY,SRC,0,0),1)
        self.assertEqual(self.call(QUERY,SRC,OUT,1),0)
        self.assertEqual(self.mem.read(OUT,2),bytes(2))
        self.assertEqual(self.errors,[0])
        before=self.mem.read(OUT,4096)
        self.source("missing")
        self.assertEqual(self.call(QUERY,SRC,OUT,100),0)
        self.assertEqual(self.errors,[0,203])
        self.assertEqual(self.mem.read(OUT,4096),before)

    def test_expansion_once_preserves_unknown_percent_and_case(self):
        source="a%TESTNAME%:%empty%/%Nested%/%unknown%/%%/%x%%X%/%tail"
        expected="acafé😀:/%TestName%/%unknown%/%%/1212/%tail"
        self.source(source)
        payload=wide(expected)
        required=len(payload)//2
        for cap in (0,1,required-1):
            self.assertEqual(self.call(EXPAND,SRC,0,cap),required)
            self.assertEqual(self.call(EXPAND,SRC,OUT,cap),required)
            self.assertEqual(self.mem.read(OUT,4096),b"!"*4096)
        self.assertEqual(self.call(EXPAND,SRC,OUT,required),required)
        self.assertEqual(self.mem.read(OUT,4096),payload+b"!"*(4096-len(payload)))
        self.source("")
        self.assertEqual(self.call(EXPAND,SRC,OUT,1),1)
        self.assertEqual(self.mem.read(OUT,2),bytes(2))
        self.assertEqual(self.errors,[])

    def test_seeded_expansion_against_token_ledger(self):
        rng=random.Random(606)
        choices=[("%TestName%",VALUES["TestName"]),("%TESTNAME%",VALUES["TestName"]),
                 ("%x%","12"),("%empty%",""),("%Nested%","%TestName%"),
                 ("%UNSET%","%UNSET%"),("%%","%%"),(" /😀 "," /😀 ")]
        for _ in range(1024):
            tokens=[rng.choice(choices) for _ in range(rng.randrange(1,20))]
            source="".join(t[0] for t in tokens)
            payload=wide("".join(t[1] for t in tokens))
            self.source(source)
            self.mem.write(OUT,b"!"*4096)
            self.assertEqual(self.call(EXPAND,SRC,OUT,4096),len(payload)//2)
            self.assertEqual(self.mem.read(OUT,4096),payload+b"!"*(4096-len(payload)))

    def test_invalid_pointer_spans_names_and_overlap(self):
        self.mem.map(0,32,"rw",b"!"*32)
        self.mem.map(0x7000,16,"r")
        self.mem.map(0x8000,2,"r",b"x\0")
        self.mem.map(0x9000,4,"r",b"\x00\xd8\0\0")
        self.source("TestName")
        for symbol in (QUERY,EXPAND):
            for pointer in (0,-1,True,0x6000,0x8000,0x9000):
                self.assertEqual(self.call(symbol,pointer,OUT,100),0)
            for pointer in (0,-1,True,OUT+4095,0x7000,0x6000):
                self.assertEqual(self.call(symbol,SRC,pointer,100),0)
        self.assertEqual(self.mem.read(OUT,4096),b"!"*4096)
        self.assertEqual(self.mem.read(0,32),b"!"*32)
        for invalid in ("","X=Y"):
            self.source(invalid)
            self.assertEqual(self.call(QUERY,SRC,OUT,100),0)
        self.source("%X%")
        before=self.mem.read(SRC,20)
        for dst in (SRC,SRC+2):
            self.assertEqual(self.call(EXPAND,SRC,dst,10),0)
            self.assertEqual(self.mem.read(SRC,20),before)
        self.source("TestName")
        self.assertEqual(self.call(QUERY,SRC,SRC,20),6)
        self.assertEqual(self.mem.read(SRC,len(wide(VALUES["TestName"]))),wide(VALUES["TestName"]))
        self.assertTrue(all(error==87 for error in self.errors))

    def test_bounded_input_and_expansion_output(self):
        source=0x10000
        self.mem.map(source,65536,"rw",b"x\0"*32768)
        self.assertEqual(self.call(EXPAND,source,OUT,0),0)
        self.assertEqual(self.errors[-1],87)
        value="y"*1000
        data={"L":value}
        table=environment_services(self.mem,self.startup,data,set_last_error=self.errors.append)
        expand=table[("kernel32.dll",EXPAND)]
        self.mem.write(source,wide("%L%"*32))
        self.assertEqual(expand(source,0,0),32001)
        self.mem.write(source,wide("%L%"*33))
        self.assertEqual(expand(source,OUT,4096),0)
        self.assertEqual(self.errors[-1],8)
        self.assertEqual(self.mem.read(OUT,4096),b"!"*4096)

    def test_explicit_environment_validation_and_command_line(self):
        self.assertEqual(self.call(COMMAND),self.startup.command_line_address)
        self.assertEqual(self.mem.read(self.call(COMMAND),len(wide('demo "arg"'))),wide('demo "arg"'))
        with self.assertRaises(MemoryFault):
            self.mem.write(self.call(COMMAND),b"x")
        for bad in ([], {"":"v"}, {"a=b":"v"}, {"x":"\ud800"}, {"x":"a\0b"},
                    {"x":1}, {"X":"1","x":"2"}, {"Straße":"1","STRASSE":"2"},
                    {"X":"a"*32768}, {str(i):"" for i in range(4097)}):
            with self.assertRaises(ValueError):
                explicit_environment(bad)


def guest():
    names=(COMMAND,QUERY,EXPAND,"SetLastError","GetLastError")
    iat={name:0x20d0+i*8 for i,name in enumerate(names)}
    code=bytearray.fromhex("48 83 ec 28")
    def rel(op,target):
        code.extend(bytes.fromhex(op))
        code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    code.extend(bytes.fromhex("b9 2a 00 00 00"))
    rel("ff 15",iat["SetLastError"])
    rel("ff 15",iat[COMMAND])
    rel("48 89 05",0x3100)
    for i,(name,src,dst,cap) in enumerate(((QUERY,0x3000,0x3080,20),
                                          (EXPAND,0x3020,0x30a0,20),
                                          (QUERY,0x3040,0x30c0,20),
                                          (QUERY,0x3060,0x30e0,20))):
        rel("48 8d 0d",src)
        rel("48 8d 15",dst)
        code.extend(bytes.fromhex("41 b8")+struct.pack("<I",cap))
        rel("ff 15",iat[name])
        rel("89 05",0x3110+8*i)
        rel("ff 15",iat["GetLastError"])
        rel("89 05",0x3114+8*i)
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
    for offset,value in ((0xa00,"testname"),(0xa20,"%X%/%missing%"),(0xa40,"empty"),(0xa60,"missing")):
        data[offset:offset+len(wide(value))]=wide(value)
    return data


class EnvironmentGuestTests(unittest.TestCase):
    def test_opt_in_and_explicit_startup_block_across_backends(self):
        image=parse_pe(guest())
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image,win32_threads=True)
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None: continue
            if backend=="block" and not codegen.available(): continue
            # Scheduler provides the per-thread error service across all selections.
            with self.subTest(backend=backend):
                cpu=create_pe_cpu(image,return_from_entry=True,win32_environment=True,
                                  win32_threads=True,environment=VALUES,
                                  command_line="fixture --test",backend=backend)
                try:
                    env_ptr=int.from_bytes(cpu.memory.read(PROCESS_PARAMS_BASE+0x80,8),"little")
                    block=wide("\0".join(f"{key}={value}" for key,value in sorted(VALUES.items()))+"\0")
                    self.assertEqual(cpu.memory.read(env_ptr,len(block)),block)
                    cpu.run(max_steps=1000)
                    base=image.image_base
                    command=int.from_bytes(cpu.memory.read(base+0x3100,8),"little")
                    self.assertEqual(command,int.from_bytes(cpu.memory.read(PROCESS_PARAMS_BASE+0x78,8),"little"))
                    self.assertEqual(cpu.memory.read(command,len(wide("fixture --test"))),wide("fixture --test"))
                    self.assertEqual(cpu.memory.read(base+0x3080,len(wide(VALUES["TestName"]))),wide(VALUES["TestName"]))
                    expanded=wide("12/%missing%")
                    self.assertEqual(cpu.memory.read(base+0x30a0,len(expanded)),expanded)
                    self.assertEqual(struct.unpack("<8I",cpu.memory.read(base+0x3110,32)),
                                     (6,42,len(expanded)//2,42,0,0,0,203))
                finally:
                    if cpu.native_runner is not None: cpu.native_runner.close()

    def test_cli_preflight_env_and_reserved_size(self):
        image=parse_pe(guest())
        with self.assertRaisesRegex(ValueError,"reserved process strings"):
            create_pe_cpu(image,win32_environment=True,win32_threads=True,environment={"X":"a"*2048})
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"guest.exe"
            path.write_bytes(guest())
            denied=run_cli("check-pe",str(path),"--win32-threads")
            self.assertNotEqual(denied.returncode,0)
            checked=run_cli("check-pe",str(path),"--win32-all")
            self.assertEqual(checked.returncode,0,checked.stderr+checked.stdout)
            enabled=run_cli("run-pe",str(path),"--return-from-entry","--win32-all",
                            "--env","TestName=café😀","--env","Empty=","--env","X=12")
            self.assertEqual(enabled.returncode,0,enabled.stderr+enabled.stdout)
            for settings in (("--env","bad"),("--env","X=one","--env","x=two")):
                failed=run_cli("run-pe",str(path),"--win32-all",*settings)
                self.assertNotEqual(failed.returncode,0)
                self.assertIn("unique NAME=VALUE",failed.stderr)


if __name__=="__main__":
    unittest.main()
