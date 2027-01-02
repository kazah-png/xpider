"""Guest-only temporary-directory metadata, with no host or file access."""
import random
import struct
import unittest

from tests.test_environment_mutation import make, change, OUT, VALUE, SLOT, pointer
from tests.test_environment_replace import raw_block
from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.__main__ import resolve_services
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError

HIGH=0xfacebeef00000000


class TempPathTests(unittest.TestCase):
    def assert_path(self,mem,call,expected):
        for suffix,enc in (("A","ascii"),("W","utf-16-le")):
            payload=(expected+"\0").encode(enc)
            units=len(payload)//(2 if suffix=="W" else 1)
            for cap in (0,1,units-1):
                mem.write(OUT,b"!"*600)
                self.assertEqual(call("GetTempPath"+suffix,HIGH|cap,OUT+1),units)
                self.assertEqual(call("GetTempPath"+suffix,cap,0),units)
                self.assertEqual(mem.read(OUT,600),b"!"*600)
            for cap in (units,HIGH|units,0xffffffff):
                mem.write(OUT,b"!"*600)
                self.assertEqual(call("GetTempPath"+suffix,cap,OUT+1),units-1)
                self.assertEqual(mem.read(OUT,600),b"!"+payload+b"!"*(599-len(payload)))

    def test_priority_and_live_mutations_including_empty_and_deletion(self):
        mem,startup,errors,call=make({"tMp":"C:/Xpider/First","TEMP":r"C:\Xpider\Second","userprofile":r"C:\Users\Guest","WINDIR":r"C:\ignored"})
        self.assert_path(mem,call,"C:\\Xpider\\First\\")
        self.assertEqual(change(mem,call,"TMP",""),1)
        self.assert_path(mem,call,"C:\\Xpider\\Second\\")
        self.assertEqual(change(mem,call,"tEmP",None),1)
        self.assert_path(mem,call,"C:\\Users\\Guest\\")
        self.assertEqual(change(mem,call,"USERPROFILE",None),1)
        self.assert_path(mem,call,"C:\\Windows\\")
        self.assertEqual(change(mem,call,"tmp","c:\\"),1)
        self.assert_path(mem,call,"c:\\")
        self.assertEqual(errors,[])

    def test_seeded_block_replacements_and_previous_snapshot_independence(self):
        rng=random.Random(310251)
        mem,startup,errors,call=make({"TMP":"C:\\Xpider\\start"})
        old=call("GetEnvironmentStringsW")
        original=raw_block([("TMP","C:\\Xpider\\start")])
        for i in range(256):
            choices=(("TMP","TEMP","USERPROFILE"))
            entries=[(key.swapcase() if rng.randrange(2) else key,
                      "" if rng.randrange(4)==0 else f"C:\\Xpider\\{key}{i}")
                     for key in choices if rng.randrange(2)]
            rng.shuffle(entries)
            raw=raw_block(entries) if entries else bytes(4)
            mem.write(VALUE,raw)
            self.assertEqual(call("SetEnvironmentStringsW",VALUE),1)
            dictionary={k.casefold():v for k,v in entries}
            chosen=next((dictionary[k] for k in ("tmp","temp","userprofile") if dictionary.get(k)), "C:\\Windows")
            self.assert_path(mem,call,chosen+"\\")
        self.assertEqual(mem.read(old,len(original)),original)
        self.assertEqual(call("FreeEnvironmentStringsW",old),1)
        self.assertEqual(errors,[])

    def test_unicode_and_maximum_exact_capacity(self):
        mem,startup,errors,call=make({"TMP":"C:\\é😀"})
        payload="C:\\é😀\\\0".encode("utf-16-le")
        units=len(payload)//2
        mem.write(OUT,b"!"*600)
        self.assertEqual(call("GetTempPathA",0,0),0)
        self.assertEqual(errors[-1],1113)
        self.assertEqual(call("GetTempPathW",0,0),units)
        self.assertEqual(call("GetTempPathW",units,OUT+1),units-1)
        self.assertEqual(mem.read(OUT,600),b"!"+payload+b"!"*(599-len(payload)))
        self.assertEqual(change(mem,call,"TMP","C:\\"+"x"*256),1)
        self.assert_path(mem,call,"C:\\"+"x"*256+"\\")
        self.assertEqual(change(mem,call,"TMP","C:\\"+"x"*257),1)
        before=mem.read(OUT,600)
        for suffix in ("A","W"):
            self.assertEqual(call("GetTempPath"+suffix,0,0),0)
            self.assertEqual(call("GetTempPath"+suffix,261,OUT),0)
            self.assertEqual(errors[-1],87)
        self.assertEqual(mem.read(OUT,600),before)

    def test_invalid_selected_path_and_bad_spans_do_not_fall_back_or_write(self):
        mem,startup,errors,call=make({"TMP":"C:\\Xpider\\good","TEMP":"C:\\Xpider\\other"})
        mem.write(OUT,b"!"*600)
        for path in ("relative","C:relative","D:\\tmp","\\\\server\\share","C:\\..\\outside",
                     "C:\\a\\.\\b","C:\\a\\\\b","C:\\a*","C:\\a ","C:\\a\t"):
            self.assertEqual(change(mem,call,"TMP",path),1)
            for suffix in ("A","W"):
                self.assertEqual(call("GetTempPath"+suffix,600,OUT),0)
                self.assertEqual(errors[-1],87)
        self.assertEqual(change(mem,call,"TMP","C:\\Xpider\\good"),1)
        mem.map(0x70000,30,"r",b"!"*30)
        mem.map(0x71000,10,"rw",b"!"*10)
        mem.map(0x7100a,22,"rw",b"!"*22)
        for suffix in ("A","W"):
            for cap in (-1,True,1<<64,[]):
                self.assertEqual(call("GetTempPath"+suffix,cap,OUT),0)
            for ptr in (0,True,-1,1<<64,0x70000,0x71000,OUT+SLOT-1,[]):
                self.assertEqual(call("GetTempPath"+suffix,600,ptr),0)
                self.assertEqual(errors[-1],87)
        self.assertEqual(mem.read(OUT,600),b"!"*600)
        self.assertEqual(mem.read(0x71000,10),b"!"*10)
        self.assertEqual(mem.read(0x7100a,22),b"!"*22)

    def test_repeated_named_guest_imports_all_four_engines(self):
        names=("GetTempPathA","GetTempPathW")
        code=bytearray.fromhex("48 83 ec 28")
        def emit(s):code.extend(bytes.fromhex(s))
        def rel(op,target):
            emit(op);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
        path="C:\\Xpider\\Scratch\\"
        required=len(path)+1
        for group in range(2):
            for i in range(2):
                if group:
                    emit("b9");code.extend(struct.pack("<I",required))
                    rel("48 8d 15",0x3400+i*64)
                else:emit("31 c9 31 d2")
                rel("ff 15",0x2200+group*0x40+i*8)
                rel("89 05",0x3100+(group*2+i)*4)
        emit("48 83 c4 28 31 c0 c3")
        image,_=fixture("kernel32.dll",names,bytes(code))
        enabled=resolve_services(False,False,win32_environment=True)
        for name in names:self.assertIn(("kernel32.dll",name),enabled)
        with self.assertRaises(PEExecutionError):create_pe_cpu(image)
        for backend in backends():
            cpu=create_pe_cpu(image,win32_environment=True,return_from_entry=True,backend=backend,
                              environment={"tmp":"C:\\Xpider\\Scratch"})
            try:
                for i in range(2):
                    cpu.memory.map(IMAGE_BASE+0x3400+i*64,64,"rw",b"!"*64)
                cpu.run(1000)
                self.assertEqual(struct.unpack("<4I",cpu.memory.read(IMAGE_BASE+0x3100,16)),(required,required,required-1,required-1))
                for i,enc in enumerate(("ascii","utf-16-le")):
                    payload=(path+"\0").encode(enc)
                    self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3400+i*64,64),payload+b"!"*(64-len(payload)))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
