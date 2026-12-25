"""Checked full-path queries resolve only the explicit synthetic tree."""

import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image
from tests.test_vfs import IMAGE_BASE
from tests.test_vfs_current_directory import OUT, ROOT, wide
from xpider_emu import codegen
from xpider_emu.memory import Memory
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.vfs import VirtualFiles, file_services, file_service_placeholders

NAME = "GetFullPathNameW"
PART = OUT+768
SOURCE = OUT+1024


class FullPathTests(unittest.TestCase):
    def setUp(self):
        self.table = VirtualFiles({"a/file":b"A","a/sub/😀":b"deep",
                                   "b/file":b"B","file":b"root",
                                   "Straße/😀/x":b"x"},tree=True)
        self.mem = Memory()
        self.mem.map(OUT,4096,"rw",b"!"*4096)
        self.errors = [42]
        self.callbacks = file_services(self.table,self.mem,set_last_error=self.errors.append)

    def call(self,name,capacity=260,output=OUT,part=PART,source=SOURCE):
        if name is not None:
            self.mem.write(source,wide(name))
        return self.callbacks[("kernel32.dll",NAME)](source,capacity,output,part)

    def check_path(self,name,expected,leaf):
        data = wide(expected)
        units = len(data)//2
        old = self.mem.read(OUT,520)
        part = self.mem.read(PART,8)
        self.assertEqual(self.call(name,0,0,PART),units)
        self.assertEqual(self.call(name,units-1),units)
        self.assertEqual(self.mem.read(OUT,520),old)
        self.assertEqual(self.mem.read(PART,8),part)
        self.assertEqual(self.call(name,(0xbaad<<32)|units),units-1)
        self.assertEqual(self.mem.read(OUT,520),data+old[len(data):])
        pointer = 0 if leaf is None else OUT+len(expected[:-len(leaf)].encode("utf-16-le"))
        self.assertEqual(struct.unpack("<Q",self.mem.read(PART,8))[0],pointer)
        if leaf is not None:
            self.assertEqual(self.mem.read(pointer,len(wide(leaf))),wide(leaf))

    def test_existing_missing_and_aliases_follow_current_directory(self):
        for name,expected,leaf in (("file",ROOT+"\\file","file"),
                                   ("missing",ROOT+"\\missing","missing"),
                                   ("a/sub",ROOT+"\\a\\sub",None),
                                   ("c:/XPIDER/",ROOT,None)):
            self.check_path(name,expected,leaf)
        self.assertEqual(self.table.change_directory("a"),0)
        for name,expected,leaf in ((".",ROOT+"\\a",None),
                                   ("./FILE",ROOT+"\\a\\file","file"),
                                   ("sub/😀",ROOT+"\\a\\sub\\😀","😀"),
                                   ("missing/NEW",ROOT+"\\a\\missing\\new","new"),
                                   ("C:/Xpider/b/file",ROOT+"\\b\\file","file")):
            self.check_path(name,expected,leaf)
        self.assertEqual(self.table.current_directory,ROOT+"\\a")
        self.assertEqual(self.errors,[42])
        self.assertEqual(self.table.read(self.table.open("file"),2),b"A")

    def test_utf16_file_part_and_expanded_casefold(self):
        self.assertEqual(self.table.change_directory("STRASSE/😀"),0)
        for leaf in ("x","😀","Straße","Résumé"):
            self.check_path(leaf,ROOT+"\\strasse\\😀\\"+leaf.casefold(),leaf.casefold())
        self.assertEqual(self.call("x",260,OUT,0),len(wide(ROOT+"\\strasse\\😀\\x"))//2-1)

    def test_seeded_paths_against_explicit_ledger(self):
        rng=random.Random(741)
        for _ in range(256):
            directory=rng.choice(("","a","a\\sub","b","strasse\\😀"))
            self.assertEqual(self.table.change_directory(ROOT+("\\"+directory if directory else "")),0)
            leaf=rng.choice(("MISSING","😀","file","STRASSE","new.txt"))
            expected=ROOT+"\\"+"\\".join(filter(None,(directory,leaf.casefold())))
            directories={ROOT+"\\strasse",ROOT+"\\a",ROOT+"\\b",ROOT+"\\a\\sub",ROOT+"\\strasse\\😀"}
            self.check_path("./"+leaf,expected,None if expected in directories else leaf.casefold())
        self.assertEqual(self.errors,[42])

    def test_path_limits_and_invalid_inputs_change_neither_output(self):
        valid="x"*(259-len(ROOT)-1)
        self.check_path(valid,ROOT+"\\"+valid,valid)
        self.assertEqual(self.table.change_directory("a"),0)
        invalid=("", "..", "../b", "C:/Xpider/../b", "C:/Other",
                 "C:/Xpider2/a", "D:/Xpider/file", "C:Xpider", "/a",
                 "\\\\?\\C:\\Outside\\a", "a//b", "C:/Xpider/.\\a",
                 "a/", "*", "x." ,"x ", "a/a/a/a/a/a/a/a", valid,
                 "ß"*130, "x"*260)
        before=self.mem.read(OUT,520)
        for name in invalid:
            self.assertEqual(self.call(name),0,name)
            self.assertEqual(self.errors[-1],87,name)
            self.assertEqual(self.mem.read(OUT,520),before,name)
        for data in (b"\x00\xd8\0\0",b"x\0"*260):
            self.mem.write(SOURCE,data)
            self.assertEqual(self.call(None),0)
            self.assertEqual(self.errors[-1],87)
        self.assertEqual(self.call(None,source=0),0)
        self.assertEqual(self.mem.read(OUT,520),before)
        self.assertEqual(self.table.current_directory,ROOT+"\\a")

    def test_outputs_checked_atomically_and_input_may_alias(self):
        expected=wide(ROOT+"\\file")
        self.call("file")
        before=self.mem.read(OUT,4096)
        for output,part in ((0,PART),(OUT+4096-3,PART),(OUT,OUT+4096-7),
                            (OUT,OUT+2),(OUT,OUT+len(expected)-1)):
            self.assertEqual(self.call("file",260,output,part),0)
            self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.mem.read(OUT,4096),before)
        self.mem.map(0x70000000,8,"r",b"!"*8)
        self.assertEqual(self.call("file",260,OUT,0x70000000),0)
        self.assertEqual(self.call("file",260,0x70000000,PART),0)
        self.assertEqual(self.call("file",0,0x70000000,0x70000000),len(expected)//2)
        self.assertEqual(self.mem.read(OUT,4096),before)
        # Capacity is a promise, only the actual written span is required.
        self.assertEqual(self.call("file",260,OUT+4096-len(expected),PART),len(expected)//2-1)
        self.assertEqual(self.mem.read(OUT+4096-len(expected),len(expected)),expected)
        self.assertEqual(self.call("file",260,OUT,PART,OUT),len(expected)//2-1)
        self.assertEqual(self.mem.read(OUT,len(expected)),expected)
        # The file-part destination can also alias the snapshotted input.
        self.assertEqual(self.call("file",260,OUT,SOURCE),len(expected)//2-1)
        self.assertEqual(self.mem.read(SOURCE,8),struct.pack("<Q",OUT+len(wide(ROOT))))
        # Adjacent output spans are allowed and the pointer fits even at
        # the final mapped byte below the top of the guest address space.
        high=(1<<64)-len(expected)
        self.mem.map(high,len(expected),"rw")
        self.assertEqual(self.call("file",260,high,PART),len(expected)//2-1)
        self.assertEqual(self.mem.read(high,len(expected)),expected)
        self.assertEqual(self.mem.read(PART,8),struct.pack("<Q",high+len(wide(ROOT))))
        self.assertEqual(self.call("file",260,OUT,OUT+len(expected)),len(expected)//2-1)
        self.assertEqual(self.mem.read(OUT+len(expected),8),struct.pack("<Q",OUT+len(wide(ROOT))))

    def test_flat_namespace_has_no_full_path_service(self):
        self.assertNotIn(("kernel32.dll",NAME),file_services(VirtualFiles(),self.mem))
        self.assertNotIn(("kernel32.dll",NAME),file_service_placeholders())
        self.assertIn(("kernel32.dll",NAME),file_service_placeholders(tree=True))


def guest_image():
    names=("SetCurrentDirectoryW",NAME,"GetFileAttributesW")
    iat={name:0x20d0+i*8 for i,name in enumerate(names)}
    code=bytearray()
    def emit(s): code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s); code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def imm(s,value):
        emit(s); code.extend(struct.pack("<Q",value))
    def call(name): rel("ff 15",iat[name])
    emit("48 83 ec 28")
    rel("48 8d 0d",0x2280); call(names[0]); rel("89 05",0x3000)
    rel("48 8d 0d",0x22a0); emit("ba 04 01 00 00")
    imm("49 b8",OUT); imm("49 b9",PART)
    call(NAME); rel("89 05",0x3004)
    imm("48 b9",OUT); call(names[2]); rel("89 05",0x3008)
    emit("48 83 c4 28 31 c0 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2120,0x20d0)
    data[0x520:0x52d]=b"kernel32.dll\0"
    for i,name in enumerate(names):
        rva=0x2140+0x40*i
        struct.pack_into("<Q",data,0x480+i*8,rva)
        struct.pack_into("<Q",data,0x4d0+i*8,rva)
        raw=b"\0\0"+name.encode("ascii")+b"\0"
        at=0x400+rva-0x2000
        data[at:at+len(raw)]=raw
    for rva,value in ((0x2280,"Dir/😀"),(0x22a0,"FILE")):
        raw=wide(value); at=0x400+rva-0x2000; data[at:at+len(raw)]=raw
    return parse_pe(data)


class FullPathGuestTests(unittest.TestCase):
    def test_guest_resolves_and_queries_canonical_path(self):
        image=guest_image()
        files={"Dir/😀/file":b"nested","file":b"root"}
        with self.assertRaisesRegex(PEExecutionError,"unresolved import"):
            create_pe_cpu(image,files=files)
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None: continue
            if backend=="block" and not codegen.available(): continue
            cpu=create_pe_cpu(image,return_from_entry=True,backend=backend,
                              files=files,file_tree=True)
            try:
                cpu.memory.map(OUT,776,"rw")
                cpu.run(1000)
                data=wide(ROOT+"\\dir\\😀\\file")
                self.assertEqual(cpu.memory.read(OUT,len(data)),data)
                self.assertEqual(cpu.memory.read(PART,8),
                                 struct.pack("<Q",OUT+len(wide(ROOT+"\\dir\\😀"))))
                self.assertEqual(struct.unpack("<III",cpu.memory.read(IMAGE_BASE+0x3000,12)),
                                 (1,len(data)//2-1,1))
            finally:
                if cpu.native_runner is not None: cpu.native_runner.close()


if __name__=="__main__": unittest.main()
