"""A process-wide current directory in the explicit immutable guest tree."""

import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image
from tests.test_vfs import IMAGE_BASE, find_record
from tests.test_vfs_tree import directory_record, inventory
from xpider_emu import codegen
from xpider_emu.memory import Memory
from xpider_emu.native import load_library
from xpider_emu.pe_runner import (create_pe_cpu, PEExecutionError, PROCESS_PARAMS_BASE,
                                  PROCESS_DIRECTORY_ADDRESS)
from xpider_emu.vfs import (VirtualFiles, file_services, INVALID_HANDLE,
                            CURRENT_DIRECTORY_UNITS, FIND_DATA_SIZE, ERROR_DIRECTORY)

ROOT = "C:\\Xpider"
OUT = 0x50000000
RECORD = 0x30000000
BUFFER = 0x30001000
GET, SET = "GetCurrentDirectoryW", "SetCurrentDirectoryW"


def wide(text):
    return text.encode("utf-16-le")+bytes(2)


class CurrentDirectoryTests(unittest.TestCase):
    def setUp(self):
        self.table = VirtualFiles({"a/file":b"A","a/sub/file":b"deep",
                                   "b/file":b"B","file":b"root","a/only":b"!"},tree=True)
        self.mem = Memory()
        self.mem.map(OUT,4096,"rw",b"!"*4096)
        self.errors = [42]
        self.callbacks = file_services(self.table,self.mem,set_last_error=self.errors.append)

    def call(self,name,*args):
        return self.callbacks[("kernel32.dll",name)](*args)

    def path(self,name,at=OUT+1024):
        self.mem.write(at,wide(name))
        return at

    def test_exact_capacity_unicode_and_preserved_suffix(self):
        self.table = VirtualFiles({"Straße/😀/x":b"x"},tree=True)
        self.callbacks = file_services(self.table,self.mem,set_last_error=self.errors.append)
        for directory, wanted in ((ROOT, ROOT),("STRASSE",ROOT+"\\strasse"),
                                  ("😀",ROOT+"\\strasse\\😀"),(ROOT,ROOT)):
            self.assertEqual(self.call(SET,self.path(directory)),1)
            self.assertEqual(self.table.current_directory,wanted)
            expected = wide(wanted); units = len(expected)//2
            before = self.mem.read(OUT,520)
            self.assertEqual(self.call(GET,0,0),units)
            self.assertEqual(self.call(GET,units-1,OUT),units)
            self.assertEqual(self.mem.read(OUT,520),before)
            self.assertEqual(self.call(GET,(0xbaad<<32)|units,OUT),units-1)
            self.assertEqual(self.mem.read(OUT,520),expected+before[len(expected):])
            self.assertEqual(self.call(GET,units+10,OUT+4096-len(expected)),units-1)
            self.assertEqual(self.mem.read(OUT+4096-len(expected),len(expected)),expected)
        self.assertEqual(self.errors,[42])
        before=self.mem.read(OUT,4096)
        self.assertEqual(self.call(GET,260,OUT+4096-3),0)
        self.assertEqual(self.call(GET,260,0),0)
        self.assertEqual(self.errors[-2:],[87,87])
        self.assertEqual(self.mem.read(OUT,4096),before)

    def test_relative_open_attribute_search_and_fixed_root_alias(self):
        old = self.table.open("file")
        search, first = self.table.find_first("*")
        self.assertEqual(first,directory_record("a"))
        self.assertEqual(self.call(SET,self.path("A")),1)
        self.assertEqual(self.table.current_directory,ROOT+"\\a")
        self.assertEqual(self.table.read(old,99),b"root")
        self.assertEqual(self.table.find_next(search),directory_record("b"))
        self.assertEqual(self.table.find_next(search),find_record("file",4))
        self.assertEqual(self.table.find_close(search),1)
        for path, data in (("file",b"A"),("./FILE",b"A"),
                          ("c:/xpider/file",b"root"),("C:\\Xpider\\b\\file",b"B"),
                          ("sub/file",b"deep")):
            handle=self.call("CreateFileW",self.path(path),0x80000000,0,0,3,0,0)
            self.assertNotEqual(handle,INVALID_HANDLE)
            self.assertEqual(self.table.read(handle,99),data)
            self.assertEqual(self.table.close(handle),1)
        self.assertEqual(self.table.named_information("."),((0x10,0),0))
        self.assertEqual(inventory(self.table,"*"),[find_record("file",1),find_record("only",1),
                                                  directory_record("sub")])
        self.assertEqual(inventory(self.table,"C:/Xpider/*"),
                         [directory_record("a"),directory_record("b"),find_record("file",4)])
        self.assertEqual(self.call(SET,self.path("sub")),1)
        self.assertEqual(self.table.current_directory,ROOT+"\\a\\sub")
        self.assertEqual(self.table.read(self.table.open("file"),99),b"deep")
        self.assertEqual(self.call(SET,self.path("c:/XPIDER/")),1)
        self.assertEqual(self.table.current_directory,ROOT)

    def test_invalid_paths_never_escape_or_change_current_directory(self):
        self.assertEqual(self.call(SET,self.path("a")),1)
        for path,error in (("missing",3),("file",ERROR_DIRECTORY),("",87),
                           ("..",87),("../b",87),("C:/Xpider/../b",87),
                           ("C:/Xpider2/a",87),("C:/unrelated",87),
                           ("D:/Xpider/a",87),("C:Xpider",87),("/a",87),
                           ("\\\\?\\C:\\Outside\\a",87),("a//b",87),
                           ("C:/Xpider/.\\a",87),("C:/Xpider/a/",87),
                           ("*",87),("sub/../file",87)):
            self.assertEqual(self.call(SET,self.path(path)),0,path)
            self.assertEqual(self.errors[-1],error,path)
            self.assertEqual(self.table.current_directory,ROOT+"\\a")
            self.assertEqual(self.table.named_size("file"),1)
        self.mem.write(OUT+1024,b"\x00\xd8\0\0")
        self.assertEqual(self.call(SET,OUT+1024),0)
        self.mem.write(OUT+1024,b"x\0"*CURRENT_DIRECTORY_UNITS)
        self.assertEqual(self.call(SET,OUT+1024),0)
        self.assertEqual(self.call(SET,0),0)
        self.assertEqual(self.errors[-3:],[87,87,87])

    def test_seeded_directory_ledger_with_combined_depth_bound(self):
        rng=random.Random(277)
        entries={f"d{i}/s{j}/file":bytes([i,j]) for i in range(4) for j in range(4)}
        entries.update({f"d{i}/file":bytes([i]) for i in range(4)})
        table=VirtualFiles(entries,tree=True)
        for _ in range(128):
            i,j=rng.randrange(4),rng.randrange(4)
            self.assertEqual(table.change_directory(f"C:/XPIDER/D{i}"),0)
            self.assertEqual(table.read(table.open("file"),2),bytes([i]))
            self.assertEqual(table.change_directory(f"./S{j}"),0)
            self.assertEqual(table.read(table.open("FILE"),2),bytes([i,j]))
            self.assertEqual(table.read(table.open(f"c:/xpider/d{i}/file"),1),bytes([i]))
            self.assertEqual(table.change_directory("."),0)
            self.assertEqual(table.current_directory,ROOT+f"\\d{i}\\s{j}")
        deep = VirtualFiles({"a/a/a/a/a/a/a/f":b"f"},tree=True)
        self.assertEqual(deep.change_directory("a/a/a/a/a/a/a"),0)
        self.assertEqual(deep.named_size("f"),1)
        self.assertEqual(deep.named_information("a/a"),(None,87))

    def test_current_path_length_limit_does_not_remove_existing_files(self):
        # The total absolute path, not just the leaf, has a fixed DOS buffer.
        good="x"*(259-len(ROOT)-1)
        bad=good+"x"
        table=VirtualFiles({good+"/a":b"a",bad+"/b":b"b"},tree=True)
        self.assertEqual(table.change_directory(good),0)
        self.assertEqual(len(wide(table.current_directory)),520)
        self.assertEqual(table.change_directory(ROOT),0)
        self.assertEqual(table.change_directory(bad),87)
        self.assertEqual(table.current_directory,ROOT)
        self.assertEqual(table.named_size(bad+"/b"),1)

    def test_peb_publication_and_failure_are_transactional(self):
        initial=wide(ROOT); cap=CURRENT_DIRECTORY_UNITS*2
        self.mem.map(RECORD,16,"rw",struct.pack("<HH4xQ",len(initial)-2,cap,BUFFER))
        self.mem.map(BUFFER,cap,"rw",initial)
        self.callbacks=file_services(self.table,self.mem,set_last_error=self.errors.append,
                                     current_directory_record=(RECORD,BUFFER))
        self.assertEqual(self.call(SET,self.path("a/sub")),1)
        expected=wide(ROOT+"\\a\\sub")
        self.assertEqual(self.mem.read(RECORD,16),struct.pack("<HH4xQ",len(expected)-2,cap,BUFFER))
        self.assertEqual(self.mem.read(BUFFER,cap),expected.ljust(cap,b"\0"))
        self.assertEqual(self.call(SET,BUFFER),1) # input aliases the old DOS path
        self.mem.write(RECORD+8,(BUFFER+2).to_bytes(8,"little"))
        before=self.mem.read(RECORD,16)
        self.assertEqual(self.call(SET,self.path(ROOT)),0)
        self.assertEqual(self.mem.read(RECORD,16),before)
        self.assertEqual(self.mem.read(BUFFER,cap),expected.ljust(cap,b"\0"))
        self.assertEqual(self.table.current_directory,ROOT+"\\a\\sub")
        self.mem.write(RECORD+8,BUFFER.to_bytes(8,"little"))
        self.mem.unmap(BUFFER,cap)
        self.mem.map(BUFFER,cap,"r",expected)
        self.assertEqual(self.call(SET,self.path(ROOT)),0)
        self.assertEqual(self.table.current_directory,ROOT+"\\a\\sub")
        self.assertEqual(self.mem.read(RECORD,16),struct.pack("<HH4xQ",len(expected)-2,cap,BUFFER))
        self.assertEqual(self.errors[-2:],[87,87])

    def test_flat_namespace_never_enables_directory_services(self):
        flat=VirtualFiles({"a/file":b"flat"})
        self.assertNotIn(("kernel32.dll",GET),file_services(flat,self.mem))
        self.assertNotIn(("kernel32.dll",SET),file_services(flat,self.mem))
        self.assertEqual(flat.change_directory("a"),87)
        self.assertEqual(flat.read(flat.open("C:/unrelated/file"),99),b"flat")


def guest_image():
    names=(GET,SET,"GetFileAttributesW","GetFileAttributesExW")
    iat={name:0x20d0+i*8 for i,name in enumerate(names)}
    code=bytearray()
    def emit(s): code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s); code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def imm(s,value):
        emit(s); code.extend(struct.pack("<Q",value))
    def call(name): rel("ff 15",iat[name])
    emit("48 83 ec 28 31 c9 31 d2")
    call(GET); rel("89 05",0x3000)
    rel("48 8d 0d",0x2280); call(SET); rel("89 05",0x3004)
    emit("b9 04 01 00 00"); imm("48 ba",OUT)
    call(GET); rel("89 05",0x3008)
    rel("48 8d 0d",0x22a0); call("GetFileAttributesW"); rel("89 05",0x300c)
    rel("48 8d 0d",0x22a0); emit("31 d2"); imm("49 b8",OUT+520)
    call("GetFileAttributesExW"); rel("89 05",0x3010)
    # Follow the GS/PEB/process parameters chain and load the directory
    # Length/MaximumLength and Buffer fields from the actual guest record.
    emit("65 48 8b 04 25 60 00 00 00 48 8b 40 20 8b 48 38 48 8b 40 40")
    rel("89 0d",0x3014); rel("48 89 05",0x3018)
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
    for rva,value in ((0x2280,"Dir"),(0x22a0,"file")):
        raw=wide(value); at=0x400+rva-0x2000; data[at:at+len(raw)]=raw
    return parse_pe(data)


class CurrentDirectoryGuestTests(unittest.TestCase):
    def test_guest_observes_same_directory_in_apis_and_peb(self):
        image=guest_image()
        files={"Dir/file":b"nested","file":b"root"}
        with self.assertRaisesRegex(PEExecutionError,"unresolved import"):
            create_pe_cpu(image,files=files)
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None: continue
            if backend=="block" and not codegen.available(): continue
            cpu=create_pe_cpu(image,return_from_entry=True,backend=backend,
                              files=files,file_tree=True)
            try:
                cpu.memory.map(OUT,556,"rw")
                cpu.run(1000)
                data=wide(ROOT+"\\dir")
                self.assertEqual(cpu.memory.read(OUT,len(data)),data)
                self.assertEqual(cpu.memory.read(OUT+520,36),find_record("file",6)[:36])
                fields=struct.unpack("<6IQ",cpu.memory.read(IMAGE_BASE+0x3000,32))
                self.assertEqual(fields,(len(wide(ROOT))//2,1,len(data)//2-1,1,1,
                                         (520<<16)|(len(data)-2),PROCESS_DIRECTORY_ADDRESS))
                self.assertEqual(cpu.memory.read(PROCESS_PARAMS_BASE+0x38,16),
                                 struct.pack("<HH4xQ",len(data)-2,520,PROCESS_DIRECTORY_ADDRESS))
                self.assertEqual(cpu.memory.read(PROCESS_DIRECTORY_ADDRESS,520),data.ljust(520,b"\0"))
            finally:
                if cpu.native_runner is not None: cpu.native_runner.close()


if __name__=="__main__": unittest.main()
