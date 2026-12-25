"""An explicit, immutable directory tree separate from the legacy flat view."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image
from tests.test_vfs import IMAGE_BASE, find_record
from tests.test_vfs_information import guest as information_guest, expected_legacy, PATH_RVA
from xpider_emu import codegen
from xpider_emu.memory import Memory
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.vfs import (VirtualFiles, file_services, INVALID_HANDLE, MAX_FILES,
                            MAX_TREE_DEPTH, FIND_DATA_SIZE, MAX_SEARCHES)

OUT=0x50000000


def directory_record(name):
    return struct.pack("<I",0x10)+find_record(name,0)[4:]


def inventory(table, pattern):
    handle,record=table.find_first(pattern)
    if handle==INVALID_HANDLE:
        return []
    found=[record]
    while (record:=table.find_next(handle)) is not None:
        found.append(record)
    table.find_close(handle)
    return found


class VirtualTreeTests(unittest.TestCase):
    def test_equal_basenames_are_distinct_and_legacy_aliases_still_work(self):
        contents={"A/file.dat":b"abc","B\\FILE.dat":b"xyz","file.dat":b"root"}
        table=VirtualFiles(contents,tree=True)
        for name,value,index in (("a/FILE.dat",b"abc",1),(".\\B/file.dat",b"xyz",2),
                                 ("file.dat",b"root",3)):
            handle=table.open(name)
            self.assertNotEqual(handle,INVALID_HANDLE)
            self.assertEqual(table.read(handle,99),value)
            self.assertEqual(table.information(handle),(expected_legacy(len(value),index),0))
            table.close(handle)
        self.assertEqual(table.open("missing/file.dat"),INVALID_HANDLE)
        flat=VirtualFiles(contents)
        handle=flat.open("C:/unrelated/file.dat")
        self.assertEqual(flat.read(handle,99),b"root")
        self.assertEqual(inventory(flat,"C:/ignored/*"),[find_record("file.dat",4)])

    def test_immediate_children_only_sorted_and_casefolded(self):
        table=VirtualFiles({"A/z.TXT":b"z","a/Folder/sub/leaf":b"long",
                            "A/[a].txt":b"1","B/readme":b"r","root":b""},tree=True)
        self.assertEqual(inventory(table,"*.*"),[directory_record("a"),directory_record("b"),
                                                find_record("root",0)])
        self.assertEqual(inventory(table,".\\A/*"),[find_record("[a].txt",1),
                         directory_record("folder"),find_record("z.txt",1)])
        self.assertEqual(inventory(table,"A/[A].TXT"),[find_record("[a].txt",1)])
        self.assertEqual(inventory(table,"a/folder/*"),[directory_record("sub")])
        self.assertEqual(inventory(table,"a/folder/sub/*"),[find_record("leaf",4)])
        self.assertEqual(inventory(table,"b/*.*"),[find_record("readme",1)])
        self.assertEqual(inventory(table,"a/*.txt"),[find_record("[a].txt",1),find_record("z.txt",1)])
        self.assertEqual(inventory(table,"A"),[directory_record("a")])

    def test_seeded_inventory_and_stable_file_identities(self):
        rng=random.Random(813)
        names=[f"d{i%4}/sub{i%3}/file{i:02}" for i in range(32)]
        ledger={name:bytes([i])*i for i,name in enumerate(names)}
        for _ in range(24):
            order=names[:]; rng.shuffle(order)
            table=VirtualFiles({n:ledger[n] for n in order},tree=True)
            for i,name in enumerate(sorted(names),1):
                h=table.open(name.upper())
                self.assertEqual(table.information(h),(expected_legacy(len(ledger[name]),i),0))
                self.assertEqual(table.read(h,99),ledger[name])
                table.close(h)
            for top in range(4):
                prefix=f"d{top}/"
                self.assertEqual(inventory(table,prefix+"*"),[directory_record(f"sub{i}") for i in range(3)])
                for sub in range(3):
                    parent=f"{prefix}sub{sub}/"
                    expected=[find_record(n.rsplit("/",1)[1],len(ledger[n]))
                              for n in sorted(names) if n.startswith(parent)]
                    self.assertEqual(inventory(table,parent+"*"),expected)

    def test_reject_ambiguous_or_nonrelative_inputs_and_caps(self):
        bad=("","/file","\\\\server\\file","C:/file","../file","dir/../file",
             "dir/./file","dir//file","dir/file/","dir:stream","dir/?.txt",
             "dir/*","dir/x\t","dir/x.","dir/x ","dir/\ud800",
             "dir/"+"😀"*130,"dir/"+"İ"*130,"/".join(["a"]*(MAX_TREE_DEPTH+1)),".")
        # NUL is a Python mapping error, not a guest string terminator here.
        bad=bad+("dir/x"+chr(0)+"y",)
        for path in bad:
            with self.subTest(path=repr(path)):
                with self.assertRaises(ValueError): VirtualFiles({path:b"x"},tree=True)
        for items in ({"A/x":b"a","a\\X":b"b"},
                      {"straße/x":b"a","STRASSE/X":b"b"},
                      {"a":b"a","a/b":b"b"},{"a/b":b"b","A":b"a"}):
            with self.assertRaises(ValueError): VirtualFiles(items,tree=True)
        with self.assertRaises(ValueError):
            VirtualFiles({f"d/{i}":b"" for i in range(MAX_FILES+1)},tree=True)
        with self.assertRaises(ValueError): VirtualFiles({},tree=1)
        leaf="/".join(["a"]*(MAX_TREE_DEPTH-1)+["😀"*129+"x"])
        table=VirtualFiles({leaf:b"x"},tree=True)
        self.assertEqual(table.named_size(leaf),1)
        self.assertEqual(inventory(table,leaf.rsplit("/",1)[0]+"/*"),[find_record("😀"*129+"x",1)])

    def test_named_directory_attributes_error_codes_and_checked_search(self):
        table=VirtualFiles({"dir/a":b"x","dir/b/nested":b"y"},tree=True)
        memory=Memory(); memory.map(0x1000,0x400,"rw")
        memory.map(OUT,FIND_DATA_SIZE+1,"rw",b"!"*(FIND_DATA_SIZE+1))
        errors=[42]; api=file_services(table,memory,set_last_error=errors.append)
        def path(name):
            memory.write(0x1000,name.encode("utf-16-le")+bytes(2))
            return 0x1000
        def call(name,*args): return api["kernel32.dll",name](*args)
        for name,expected in ((".",directory_record("")),("dir",directory_record("dir")),
                              ("DIR/b",directory_record("b")),("dir/A",find_record("a",1))):
            self.assertEqual(call("GetFileAttributesW",path(name)),int.from_bytes(expected[:4],"little"))
            self.assertEqual(call("GetFileAttributesExW",path(name),0,OUT),1)
            self.assertEqual(memory.read(OUT,36),expected[:36])
        self.assertEqual(errors,[42])
        for name,error in (("no",2),("missing/a",3),("dir/a/f",3),("dir/../a",87),("C:/dir/a",87)):
            before=memory.read(OUT,FIND_DATA_SIZE+1)
            self.assertEqual(call("GetFileAttributesW",path(name)),0xffffffff)
            self.assertEqual(errors[-1],error)
            self.assertEqual(call("GetFileAttributesExW",path(name),0,OUT),0)
            self.assertEqual(errors[-1],error)
            self.assertEqual(memory.read(OUT,FIND_DATA_SIZE+1),before)
        self.assertEqual(call("CreateFileW",path("dir"),0,0,0,3,0,0),INVALID_HANDLE)
        self.assertEqual(errors[-1],5)
        for pattern,error in (("dir/no*",2),("missing/*",3),("dir/a/*",3),("*/a",87),("dir/../*",87)):
            self.assertEqual(call("FindFirstFileW",path(pattern),OUT),INVALID_HANDLE)
            self.assertEqual(errors[-1],error)
        handle=call("FindFirstFileW",path("dir/*"),OUT)
        self.assertEqual(memory.read(OUT,FIND_DATA_SIZE+1),find_record("a",1)+b"!")
        self.assertEqual(call("FindNextFileW",handle,OUT+2),0)
        self.assertEqual(errors[-1],87)
        self.assertEqual(call("FindNextFileW",handle,OUT),1)
        self.assertEqual(memory.read(OUT,FIND_DATA_SIZE+1),directory_record("b")+b"!")
        self.assertEqual(call("FindNextFileW",handle,OUT),0)
        self.assertEqual(errors[-1],18)
        self.assertEqual(call("FindClose",handle),1)
        self.assertGreater(call("CreateFileW",path("dir/a"),0,0,0,3,0,0),handle)

    def test_tree_search_capacity_and_independent_cursors(self):
        table=VirtualFiles({"a/x":b"x","a/y":b"yy","b/x":b"xxx"},tree=True)
        handles=[table.find_first("a/*")[0] for _ in range(MAX_SEARCHES)]
        self.assertEqual(len(set(handles)),MAX_SEARCHES)
        self.assertEqual(table.find_first_checked("b/*"),(INVALID_HANDLE,None,4))
        for h in handles:
            self.assertEqual(table.find_next(h),find_record("y",2))
            self.assertIsNone(table.find_next(h))
            self.assertEqual(table.find_close(h),1)
        self.assertEqual(inventory(table,"b/*"),[find_record("x",3)])
        empty=VirtualFiles(tree=True)
        self.assertEqual(empty.named_information("."),((0x10,0),0))
        self.assertEqual(empty.find_first_checked("*"),(INVALID_HANDLE,None,2))


def make_directory_guest():
    names=("FindFirstFileW","FindNextFileW","FindClose","GetFileAttributesExW")
    iat={name:0x20d0+i*8 for i,name in enumerate(names)}
    code=bytearray()
    def emit(s): code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s); code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def imm(s,value):
        emit(s); code.extend(struct.pack("<Q",value))
    def call(name): rel("ff 15",iat[name])
    emit("48 83 ec 28")
    rel("48 8d 0d",0x2280); imm("48 ba",OUT)
    call("FindFirstFileW"); emit("48 89 c3 48 89 c1")
    imm("48 ba",OUT+FIND_DATA_SIZE); call("FindNextFileW"); rel("89 05",0x3000)
    emit("48 89 d9"); call("FindClose"); rel("89 05",0x3004)
    rel("48 8d 0d",0x22a0); emit("31 d2"); imm("49 b8",OUT+2*FIND_DATA_SIZE)
    call("GetFileAttributesExW"); rel("89 05",0x3008)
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
    for rva,value in ((0x2280,"Dir/*"),(0x22a0,"DIR/Child")):
        raw=value.encode("utf-16-le")+bytes(2)
        at=0x400+rva-0x2000; data[at:at+len(raw)]=raw
    return parse_pe(data)


class VirtualTreeGuestTests(unittest.TestCase):
    def test_guest_names_directories_and_distinct_file_identity(self):
        data={"Dir/a":b"abc","Dir/Child/a":b"nested","a":b"root"}
        file_guest=information_guest()
        path="DIR/Child/a".encode("utf-16-le")+bytes(2)
        at=0x400+PATH_RVA-0x2000
        file_guest[at:at+len(path)]=path
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None: continue
            if backend=="block" and not codegen.available(): continue
            cpu=create_pe_cpu(make_directory_guest(),return_from_entry=True,backend=backend,
                              files=data,file_tree=True)
            try:
                cpu.memory.map(OUT,2*FIND_DATA_SIZE+36,"rw")
                cpu.run(1000)
                self.assertEqual(cpu.memory.read(OUT,2*FIND_DATA_SIZE+36),
                                 find_record("a",3)+directory_record("child")+directory_record("child")[:36])
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3000,12),struct.pack("<3I",1,1,1))
            finally:
                if cpu.native_runner is not None: cpu.native_runner.close()
            cpu=create_pe_cpu(parse_pe(file_guest),return_from_entry=True,backend=backend,
                              files=data,file_tree=True)
            try:
                cpu.run(1000)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3000,52),expected_legacy(6,3))
            finally:
                if cpu.native_runner is not None: cpu.native_runner.close()


if __name__=="__main__":
    unittest.main()
