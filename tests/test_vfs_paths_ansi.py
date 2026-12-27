"""ASCII path projections share one immutable tree and UTF-16 process record."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image, IMAGE_BASE
from tests.test_sse41_extrema import backends
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import (create_pe_cpu, PEExecutionError,
                                  PROCESS_PARAMS_BASE, PROCESS_DIRECTORY_ADDRESS)
from xpider_emu.vfs import VirtualFiles, file_services, file_service_placeholders

PATH, OUT, PART = 0x10000, 0x11000, 0x12000
RECORD, BUFFER = 0x13000, 0x14000
ROOT = "C:\\Xpider"
PREFIX = "\\\\?\\"
HIGH = 0xdeadbeef00000000
CAP = 4096
NAMES = ("SetCurrentDirectoryA", "GetCurrentDirectoryA", "GetFullPathNameA",
         "GetFinalPathNameByHandleA")


def narrow(text):
    return text.encode("ascii")+b"\0"


def wide(text):
    return text.encode("utf-16-le")+b"\0\0"


class AnsiPathTests(unittest.TestCase):
    def setup_table(self, files):
        self.table = VirtualFiles(files, tree=True)
        self.mem = Memory()
        for address, size in ((PATH,1024),(OUT,CAP),(PART,8)):
            self.mem.map(address,size,"rw",b"!"*size)
        self.errors = [42]
        self.api = file_services(self.table,self.mem,set_last_error=self.errors.append)

    def call(self,name,*args):
        return self.api["kernel32.dll",name](*args)

    def path(self,name,*,unicode=False):
        self.mem.write(PATH,wide(name) if unicode else narrow(name))
        return PATH

    def error(self,err,name,*args):
        before=len(self.errors)
        self.assertEqual(self.call(name,*args),0)
        self.assertEqual(self.errors[before:],[err])

    def test_shared_current_directory_and_peb_publication(self):
        self.setup_table({"a/sub/file":b"x","b/file":b"y","file":b"root"})
        initial=wide(ROOT);capacity=520
        self.mem.map(RECORD,16,"rw",struct.pack("<HH4xQ",len(initial)-2,capacity,BUFFER))
        self.mem.map(BUFFER,capacity,"rw",initial)
        self.api=file_services(self.table,self.mem,set_last_error=self.errors.append,
                               current_directory_record=(RECORD,BUFFER))
        old=self.table.open("file")
        for name,want in (("A",ROOT+"\\a"),("SUB",ROOT+"\\a\\sub"),
                          (ROOT,ROOT),("B",ROOT+"\\b")):
            self.assertEqual(self.call(NAMES[0],self.path(name)),1)
            raw=narrow(want);w=wide(want)
            self.assertEqual(self.table.current_directory,want)
            self.assertEqual(self.mem.read(RECORD,16),struct.pack("<HH4xQ",len(w)-2,capacity,BUFFER))
            self.assertEqual(self.mem.read(BUFFER,capacity),w.ljust(capacity,b"\0"))
            before=self.mem.read(OUT,CAP)
            self.assertEqual(self.call(NAMES[1],0,0),len(raw))
            self.assertEqual(self.call(NAMES[1],len(raw)-1,OUT),len(raw))
            self.assertEqual(self.mem.read(OUT,CAP),before)
            self.assertEqual(self.call(NAMES[1],HIGH|len(raw),OUT),len(raw)-1)
            self.assertEqual(self.mem.read(OUT,CAP),raw+before[len(raw):])
            self.assertEqual(self.call("GetCurrentDirectoryW",len(w)//2,OUT),len(w)//2-1)
            self.assertEqual(self.mem.read(OUT,len(w)),w)
        self.assertEqual(self.table.read(old,99),b"root")
        self.assertEqual(self.table.read(self.table.open("file"),99),b"y")
        self.assertEqual(self.errors,[42])
        before=self.mem.read(BUFFER,capacity)
        self.mem.write(RECORD+8,struct.pack("<Q",BUFFER+2))
        self.error(87,NAMES[0],self.path(ROOT))
        self.assertEqual(self.mem.read(BUFFER,capacity),before)
        self.assertEqual(self.table.current_directory,ROOT+"\\b")
        saved=self.mem.read(OUT,CAP)
        for output in (0,OUT+CAP-len(narrow(ROOT+"\\b"))+1):
            self.error(87,NAMES[1],260,output)
        self.assertEqual(self.mem.read(OUT,CAP),saved)

    def test_full_path_required_length_pointer_offset_and_aliases(self):
        self.setup_table({"a/file":b"x","a/sub/a":b"y"})
        self.assertEqual(self.call(NAMES[0],self.path("a")),1)
        for name,want,leaf in (("FiLe",ROOT+"\\a\\file","file"),
                              ("./not-present",ROOT+"\\a\\not-present","not-present"),
                              ("sub/missing/leaf",ROOT+"\\a\\sub\\missing\\leaf","leaf"),
                              ("SUB",ROOT+"\\a\\sub",None),(ROOT,ROOT,None)):
            ptr=self.path(name)
            raw=narrow(want)
            before=self.mem.read(OUT,CAP);part=self.mem.read(PART,8)
            self.assertEqual(self.call(NAMES[2],ptr,0,0,PART),len(raw))
            self.assertEqual(self.call(NAMES[2],ptr,len(raw)-1,OUT,PART),len(raw))
            self.assertEqual(self.mem.read(OUT,CAP),before)
            self.assertEqual(self.mem.read(PART,8),part)
            self.assertEqual(self.call(NAMES[2],ptr,HIGH|len(raw),OUT,PART),len(raw)-1)
            self.assertEqual(self.mem.read(OUT,CAP),raw+before[len(raw):])
            self.assertEqual(self.mem.read(PART,8),struct.pack("<Q",0 if leaf is None else OUT+len(want)-len(leaf)))
            self.assertEqual(self.call(NAMES[2],self.path(name),len(raw),PATH,PART),len(raw)-1)
            self.assertEqual(self.mem.read(PATH,len(raw)),raw)
        # Exact byte boundary (including final NUL) and adjacent pointer.
        raw=narrow(ROOT+"\\a\\file");high=(1<<64)-len(raw)
        self.mem.map(high,len(raw),"rw")
        self.assertEqual(self.call(NAMES[2],self.path("file"),260,high,PART),len(raw)-1)
        self.assertEqual(self.mem.read(high,len(raw)),raw)
        self.assertEqual(self.mem.read(PART,8),struct.pack("<Q",high+len(raw)-5))
        self.assertEqual(self.call(NAMES[2],self.path("file"),260,OUT,OUT+len(raw)),len(raw)-1)
        before=self.mem.read(OUT,CAP)
        for output,part in ((0,PART),(OUT+CAP-len(raw)+1,PART),(OUT,OUT+1),(OUT,PART+1)):
            self.error(87,NAMES[2],self.path("file"),260,output,part)
        self.assertEqual(self.mem.read(OUT,CAP),before)
        for name,err in (("../x",87),("C:/outside/x",87),("D:/Xpider/a",87)):
            self.error(err,NAMES[2],self.path(name),260,OUT,PART)

    def test_unicode_projection_never_substitutes_or_changes_state(self):
        self.setup_table({"é/sub/file":b"x","😀/f":b"y","ascii/file":b"z"})
        self.assertEqual(self.call("SetCurrentDirectoryW",self.path("é",unicode=True)),1)
        before=self.mem.read(OUT,CAP);old_part=self.mem.read(PART,8)
        self.error(1113,NAMES[1],0,0)
        self.error(1113,NAMES[1],260,OUT)
        self.error(1113,NAMES[2],self.path("sub/file"),0,0,PART)
        self.error(1113,NAMES[2],self.path("sub/file"),260,OUT,PART)
        # ASCII relative input can select an existing child of a Unicode
        # directory; the PEB stays UTF-16 and the A query still rejects it.
        self.assertEqual(self.call(NAMES[0],self.path("sub")),1)
        self.assertEqual(self.table.current_directory,ROOT+"\\é\\sub")
        h=self.table.open("file")
        for flags in (0,4):
            self.error(1113,NAMES[3],h,OUT,260,flags)
            self.error(1113,NAMES[3],h,0,0,flags)
        self.assertEqual(self.mem.read(OUT,CAP),before)
        self.assertEqual(self.mem.read(PART,8),old_part)
        self.assertGreater(self.call("GetFinalPathNameByHandleW",h,OUT,260,0),0)
        self.assertEqual(self.table.read(h,99),b"x")
        self.assertEqual(self.call(NAMES[0],self.path(ROOT)),1)
        self.assertEqual(self.call(NAMES[1],260,OUT),len(ROOT))
        self.assertEqual(self.mem.read(OUT,len(ROOT)+1),narrow(ROOT))

    def test_final_path_identity_long_output_and_error_bounds(self):
        long_name="/".join(("x"*259,)*7+("leaf",))
        self.setup_table({"a/file":b"x","b/file":b"x",long_name:b"z"})
        a,b,large=(self.table.open(n) for n in ("a/file","b/file",long_name))
        alias,error=self.table.duplicate(a)
        self.assertEqual(error,0)
        self.assertEqual(self.table.close(a),1)
        self.assertEqual(self.call(NAMES[0],self.path("b")),1)
        for handle,path in ((alias,ROOT+"\\a\\file"),(b,ROOT+"\\b\\file"),
                            (large,ROOT+"\\"+long_name.replace("/","\\"))):
            for flags,want in ((0,PREFIX+path),(4,path[2:])):
                raw=narrow(want);old=self.mem.read(OUT,CAP)
                self.assertEqual(self.call(NAMES[3],handle,0,0,flags),len(raw))
                self.assertEqual(self.call(NAMES[3],handle,OUT,len(raw)-1,flags),len(raw))
                self.assertEqual(self.mem.read(OUT,CAP),old)
                self.assertEqual(self.call(NAMES[3],handle,OUT,HIGH|len(raw),HIGH|flags),len(raw)-1)
                self.assertEqual(self.mem.read(OUT,CAP),raw+old[len(raw):])
        old=self.mem.read(OUT,CAP)
        expected=narrow(PREFIX+ROOT+"\\b\\file")
        self.mem.map((1<<64)-len(expected),len(expected),"rw")
        self.assertEqual(self.call(NAMES[3],b,(1<<64)-len(expected),260,0),len(expected)-1)
        self.assertEqual(self.mem.read((1<<64)-len(expected),len(expected)),expected)
        for pointer in (0,OUT+CAP-len(expected)+1,(1<<64)-len(expected)+1):
            self.error(87,NAMES[3],b,pointer,260,0)
        for handle,flags,err in ((a,0,6),(0,0,6),(b,1,87),(b,2,87),(b,8,87)):
            self.error(err,NAMES[3],handle,OUT,260,flags)
        self.assertEqual(self.mem.read(OUT,CAP),old)
        self.assertEqual(self.table.read(alias,99),b"x")
        self.assertEqual(self.table.read(b,99),b"x")
        self.assertEqual(self.table.read(large,99),b"z")

    def test_ascii_input_limits_and_seeded_path_ledger(self):
        files={f"d{i}/f{j}":bytes([i,j]) for i in range(4) for j in range(4)}
        maximum="x"*(259-len(ROOT)-1)
        files[maximum+"/a"]=b"maximum"
        files[maximum+"x/b"]=b"too long"
        self.setup_table(files)
        self.assertEqual(self.call(NAMES[0],self.path(maximum)),1)
        self.assertEqual(self.call(NAMES[1],260,OUT),259)
        self.assertEqual(self.mem.read(OUT,260),narrow(ROOT+"\\"+maximum))
        self.error(87,NAMES[2],self.path("a"),260,OUT,PART)
        self.assertEqual(self.call(NAMES[0],self.path(ROOT)),1)
        self.error(87,NAMES[0],self.path(maximum+"x"))
        for v in range(128,256):
            self.mem.write(PATH,bytes((v,0)))
            self.error(87,NAMES[0],PATH)
            self.error(87,NAMES[2],PATH,260,OUT,PART)
        self.mem.write(PATH,b"a"*260+b"\0")
        self.error(87,NAMES[0],PATH)
        self.error(87,NAMES[2],PATH,260,OUT,PART)
        self.mem.map((1<<64)-len(narrow(ROOT)),len(narrow(ROOT)),"r",narrow(ROOT))
        self.assertEqual(self.call(NAMES[0],(1<<64)-len(narrow(ROOT))),1)
        rng=random.Random(3012)
        for _ in range(2048):
            i,j=rng.randrange(4),rng.randrange(4)
            self.assertEqual(self.call(NAMES[0],self.path(f"C:/XPIDER/D{i}")),1)
            path=ROOT+f"\\d{i}\\f{j}";raw=narrow(path)
            self.assertEqual(self.call(NAMES[1],260,OUT),len(ROOT)+3)
            self.assertEqual(self.mem.read(OUT,len(ROOT)+4),narrow(ROOT+f"\\d{i}"))
            name=rng.choice((f"F{j}",f"./f{j}",f"c:/xpider/d{i}/F{j}"))
            self.assertEqual(self.call(NAMES[2],self.path(name),260,OUT,PART),len(raw)-1)
            self.assertEqual(self.mem.read(OUT,len(raw)),raw)
            self.assertEqual(self.mem.read(PART,8),struct.pack("<Q",OUT+len(raw)-3))
            h=self.table.open(name)
            self.assertEqual(self.call(NAMES[3],h,OUT,260,0),len(PREFIX+path))
            self.assertEqual(self.mem.read(OUT,len(PREFIX)+len(raw)),narrow(PREFIX+path))
            self.assertEqual(self.table.read(h,2),bytes([i,j]))
            self.assertEqual(self.table.close(h),1)


def guest():
    names=(*NAMES,"CreateFileA","CloseHandle","GetLastError","SetLastError")
    code=bytearray.fromhex("48 83 ec 38")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def imm(s,value):
        emit(s);code.extend(struct.pack("<Q",value))
    def call(i):rel("ff 15",0x2200+8*i)
    def save(i):rel("89 05",0x3180+4*i)
    emit("b9 2a 00 00 00");call(7)
    rel("48 8d 0d",0x2580);call(0);save(0)
    emit("b9 04 01 00 00");imm("48 ba",OUT);call(1);save(1)
    rel("48 8d 0d",0x2590);emit("ba 04 01 00 00")
    imm("49 b8",OUT+300);imm("49 b9",PART);call(2);save(2)
    imm("48 b9",OUT+300);emit("ba 00 00 00 80 45 31 c0 45 31 c9")
    emit("48 c7 44 24 20 03 00 00 00 48 c7 44 24 28 00 00 00 00 48 c7 44 24 30 00 00 00 00")
    call(4);save(3);emit("48 89 c3")
    emit("48 89 d9");imm("48 ba",OUT+600)
    emit("41 b8 04 01 00 00 45 31 c9");call(3);save(4)
    emit("48 89 d9");call(5);save(5);call(6);save(6)
    emit("48 83 c4 38 31 c0 c3")
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2100,0,0,0x2300,0x2200)
    struct.pack_into("<IIIII",data,0x454,0,0,0,0,0)
    data[0x700:0x70d]=b"kernel32.dll\0"
    for i,name in enumerate(names):
        rva=0x2340+0x30*i
        struct.pack_into("<Q",data,0x500+i*8,rva)
        struct.pack_into("<Q",data,0x600+i*8,rva)
        raw=b"\0\0"+name.encode()+b"\0";at=0x400+rva-0x2000
        data[at:at+len(raw)]=raw
    data[0x980:0x984]=b"Dir\0";data[0x990:0x995]=b"file\0"
    return parse_pe(data)


class AnsiPathGuestTests(unittest.TestCase):
    def test_guest_full_path_and_final_handle_agree_with_peb(self):
        image=guest()
        files={"Dir/file":b"test","file":b"root"}
        for name in NAMES:
            self.assertNotIn(("kernel32.dll",name),file_service_placeholders())
            self.assertIn(("kernel32.dll",name),file_service_placeholders(tree=True))
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image,files=files,win32_threads=True)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,win32_threads=True,
                              files=files,file_tree=True,backend=backend)
            try:
                cpu.memory.map(OUT,900,"rw",b"!"*900)
                cpu.memory.map(PART,8,"rw")
                cpu.run(1000)
                directory=ROOT+"\\dir";full=directory+"\\file"
                final=PREFIX+full
                self.assertEqual(struct.unpack("<7I",cpu.memory.read(IMAGE_BASE+0x3180,28)),
                                 (1,len(directory),len(full),0x20000,len(final),1,42))
                self.assertEqual(cpu.memory.read(OUT,len(directory)+1),narrow(directory))
                self.assertEqual(cpu.memory.read(OUT+300,len(full)+1),narrow(full))
                self.assertEqual(cpu.memory.read(OUT+600,len(final)+1),narrow(final))
                self.assertEqual(cpu.memory.read(PART,8),struct.pack("<Q",OUT+300+len(full)-4))
                self.assertEqual(cpu.memory.read(PROCESS_PARAMS_BASE+0x38,16),
                                 struct.pack("<HH4xQ",len(wide(directory))-2,520,PROCESS_DIRECTORY_ADDRESS))
                self.assertEqual(cpu.memory.read(PROCESS_DIRECTORY_ADDRESS,520),
                                 wide(directory).ljust(520,b"\0"))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()
