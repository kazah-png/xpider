"""Existing-name queries over a strictly explicit tree without short aliases."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image, IMAGE_BASE
from tests.test_sse41_extrema import backends
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.vfs import VirtualFiles, file_services, file_service_placeholders

NAMES=("GetLongPathNameA","GetShortPathNameA","GetLongPathNameW","GetShortPathNameW")
PATH,OUT=0x10000,0x12000
HIGH=0xfacebeef00000000
MAX=(1<<64)-1
FILES={"folder/long asset.bin":b"abc","folder/raw":b"","folder/😀.bin":b"x",
       "é/asset":b"y","root.bin":b"z","a"*259:b"long","literal~1":b"ordinary"}


def encode(text,wide):
    return text.encode("utf-16-le" if wide else "ascii")+bytes(2 if wide else 1)


class ExistingNameTests(unittest.TestCase):
    def setUp(self):
        self.mem=Memory()
        for address in (PATH,OUT):self.mem.map(address,1024,"rw",b"!"*1024)
        self.table=VirtualFiles(FILES,tree=True)
        self.errors=[123]
        self.api=file_services(self.table,self.mem,set_last_error=self.errors.append)

    def call(self,name,*args):return self.api["kernel32.dll",name](*args)

    def query(self,name,path,capacity=260,output=OUT):
        self.mem.write(PATH,encode(path,name.endswith("W")))
        return self.call(name,PATH,output,HIGH|capacity)

    def test_existing_relative_absolute_extended_and_no_generated_alias(self):
        flat=file_services(VirtualFiles(FILES),self.mem)
        for name in NAMES:
            key=("kernel32.dll",name)
            self.assertNotIn(key,flat)
            self.assertNotIn(key,file_service_placeholders())
            self.assertIn(key,file_service_placeholders(tree=True))
            self.assertEqual(self.table.change_directory("C:/Xpider"),0)
            for path in (".","C:/XPIDER/","folder","FoLdEr/Long Asset.BIN",
                         "C:/Xpider/folder/RAW",r"\\?\C:\Xpider\Folder\raw",
                         "LITERAL~1","a"*259):
                raw=encode(path,name.endswith("W"))
                self.mem.write(OUT,b"!"*1024)
                self.assertEqual(self.query(name,path),len(raw)//(2 if name.endswith("W") else 1)-1)
                self.assertEqual(self.mem.read(OUT,len(raw)+1),raw+b"!")
            self.assertEqual(self.table.change_directory("folder"),0)
            self.assertEqual(self.query(name,"./RAW"),5)
            self.assertEqual(self.query(name,"LONGAS~1.BIN"),0)
            self.assertEqual(self.errors[-1],2)
        self.assertEqual(self.table.handle_count(),0)
        self.assertEqual(self.table._next_handle,0x20000)

    def test_utf16_code_units_and_relative_ascii_under_unicode_directory(self):
        for name in NAMES:
            wide=name.endswith("W")
            self.assertEqual(self.table.change_directory("C:/Xpider"),0)
            for path in ("folder/😀.bin","é/asset"):
                if wide:
                    raw=encode(path,True)
                    self.assertEqual(self.query(name,path),len(raw)//2-1)
                    self.assertEqual(self.mem.read(OUT,len(raw)),raw)
                else:
                    self.mem.write(PATH,path.encode("utf-8")+b"\0")
                    before=self.mem.read(OUT,128)
                    self.assertEqual(self.call(name,PATH,OUT,260),0)
                    self.assertEqual(self.errors[-1],87)
                    self.assertEqual(self.mem.read(OUT,128),before)
            self.assertEqual(self.table.change_directory("é"),0)
            self.assertEqual(self.query(name,"ASSET"),5)
            self.assertEqual(self.mem.read(OUT,len(encode("ASSET",wide))),encode("ASSET",wide))
            # The relative output does not include the Unicode parent.
            self.assertEqual(self.table.current_directory,"C:\\Xpider\\é")

    def test_missing_parent_leaf_and_malformed_namespace_errors(self):
        for name in NAMES:
            self.mem.write(OUT,b"!"*1024)
            self.assertEqual(self.table.change_directory("C:/Xpider"),0)
            for path,error in (("missing",2),("folder/missing",2),("missing/leaf",3),
                               ("root.bin/leaf",3),("folder/*",87),("folder//raw",87),
                               ("../root.bin",87),("C:/outside/root.bin",87),
                               ("//host/share/file",87),(r"\\?\D:\folder\raw",87),("",87)):
                for cap in (0,260):
                    self.assertEqual(self.query(name,path,cap),0)
                    self.assertEqual(self.errors[-1],error)
                    self.assertEqual(self.mem.read(OUT,1024),b"!"*1024)
            self.assertEqual(self.table.handle_count(),0)

    def test_exact_spans_sizes_aliasing_and_strict_argument_fields(self):
        for i,name in enumerate(NAMES):
            raw=encode("RoOt.BIN",name.endswith("W"))
            units=len(raw)//(2 if name.endswith("W") else 1)
            base=0x20000+i*0x10000
            self.mem.map(base,len(raw)-1,"rw",b"!"*(len(raw)-1))
            self.mem.map(base+0x1000,len(raw),"r",b"!"*len(raw))
            self.mem.map(base+0x2000,1,"rw",b"!")
            self.mem.map(base+0x2001,len(raw)-1,"rw",b"!"*(len(raw)-1))
            self.mem.map(base+0x3000,len(raw),"r",raw)
            self.mem.write(PATH,raw)
            self.mem.write(OUT,b"!"*1024)
            for cap in range(units):
                for output in (0,OUT,MAX+1):
                    self.assertEqual(self.call(name,PATH,output,HIGH|cap),units)
            self.assertEqual(self.mem.read(OUT,1024),b"!"*1024)
            for output in (0,True,base,base+0x1000,base+0x2000,MAX):
                self.assertEqual(self.call(name,PATH,output,units),0)
                self.assertEqual(self.errors[-1],87)
            for cap in (-1,True,MAX+1):
                self.assertEqual(self.call(name,PATH,OUT,cap),0)
                self.assertEqual(self.errors[-1],87)
            for pointer in (0,True,-1,MAX+1):
                self.assertEqual(self.call(name,pointer,OUT,units),0)
                self.assertEqual(self.errors[-1],87)
            self.assertEqual(self.call(name,base+0x3000,OUT,units),units-1)
            self.assertEqual(self.mem.read(OUT,len(raw)+1),raw+b"!")
            self.assertEqual(self.call(name,PATH,PATH+1,units),units-1)
            self.assertEqual(self.mem.read(PATH+1,len(raw)),raw)
            self.mem.write(PATH,raw)
            self.assertEqual(self.call(name,PATH,PATH,units),units-1)
            self.assertEqual(self.mem.read(PATH,len(raw)),raw)
            self.mem.map(MAX-len(raw)+1,len(raw),"rw")
            self.assertEqual(self.call(name,PATH,MAX-len(raw)+1,units),units-1)
            self.assertEqual(self.mem.read(MAX-len(raw)+1,len(raw)),raw)
            self.mem.unmap(MAX-len(raw)+1,len(raw))
            self.assertEqual(self.mem.read(base,len(raw)-1),b"!"*(len(raw)-1))

    def test_seeded_case_and_current_directory_ledger_keeps_file_cursors(self):
        rng=random.Random(0x5A0B)
        self.assertEqual(self.table.change_directory("folder"),0)
        h=self.table.open("long asset.bin")
        self.assertNotEqual(h,MAX)
        self.assertEqual(self.table.read(h,1),b"a")
        for _ in range(4096):
            name=rng.choice(NAMES)
            cwd=rng.choice((".","C:/Xpider","C:/Xpider/folder","C:/Xpider/é"))
            self.assertEqual(self.table.change_directory(cwd),0)
            where=self.table.current_directory
            path=rng.choice(("root.bin","folder/raw","long asset.bin","raw","asset","missing"))
            prefix=rng.choice(("", "./", "C:/Xpider/"))
            path=prefix+path
            path="".join(ch.upper() if rng.randrange(2) else ch for ch in path)
            key=path.replace("/", "\\").lower()
            if key.startswith("c:\\xpider\\"):key=key[len("c:\\xpider\\"):]
            else:
                parent=where[len("C:\\Xpider"):].lstrip("\\")
                if key.startswith(".\\"):key=key[2:]
                key=(parent+"\\" if parent else "")+key
            key=key.lower()
            present=key in {p.replace("/","\\").lower() for p in FILES}
            raw=encode(path,name.endswith("W"))
            self.mem.write(OUT,b"!"*128)
            ret=self.query(name,path)
            if present:
                self.assertEqual(ret,len(raw)//(2 if name.endswith("W") else 1)-1)
                self.assertEqual(self.mem.read(OUT,len(raw)),raw)
            else:
                self.assertEqual(ret,0)
                self.assertEqual(self.mem.read(OUT,128),b"!"*128)
            self.assertEqual(self.table.current_directory,where)
            self.assertEqual(self.table.handle_count(),1)
        self.assertEqual(self.table.read(h,8),b"bc")

    def test_named_imports_opt_in_and_repeated_a_w_calls(self):
        image=parse_pe(guest())
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image,return_from_entry=True,files=FILES)
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,files=FILES,file_tree=True,backend=backend)
            try:
                cpu.run(1000)
                base=image.image_base
                self.assertEqual(struct.unpack("<8I",cpu.memory.read(base+0x3100,32)),(9,8)*4)
                for i,name in enumerate(NAMES):
                    self.assertEqual(cpu.memory.read(base+0x3040+i*0x20,len(encode("RoOt.bin",name.endswith("W")))),encode("RoOt.bin",name.endswith("W")))
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()


def guest():
    iat={name:0x2200+i*8 for i,name in enumerate(NAMES)}
    code=bytearray.fromhex("48 83 ec 28")
    def rel(op,target):
        code.extend(bytes.fromhex(op));code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    for i,name in enumerate(NAMES):
        for probe in (True,False):
            rel("48 8d 0d",0x2580 if name.endswith("A") else 0x25a0)
            if probe:code.extend(bytes.fromhex("31 d2"))
            else:rel("48 8d 15",0x3040+i*0x20)
            code.extend(bytes.fromhex("41 b8")+struct.pack("<I",0 if probe else 9))
            rel("ff 15",iat[name]);rel("89 05",0x3100+8*i+(0 if probe else 4))
    code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
    data=build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2100,0,0,0x2300,0x2200)
    data[0x700:0x70d]=b"kernel32.dll\0"
    for i,name in enumerate(NAMES):
        rva=0x2340+0x30*i
        struct.pack_into("<Q",data,0x500+i*8,rva)
        struct.pack_into("<Q",data,0x600+i*8,rva)
        off=0x400+rva-0x2000
        record=b"\0\0"+name.encode("ascii")+b"\0"
        data[off:off+len(record)]=record
    for offset,wide in ((0x980,False),(0x9a0,True)):
        raw=encode("RoOt.bin",wide);data[offset:offset+len(raw)]=raw
    return data
