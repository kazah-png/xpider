"""Count only issued synthetic references, never host handles."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image, IMAGE_BASE
from tests.test_threads import make_cpu, THREAD_FN_RVA
from tests.test_sse41_extrema import backends
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.sync import Event, EventTable
from xpider_emu.threads import CURRENT_PROCESS, CURRENT_THREAD, thread_services
from xpider_emu.vfs import VirtualFiles

OUT = 0x510000
FILES = {"a": b"abc", "d/b": b"def"}


class ProcessHandleCountTests(unittest.TestCase):
    def setUp(self):
        self.cpu = make_cpu()
        self.scheduler = self.cpu.scheduler
        self.mem = self.cpu.memory
        self.mem.map(OUT, 64, "rw", b"!"*64)
        self.events = EventTable(self.scheduler)
        self.files = VirtualFiles(FILES, tree=True)
        self.snap = self.cpu.toolhelp
        self.api = thread_services(
            self.scheduler, events=self.events,
            additional_handle_count=lambda: self.snap.handle_count()+self.files.handle_count())
        self.call("SetLastError", 123)

    def call(self, name, *args):
        return self.api["kernel32.dll", name](*args)

    def count(self, expected):
        self.mem.write(OUT, b"!"*64)
        self.assertEqual(self.call("GetProcessHandleCount", CURRENT_PROCESS, OUT+1), 1)
        self.assertEqual(self.mem.read(OUT,64), b"!"+struct.pack("<I",expected)+b"!"*59)

    def worker(self):
        return self.call("CreateThread",0,0,IMAGE_BASE+THREAD_FN_RVA,0,4)

    def test_pseudo_handles_and_wait_registration_are_not_new_references(self):
        self.count(0)
        self.assertEqual(self.call("GetCurrentThread"),CURRENT_THREAD)
        self.assertEqual(self.call("GetCurrentProcess"),CURRENT_PROCESS)
        self.count(0)
        first,second = self.worker(),self.worker()
        self.count(2)
        self.assertEqual(self.events.duplicate(first),(0,6))
        self.count(2)
        # Exit state and closing an issued reference are separate.
        self.assertEqual(self.call("ResumeThread",first),1)
        self.assertTrue(self.scheduler.switch())
        self.assertEqual(self.scheduler.index,1)
        self.scheduler.exit_current(77)
        self.assertTrue(self.scheduler.switch())
        self.assertEqual(self.scheduler.index,0)
        self.count(2)
        self.assertEqual(self.call("CloseHandle",first),1)
        self.count(1)
        self.assertEqual(self.call("CloseHandle",first),0)
        self.assertEqual(self.call("CloseHandle",second),1)
        self.count(0)
        self.assertEqual(len(self.scheduler.threads),3)

    def test_named_aliases_file_mapping_search_and_snapshot_lifetimes(self):
        event,err = self.events.named_create(Event,b"example",self.events.create)
        self.assertEqual(err,0)
        alias,err = self.events.named_open(Event,b"example")
        self.assertEqual(err,0)
        file = self.files.open("a")
        file_alias,err = self.files.duplicate(file)
        self.assertEqual(err,0)
        directory,err = self.files.open_directory("d",read_attributes=True,list_directory=True)
        self.assertEqual(err,0)
        mapping,err = self.files.create_mapping(file,0)
        self.assertEqual(err,0)
        mapping_alias,err = self.files.duplicate(mapping)
        self.assertEqual(err,0)
        view,err = self.files.map_view(self.mem,mapping,0,0)
        self.assertEqual(err,0)
        search,_ = self.files.find_first("*")
        snapshot,err = self.snap.create(6)
        self.assertEqual(err,0)
        self.count(9)
        self.assertEqual(self.files.close(search),0)
        self.count(9)
        self.assertEqual(self.files.close(mapping),1)
        self.count(8)
        self.assertEqual(self.files.close(mapping_alias),1)
        self.count(7)
        self.assertEqual(self.mem.read(view,3),b"abc")
        self.assertTrue(self.files.unmap_view(self.mem,view))
        self.count(7)
        for i,(close,handle) in enumerate(((self.events.close,event),(self.events.close,alias),
                (self.files.close,file),(self.files.close,file_alias),(self.files.close,directory),
                (self.files.find_close,search),(self.snap.close,snapshot))):
            self.assertEqual(close(handle),1)
            self.count(6-i)
        self.assertEqual(self.call("GetLastError"),123)

    def test_seeded_mixed_reference_ledger(self):
        rng = random.Random(47411)
        entries = []
        categories = ("event","file","directory","mapping","search","snapshot")
        for _ in range(4096):
            if entries and (len(entries)>=20 or rng.randrange(3)==0):
                kind,handle = entries.pop(rng.randrange(len(entries)))
                close = (self.events.close if kind=="event" else self.snap.close if kind=="snapshot"
                         else self.files.find_close if kind=="search" else self.files.close)
                self.assertEqual(close(handle),1)
            else:
                kind = rng.choice(categories)
                sources = [h for k,h in entries if k==kind]
                if sources and kind in ("event","file","directory","mapping") and rng.randrange(2):
                    duplicate = self.events.duplicate if kind=="event" else self.files.duplicate
                    handle,err = duplicate(rng.choice(sources))
                    self.assertEqual(err,0)
                elif kind=="event":
                    handle = rng.choice((self.events.create,self.events.create_mutex,self.events.create_timer))()
                elif kind=="file":
                    handle = self.files.open("a")
                elif kind=="directory":
                    handle,err = self.files.open_directory("d",read_attributes=True,list_directory=True)
                    self.assertEqual(err,0)
                elif kind=="mapping":
                    source = self.files.open("a")
                    handle,err = self.files.create_mapping(source,0)
                    self.assertEqual(err,0)
                    self.assertEqual(self.files.close(source),1)
                elif kind=="search":
                    handle,record = self.files.find_first("*")
                    self.assertIsNotNone(record)
                else:
                    handle,err = self.snap.create(6)
                    self.assertEqual(err,0)
                entries.append((kind,handle))
            self.count(len(entries))
        self.assertEqual(self.call("GetLastError"),123)

    def test_exact_output_span_wrong_handles_and_failure_preservation(self):
        self.mem.map(OUT+0x1000,3,"rw",b"!!!")
        self.mem.map(OUT+0x1003,1,"rw",b"!")
        self.mem.map(OUT+0x2000,4,"r",b"!!!!")
        self.mem.map((1<<64)-4,4,"rw",b"!!!!")
        event = self.events.create()
        for handle in (0,CURRENT_THREAD,event,-1,True,0x1234):
            self.assertEqual(self.call("GetProcessHandleCount",handle,OUT),0)
            self.assertEqual(self.call("GetLastError"),6)
            self.assertEqual(self.mem.read(OUT,64),b"!"*64)
        for pointer in (0,-1,True,OUT+61,OUT+0x1000,OUT+0x2000,(1<<64)-3,1<<64):
            self.assertEqual(self.call("GetProcessHandleCount",CURRENT_PROCESS,pointer),0)
            self.assertEqual(self.call("GetLastError"),87)
            self.assertEqual(self.mem.read(OUT,64),b"!"*64)
        self.assertEqual(self.mem.read(OUT+0x1000,3),b"!!!")
        self.assertEqual(self.mem.read(OUT+0x1003,1),b"!")
        self.assertEqual(self.call("GetProcessHandleCount",CURRENT_PROCESS,(1<<64)-4),1)
        self.assertEqual(self.mem.read((1<<64)-4,4),struct.pack("<I",1))
        self.assertEqual(self.call("GetLastError"),87)

    def test_without_other_opt_ins(self):
        api = thread_services(self.scheduler)
        query = api["kernel32.dll","GetProcessHandleCount"]
        self.assertEqual(query(CURRENT_PROCESS,OUT),1)
        self.assertEqual(self.mem.read(OUT,4),bytes(4))
        worker = api["kernel32.dll","CreateThread"](0,0,IMAGE_BASE+THREAD_FN_RVA,0,4)
        self.assertEqual(query(CURRENT_PROCESS,OUT),1)
        self.assertEqual(self.mem.read(OUT,4),struct.pack("<I",1))
        self.assertEqual(api["kernel32.dll","CloseHandle"](worker),1)
        self.assertEqual(query(CURRENT_PROCESS,OUT),1)
        self.assertEqual(self.mem.read(OUT,4),bytes(4))


def guest():
    # Three independent named IAT bindings and a snapshot of live counts.
    names = ("GetProcessHandleCount","GetProcessHandleCount","GetProcessHandleCount",
             "CreateEventW","CloseHandle","GetLastError","SetLastError")
    code = bytearray.fromhex("48 83 ec 28")
    def emit(s):code.extend(bytes.fromhex(s))
    def rel(s,target):
        emit(s);code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))
    def call(i):rel("ff 15",0x2200+8*i)
    def query(i):
        emit("48 c7 c1 ff ff ff ff")
        rel("48 8d 15",0x3100+4*i)
        call(i);rel("89 05",0x3120+4*i)
    emit("b9 7b 00 00 00");call(6)
    query(0)
    emit("31 c9 31 d2 45 31 c0 45 31 c9");call(3);emit("48 89 c3")
    query(1)
    emit("48 89 d9");call(4)
    query(2)
    call(5);rel("89 05",0x312c)
    emit("48 83 c4 28 31 c0 c3")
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
    return data


class ProcessHandleCountGuestTests(unittest.TestCase):
    def test_repeated_iat_bindings_and_opt_in_tables(self):
        image=parse_pe(guest())
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image,win32_sync=True,files=FILES)
        for backend in backends():
            for files in (None,FILES):
                cpu=create_pe_cpu(image,return_from_entry=True,win32_threads=True,
                                  win32_sync=True,files=files,backend=backend)
                try:
                    snapshot,err=cpu.toolhelp.create(6)
                    self.assertEqual(err,0)
                    baseline=1
                    if files is not None:
                        cpu.files.open("a")
                        baseline+=1
                    cpu.run(1000)
                    self.assertEqual(struct.unpack("<3I",cpu.memory.read(IMAGE_BASE+0x3100,12)),
                                     (baseline,baseline+1,baseline))
                    # Unnamed creation and successful queries preserve last error.
                    self.assertEqual(struct.unpack("<4I",cpu.memory.read(IMAGE_BASE+0x3120,16)),
                                     (1,1,1,123))
                finally:
                    if cpu.native_runner is not None:cpu.native_runner.close()
