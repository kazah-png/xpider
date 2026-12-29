"""ASCII guest projections share the explicit wide environment, never the host."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_environment_copies import expected, GET, FREE
from tests.test_environment_mutation import make, pointer, change, NAME, VALUE, OUT, SLOT
from tests.test_process_environment import wide, QUERY, EXPAND
from tests.test_tls import build_image
from xpider_emu import codegen
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu

GET_A = "GetEnvironmentVariableA"
EXPAND_A = "ExpandEnvironmentStringsA"
SET_A = "SetEnvironmentVariableA"


def narrow(text):
    return text.encode("ascii") + b"\0"


def set_a(mem, call, name, value):
    mem.write(NAME, narrow(name))
    if value is not None:
        mem.write(VALUE, narrow(value))
    return call(SET_A, NAME, 0 if value is None else VALUE)


class AnsiEnvironmentTests(unittest.TestCase):
    def test_sizes_case_empty_missing_and_unrepresentable(self):
        mem, _, errors, call = make({"Name": "alpha", "Empty": "", "Unicode": "café😀"})
        for name, value in (("nAME", "alpha"), ("EMPTY", "")):
            mem.write(NAME, narrow(name))
            payload = narrow(value)
            mem.write(OUT, b"!" * 32)
            for capacity in range(len(payload)):
                self.assertEqual(call(GET_A, NAME, 0, capacity), len(payload))
                self.assertEqual(call(GET_A, NAME, OUT, capacity), len(payload))
                self.assertEqual(mem.read(OUT, 32), b"!" * 32)
            self.assertEqual(call(GET_A, NAME, OUT, (1 << 32) + len(payload)), len(payload)-1)
            self.assertEqual(mem.read(OUT, 32), payload + b"!" * (32-len(payload)))
        self.assertEqual(errors, [0])
        before = mem.read(OUT, 32)
        for name, error in (("Missing", 203), ("Unicode", 1113)):
            mem.write(NAME, narrow(name))
            for capacity in (0, 100):
                self.assertEqual(call(GET_A, NAME, OUT, capacity), 0)
                self.assertEqual(errors[-1], error)
                self.assertEqual(mem.read(OUT, 32), before)
        mem.write(NAME, wide("Unicode"))
        self.assertEqual(call(QUERY, NAME, OUT, 100), 6)
        self.assertEqual(mem.read(OUT, 14), wide("café😀"))

    def test_nonrecursive_expansion_and_projection_failure(self):
        mem, _, errors, call = make({"X": "12", "Nested": "%X%", "U": "é", "Empty": ""})
        choices = [("%X%", "12"), ("%Nested%", "%X%"), ("%EMPTY%", ""),
                   ("%unknown%", "%unknown%"), ("%%", "%%"), (" / ", " / ")]
        rng = random.Random(901)
        for _ in range(1024):
            tokens = [rng.choice(choices) for _ in range(rng.randrange(1, 24))]
            src = narrow("".join(a for a, _ in tokens))
            result = narrow("".join(b for _, b in tokens))
            mem.write(NAME, src)
            mem.write(OUT, b"!" * 512)
            self.assertEqual(call(EXPAND_A, NAME, 0, len(result)-1), len(result))
            self.assertEqual(call(EXPAND_A, NAME, OUT, len(result)), len(result))
            self.assertEqual(mem.read(OUT, 512), result + b"!" * (512-len(result)))
        before = mem.read(OUT, 512)
        mem.write(NAME, b"%U%\0")
        for capacity in (0, 512):
            self.assertEqual(call(EXPAND_A, NAME, OUT, capacity), 0)
            self.assertEqual(errors[-1], 1113)
            self.assertEqual(mem.read(OUT, 512), before)

    def test_mixed_mutations_and_wide_snapshots(self):
        mem, _, errors, call = make({"First": "start"})
        ledger = {"First": "start"}
        frozen = call(GET)
        rng = random.Random(902)
        for step in range(2048):
            name = rng.choice(("First", "SECOND", "third", "FOURTH"))
            name = name.swapcase() if rng.randrange(2) else name
            use_a = bool(rng.randrange(2))
            value = rng.choice((None, "", "%First%", str(step), "a=b", "plain" if use_a else "😀"))
            old_name = next((k for k in ledger if k.lower() == name.lower()), name)
            self.assertEqual((set_a if use_a else change)(mem, call, name, value), 1)
            if value is None:
                ledger.pop(old_name, None)
            else:
                ledger[old_name] = value
            raw = expected(ledger)
            self.assertEqual(mem.read(pointer(mem), len(raw)), raw)
            mem.write(NAME, narrow(name))
            ret = call(GET_A, NAME, OUT, 100)
            if value is None or value == "😀":
                self.assertEqual(ret, 0)
                self.assertEqual(errors[-1], 203 if value is None else 1113)
            else:
                self.assertEqual(ret, len(value))
                self.assertEqual(mem.read(OUT, len(value)+1), narrow(value))
            mem.write(NAME, wide(name))
            self.assertEqual(call(QUERY, NAME, OUT, 100), 0 if value is None else len(wide(value))//2-1)
            if value is not None:
                self.assertEqual(mem.read(OUT, len(wide(value))), wide(value))
        self.assertEqual(mem.read(frozen, len(expected({"First": "start"}))), expected({"First": "start"}))
        self.assertEqual(call(FREE, frozen), 1)

    def test_exact_spans_overlap_and_malformed_inputs(self):
        mem, _, errors, call = make({"X": "abc"})
        mem.map(0x60000, 4, "rw", b"!!!!")
        mem.map(0x61000, 3, "rw", b"!!!")
        mem.map(0x61003, 1, "rw", b"!")
        mem.map(0x62000, 4, "r", b"!!!!")
        mem.map((1<<64)-4, 4, "rw", b"!!!!")
        mem.write(NAME, b"X\0")
        for dst in (0, True, 0x61000, 0x62000, (1<<64)-3):
            self.assertEqual(call(GET_A, NAME, dst, 4), 0)
            self.assertEqual(errors[-1], 87)
        self.assertEqual(mem.read(0x61000, 3), b"!!!")
        self.assertEqual(mem.read(0x61003, 1), b"!")
        for dst in (0x60000, (1<<64)-4, NAME):
            mem.write(NAME, b"X\0")
            self.assertEqual(call(GET_A, NAME, dst, 4), 3)
            self.assertEqual(mem.read(dst, 4), b"abc\0")
        mem.write(NAME, b"%X%\0")
        for dst in (NAME, NAME+3):
            self.assertEqual(call(EXPAND_A, NAME, dst, 4), 0)
            self.assertEqual(mem.read(NAME, 4), b"%X%\0")
        self.assertEqual(call(EXPAND_A, NAME, NAME+4, 4), 4)
        self.assertEqual(mem.read(NAME, 8), b"%X%\0abc\0")
        mem.write(VALUE, b"new\0")
        addr = pointer(mem)
        for raw in (b"\0", b"A=B\0", b"\xff\0"):
            mem.write(NAME, raw)
            self.assertEqual(call(GET_A, NAME, OUT, 100), 0)
            self.assertEqual(call(SET_A, NAME, VALUE), 0)
            self.assertEqual(errors[-1], 87)
        mem.write(NAME, b"X\0")
        for value in (True, -1, 0x50000):
            self.assertEqual(call(SET_A, NAME, value), 0)
        mem.write(VALUE, b"\x80\0")
        self.assertEqual(call(SET_A, NAME, VALUE), 0)
        self.assertEqual(pointer(mem), addr)
        self.assertEqual(mem.read(addr, len(expected({"X":"abc"}))), expected({"X":"abc"}))

    def test_character_and_expansion_budgets_and_mutation_atomicity(self):
        mem, _, errors, call = make({})
        huge = "x" * (SLOT//2-4)
        self.assertEqual(set_a(mem, call, "X", huge), 1)
        addr = pointer(mem)
        self.assertEqual(mem.read(addr, SLOT), expected({"X": huge}))
        self.assertEqual(set_a(mem, call, "X", huge+"x"), 0)
        self.assertEqual(errors[-1], 8)
        self.assertEqual(pointer(mem), addr)
        mem.write(NAME, b"%X%%X%\0")
        self.assertEqual(call(EXPAND_A, NAME, OUT, SLOT), 0)
        self.assertEqual(errors[-1], 8)
        mem.write(NAME, b"!"*(SLOT//2))
        self.assertEqual(call(EXPAND_A, NAME, OUT, SLOT), 0)
        self.assertEqual(errors[-1], 87)
        mem.write(NAME, b"x"*(SLOT//2-1)+b"\0")
        self.assertEqual(call(EXPAND_A, NAME, OUT, SLOT), SLOT//2)
        self.assertEqual(mem.read(OUT, SLOT//2), b"x"*(SLOT//2-1)+b"\0")

    def test_authored_imports_across_four_backends(self):
        names = (SET_A, GET_A, EXPAND_A, QUERY)
        iat = {name: 0x20d0+i*8 for i, name in enumerate(names)}
        code = bytearray.fromhex("48 83 ec 28")
        def rel(op, target):
            code.extend(bytes.fromhex(op))
            code.extend(struct.pack("<i", target-(0x1000+len(code)+4)))
        for i, (symbol, src, dst, cap) in enumerate((
                (SET_A, 0x3000, 0x3020, 0), (GET_A, 0x3000, 0x3080, 20),
                (EXPAND_A, 0x3040, 0x30a0, 20), (QUERY, 0x3060, 0x30c0, 20),
                (SET_A, 0x3000, 0x30e0, 0), (GET_A, 0x3000, 0x30f0, 20))):
            rel("48 8d 0d", src)
            rel("48 8d 15", dst)
            code.extend(bytes.fromhex("41 b8")+struct.pack("<I", cap))
            rel("ff 15", iat[symbol])
            rel("89 05", 0x3100+4*i)
        code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
        data = build_image(code=bytes(code), callbacks=(), directory=(0,0))
        struct.pack_into("<II",data,0x98+112+8,0x2040,40)
        struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2120,0x20d0)
        data[0x520:0x52d]=b"kernel32.dll\0"
        for i, name in enumerate(names):
            rva=0x2140+0x40*i
            struct.pack_into("<Q",data,0x480+i*8,rva)
            struct.pack_into("<Q",data,0x4d0+i*8,rva)
            offset=0x400+rva-0x2000
            rec=b"\0\0"+name.encode("ascii")+b"\0"
            data[offset:offset+len(rec)]=rec
        for offset, raw in ((0xa00,b"NaMe\0"),(0xa20,b"value\0"),(0xa40,b"%NAME%/x\0"),
                            (0xa60,wide("name")),(0xae0,b"new\0")):
            data[offset:offset+len(raw)]=raw
        image=parse_pe(data)
        for backend in ("interpreter","jit","native","block"):
            if backend=="native" and load_library() is None: continue
            if backend=="block" and not codegen.available(): continue
            with self.subTest(backend=backend):
                cpu=create_pe_cpu(image, return_from_entry=True,win32_environment=True,
                                  win32_threads=True,environment={"Name":"old"},backend=backend)
                try:
                    cpu.run(max_steps=1000)
                    base=image.image_base
                    self.assertEqual(struct.unpack("<6I",cpu.memory.read(base+0x3100,24)),(1,5,8,5,1,3))
                    self.assertEqual(cpu.memory.read(base+0x3080,6),b"value\0")
                    self.assertEqual(cpu.memory.read(base+0x30a0,8),b"value/x\0")
                    self.assertEqual(cpu.memory.read(base+0x30c0,12),wide("value"))
                    self.assertEqual(cpu.memory.read(base+0x30f0,4),b"new\0")
                finally:
                    if cpu.native_runner is not None: cpu.native_runner.close()
