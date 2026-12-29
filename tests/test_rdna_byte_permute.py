"""Public GFX10 byte selection and three-input XOR in unmodified VOP3A."""
import itertools
import random
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_unary import unary, words, END, MASK
from tests.test_rdna_ternary import LOAD_TRIPLES, data_for, ternary
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (CMD_RUN_WAVE32_BUFFER, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError

PERM, XOR3 = 836, 376


def perm_reference(a, b, c):
    data = b.to_bytes(4, "little") + a.to_bytes(4, "little")
    # Independent byte lookup table: four signs of signed 16-bit cells.
    extension = bytes(255 if int.from_bytes(data[i:i+2], "little", signed=True) < 0
                      else 0 for i in range(0, 8, 2))
    table = data + extension + bytes(1) + bytes([255])*243
    return int.from_bytes(bytes(table[index] for index in c.to_bytes(4, "little")), "little")


def xor_reference(a, b, c):
    return int("".join(str(sum(int(bit) for bit in digit) % 2)
                       for digit in zip(*(f"{v:032b}" for v in (a, b, c)))), 2)


def reference(op, a, b, c):
    return perm_reference(a, b, c) if op == PERM else xor_reference(a, b, c)


class BytePermuteWaveTests(unittest.TestCase):
    def assert_groups(self, op, triples):
        code = words(*LOAD_TRIPLES, *ternary(op, 0, 260, 261, 262), END)
        for start in range(0, len(triples), 32):
            batch = triples[start:start+32]
            got = execute_wave32(code, global_data=data_for(batch+[(0, 0, 0)]*(32-len(batch))))
            self.assertEqual(got[:len(batch)], tuple(reference(op, *t) for t in batch), (op, start))

    def test_published_bytes_all_control_values_and_sign_patterns(self):
        # LLVM 19.1.7 gfx10_asm_vop3.s: v5, v1, v2, v3.
        self.assertEqual(words(*ternary(PERM, 5, 257, 258, 259)).hex(), "050044d701050e04")
        self.assertEqual(words(*ternary(XOR3, 5, 257, 258, 259)).hex(), "050078d501050e04")
        cases = []
        for mask in range(16):
            raw = bytes([0x21, 0x34 | ((mask&1)<<7),
                         0x45, 0x56 | ((mask&2)<<6),
                         0x67, 0x78 | ((mask&4)<<5),
                         0x19, 0x2a | ((mask&8)<<4)])
            b, a = (int.from_bytes(raw[i:i+4], "little") for i in (0, 4))
            for control in range(256):
                # Permutations of 0..255 independently in each byte slot.
                c = int.from_bytes(bytes((control, control^255, (control+137)%256,
                                          (control*197+19)%256)), "little")
                cases.append((a, b, c))
        self.assert_groups(PERM, cases)

    def test_composed_selector_classes_and_seeded_inputs(self):
        # Every combination of the fourteen semantic selector classes.
        a, b = 0xfedcba98, 0x76543210
        triples = [(a, b, int.from_bytes(bytes(selectors), "little"))
                   for selectors in itertools.product(range(14), repeat=4)]
        self.assert_groups(PERM, triples)
        rng = random.Random(0xD744)
        triples = [(rng.getrandbits(32), rng.getrandbits(32), rng.getrandbits(32))
                   for _ in range(4096)]
        self.assert_groups(PERM, triples)
        self.assert_groups(XOR3, triples)

    def test_xor_truth_table_and_directed_byte_boundaries(self):
        cases = [(a, b, c) for a,b,c in itertools.product((0, MASK), repeat=3)]
        cases += [(1<<i, 1<<j, 1<<k) for i in range(32) for j in (0, i, 31) for k in (0, i, 31)]
        self.assert_groups(XOR3, cases)
        # Highest and lowest source bytes, negative/positive halfwords,
        # explicit zero, ones, and controls above a four-bit truncation.
        self.assert_groups(PERM, [(0x7f01ff80, 0x8001007f, c) for c in
                            (0x07060504, 0x03020100, 0x0b0a0908,
                             0xff800d0c, 0x100021fe, 0x00000000)])

    def test_aliases_sparse_exec_preserve_flags(self):
        triples = [(0x805fe123+i, 0xa06db32f-i, 0x0d080400+i%8) for i in range(32)]
        data = data_for(triples)
        for op in (PERM, XOR3):
            want = tuple(reference(op,*t) for t in triples)
            for dst in (4,5,6,31):
                code = words(*LOAD_TRIPLES,*ternary(op,dst,260,261,262),
                             unary(1,0,256+dst),END)
                self.assertEqual(execute_wave32(code,global_data=data),want)
            for mask in (0,0xaaaaaaaa,0x80000001):
                code = words(*LOAD_TRIPLES,0x7d8c00c1,0xbf008080,
                             0xbefe03ff,mask,*ternary(op,0,260,261,262),
                             0xbefe03c1,0xbf850001,unary(1,0,128),0x02000080,END)
                self.assertEqual(execute_wave32(code,global_data=data),
                                 tuple(v if mask&1<<i else i for i,v in enumerate(want)))

    def test_scalar_literals_inline_and_reserved_encodings(self):
        a,b = 0x807f31ff,0x010b0804
        prefix=(0xbe9f03ff,a,0xbe9e03ff,b,0x7d8c00c1)
        for op in (PERM,XOR3):
            for selectors,values,suffix in (
                ((31,30,128),(a,b,0),()),
                ((255,31,255),(b,a,b),(b,)),
                ((31,255,242),(a,b,0x3f800000),(b,)),
                ((126,106,128),(MASK,MASK,0),()),
                ((256,31,208),(None,a,0xfffffff0),()),
                ((192,256,31),(64,None,a),())):
                code=words(*prefix,*ternary(op,0,*selectors),*suffix,END)
                self.assertEqual(execute_wave32(code),tuple(reference(op,*(i if v is None else v
                                  for v in values)) for i in range(32)),(op,selectors))
            first,second=ternary(op,0,256,257,258)
            for bit in range(8,16):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first|1<<bit,second,END))
            for bit in range(27,32):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(first,second|1<<bit,END))
            for args in ((32,256,257,258),(0,288,257,258),(0,256,32,258),
                         (0,256,249,258),(0,1,2,3),(0,256,257,288)):
                with self.assertRaises(WaveProgramError):
                    execute_wave32(words(*ternary(op,*args),END))
            with self.assertRaisesRegex(WaveProgramError,"operand word"):
                execute_wave32(words(first))
            with self.assertRaisesRegex(WaveProgramError,"literal"):
                execute_wave32(words(*ternary(op,0,256,255,258)))
            with self.assertRaisesRegex(WaveProgramError,"instruction boundary"):
                execute_wave32(words(0xbf820001,first,second,END))
            with self.assertRaisesRegex(WaveProgramError,"instruction boundary"):
                execute_wave32(words(0xbf820002,*ternary(op,0,255,255,255),123,END))
            self.assertEqual(execute_wave32(words(0xbf820003,*ternary(op,0,255,255,255),123,END)),
                             tuple(range(32)))


class BytePermuteGuestTests(unittest.TestCase):
    def test_authored_channel_reordering_texture(self):
        output,data_offset = TEXTURE_OFFSET+128,TEXTURE_OFFSET+512
        shader = [*LOAD_TRIPLES,*ternary(PERM,3,260,261,262),
                  *ternary(XOR3,0,259,128,255),0x00010000,END]
        triples = [(0x1234ab00+i,0x8765cd00+2*i,0x0d0c0400) for i in range(32)]
        commands = [CMD_RUN_WAVE32_BUFFER,TEXTURE_OFFSET,len(shader),output,
                    data_offset,512,CMD_SET_TEXTURE,output,32,1,
                    CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
        want = [0xff010000 | i<<8 | 2*i for i in range(32)]
        self.assertEqual(len(set(want)),32)
        for backend in backends():
            cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),return_from_entry=True,gpu=True,backend=backend)
            try:
                write_commands(cpu.memory, shader, TEXTURE_ADDRESS)
                cpu.memory.write(VRAM_BASE+data_offset,data_for(triples))
                cpu.run(max_steps=100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.memory.read(VRAM_BASE+output,128),words(*want))
                self.assertEqual(cpu.gpu.present()[:128],words(*want))
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()
