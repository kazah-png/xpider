"""Wave32 binary32 class masks and binary16 compare-exec classification."""
import math
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, write_commands, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_unary import unary, words, END, MASK
from tests.test_rdna_ternary import LOAD_TRIPLES, data_for
from tests.test_rdna_mask_e64 import compare, select
from tests.test_rdna_fp16_compare import instruction, run, FORMS
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (CMD_RUN_WAVE32_BUFFER, CMD_SET_TEXTURE,
                            CMD_DRAW_TEXTURED_QUAD, CMD_END, VRAM_BASE)
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_wave import execute_wave32, WaveProgramError, _compare

F32,F16=136,143
# One representative of every mask bit in the hardware-defined order.
F32_CLASSES=(0x7f800001,0x7fc00000,0xff800000,0xbf800000,0x80000001,
             0x80000000,0,1,0x3f800000,0x7f800000)
F16_CLASSES=(0x7c01,0x7e00,0xfc00,0xbc00,0x8001,0x8000,0,1,0x3c00,0x7c00)
F32_EDGES=F32_CLASSES+(0xff800001,0xffc00001,0x807fffff,0x00800000,
                       0x80800000,0x007fffff,0x7f7fffff,0xff7fffff)
F16_EDGES=F16_CLASSES+(0xfc01,0xfe01,0x83ff,0x0400,0x8400,0x03ff,0x7bff,0xfbff)


def ref(op, raw):
    if op==F32:
        raw &= 0xffffffff
        number=struct.unpack("<f",struct.pack("<I",raw))[0]
        quiet=bool(raw&0x00400000); tiny=2.0**-126
    else:
        raw &= 0xffff
        number=struct.unpack("<e",struct.pack("<H",raw))[0]
        quiet=bool(raw&0x0200); tiny=2.0**-14
    if math.isnan(number): return 1 if quiet else 0
    neg=math.copysign(1,number)<0
    if math.isinf(number): return 2 if neg else 9
    if number==0: return 5 if neg else 6
    if abs(number)<tiny: return 4 if neg else 7
    return 3 if neg else 8


def forms(op):
    # The pinned assembler only confirms W32 for ordinary F32 and for
    # both CMPX widths, not ordinary F16 destinations.
    return FORMS if op==F32 else ((False,True),(True,True))


def suffix(wide,cmpx,dst=31):
    return ((unary(1,0,129),0xbefe03c1,END) if cmpx else
            (0xbefe03c1,*select(0,128,129,dst if wide else 106),END))


class FloatClassTests(unittest.TestCase):
    def test_every_half_pattern_and_ten_class_bits(self):
        for raw in range(65536):
            dirty=raw|((raw*25173+13849)&0xffff)<<16
            expected=ref(F16,dirty)
            self.assertEqual(tuple(_compare(F16,dirty,1<<i) for i in range(10)),
                             tuple(i==expected for i in range(10)))
            self.assertFalse(_compare(F16,dirty,0xfffffc00))
            self.assertTrue(_compare(F16,dirty,0xffffffff))

    def test_binary32_edges_and_all_class_masks(self):
        rng=random.Random(136)
        for op,values in ((F32,F32_EDGES),(F16,F16_EDGES)):
            for mask in range(1024):
                for raw in values:
                    self.assertEqual(_compare(op,raw,mask|0xa5a50000),
                                     bool(mask&(1<<ref(op,raw))))
        for raw in (*F32_EDGES,*(rng.getrandbits(32) for _ in range(65536))):
            i=ref(F32,raw)
            self.assertEqual(tuple(_compare(F32,raw,1<<j) for j in range(10)),
                             tuple(j==i for j in range(10)))

    def test_all_supported_decoded_forms_and_exec_masks(self):
        rng=random.Random(136143)
        for op,edges in ((F32,F32_EDGES),(F16,F16_EDGES)):
            cases=[(raw,mask|0xdead0000) for raw in edges for mask in (0,0x3ff,*[1<<i for i in range(10)])]
            cases += [(rng.getrandbits(32),rng.getrandbits(32)) for _ in range(4096)]
            for start in range(0,len(cases),32):
                batch=cases[start:start+32]
                active=(MASK,0xaaaaaaaa,0x80000001,0)[(start//32)%4]
                expected=tuple(int(bool(active&(1<<j) and b&(1<<ref(op,a)))) for j,(a,b) in enumerate(batch))
                for wide,cmpx in forms(op):
                    self.assertEqual(run(op,batch,wide,cmpx,active),expected)
                if op==F32:self.assertEqual(run(op,batch,True,False,active,dst=106),expected)

    def test_inline_values_integer_masks_literals_and_aliases(self):
        for op in (F32,F16):
            for wide,cmpx in forms(op):
                for i,num in enumerate((0.5,-0.5,1.0,-1.0,2.0,-2.0,4.0,-4.0)):
                    raw=int.from_bytes(struct.pack("<f" if op==F32 else "<e",num),"little")
                    for mask in (1<<ref(op,raw),0,0x3ff,1):
                        code=words(unary(1,1,255),mask,unary(1,0,128),
                                   *instruction(op,wide,cmpx,240+i,257),*suffix(wide,cmpx))
                        self.assertEqual(execute_wave32(code),(int(bool(mask&(1<<ref(op,raw)))),)*32)
                # Raw literal classification including NaN sign/payload.
                edges=F32_EDGES if op==F32 else F16_EDGES
                for raw in edges:
                    mask=1<<ref(op,raw)
                    code=words(unary(1,1,255),mask,unary(1,0,128),
                               *instruction(op,wide,cmpx,255,257),raw,*suffix(wide,cmpx))
                    self.assertEqual(execute_wave32(code),(1,)*32)
                if wide:
                    for mask in (0,1,2,4,8,16,32,63,64,0xffffffff):
                        selector=128+mask if mask<=64 else 193
                        raw=0x80000000 if op==F32 else 0x8000
                        code=words(unary(1,1,255),raw,unary(1,0,128),
                                   *instruction(op,True,cmpx,257,selector),*suffix(True,cmpx))
                        self.assertEqual(execute_wave32(code),(int(bool(mask&32)),)*32)
                    for raw in edges:
                        code=words(unary(1,0,128),*instruction(op,True,cmpx,255,255),
                                   raw,*suffix(True,cmpx))
                        self.assertEqual(execute_wave32(code),(int(bool(raw&(1<<ref(op,raw)))),)*32)
        # Ordinary SGPR destination aliases S1; CMPX preserves VCC and SCC.
        pairs=[(F32_CLASSES[i%10],0x3ff) for i in range(32)]
        data=data_for([(a,b,0) for a,b in pairs])
        for active in (MASK,0x55555555,0x80000001,0):
            prefix=(*LOAD_TRIPLES,0xbe9f03ff,1<<8,0x7d8c00c1,0xbf008080,
                    unary(1,0,128),0xbefe03ff,active)
            for wide in (False,True):
                code=words(*prefix,*compare(F32,31,260,31),
                           *instruction(F32,wide,True),
                           unary(1,0,129),0xbefe03c1,
                           *select(1,128,130,31),*select(2,128,132,106),
                           0xd5250000,256|257<<9,0xd5250000,256|258<<9,
                           0xbf850001,unary(1,0,128),END)
                expected=tuple(4+int(bool(active&1<<i))+2*int(i%10==8 and bool(active&1<<i))
                               for i in range(32))
                self.assertEqual(execute_wave32(code,global_data=data),expected)

    def test_pinned_public_encodings_and_rejected_fields(self):
        for op,compact,widecode in ((F32,0x10,0x88),(F16,0x1e,0x8f)):
            for wide,cmpx in forms(op):
                actual=words(*instruction(op,wide,cmpx,257,258,10))
                expected=(bytes((0x7e if cmpx else 10,0,widecode+16*cmpx,0xd4,1,5,2,0))
                          if wide else bytes((1,5,compact+32*cmpx,0x7d)))
                self.assertEqual(actual,expected)
                if wide:
                    first,second=instruction(op,True,cmpx)
                    for bit in range(8,16):
                        with self.assertRaises(WaveProgramError):
                            execute_wave32(words(first|1<<bit,second,END))
                    for bit in range(18,32):
                        with self.assertRaises(WaveProgramError):
                            execute_wave32(words(first,second|1<<bit,END))
                    for dest in ((0,31,106,127) if cmpx else (32,126,127)):
                        with self.assertRaises(WaveProgramError):
                            execute_wave32(words((first&~255)|dest,second,END))
                    for selector in range(240,248):
                        with self.assertRaises(WaveProgramError):
                            execute_wave32(words(*instruction(op,True,cmpx,257,selector),END))
                    for a,b in ((288,257),(256,249),(32,257)):
                        with self.assertRaises(WaveProgramError):
                            execute_wave32(words(*instruction(op,True,cmpx,a,b),END))
                with self.assertRaisesRegex(WaveProgramError,"literal"):
                    execute_wave32(words(*instruction(op,wide,cmpx,255,257)))
            with self.assertRaisesRegex(WaveProgramError,"instruction boundary"):
                execute_wave32(words(0xbf820002,*instruction(op,True,True,255,257),0,END))
        for wide in (False,True):
            with self.assertRaises(WaveProgramError):
                execute_wave32(words(*instruction(F16,wide,False),END))

    def test_authored_class_texture_all_backends(self):
        output,data_offset=TEXTURE_OFFSET+128,TEXTURE_OFFSET+512
        # F32 positive/negative normal pixels: green, otherwise red.
        # F16 CMPX selects NaNs for a final blue overlay.
        shader=[*LOAD_TRIPLES,*compare(F32,31,260,261),
                # Use distinct literal colors via a scalar-backed select.
                unary(1,0,255),0xffff0000,
                unary(1,1,255),0xff00ff00,
                *select(0,256,257,31),
                *instruction(F16,True,True,262,131),
                unary(1,0,255),0xff0000ff,END]
        # Three source fields: F32 value, class mask, F16 raw value.
        triples=[(F32_CLASSES[i%10],(1<<3)|(1<<8),F16_CLASSES[i%10]|0xbeef0000)
                 for i in range(32)]
        expected=words(*(0xff0000ff if i%10 in (0,1) else
                         0xff00ff00 if i%10 in (3,8) else 0xffff0000
                         for i in range(32)))
        commands=[CMD_RUN_WAVE32_BUFFER,TEXTURE_OFFSET,len(shader),output,data_offset,512,
                  CMD_SET_TEXTURE,output,32,1,CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
        image=parse_pe(make_gpu_pe(commands))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                write_commands(cpu.memory,shader,TEXTURE_ADDRESS)
                cpu.memory.write(VRAM_BASE+data_offset,data_for(triples))
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.memory.read(VRAM_BASE+output,128),expected)
                self.assertEqual(cpu.gpu.present()[:128],expected)
            finally:
                if cpu.native_runner is not None: cpu.native_runner.close()
