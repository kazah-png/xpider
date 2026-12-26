"""Public gfx1030 narrow raw-buffer transfers and complete lane bounds."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_carry import s_mov
from tests.test_rdna_global_scalar_base import vector, literal
from tests.test_rdna_mubuf import load, resource, RAW_FLAGS
from tests.test_rdna_round import vop2
from tests.test_rdna_wave_scalar import binary, compare, words, END, MASK
from tests.test_sse41_extrema import backends
from xpider_emu.gpu import (
    CMD_DRAW_TEXTURED_QUAD, CMD_END, CMD_RUN_WAVE32_MUTABLE, CMD_SET_TEXTURE,
    GpuDevice, VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.rdna_scalar import execute_scalar, ScalarProgramError
from xpider_emu.rdna_wave import execute_wave32, execute_wave32_mutable, WaveProgramError

READS = ((8, 1, False), (9, 1, True), (10, 2, False), (11, 2, True))
WRITES = ((24, 1), (26, 2))


def signed_value(value, width, signed):
    if signed and value >= (1 << (8*width-1)):
        return (value - (1 << (8*width))) & MASK
    return value


class NarrowBufferTests(unittest.TestCase):
    def test_every_encoded_byte_and_halfword_both_extensions(self):
        for op, width, signed in READS:
            limit = 1 << (8*width)
            # Two halfword-sized windows preserve the 64 KiB limit.
            per_window = min(limit, 65536//width)
            for start in range(0, limit, per_window):
                data = b"".join(n.to_bytes(width,"little") for n in range(start,start+per_window))
                for i in range(0,per_window,32):
                    code=words(*resource(28,i*width,32*width),
                               vop2(26,31,128+width.bit_length()-1,0),
                               *load(op,31),0xbf8c3f70,vector(0,287),END)
                    self.assertEqual(execute_wave32(code,global_data=data),
                                     tuple(signed_value(n,width,signed)
                                           for n in range(start+i,start+i+32)),(op,start,i))

    def test_seeded_masks_offsets_aliases_and_raw_records(self):
        rng=random.Random(0xB0F806)
        data=rng.randbytes(65536)
        for op,width,signed in READS:
            for i in range(128):
                rsrc=(0,4,28)[i%3]
                dst=31 if i%2 else 16
                offen=i%4!=0
                stride=(width << rng.randrange(3)) if offen else 0
                span=31*stride+width
                base=0 if i==0 else (len(data)-span if i==1 else rng.randrange((len(data)-span)//width+1)*width)
                total=rng.randrange((len(data)-base-span)//width+1)*width
                immediate=rng.randrange(min(4095//width,total//width)+1)*width
                scalar=total-immediate
                extent=total+span+rng.randrange(len(data)-base-total-span+1)
                mask=MASK if i in (0,1) else rng.getrandbits(32)
                if i==2:mask=0
                prefix=[*resource(rsrc,base,extent),*s_mov(24,scalar),vector(dst,170)]
                if offen:prefix += [vop2(26,31,128+stride.bit_length()-1,0)]
                code=words(*prefix,*s_mov(126,mask),
                           *load(op,dst,rsrc,31 if offen else 0,24 if scalar else 128,immediate,offen),
                           *s_mov(126,MASK),vector(0,256+dst),END)
                result=[]
                for lane in range(32):
                    if not mask & 1<<lane:
                        result.append(lane*stride if offen and dst==31 else 42)
                        continue
                    a=base+total+lane*stride
                    value=sum(data[a+j] << (8*j) for j in range(width))
                    result.append(signed_value(value,width,signed))
                self.assertEqual(execute_wave32(code,global_data=data),tuple(result),(op,i))
        for op,width in WRITES:
            for i in range(128):
                rsrc=(0,4,28)[i%3]
                src=31 if i%2 else 16
                offen=i%4!=0
                stride=(width << rng.randrange(3)) if offen else 0
                span=31*stride+width
                base=0 if i==0 else (len(data)-span if i==1 else rng.randrange((len(data)-span)//width+1)*width)
                total=rng.randrange((len(data)-base-span)//width+1)*width
                immediate=rng.randrange(min(4095//width,total//width)+1)*width
                scalar=total-immediate
                extent=total+span+rng.randrange(len(data)-base-total-span+1)
                mask=rng.getrandbits(32) if offen else 1<<rng.randrange(32)
                if i==1:mask=MASK
                if i==2:mask=0
                datum=rng.getrandbits(32)
                prefix=[*resource(rsrc,base,extent),*s_mov(24,scalar),vop2(37,src,255,0),datum]
                if offen:prefix += [vop2(26,31,128+stride.bit_length()-1,0)]
                code=words(*prefix,*s_mov(126,mask),
                           *load(op,src,rsrc,31 if offen else 0,24 if scalar else 128,immediate,offen),END)
                expected=bytearray(data)
                for lane in range(32):
                    if mask & 1<<lane:
                        value=lane*stride if offen and src==31 else (datum+lane)&MASK
                        a=base+total+lane*stride
                        for j in range(width):expected[a+j]=(value>>(8*j))&255
                self.assertEqual(execute_wave32_mutable(code,global_data=data),bytes(expected),(op,i))

    def test_exact_width_alignment_and_resource_end(self):
        data=bytes(range(256))*32
        for op,width,signed in READS+tuple((op,w,False) for op,w in WRITES):
            write=op>=24
            run=execute_wave32_mutable if write else execute_wave32
            # Byte components may all be odd, halfwords may independently
            # be 2 modulo 4. Every component is checked for its own width.
            base=width
            offset=width
            immediate=4096-width
            lane_off=width
            relative=offset+immediate+lane_off
            extent=relative+width
            code=words(*resource(28,base,extent),*s_mov(24,offset),
                       *literal(31,lane_off),*literal(16,0xdeadbeef),*s_mov(126,1),
                       *load(op,16,28,31,24,immediate),*s_mov(126,MASK),
                       vector(0,272),END)
            if write:
                expected=bytearray(data)
                expected[base+relative:base+relative+width]=bytes((0xef,0xbe))[:width]
                self.assertEqual(run(code,global_data=data),bytes(expected))
            else:
                value=int.from_bytes(data[base+relative:base+relative+width],"little")
                self.assertEqual(run(code,global_data=data),
                                 (signed_value(value,width,signed),)+(0xdeadbeef,)*31)
            invalid=[
                (base,extent-1,offset,immediate,lane_off),
                (base,len(data)-base+1,offset,immediate,lane_off),
                (1<<32,extent,offset,immediate,lane_off),
                (base,extent,MASK&~(width-1),immediate,lane_off),
                (base,extent,offset,immediate,MASK&~(width-1)),
            ]
            if width==2:
                invalid += [(1,extent,offset,immediate,lane_off),
                            (base,extent,1,immediate,lane_off),
                            (base,extent,offset,1,lane_off),
                            (base,extent,offset,immediate,1),
                            (1,extent,1,immediate,lane_off)]
            for b,n,o,k,v in invalid:
                fault=words(*resource(28,b,n),*s_mov(24,o),*literal(31,v),
                            *s_mov(126,1),*load(op,16,28,31,24,k),END)
                with self.assertRaises(WaveProgramError,msg=(op,b,n,o,k,v)):
                    run(fault,global_data=data)
            # Last exact byte/halfword, including trailing non-dword extent.
            exact=words(*resource(28,len(data)-width,width),*s_mov(126,1),
                        *literal(16,0xdeadbeef),*load(op,16,28,0,128,0,False),
                        *s_mov(126,MASK),vector(0,272),END)
            if write:self.assertEqual(run(exact,global_data=data),
                                      data[:-width]+bytes((0xef,0xbe))[:width])
            else:self.assertEqual(run(exact,global_data=data)[0],
                                  signed_value(int.from_bytes(data[-width:],"little"),width,signed))

    def test_preserve_flags_inactive_words_and_prior_write_visibility(self):
        for store,width in WRITES:
            read=8 if width==1 else 10
            signed=read+1
            base=width
            original=words(*range(32))
            prefix=(*resource(28,base,width),compare(0,128,128),0x7d8c00c1,
                    *s_mov(126,1),*literal(16,0xdeadbeef),
                    *load(store,16,28,0,128,0,False),
                    *load(read,8,28,0,128,0,False),*load(signed,9,28,0,128,0,False),
                    0xbe9a037e,0xbe9b036a,binary(10,24,129,128))
            code=list(prefix)
            for reg,at in ((16,32),(8,36),(9,40),(24,44),(26,48),(27,52),(28,56),(30,60),(31,64)):
                if reg>=24:code.append(vector(4,reg));reg=4
                code += [0xdc708000|at,reg<<8]
            code.append(END)
            value=0xdeadbeef&((1<<(8*width))-1)
            expected=bytearray(original)
            expected[base:base+width]=value.to_bytes(width,"little")
            expected[32:68]=words(0xdeadbeef,value,signed_value(value,width,True),1,1,MASK,base,width,RAW_FLAGS)
            self.assertEqual(execute_wave32_mutable(words(*code),global_data=original),bytes(expected))
            # Empty EXEC still validates descriptor, but no lane access.
            for op in (read,signed,store):
                run=execute_wave32_mutable if op==store else execute_wave32
                empty=words(*resource(28,0,0),*literal(31,MASK),*s_mov(126,0),*load(op),
                            *s_mov(126,MASK),END)
                self.assertEqual(run(empty,global_data=original),
                                 original if op==store else tuple(range(32)))
                invalid=words(*resource(28,0,len(original)+1),*s_mov(126,0),*load(op),END)
                with self.assertRaises(WaveProgramError):run(invalid,global_data=original)

    def test_faults_reject_entire_wave_unsupported_modes_and_readonly(self):
        original=words(*range(64))
        mem=Memory();mem.map(VRAM_BASE,VRAM_SIZE,"rw")
        gpu=GpuDevice(mem);code_at,data_at,out=0x10000,0x20000,0x30000
        for op,width in WRITES:
            prefix=(*resource(28,0,width),*s_mov(126,1),*literal(16,0xffffffff),
                    *load(op,16,28,0,128,0,False))
            for late in (
                    (*resource(28,0,256),*s_mov(126,3),*load(op,16,28,0,128,0,False)),
                    (*resource(28,0,width),vop2(26,31,128+width.bit_length()-1,0),*s_mov(126,3),*load(op)),
                    (*resource(28,0,0),*load(8 if width==1 else 10),)):
                code=words(*prefix,*late,END)
                mem.write(VRAM_BASE+code_at,code);mem.write(VRAM_BASE+data_at,original)
                self.assertFalse(gpu.run_wave32_mutable(code_at,len(code)//4,data_at,256))
                self.assertEqual(mem.read(VRAM_BASE+data_at,256),original)
            first,second=load(op)
            with self.assertRaisesRegex(WaveProgramError,"mutable data window"):
                execute_wave32(words(0xbf820002,first,second,END),global_data=original)
        for op,_,_ in READS:
            code=words(*resource(28,0,1),vop2(26,31,128,0),*s_mov(126,3),*load(op),END)
            mem.write(VRAM_BASE+code_at,code);mem.write(VRAM_BASE+out,b"!"*128)
            self.assertFalse(gpu.run_wave32_buffer(code_at,len(code)//4,out,data_at,256))
            self.assertEqual(mem.read(VRAM_BASE+out,128),b"!"*128)
        for op in [o for o,_,_ in READS]+[o for o,_ in WRITES]:
            first,second=load(op)
            run=execute_wave32_mutable if op>=24 else execute_wave32
            for bit in (13,14,15,16,17,25):
                with self.assertRaises(WaveProgramError):run(words(first|1<<bit,second,END),global_data=original)
            for bit in (21,22,23):
                with self.assertRaises(WaveProgramError):run(words(first,second|1<<bit,END),global_data=original)
            for code in (words(first),words(0xbf820001,first,second,END)):
                with self.assertRaises(WaveProgramError):run(code,global_data=original)
            with self.assertRaises(ScalarProgramError):execute_scalar(words(first,second,END))
        for op in (25,27): # high-half variants remain outside the subset
            with self.assertRaises(WaveProgramError):
                execute_wave32_mutable(words(*load(op),END),global_data=original)

    def test_guest_draws_palette_from_narrow_nonzero_byte_offsets(self):
        # Write R and G through byte stores and BA through a short store;
        # each lane owns a disjoint four-byte pixel.
        shader=words(*resource(28,0,128),vop2(26,31,130,0),
                     vop2(37,16,255,0),0xdeadff10,*load(24,16),
                     vop2(37,16,255,0),0xbeef8040,*load(24,16,28,31,128,1),
                     *literal(16,0x1234ff90),*load(26,16,28,31,128,2),
                     0xbf8c3f70,END)
        data_at=TEXTURE_OFFSET+512
        commands=[CMD_RUN_WAVE32_MUTABLE,TEXTURE_OFFSET,len(shader)//4,data_at,128,
                  CMD_SET_TEXTURE,data_at,32,1,CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
        image=parse_pe(make_gpu_pe(commands))
        expected=b"".join(bytes((0x10+i,0x40+i,0x90,0xff)) for i in range(32))
        for backend in backends():
            cpu=create_pe_cpu(image,return_from_entry=True,gpu=True,backend=backend)
            try:
                cpu.memory.write(TEXTURE_ADDRESS,shader)
                cpu.memory.write(VRAM_BASE+data_at,bytes(128))
                cpu.run(100)
                self.assertEqual(cpu.regs["rax"],1)
                self.assertEqual(cpu.memory.read(VRAM_BASE+data_at,128),expected)
                self.assertEqual(cpu.gpu.present()[:128],expected)
            finally:
                if cpu.native_runner is not None:cpu.native_runner.close()


if __name__=="__main__":
    unittest.main()
