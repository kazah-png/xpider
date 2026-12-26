"""Checked gfx1030 dword stores to explicitly supplied raw resources."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_gpu import make_gpu_pe, TEXTURE_OFFSET, TEXTURE_ADDRESS
from tests.test_rdna_carry import s_mov
from tests.test_rdna_global_scalar_base import vector, literal
from tests.test_rdna_mubuf import load, resource, RAW_FLAGS
from tests.test_rdna_round import vop2
from tests.test_rdna_smem import load as scalar_load, pair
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

OP_COUNTS = ((28,1),(29,2),(31,3),(30,4))


class VectorBufferStoreTests(unittest.TestCase):
    def test_seeded_masked_writes_against_independent_byte_ledger(self):
        rng=random.Random(0xB0FF570)
        original=rng.randbytes(65536)
        for op,count in OP_COUNTS:
            for i in range(100):
                rsrc=(0,4,28)[i%3]
                data=32-count if i%2 else 4
                offen=i%4!=0
                stride=(1 << (count-1).bit_length())*4 if offen else 0
                span=31*stride+count*4
                base=(0 if i==0 else len(original)-span if i==1
                      else rng.randrange((len(original)-span)//4+1)*4)
                total=rng.randrange((len(original)-base-span)//4+1)*4
                imm=rng.randrange(min(1023,total//4)+1)*4
                scalar=total-imm
                extent=total+span
                if i%3==2:
                    extent+=rng.randrange(len(original)-base-extent+1)
                mask=(MASK if i==1 else rng.getrandbits(32)) if offen else 1<<rng.randrange(32)
                if i==2:
                    mask=0
                inputs=[rng.getrandbits(32) for _ in range(count)]
                prefix=[*resource(rsrc,base,extent),*s_mov(24,scalar)]
                for j,datum in enumerate(inputs):
                    prefix += [vop2(37,data+j,255,0),datum]
                if offen:
                    prefix += [vop2(26,31,128+stride.bit_length()-1,0)]
                prefix += [*s_mov(126,mask),*load(op,data,rsrc,31 if offen else 0,
                            24 if scalar else 128,imm,offen),END]
                expected=bytearray(original)
                for lane in range(32):
                    if mask & 1<<lane:
                        for j,datum in enumerate(inputs):
                            start=base+total+lane*stride+4*j
                            value=lane*stride if offen and data+j==31 else (datum+lane)&MASK
                            expected[start:start+4]=value.to_bytes(4,"little")
                result=execute_wave32_mutable(words(*prefix),global_data=original)
                self.assertEqual(result,bytes(expected),(op,i))
        self.assertIsInstance(original,bytes)

    def test_checked_resource_and_active_lane_bounds(self):
        original=bytes(256)
        for op,count in OP_COUNTS:
            width=count*4
            for base,extent,off,imm,lane_off in (
                    (1,width,0,0,0),(0,width,1,0,0),(0,width,0,1,0),
                    (0,width,0,0,2),(0,width-1,0,0,0),(0,width,4,0,0),
                    (0,width,0,4,0),(0,width,0,0,4),(256-width+4,width,0,0,0),
                    (0,257,0,0,0),(1<<32,width,0,0,0),(0,MASK,0,0,0),
                    (0,width,MASK&~3,4,0),(0,width,0,4,MASK&~3)):
                code=words(*resource(0,base,extent),*s_mov(24,off),
                           *literal(31,lane_off),*s_mov(126,1),
                           *load(op,16,0,31,24,imm),END)
                with self.assertRaises(WaveProgramError):
                    execute_wave32_mutable(code,global_data=original)
            exact=words(*resource(0,256-width,width),*s_mov(126,1),*literal(31,0),
                        *(vector(16+j,170) for j in range(count)),*load(op,16,0),END)
            self.assertEqual(execute_wave32_mutable(exact,global_data=original),
                             bytes(256-width)+words(*([42]*count)))
            empty=words(*resource(28,0,0),*literal(31,MASK),*s_mov(126,0),*load(op),END)
            self.assertEqual(execute_wave32_mutable(empty,global_data=original),original)
            invalid=words(*resource(28,0,257),*s_mov(126,0),*load(op),END)
            with self.assertRaises(WaveProgramError):
                execute_wave32_mutable(invalid,global_data=original)

    def test_conflicting_writes_and_late_faults_do_not_publish(self):
        original=words(*range(64))
        mem=Memory();mem.map(VRAM_BASE,VRAM_SIZE,"rw")
        gpu=GpuDevice(mem);code_at,data_at=0x10000,0x20000
        # First store is legal and would change a word. The following
        # instruction either aliases, partially overlaps or exceeds the resource.
        prefix=(*resource(28,0,4),*s_mov(126,1),vector(1,170),
                *load(28,1,28,0,128,0,False))
        for op,count in OP_COUNTS:
            width=count*4
            cases=[(*resource(28,0,256),*s_mov(126,3),*load(op,16,28,0,128,0,False)),
                   (*resource(28,0,width+4),vop2(26,31,130,0),*s_mov(126,7),*load(op))]
            if count>1:
                cases.append((*resource(28,0,256),vop2(26,31,130,0),
                              *s_mov(126,3),*load(op)))
            for case in cases:
                code=words(*prefix,*case,END)
                mem.write(VRAM_BASE+code_at,code);mem.write(VRAM_BASE+data_at,original)
                with self.assertRaises(WaveProgramError):
                    execute_wave32_mutable(code,global_data=original)
                self.assertFalse(gpu.run_wave32_mutable(code_at,len(code)//4,data_at,256))
                self.assertEqual(mem.read(VRAM_BASE+data_at,256),original)
            # Adjacent groups are legal, despite overlapping source and
            # address register identities.
            code=words(*resource(28,0,2*width),*s_mov(126,3),
                       vector(31,256),*([vop2(37,31,256,31)]*(width-1)),
                       *load(op,32-count),END)
            result=execute_wave32_mutable(code,global_data=original)
            expected=words(*([0]*count),*([0]*(count-1)),width)+original[2*width:]
            self.assertEqual(result,expected)

    def test_flags_data_and_descriptor_reads_from_mutable_window(self):
        for op,count in OP_COUNTS:
            width=count*4
            # Descriptor lives inside the explicit data window. SMEM
            # fetches it; MUBUF stores then reads through the same resource.
            original=words(32,0,width,RAW_FLAGS)+bytes(240)
            prefix=(*pair(0,0),*scalar_load(2,28,0),0xbf8cc07f,
                    compare(0,128,128),0x7d8c00c1,*s_mov(126,1),
                    *(vector(16+j,170+j) for j in range(count)),
                    *load(op,16,28,0,128,0,False),0xbe9a037e,0xbe9b036a,
                    binary(10,24,129,128),*load(op-16,8,28,0,128,0,False))
            # The store did not change data VGPRs, EXEC, VCC, SCC or
            # resource words. Publish observable witnesses through fixed
            # global stores at offsets beyond the resource.
            witnesses=[(16+j,64+4*j) for j in range(count)]
            witnesses += [(8+j,80+4*j) for j in range(count)]
            witnesses += [(24,96),(26,100),(27,104)]
            code=list(prefix)
            for reg,at in witnesses:
                # The last three are scalar registers, copied to v4.
                if at>=96:
                    code.append(vector(4,reg));reg=4
                code += [0xdc708000|at,reg<<8]
            code.append(END)
            expected=bytearray(original)
            for j in range(count):
                for at in (32,64,80):
                    expected[at+4*j:at+4*j+4]=struct.pack("<I",42+j)
            expected[96:108]=words(1,1,MASK)
            self.assertEqual(execute_wave32_mutable(words(*code),global_data=original),
                             bytes(expected))

    def test_reject_unsupported_encodings_and_read_only_dispatches(self):
        original=bytes(256)
        for op,count in OP_COUNTS:
            first,second=load(op)
            for bit in (13,14,15,16,17,25):
                with self.assertRaises(WaveProgramError):
                    execute_wave32_mutable(words(first|1<<bit,second,END),global_data=original)
            for bit in (21,22,23):
                with self.assertRaises(WaveProgramError):
                    execute_wave32_mutable(words(first,second|1<<bit,END),global_data=original)
            for dst,rsrc,addr,soff,offen in (
                    (32,0,31,128,True),(16,32,31,128,True),(16,0,32,128,True),
                    (16,0,31,32,True),(16,0,31,124,True),(16,0,31,129,True),
                    (16,0,31,128,False)):
                with self.assertRaises(WaveProgramError):
                    execute_wave32_mutable(words(*load(op,dst,rsrc,addr,soff,0,offen),END),
                                           global_data=original)
            if count>1:
                with self.assertRaises(WaveProgramError):
                    execute_wave32_mutable(words(*load(op,31),END),global_data=original)
            for base in (1<<48,1<<62,1<<63):
                code=words(*resource(28,base,256),*load(op),END)
                with self.assertRaises(WaveProgramError):
                    execute_wave32_mutable(code,global_data=original)
            for bit in range(32):
                code=words(*resource(28,0,256,RAW_FLAGS^1<<bit),*load(op),END)
                with self.assertRaises(WaveProgramError):
                    execute_wave32_mutable(code,global_data=original)
            for code in (words(first),words(0xbf820001,first,second,END)):
                with self.assertRaises(WaveProgramError):
                    execute_wave32_mutable(code,global_data=original)
            skipped=words(0xbf820002,first,second,END)
            for data in (None,original):
                with self.assertRaisesRegex(WaveProgramError,"mutable data window"):
                    execute_wave32(skipped,global_data=data)
            self.assertEqual(execute_wave32_mutable(skipped,global_data=original),original)
            with self.assertRaises(ScalarProgramError):
                execute_scalar(words(first,second,END))

    def test_guest_draws_palette_from_mutable_buffer_resource(self):
        shader=words(*resource(28,0,128),vop2(26,31,130,0),
                     vop2(37,16,255,0),0xff000080,*load(28),0xbf8c3f70,END)
        data_at=TEXTURE_OFFSET+512
        commands=[CMD_RUN_WAVE32_MUTABLE,TEXTURE_OFFSET,len(shader)//4,data_at,128,
                  CMD_SET_TEXTURE,data_at,32,1,CMD_DRAW_TEXTURED_QUAD,0,0,32,1,CMD_END]
        image=parse_pe(make_gpu_pe(commands))
        expected=words(*(0xff000080+i for i in range(32)))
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
