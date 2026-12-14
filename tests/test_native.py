"""Differential tests: interpreter, Python recompiler and the native core.

Every program is run three times from the same initial state and the final
registers, flags, RIP, timestamp and memory must agree. The native core is an
optional build (``python scripts/build_native.py``); without the DLL the suite
skips instead of failing.
"""

import random
import unittest

from xpider_emu.cpu import CPU, StepLimitExceeded
from xpider_emu.jit import BlockJit
from xpider_emu.memory import Memory, MemoryFault
from xpider_emu.native import (FAULT_FETCH, FAULT_NONE, FAULT_READ,
                               FAULT_UNSUPPORTED, NativeCore, load_library)

CODE = 0x1000
DATA = 0x3000
STACK = 0x5000

LIBRARY = load_library()
SKIP = "the native core is not built"


def build_core(memory):
    """Mirror every mapped region into its own buffer and map it natively."""
    core = NativeCore(load_library())
    regions = {}
    for start, end in memory.mapped_ranges():
        data = bytearray(memory.read(start, end - start))
        regions[start] = data
        assert core.map_span(start, end, data, memory.permissions_at(start))
    return core, regions


@unittest.skipIf(LIBRARY is None, SKIP)
class NativeDifferentialTests(unittest.TestCase):
    def build(self, code, data=b"", stack=True, regs=None, jit=False):
        memory = Memory()
        memory.map(CODE, 0x1000, "rwx", code)
        memory.map(DATA, 0x1000, "rw", data)
        if stack:
            memory.map(STACK, 0x1000, "rw")
        cpu = CPU(memory, rip=CODE)
        cpu.regs["rsp"] = STACK + 0x800
        for name, value in (regs or {}).items():
            cpu.regs[name] = value
        if jit:
            cpu.jit_runner = BlockJit(cpu)
        return cpu

    def run_all(self, code, steps=500, data=b"", stack=True, regs=None):
        """Run the three backends and assert that they end in the same state."""
        probe = self.build(code, data, stack, regs)
        core, regions = build_core(probe.memory)
        core.set_rip(probe.rip)
        core.load_regs(dict(probe.regs))
        core.set_flags(dict(probe.flags))
        native_steps = core.run(steps)

        plain = self.build(code, data, stack, regs)
        plain_steps = plain.run(steps)
        fast = self.build(code, data, stack, regs, jit=True)
        fast_steps = fast.run(steps)

        self.assertEqual(native_steps, plain_steps)
        self.assertEqual(native_steps, fast_steps)
        native_regs = core.regs()
        self.assertEqual(dict(plain.regs), native_regs)
        self.assertEqual(dict(fast.regs), native_regs)
        self.assertEqual(dict(plain.flags), core.flags())
        self.assertEqual(dict(fast.flags), core.flags())
        self.assertEqual(plain.rip, core.get_rip())
        self.assertEqual(plain.tsc, core.get_tsc())
        self.assertEqual(plain.halted, core.halted())
        self.assertEqual(core.fault(), FAULT_NONE)
        for start, data in regions.items():
            self.assertEqual(plain.memory.read(start, len(data)), bytes(data))
        return plain

    def test_counting_loop_matches_the_interpreter(self):
        code = (bytes([0xB9]) + (2000).to_bytes(4, "little")
                + bytes([0xFF, 0xC9, 0x75, 0xFC, 0xF4]))
        cpu = self.run_all(code, steps=100_000)
        self.assertEqual(cpu.regs["rcx"], 0)

    def test_arithmetic_and_flags_match(self):
        code = bytes.fromhex(
            "b811223344"          # mov eax, 0x44332211
            "4883c0ff"            # add rax, -1
            "4831c9"              # xor rcx, rcx
            "4883c1ff"            # add rcx, -1
            "4883e97f"            # sub rcx, 0x7f
            "4883f980"            # cmp rcx, -128
            "4831d2"              # xor rdx, rdx
            "4881c3f0ffffff"      # add rbx, -16
            "48f7d3"              # not rbx
            "48f7db"              # neg rbx
            "f4")
        self.run_all(code)

    def test_every_condition_code_matches(self):
        setup = bytes.fromhex("b801000000" "39c0")   # mov eax, 1 ; cmp eax, eax
        for condition in range(16):
            code = (setup + bytes([0x70 + condition, 0x06])
                    + bytes.fromhex("b901000000f4")
                    + bytes.fromhex("b902000000f4"))
            with self.subTest(condition=condition):
                self.run_all(code)

    def test_setcc_and_cmovcc_match(self):
        for condition in range(16):
            code = (bytes.fromhex("b805000000" "83f805")     # mov eax,5 ; cmp eax,5
                    + bytes([0x0F, 0x40 + condition, 0xC1])  # cmovcc ecx, ecx
                    + bytes([0x48, 0x0F, 0x90 + condition, 0xC2])  # setcc dl
                    + bytes([0xF4]))
            with self.subTest(condition=condition):
                self.run_all(code, regs={"rcx": 0x1234})

    def test_memory_operands_match(self):
        data = (bytes([0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88])
                + (0x10).to_bytes(8, "little")
                + bytes(range(0x18)))
        code = (bytes([0x48, 0xB8]) + DATA.to_bytes(8, "little")  # mov rax, DATA
                + bytes([0x48, 0x8B, 0x08])          # mov rcx, [rax]
                + bytes([0x48, 0x89, 0x48, 0x08])    # mov [rax+8], rcx
                + bytes([0xBA, 0x02, 0x00, 0x00, 0x00])   # mov edx, 2
                + bytes([0x48, 0x8B, 0x4C, 0xD0, 0x08])   # mov rcx, [rax+rdx*8+8]
                + bytes([0x48, 0xB8]) + DATA.to_bytes(8, "little")
                + bytes([0x8A, 0x40, 0x02])          # mov al, [rax+2]
                + bytes([0x88, 0x48, 0x20])          # mov [rax+0x20], cl
                + bytes([0x80, 0x40, 0x21, 0x7F])    # add byte [rax+0x21], 0x7f
                + bytes([0xF6, 0x50, 0x22])          # not byte [rax+0x22]
                + bytes([0xF4]))
        self.run_all(code, data=data)

    def test_rip_relative_operand_matches(self):
        prefix = bytes([0x48, 0xB8]) + DATA.to_bytes(8, "little")
        here = CODE + len(prefix)
        load = bytes([0x48, 0x8B, 0x0D])
        displacement = (DATA - (here + 3 + 4)).to_bytes(4, "little", signed=True)
        store = bytes([0x48, 0x89, 0x0D])
        store_at = here + 3 + 4 + 3
        store_displacement = (DATA + 8 - (store_at + 3 + 4)).to_bytes(
            4, "little", signed=True)
        code = prefix + load + displacement + store + store_displacement + bytes([0xF4])
        self.run_all(code, data=(7).to_bytes(8, "little") + bytes(8))

    def test_stack_call_and_ret_match(self):
        # call target ; hlt ; target: mov eax, 0x99 ; ret
        code = bytes.fromhex("e801000000" "f4" "b899000000" "c3")
        self.run_all(code, steps=50)

    def test_push_and_pop_match(self):
        code = (bytes([0x48, 0xB8]) + (0x1122334455667788).to_bytes(8, "little")
                + bytes([0x50])                # push rax
                + bytes([0x6A, 0x7F])          # push 0x7f
                + bytes([0x59])                # pop rcx
                + bytes([0x5A])                # pop rdx
                + bytes([0x54])                # push rsp
                + bytes([0x5B])                # pop rbx
                + bytes([0xF4]))
        self.run_all(code, steps=50)

    def test_indirect_jump_and_call_match(self):
        # mov rax, END ; jmp rax ; hlt ; END: mov eax, 0x99 ; hlt
        code = (bytes([0x48, 0xB8]) + (CODE + 13).to_bytes(8, "little")
                + bytes([0xFF, 0xE0])
                + bytes([0xF4])
                + bytes([0xB8, 0x99, 0x00, 0x00, 0x00])
                + bytes([0xF4]))
        cpu = self.run_all(code, steps=50)
        self.assertEqual(cpu.regs["rax"], 0x99)
        # push END ; ret  reaches the same place through the stack.
        stack_code = (bytes([0x68]) + (CODE + 6).to_bytes(4, "little")
                      + bytes([0xC3])
                      + bytes([0xB8, 0x55, 0x00, 0x00, 0x00])
                      + bytes([0xF4]))
        cpu = self.run_all(stack_code, steps=50)
        self.assertEqual(cpu.regs["rax"], 0x55)

    def test_byte_register_halves_match(self):
        code = (bytes.fromhex("b8ffffff5a")        # mov eax, 0x5affffff
                + bytes.fromhex("b459")            # mov ah, 0x59
                + bytes.fromhex("b37f")            # mov bl, 0x7f
                + bytes.fromhex("f6d7")            # not bh
                + bytes.fromhex("84c0")            # test al, al
                + bytes([0xF4]))
        cpu = self.run_all(code)
        self.assertEqual((cpu.regs["rax"] >> 8) & 0xFF, 0x59)

    def test_shifts_and_signed_ops_match(self):
        code = (bytes.fromhex("48c7c0f0ffffff")   # mov rax, -16
                + bytes.fromhex("48c1e002")       # shl rax, 2
                + bytes.fromhex("48c1f803")       # sar rax, 3
                + bytes.fromhex("48d1e8")         # shr rax, 1
                + bytes.fromhex("486bc00f")       # imul rax, rax, 15
                + bytes.fromhex("48f7d8")         # neg rax
                + bytes.fromhex("480fafc3")       # imul rax, rbx
                + bytes.fromhex("4863c9")         # movsxd rcx, ecx
                + bytes.fromhex("480fb6d0")       # movzx rdx, al
                + bytes.fromhex("480fbed8")       # movsx rbx, al
                + bytes([0xF4]))
        self.run_all(code, regs={"rbx": 3, "rcx": 0xFFFFFFFF})

    def test_multiply_divide_and_sign_forms_match(self):
        code = bytes.fromhex(
            "b8d2040000"            # mov eax, 1234
            "b90a000000"            # mov ecx, 10
            "31d2"                  # xor edx, edx
            "f7f1"                  # div ecx
            "99"                    # cdq
            "f7f9"                  # idiv ecx
            "f7e1"                  # mul ecx
            "f7e9"                  # imul ecx
            "87c1"                  # xchg eax, ecx
            "86cd"                  # xchg cl, ch
            "98"                    # cwde
            "f7c10f000000"          # test ecx, 15
            "f6c3f0"                # test bl, 0xf0
            "48f7d1"                # not rcx
            "48f7d9"                # neg rcx
            "48c7c0e8030000"        # mov rax, 1000
            "48c7c200000000"        # mov rdx, 0
            "48c7c107000000"        # mov rcx, 7
            "48f7f1"                # div rcx -> rax 142, rdx 6
            "4899"                  # cqo -> rdx 0
            "48f7f9"                # idiv rcx -> rax 20, rdx 2
            "f4")
        cpu = self.run_all(code, steps=100)
        self.assertEqual(cpu.regs["rdx"], 2)

    def test_long_conditional_branches_match(self):
        prefix = bytes([0x48, 0xB8]) + DATA.to_bytes(8, "little")
        taken = (prefix + bytes([0x31, 0xC9])                  # xor ecx, ecx
                 + bytes([0x0F, 0x84, 0x05, 0x00, 0x00, 0x00])  # je +5
                 + bytes([0xB9, 0xFF, 0xFF, 0xFF, 0xFF])        # mov ecx, -1
                 + bytes([0xF4]))
        cpu = self.run_all(taken, steps=50)
        self.assertEqual(cpu.regs["rcx"], 0)
        not_taken = (prefix + bytes([0x31, 0xC9])
                     + bytes([0x0F, 0x85, 0x05, 0x00, 0x00, 0x00])  # jne +5
                     + bytes([0xB9, 0xFF, 0xFF, 0xFF, 0xFF])
                     + bytes([0xF4]))
        cpu = self.run_all(not_taken, steps=50)
        self.assertEqual(cpu.regs["rcx"], 0xFFFFFFFF)

    def test_byte_store_immediate_and_prefixed_nops_match(self):
        code = (bytes([0x48, 0xB8]) + DATA.to_bytes(8, "little")
                + bytes([0xC6, 0x00, 0x5A])                    # mov byte [rax], 0x5a
                + bytes([0xC6, 0x40, 0x01, 0x77])              # mov byte [rax+1], 0x77
                + bytes([0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00])  # prefixed nop
                + bytes([0x66, 0x90])                          # xchg ax, ax
                + bytes([0xF4]))
        cpu = self.run_all(code, steps=50)
        self.assertEqual(cpu.memory.read(DATA, 2), bytes([0x5A, 0x77]))

    def test_vector_moves_match(self):
        data = bytes(range(32))
        code = (bytes([0x48, 0xB8]) + DATA.to_bytes(8, "little")
                + bytes([0x0F, 0x10, 0x00])                  # movups xmm0, [rax]
                + bytes([0x0F, 0x11, 0x40, 0x10])            # movups [rax+0x10], xmm0
                + bytes([0x66, 0x0F, 0x6F, 0x48, 0x00])      # movdqa xmm1, [rax]
                + bytes([0xF3, 0x0F, 0x10, 0x50, 0x04])      # movss xmm2, [rax+4]
                + bytes([0xF2, 0x0F, 0x10, 0x58, 0x08])      # movsd xmm3, [rax+8]
                + bytes([0x0F, 0x57, 0xC1])                  # xorps xmm0, xmm1
                + bytes([0x66, 0x0F, 0x7F, 0x08])            # movdqa [rax], xmm1
                + bytes([0xF4]))
        self.run_all(code, data=data, steps=100)

    def test_vector_lanewise_operations_match(self):
        data = bytes([0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80]) + bytes(24)
        code = (bytes([0x48, 0xB8]) + DATA.to_bytes(8, "little")
                + bytes([0x66, 0x0F, 0x6E, 0x00])            # movd xmm0, [rax]
                + bytes([0x66, 0x0F, 0xFE, 0xC0])            # paddd xmm0, xmm0
                + bytes([0x66, 0x0F, 0x70, 0xC8, 0x1B])      # pshufd xmm1, xmm0, 0x1b
                + bytes([0x66, 0x0F, 0xEF, 0xC1])            # pxor xmm0, xmm1
                + bytes([0x66, 0x0F, 0x76, 0xC2])            # pcmpeqd xmm0, xmm2
                + bytes([0x0F, 0x11, 0x40, 0x10])            # movups [rax+0x10], xmm0
                + bytes([0x66, 0x0F, 0x7E, 0xC1])            # movd ecx, xmm0
                + bytes([0x66, 0x0F, 0xD7, 0xC2])            # pmovmskb eax, xmm2
                + bytes([0xF4]))
        self.run_all(code, data=data, steps=100)

    def test_floating_point_arithmetic_matches(self):
        import struct

        data = struct.pack("<d", 1.5) + struct.pack("<d", -0.25) + bytes(16)
        code = (bytes([0x48, 0xB8]) + DATA.to_bytes(8, "little")
                + bytes([0xF2, 0x0F, 0x10, 0x08])            # movsd xmm1, [rax]
                + bytes([0xF2, 0x0F, 0x58, 0xC8])            # addsd xmm1, xmm0
                + bytes([0xF2, 0x0F, 0x59, 0xC1])            # mulsd xmm0, xmm1
                + bytes([0xF2, 0x0F, 0x11, 0x48, 0x08])      # movsd [rax+8], xmm1
                + bytes([0x66, 0x0F, 0x2F, 0xC8])            # comisd xmm1, xmm0
                + bytes([0x0F, 0x57, 0xC9])                  # xorps xmm1, xmm1
                + bytes([0xF2, 0x0F, 0x58, 0xC1])            # addsd xmm0, xmm1
                + bytes([0xF2, 0x0F, 0x5E, 0xC9])            # divsd 0/0
                + bytes([0x66, 0x0F, 0x2F, 0xC1])            # comisd, unordered
                + bytes([0x0F, 0x58, 0x08])                  # addps xmm1, [rax]
                + bytes([0x66, 0x0F, 0x58, 0x48, 0x10])      # addpd xmm1, [rax+0x10]
                + bytes([0xF4]))
        self.run_all(code, data=data, steps=100)

    def test_floating_point_conversions_match(self):
        import struct

        data = struct.pack("<f", 1.5) + struct.pack("<f", -2.25) + bytes(8)
        code = (bytes([0x48, 0xB8]) + DATA.to_bytes(8, "little")
                + bytes([0x0F, 0x5A, 0xC0])                  # cvtps2pd xmm0, xmm0
                + bytes([0xF3, 0x0F, 0x10, 0x08])            # movss xmm1, [rax]
                + bytes([0xF2, 0x0F, 0x2C, 0xC8])            # cvttsd2si ecx, xmm0
                + bytes([0x66, 0x0F, 0x6F, 0x10])            # movdqa xmm2, [rax]
                + bytes([0x0F, 0x5B, 0xD2])                  # cvtdq2ps xmm2, xmm2
                + bytes([0xF2, 0x0F, 0x2A, 0xD3])            # cvtsi2sd xmm2, ebx
                + bytes([0xF3, 0x0F, 0x2A, 0xDB])            # cvtsi2ss xmm3, ebx
                + bytes([0xF2, 0x0F, 0x11, 0x50, 0x10])      # movsd [rax+0x10], xmm2
                + bytes([0xF4]))
        self.run_all(code, data=data, regs={"rbx": 7}, steps=100)

    def test_rotations_match(self):
        code = (bytes.fromhex("48c7c001000080")            # mov rax, -0x7fffffff
                + bytes.fromhex("48c1c003")                # rol rax, 3
                + bytes.fromhex("48d1c8")                  # ror rax, 1
                + bytes.fromhex("b878563412")              # mov eax, 0x12345678
                + bytes.fromhex("c1c005")                  # rol eax, 5
                + bytes.fromhex("d1c8")                    # ror eax, 1
                + bytes.fromhex("b15f")                    # mov cl, 0x5f
                + bytes.fromhex("d3c0")                    # rol eax, cl
                + bytes.fromhex("b35a")                    # mov bl, 0x5a
                + bytes.fromhex("c0c303")                  # rol bl, 3
                + bytes.fromhex("f6d3")                    # not bl
                + bytes.fromhex("f6c30f")                  # test bl, 0x0f
                + bytes([0xF4]))
        self.run_all(code, steps=50)

    def test_random_register_programs_match(self):
        generator = random.Random(2024)
        registers = ["rax", "rcx", "rdx", "rbx", "rsi", "rdi", "r8", "r11"]
        for trial in range(20):
            code = bytearray()
            for _ in range(generator.randrange(4, 12)):
                kind = generator.randrange(7)
                rex = 0x48 if generator.random() < 0.7 else 0x40
                destination = generator.randrange(8)
                source = generator.randrange(8)
                modrm = 0xC0 | (destination << 3) | source
                if kind == 0:
                    code += bytes([rex, 0x01, modrm])            # add
                elif kind == 1:
                    code += bytes([rex, 0x29, modrm])            # sub
                elif kind == 2:
                    code += bytes([rex, 0x31, modrm])            # xor
                elif kind == 3:
                    code += bytes([rex, 0x39, modrm])            # cmp
                elif kind == 4:
                    # Only /0 /1 /4 /5 /6 /7 exist in the subset (no ADC/SBB).
                    group = generator.choice((0, 1, 4, 5, 6, 7))
                    code += bytes([rex, 0x83, 0xC0 | (group << 3) | source,
                                   generator.randrange(256)])
                elif kind == 5:
                    code += bytes([rex, 0xFF, 0xC0 | (generator.randrange(2) << 3)
                                   | source])
                else:
                    code += bytes([rex, 0x0F, 0xAF, modrm])      # imul
            code += bytes([0xF4])
            regs = {name: generator.getrandbits(64) for name in registers}
            with self.subTest(trial=trial):
                self.run_all(bytes(code), steps=200, regs=regs)

    def test_random_memory_programs_match(self):
        generator = random.Random(99)
        for trial in range(15):
            code = bytearray(bytes([0x48, 0xB8]) + DATA.to_bytes(8, "little"))
            for _ in range(generator.randrange(2, 8)):
                displacement = generator.randrange(0, 0x30) & ~7
                kind = generator.randrange(5)
                if kind == 0:
                    code += bytes([0x48, 0x8B, 0x48, displacement])
                elif kind == 1:
                    code += bytes([0x48, 0x01, 0x48, displacement])
                elif kind == 2:
                    code += bytes([0x48, 0x31, 0x48, displacement])
                elif kind == 3:
                    code += bytes([0x48, 0x39, 0x48, displacement])
                else:
                    code += bytes([0x48, 0x83, 0x40, displacement,
                                   generator.randrange(256)])
            code += bytes([0xF4])
            data = bytes(generator.randrange(256) for _ in range(0x40))
            with self.subTest(trial=trial):
                self.run_all(bytes(code), steps=200, data=data)

    def test_unmapped_read_faults_like_the_interpreter(self):
        code = bytes([0x48, 0x8B, 0x03, 0xF4])          # mov rax, [rbx]
        regs = {"rbx": 0x9000}
        probe = self.build(code, regs=regs)
        core, _regions = build_core(probe.memory)
        core.set_reg(3, 0x9000)
        core.set_rip(CODE)
        core.run(10)
        plain = self.build(code, regs=regs)
        with self.assertRaises(MemoryFault):
            plain.run(10)
        self.assertEqual(core.fault(), FAULT_READ)
        self.assertEqual(core.fault_address(), 0x9000)
        self.assertEqual(core.get_rip(), plain.rip)
        self.assertEqual(core.last_instruction(), plain.last_instruction_address)
        self.assertEqual(core.get_tsc(), plain.tsc)

    def test_unsupported_instruction_stops_before_it(self):
        code = bytes([0xFC, 0xF4])                      # CLD is outside the subset
        probe = self.build(code)
        core, _regions = build_core(probe.memory)
        core.set_rip(CODE)
        self.assertEqual(core.run(10), 0)
        self.assertEqual(core.fault(), FAULT_UNSUPPORTED)
        self.assertEqual(core.get_rip(), CODE)
        self.assertEqual(core.last_instruction(), CODE)

    def test_unmapped_fetch_faults(self):
        probe = self.build(bytes([0xF4]))
        core, _regions = build_core(probe.memory)
        core.set_rip(0x9000)
        self.assertEqual(core.run(10), 0)
        self.assertEqual(core.fault(), FAULT_FETCH)
        self.assertEqual(core.fault_address(), 0x9000)


if __name__ == "__main__":
    unittest.main()
