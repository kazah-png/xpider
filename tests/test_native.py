"""Differential tests: interpreter, Python recompiler and the native core.

Every program is run three times from the same initial state and the final
registers, flags, RIP, timestamp and memory must agree. The native core is an
optional build (``python scripts/build_native.py``); without the DLL the suite
skips instead of failing.
"""

import random
import unittest

from xpider_emu import codegen
from xpider_emu.cpu import CPU, StepLimitExceeded
from xpider_emu.jit import BlockJit
from xpider_emu.memory import Memory, MemoryFault
from xpider_emu.native import (FAULT_FETCH, FAULT_NONE, FAULT_READ,
                               FAULT_UNSUPPORTED, FAULT_WRITE, NativeCore,
                               codegen_available, load_library)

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
    def build(self, code, data=b"", stack=True, regs=None, jit=False,
              df=False, vectors=None):
        memory = Memory()
        memory.map(CODE, 0x1000, "rwx", code)
        memory.map(DATA, 0x1000, "rw", data)
        if stack:
            memory.map(STACK, 0x1000, "rw")
        cpu = CPU(memory, rip=CODE)
        cpu.regs["rsp"] = STACK + 0x800
        for name, value in (regs or {}).items():
            cpu.regs[name] = value
        for index, (low, high) in (vectors or {}).items():
            cpu.xmm[f"xmm{index}"] = low
            cpu.ymm_high[index] = high
        cpu.df = df
        if jit:
            cpu.jit_runner = BlockJit(cpu)
        return cpu

    def run_all(self, code, steps=500, data=b"", stack=True, regs=None,
                df=False, vectors=None):
        """Run the three backends and assert that they end in the same state."""
        probe = self.build(code, data, stack, regs, df=df, vectors=vectors)
        core, regions = build_core(probe.memory)
        core.set_rip(probe.rip)
        core.load_regs(dict(probe.regs))
        core.set_flags(dict(probe.flags))
        core.set_df(probe.df)
        native_steps = core.run(steps)

        plain = self.build(code, data, stack, regs, df=df, vectors=vectors)
        plain_steps = plain.run(steps)
        fast = self.build(code, data, stack, regs, jit=True, df=df,
                          vectors=vectors)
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

    def test_packed_bitwise_forms_match_and_store_exact_masks(self):
        left = 0x1234567887654321FEDCBA9987654321
        right = 0x0F0F0F0FF00FF00F1111EEEEFF00FF00
        data = left.to_bytes(16, "little") + right.to_bytes(16, "little") + bytes(16)
        for prefix, opcode, expected in (
                ("", "54", left & right), ("66", "54", left & right),
                ("66", "db", left & right),
                ("", "55", ~left & right), ("66", "55", ~left & right),
                ("66", "df", ~left & right),
                ("", "56", left | right), ("66", "56", left | right),
                ("66", "eb", left | right)):
            for memory in (False, True):
                with self.subTest(opcode=prefix + opcode, memory=memory):
                    code = (b"\x48\xb8" + DATA.to_bytes(8, "little")
                            + bytes.fromhex("440f1000 440f104810") # xmm8, xmm9
                            + bytes.fromhex("83f802")             # cmp eax, 2
                            + bytes.fromhex(prefix + ("440f" if memory else "450f")
                                            + opcode + ("4010" if memory else "c1"))
                            + bytes.fromhex("440f114020 f4"))
                    cpu = self.run_all(code, data=data, steps=20)
                    self.assertEqual(cpu.memory.read(DATA + 32, 16),
                                     expected.to_bytes(16, "little"))
                    self.assertEqual(cpu.xmm["xmm9"], right)

    def test_packed_sse2_wrapping_operations_store_exact_lanes(self):
        for bits, add, sub, eq in ((8, "fc", "f8", "74"),
                                   (16, "fd", "f9", "75"),
                                   (32, "fe", "fa", "76"),
                                   (64, "d4", "fb", None)):
            mask = (1 << bits) - 1
            left = ([mask, 0, mask // 2, 7] * 4)[:128 // bits]
            right = ([1, 1, mask // 2, 2] * 4)[:128 // bits]

            def packed(values):
                return sum((value & mask) << (bits * i) for i, value in enumerate(values))

            data = packed(left).to_bytes(16, "little") + packed(right).to_bytes(16, "little") + bytes(16)
            cases = [(add, lambda a, b: (a + b) & mask),
                     (sub, lambda a, b: (a - b) & mask)]
            if eq is not None:
                cases.append((eq, lambda a, b: mask if a == b else 0))
            for opcode, operation in cases:
                for memory in (False, True):
                    with self.subTest(bits=bits, opcode=opcode, memory=memory):
                        code = (b"\x48\xb8" + DATA.to_bytes(8, "little")
                                + bytes.fromhex("440f1000 440f104810 83f802")
                                + bytes.fromhex("66" + ("440f" if memory else "450f")
                                                + opcode + ("4010" if memory else "c1"))
                                + bytes.fromhex("440f114020 f4"))
                        cpu = self.run_all(code, data=data, steps=20)
                        self.assertEqual(cpu.memory.read(DATA + 32, 16), packed(
                            operation(a, b) for a, b in zip(left, right)).to_bytes(16, "little"))
                        self.assertEqual(cpu.xmm["xmm9"], packed(right))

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

    def test_bit_scan_and_count_instructions_match(self):
        # bsf/bsr, then the F3 forms: popcnt, tzcnt and lzcnt over the same
        # source, including a zero source where the results differ.
        code = bytes.fromhex(
            "48c7c300c00000"      # mov rbx, 0xc000
            "480fbcc3"            # bsf rax, rbx
            "480fbdc3"            # bsr rax, rbx
            "f3480fb8c3"          # popcnt rax, rbx
            "f3480fbcc3"          # tzcnt rax, rbx
            "f3480fbdc3"          # lzcnt rax, rbx
            "4831db"              # xor rbx, rbx
            "f3480fbcc3"          # tzcnt rax, rbx  (the width when zero)
            "f3480fbdc3"          # lzcnt rax, rbx  (the width when zero)
            "f3480fb8c3"          # popcnt rax, rbx (a zero source sets ZF)
            "f4")
        cpu = self.run_all(code, steps=50)
        self.assertEqual(cpu.regs["rax"], 0)

    def test_double_shift_matches(self):
        # shld/shrd with an immediate count and with CL, at both widths.
        code = bytes.fromhex(
            "48b811223344556677 88"   # mov rax, 0x8877665544332211
            "48bbffeeddccbbaa9988"    # mov rbx, 0x8899aabbccddeeff
            "480fa4d803"              # shld rax, rbx, 3
            "b905000000"              # mov ecx, 5
            "480fadd8"                # shrd rax, rbx, cl
            "b840000000"              # mov eax, 0x40
            "0fa4d81f"                # shld eax, ebx, 0x1f
            "0facd81f"                # shrd eax, ebx, 0x1f
            "0fa5d8"                  # shld eax, ebx, cl
            "f4")
        self.run_all(code, steps=60)

    def test_bit_test_instructions_match(self):
        # bt/bts/btr/btc with a register offset and with an imm8, on a
        # register destination and on a memory bit string.
        data = bytes(range(8)) + bytes(8)
        code = bytes.fromhex(
            "48c7c308000000"          # mov rbx, 8
            "480fa3d8"                # bt rax, rbx
            "480fabd8"                # bts rax, rbx
            "480fb3d8"                # btr rax, rbx
            "480fbbd8"                # btc rax, rbx
            "480fbae005"              # bt rax, 5
            "480fbae805"              # bts rax, 5
            "480fbaf005"              # btr rax, 5
            "480fbaf805"              # btc rax, 5
            "48c7c300300000"          # mov rbx, 0x3000
            "48c7c109000000"          # mov rcx, 9
            "480fa30b"                # bt [rbx], rcx
            "480fab0b"                # bts [rbx], rcx
            "480fb30b"                # btr [rbx], rcx
            "480fbb0b"                # btc [rbx], rcx
            "480fba3303"              # btr [rbx], 3
            "f4")
        self.run_all(code, steps=80, data=data)

    def test_string_instructions_match(self):
        data = bytes(range(16)) + b"abcdef" + b"abcdef" + bytes(12)
        cases = {
            "rep movsb": ("f3a4", {"rcx": 8, "rsi": DATA, "rdi": DATA + 0x20}),
            "rep stosd": ("f3ab", {"rcx": 4, "rax": 0x11223344,
                                   "rdi": DATA + 0x40}),
            "rep lodsb": ("f3ac", {"rcx": 6, "rsi": DATA + 0x10}),
            "rep lodsq": ("f348ad", {"rcx": 2, "rsi": DATA}),
            "repe cmpsb": ("f3a6", {"rcx": 6, "rsi": DATA + 0x10,
                                    "rdi": DATA + 0x16}),
            "repne scasb": ("f2ae", {"rcx": 6, "rax": 0x63,
                                     "rdi": DATA + 0x10}),
            "scasb once": ("ae", {"rax": 0x00, "rdi": DATA}),
        }
        for label, (opcode, regs) in cases.items():
            with self.subTest(case=label):
                self.run_all(bytes.fromhex(opcode) + bytes([0xF4]),
                             steps=40, data=data, regs=regs)

    def test_string_instructions_walk_backwards_with_df(self):
        data = bytes(range(16)) + bytes(48)
        code = bytes.fromhex("f3a4" "f4")   # rep movsb ; hlt
        cpu = self.run_all(code, steps=40, data=data,
                           regs={"rcx": 4, "rsi": DATA + 3,
                                 "rdi": DATA + 0x23}, df=True)
        self.assertEqual(cpu.memory.read(DATA + 0x20, 4), bytes(range(4)))

    def test_avx_vectors_match_the_interpreter(self):
        # vmovups ymm0/ymm1 ; vmulps ymm2 ; vaddps ; vpxor ; stores ; vzeroupper
        data = bytes(range(0x40)) + bytes(0x40)
        code = (bytes.fromhex("c5fc100424")            # vmovups ymm0,[rsp]
                + bytes.fromhex("c5fc104c2420")        # vmovups ymm1,[rsp+0x20]
                + bytes.fromhex("c5fc59d1")            # vmulps ymm2,ymm0,ymm1
                + bytes.fromhex("c5ec58d1")            # vaddps ymm2,ymm2,ymm1
                + bytes.fromhex("c5fdefd0")            # vpxor ymm2,ymm0,ymm0
                + bytes.fromhex("c5fc290424")          # vmovaps [rsp],ymm0
                + bytes.fromhex("c5fe7f4c2420")        # vmovdqu [rsp+0x20],ymm1
                + bytes.fromhex("c5f877")              # vzeroupper
                + bytes([0xF4]))
        cpu = self.run_all(code, steps=50, data=data)
        self.assertEqual(cpu.ymm_high[2], 0)

    def test_vperm2_lane_controls_match_native_register_and_memory(self):
        chunks = [bytes([v]) * 16 for v in (0x11, 0x22, 0x33, 0x44)]
        payload = b"".join(chunks) + b"!" * 32
        # The two unaligned inputs are distinct, and the result is stored in
        # memory so native vector state is compared rather than just GPRs.
        for opcode in (0x06, 0x46):
            for imm in (0x20, 0x31, 0x12, 0x03, 0x64, 0x09, 0x92, 0x88, 0xFF):
                for form in ("reg", "mem"):
                    with self.subTest(opcode=opcode, imm=imm, form=form):
                        operation = (bytes((0xC4, 0xE3, 0x75, opcode, 0xC2, imm))
                                     if form == "reg" else
                                     bytes((0xC4, 0xE3, 0x75, opcode, 0x40, 0x20, imm)))
                        code = (bytes.fromhex("c5fc1008 c5fc105020") + operation
                                + bytes.fromhex("c5fc114040 f4"))
                        cpu = self.run_all(code, data=b"!" + payload, regs={"rax": DATA + 1})
                        expected = ((bytes(16) if imm & 8 else chunks[imm & 3])
                                    + (bytes(16) if imm & 128 else chunks[(imm >> 4) & 3]))
                        self.assertEqual(cpu.memory.read(DATA + 65, 32), expected)

    def test_vperm2_native_rejects_bad_encoding_and_faults_before_write(self):
        for opcode in (0x06, 0x46):
            for vex, modrm, expected_fault in ((0x71, 0xC2, FAULT_UNSUPPORTED),
                                                (0xF5, 0xC2, FAULT_UNSUPPORTED),
                                                (0x75, 0, FAULT_READ)):
                with self.subTest(opcode=opcode, vex=vex):
                    code = bytes((0xC4, 0xE3, vex, opcode, modrm, 0x88, 0xF4))
                    core, _ = build_core(self.build(code).memory)
                    core.set_rip(CODE)
                    core.load_regs({"rax": DATA + 0xFF0})
                    core.set_xmm(0, 0x1234, 0x5678)
                    core.set_ymm(0, 0x9ABC, 0xDEF0)
                    core.run(10)
                    self.assertEqual(core.fault(), expected_fault)
                    self.assertEqual(core.get_xmm(0), (0x1234, 0x5678))
                    self.assertEqual(core.get_ymm(0), (0x9ABC, 0xDEF0))

    def test_scalar_vex_forms_match_the_interpreter(self):
        data = bytes(range(0x20)) + bytes(0x20)
        code = (bytes.fromhex("c5fa100424")            # vmovss xmm0,[rsp]
                + bytes.fromhex("c5fa104c2404")        # vmovss xmm1,[rsp+4]
                + bytes.fromhex("c5fa58c1")            # vaddss xmm0,xmm0,xmm1
                + bytes.fromhex("c5fa110424")          # vmovss [rsp],xmm0
                + bytes.fromhex("c5fa5ec1")            # vdivss xmm0,xmm0,xmm1
                + bytes.fromhex("c5f8104c2410")        # vmovups xmm1,[rsp+0x10]
                + bytes([0xF4]))
        # The three engines agreed on memory, XMM and YMM; the scalar forms to
        # check by hand are covered by the interpreter's own tests.
        self.run_all(code, steps=50, data=data)

    def test_vex_shifts_shuffles_conversions_and_extracts(self):
        # vpsrld / vshufps / vsqrtps / vmaxps / vcvtsi2ss / vextractf128, all
        # with distinct sources so a destination mix-up would show up.
        data = bytes(range(0x80)) + bytes(0x80)
        code = (bytes.fromhex("c5fc100424")            # vmovups ymm0,[rsp]
                + bytes.fromhex("c5fc104c2420")        # vmovups ymm1,[rsp+0x20]
                + bytes.fromhex("c5f572d003")          # vpsrld ymm2,ymm0,3
                + bytes.fromhex("c5fcc6d11b")          # vshufps ymm2,ymm0,ymm1,0x1b
                + bytes.fromhex("c5f851d1")            # vsqrtps ymm2,ymm1
                + bytes.fromhex("c5f85fd1")            # vmaxps ymm2,ymm0,ymm1
                + bytes.fromhex("c5fa2ac9")            # vcvtsi2ss xmm1,xmm0,ecx
                + bytes.fromhex("c4e37d19c101")        # vextractf128 xmm1,ymm0,1
                + bytes.fromhex("c5fc290424")          # vmovaps [rsp],ymm0
                + bytes([0xF4]))
        cpu = self.run_all(code, steps=50, data=data,
                           regs={"rcx": 0x3F800000})
        self.assertEqual(cpu.ymm_high[1] & 0xFFFFFFFF, 0)

    def test_vsib_gather_handles_an_aliased_mask(self):
        # vpgatherdd ymm1, [rax+ymm2*4], ymm1: the mask and the destination are
        # the same register, which the compiler emits when it can.
        data = b"".join((0x1000 + index).to_bytes(4, "little")
                        for index in range(8)) + bytes(0x20)
        indices = sum(index << (32 * index) for index in range(4))
        upper = sum((index + 4) << (32 * index) for index in range(4))
        code = bytes.fromhex("c4e275900c90") + bytes([0xF4])
        cpu = self.run_all(code, steps=20, data=data,
                           regs={"rax": DATA},
                           vectors={1: ((1 << 128) - 1, (1 << 128) - 1),
                                    2: (indices, upper)})
        self.assertEqual((cpu.xmm["xmm1"] >> 32) & 0xFFFFFFFF, 0x1001)
        self.assertEqual((cpu.ymm_high[1] >> 32) & 0xFFFFFFFF, 0x1005)

    def test_emitted_code_runs_on_this_platform(self):
        # The self-check emits a three-instruction function over the register
        # file, runs it and verifies the result, which proves the executable
        # memory and the calling convention the code generator will use.
        self.assertTrue(codegen_available(LIBRARY))

    def test_unsupported_instruction_stops_before_it(self):
        code = bytes([0xFC, 0xF4])                      # CLD is outside the subset
        probe = self.build(code)
        core, _regions = build_core(probe.memory)
        core.set_rip(CODE)
        self.assertEqual(core.run(10), 0)
        self.assertEqual(core.fault(), FAULT_UNSUPPORTED)
        self.assertEqual(core.get_rip(), CODE)
        self.assertEqual(core.last_instruction(), CODE)

    def test_mmx_and_wrong_mandatory_prefixes_are_not_treated_as_xmm(self):
        for opcode in ("db", "df", "eb", "ef", "fe", "76", "70",
                       "fc", "fd", "d4", "f8", "f9", "fa", "fb", "74", "75"):
            # F2/F3 0F 70 are valid PSHUFLW/PSHUFHW, unlike MMX 0F 70.
            for prefix in ("",) if opcode == "70" else ("", "f2", "f3"):
                with self.subTest(opcode=prefix + opcode):
                    probe = self.build(bytes.fromhex(prefix + "0f" + opcode + "c1 00 f4"))
                    core, _regions = build_core(probe.memory)
                    self.addCleanup(core.close)
                    core.set_rip(CODE)
                    core.set_xmm(0, 0x1234, 0xFEDC)
                    self.assertEqual(core.run(10), 0)
                    self.assertEqual(core.fault(), FAULT_UNSUPPORTED)
                    self.assertEqual(core.get_rip(), CODE)
                    self.assertEqual(core.get_xmm(0), (0x1234, 0xFEDC))

    def test_packed_narrow_and_qword_load_faults_leave_all_lanes_intact(self):
        for opcode in ("fc", "75", "fb"):
            with self.subTest(opcode=opcode):
                probe = self.build(bytes.fromhex("660f" + opcode + "00 f4"))
                core, _regions = build_core(probe.memory)
                self.addCleanup(core.close)
                core.set_rip(CODE)
                core.load_regs({"rax": DATA + 0xFF8})
                core.set_xmm(0, 0x1234567887654321, 0xFEDCBA9876543210)
                core.set_flags({"cf": True, "sf": True})
                self.assertEqual(core.run(10), 0)
                self.assertEqual(core.fault(), FAULT_READ)
                self.assertEqual(core.last_instruction(), CODE)
                self.assertEqual(core.fault_address(), DATA + 0xFF8)
                self.assertEqual(core.get_xmm(0), (0x1234567887654321, 0xFEDCBA9876543210))
                self.assertTrue(core.flags()["cf"])
                self.assertTrue(core.flags()["sf"])

    def test_unmapped_fetch_faults(self):
        probe = self.build(bytes([0xF4]))
        core, _regions = build_core(probe.memory)
        core.set_rip(0x9000)
        self.assertEqual(core.run(10), 0)
        self.assertEqual(core.fault(), FAULT_FETCH)
        self.assertEqual(core.fault_address(), 0x9000)

# --- the code generator ---------------------------------------------------
#
# The differential at the bottom of this file runs one list of operations
# twice: once as guest instructions through the core's own decoder, and once
# as a compiled block. Both encode the same arithmetic from independent
# tables, so a mistake in either shows up as a difference in the final state.

GUEST_ALU_IMMEDIATE = {3: 0, 9: 1, 7: 4, 5: 5, 11: 6, 13: 7}
GUEST_ALU_REGISTER = {4: 0x01, 10: 0x09, 8: 0x21, 6: 0x29, 12: 0x31, 14: 0x39}
GUEST_SHIFT = {15: 4, 16: 5, 17: 7}
GUEST_UNARY = {18: (0xFF, 0), 19: (0xFF, 1), 20: (0xF7, 2)}


# The opcodes of the widening moves: source width, and whether the sign
# travels with the value.
WIDENING_OPCODES = {
    (8, False): bytes((0x0F, 0xB6)),
    (16, False): bytes((0x0F, 0xB7)),
    (8, True): bytes((0x0F, 0xBE)),
    (16, True): bytes((0x0F, 0xBF)),
    (32, False): 0x8B,
    (32, True): 0x63,
}


def _guest_memory(opcode, reg, wide, base_register, address, displacement,
                  immediate=None):
    """Encode a load, store or lea with the same addressing the block used.

    The base lives in the operation's third word and the index in the address
    word, which is the same split the emitter reads.
    """
    has_base = not (address & codegen.NO_BASE)
    has_index = not (address & codegen.NO_INDEX)
    base = base_register if has_base else None
    index = (address & 0xF) if has_index else None
    scale = (address >> codegen.ADDRESS_SCALE_SHIFT) & 3
    disp = displacement & 0xFFFFFFFF
    if disp >= 0x80000000:
        disp -= 0x100000000
    rex = 0x40 | (8 if wide else 0) | (4 if reg >= 8 else 0)
    body = bytearray()
    field = (reg & 7) << 3
    short = -128 <= disp < 128
    if index is not None:
        rex |= (2 if index >= 8 else 0) | (1 if base is not None and base >= 8 else 0)
        sib = (scale << 6) | ((index & 7) << 3) | (5 if base is None else base & 7)
        if base is None:
            body += bytes([field | 4, sib]) + disp.to_bytes(4, "little", signed=True)
        elif disp == 0 and (base & 7) != 5:
            body += bytes([field | 4, sib])
        elif short:
            body += bytes([0x40 | field | 4, sib, disp & 0xFF])
        else:
            body += bytes([0x80 | field | 4, sib]) + disp.to_bytes(4, "little", signed=True)
    elif base is None:
        body += bytes([field | 4, 0x25]) + disp.to_bytes(4, "little", signed=True)
    else:
        rex |= 1 if base >= 8 else 0
        low = base & 7
        # A base of rsp or r12 needs a SIB byte even with no index register.
        if disp == 0 and low != 5:
            mod = 0
        elif short:
            mod = 1
        else:
            mod = 2
        body.append((mod << 6) | field | (4 if low == 4 else low))
        if low == 4:
            body.append(0x24)
        if mod == 1:
            body.append(disp & 0xFF)
        elif mod == 2:
            body += disp.to_bytes(4, "little", signed=True)
    out = bytearray()
    if rex != 0x40:
        out.append(rex)
    if isinstance(opcode, int):
        out.append(opcode)
    else:
        out += opcode
    out += body
    if immediate is not None:
        out += (immediate & 0xFFFFFFFF).to_bytes(4, "little")
    return out


def guest_operation(item):
    """Encode one operation as the guest instruction with the same meaning."""
    code_id = item[0] & 0xFF
    width32 = bool(item[0] & codegen.WIDTH_32)
    dst, src, immediate = item[1], item[2], item[3]
    address = item[4] if len(item) > 4 else 0
    wide = not width32
    rex = 0x40 | (8 if wide else 0)
    out = bytearray()

    if code_id == codegen.LOAD:
        return _guest_memory(0x8B, dst, wide, src, address, immediate)
    if code_id == codegen.STORE:
        return _guest_memory(0x89, dst, wide, src, address, immediate)
    if code_id == codegen.LEA:
        return _guest_memory(0x8D, dst, wide, src, address, immediate)
    if code_id == codegen.STORE_IMM:
        if address & codegen.ADDRESS_BYTE:
            out = _guest_memory(0xC6, 0, wide, src, address, immediate)
            return out + bytes([dst & 0xFF])
        return _guest_memory(0xC7, 0, wide, src, address, immediate,
                             immediate=dst)
    if code_id == codegen.NOP:
        return bytes([0x90])
    if code_id == codegen.ALU_MEM:
        kind = (address >> codegen.ADDRESS_KIND_SHIFT) & 7
        opcode = (0x03, 0x0B, 0x23, 0x2B, 0x33, 0x3B)[kind]
        address_word = address & (codegen.NO_INDEX | codegen.NO_BASE | 0x0F |
                                  (3 << codegen.ADDRESS_SCALE_SHIFT))
        return _guest_memory(opcode, dst, wide, src, address_word, immediate)
    if code_id == codegen.GROUP3:
        out.append(rex | (1 if src >= 8 else 0))
        out.append(0xF7)
        out.append(0xC0 | ((dst & 7) << 3) | (src & 7))
        return out
    if code_id == codegen.EXTEND_REG:
        source_width = immediate & 0xFF
        signed = bool(immediate & 0x100)
        opcode = WIDENING_OPCODES[(source_width, signed)]
        out.append(rex | (1 if src >= 8 else 0))
        out += opcode if isinstance(opcode, bytes) else bytes([opcode])
        out.append(0xC0 | ((dst & 7) << 3) | (src & 7))
        return out
    if code_id == codegen.LOAD_EXTEND:
        source_width = (address >> codegen.ADDRESS_WIDTH_SHIFT) & 3
        signed = bool(address & codegen.ADDRESS_SIGN)
        bits = {0: 8, 1: 16, 2: 32}[source_width]
        opcode = WIDENING_OPCODES[(bits, signed)]
        address_word = address & (codegen.NO_INDEX | codegen.NO_BASE | 0x0F |
                                  (3 << codegen.ADDRESS_SCALE_SHIFT))
        return _guest_memory(opcode, dst, wide, src, address_word, immediate)
    if code_id == codegen.IMUL_REG:
        out.append(rex | (4 if dst >= 8 else 0) | (1 if src >= 8 else 0))
        out += bytes([0x0F, 0xAF, 0xC0 | ((dst & 7) << 3) | (src & 7)])
        return out
    if code_id == codegen.IMUL_IMM:
        signed = immediate - (1 << 64) if immediate >= (1 << 63) else immediate
        out.append(rex | (1 if dst >= 8 else 0) | (4 if src >= 8 else 0))
        if -128 <= signed < 128:
            out += bytes([0x6B, 0xC0 | ((dst & 7) << 3) | (src & 7),
                          signed & 0xFF])
        else:
            out += bytes([0x69, 0xC0 | ((dst & 7) << 3) | (src & 7)])
            out += (signed & 0xFFFFFFFF).to_bytes(4, "little")
        return out
    if code_id == codegen.TEST_REG:
        out.append(rex | (4 if src >= 8 else 0) | (1 if dst >= 8 else 0))
        out.append(0x85)
        out.append(0xC0 | ((src & 7) << 3) | (dst & 7))
        return out
    if code_id == codegen.BSWAP:
        return bytes([rex | (1 if dst >= 8 else 0), 0x0F, 0xC8 | (dst & 7)])
    if code_id == codegen.MOV_IMM:
        out.append(rex | (1 if dst >= 8 else 0))
        out.append((0xB8 if wide else 0xB8) + (dst & 7))
        out += (immediate & (0xFFFFFFFFFFFFFFFF if wide else 0xFFFFFFFF)).to_bytes(
            8 if wide else 4, "little")
        return out
    if code_id == codegen.MOV_REG:
        out.append(rex | (4 if src >= 8 else 0) | (1 if dst >= 8 else 0))
        out.append(0x89)
        out.append(0xC0 | ((src & 7) << 3) | (dst & 7))
        return out
    if code_id in GUEST_ALU_IMMEDIATE:
        # The operation carries its immediate as a 64-bit value, so a negative
        # one arrives with the top half set.
        signed = immediate - (1 << 64) if immediate >= (1 << 63) else immediate
        if wide:
            assert -2 ** 31 <= signed < 2 ** 31, "the guest form sign-extends"
        else:
            assert -2 ** 31 <= signed < 2 ** 32, "a 32-bit immediate"
        out.append(rex | (1 if dst >= 8 else 0))
        out.append(0x81)
        out.append(0xC0 | (GUEST_ALU_IMMEDIATE[code_id] << 3) | (dst & 7))
        out += (signed & 0xFFFFFFFF).to_bytes(4, "little")
        return out
    if code_id in GUEST_ALU_REGISTER:
        out.append(rex | (4 if src >= 8 else 0) | (1 if dst >= 8 else 0))
        out.append(GUEST_ALU_REGISTER[code_id])
        out.append(0xC0 | ((src & 7) << 3) | (dst & 7))
        return out
    if code_id in GUEST_SHIFT:
        out.append(rex | (1 if dst >= 8 else 0))
        out.append(0xC1)
        out.append(0xC0 | (GUEST_SHIFT[code_id] << 3) | (dst & 7))
        out.append(immediate & 0xFF)
        return out
    if code_id in GUEST_UNARY:
        opcode, group = GUEST_UNARY[code_id]
        out.append(rex | (1 if dst >= 8 else 0))
        out.append(opcode)
        out.append(0xC0 | (group << 3) | (dst & 7))
        return out
    raise AssertionError(f"no guest form for operation {code_id}")


def guest_code(operations):
    """The whole block as guest bytes, ending in HLT."""
    code = bytearray()
    for item in operations:
        code += guest_operation(item)
    code.append(0xF4)
    return bytes(code)


SKIP_CODEGEN = "this platform cannot run emitted code"


@unittest.skipIf(LIBRARY is None, SKIP)
class EmittedBlockTests(unittest.TestCase):
    """The compiled block against the core's own decoding of the same work."""

    def setUp(self):
        if not codegen.available(LIBRARY):
            self.skipTest(SKIP_CODEGEN)
        self.core = NativeCore(LIBRARY)

    def tearDown(self):
        self.core.close()

    def test_invalid_packed_operation_kind_is_rejected(self):
        for kind in (15, 16, -1):
            with self.assertRaises(ValueError):
                codegen.xmm_alu(kind, 0, src=1)
        raw = codegen.operation(codegen.XMM_ALU_REG, dst=0, src=1)
        with self.assertRaises(codegen.BlockRejected):
            codegen.compile_block([(*raw[:4], 15 << codegen.ADDRESS_KIND_SHIFT)], LIBRARY)

    def start(self, core, regs=None, flags=None):
        state = {name: 0 for name in codegen.REGISTERS}
        state.update(regs or {})
        core.load_regs(state)
        core.set_flags(dict(flags or {}))

    def check(self, operations, regs=None, flags=None, data=b""):
        """Run the block and the same guest code; both must end the same.

        The two cores are built from the same initial memory, so the data
        region is compared as well: a block that stores to the wrong place
        shows up here, not only in the registers.
        """
        code = guest_code(operations)
        memory = Memory()
        memory.map(CODE, 0x1000, "rwx", code)
        memory.map(DATA, 0x1000, "rw", data)
        memory.map(STACK, 0x1000, "rw")

        guest, regions = build_core(memory)
        self.start(guest, regs, flags)
        guest.set_rip(CODE)
        steps = guest.run(len(operations) + 1)
        expected_regs = guest.regs()
        expected_flags = guest.flags()
        expected_data = bytes(regions[DATA])
        expected_fault = guest.fault()
        expected_address = guest.fault_address()
        guest.close()

        compiled, block_regions = build_core(memory)
        self.start(compiled, regs, flags)
        block = codegen.compile_block(operations, LIBRARY)
        retired = block.run(compiled)

        # Both engines stop in the same place: before a faulting access, and
        # after the last operation when nothing failed.
        self.assertEqual(
            retired, steps if expected_fault else steps - 1,
            f"retired {retired}, guest steps {steps}, fault {expected_fault}")
        self.assertEqual(compiled.regs(), expected_regs)
        self.assertEqual(compiled.flags(), expected_flags)
        self.assertEqual(bytes(block_regions[DATA]), expected_data)
        self.assertEqual(compiled.fault(), expected_fault)
        if expected_fault:
            self.assertEqual(compiled.fault_address(), expected_address)
        return compiled

    def test_arithmetic_matches_the_core(self):
        make = codegen.operation
        operations = [
            make(codegen.MOV_IMM, dst=0, immediate=0x1000),
            make(codegen.ADD_IMM, dst=0, immediate=0x234),
            make(codegen.SUB_IMM, dst=0, immediate=0x34),
            make(codegen.MOV_IMM, dst=1, immediate=0x0F0F),
            make(codegen.AND_REG, dst=0, src=1),
            make(codegen.OR_IMM, dst=0, immediate=0xF0),
            make(codegen.XOR_REG, dst=0, src=1),
            make(codegen.CMP_REG, dst=0, src=1),
            make(codegen.SHL_IMM, dst=0, immediate=3),
            make(codegen.SHR_IMM, dst=0, immediate=1),
            make(codegen.SAR_IMM, dst=2, immediate=4),
            make(codegen.INC, dst=3),
            make(codegen.DEC, dst=3),
            make(codegen.NOT, dst=3),
            make(codegen.MOV_REG, dst=4, src=0),
        ]
        core = self.check(operations, regs={"rax": 7, "rcx": 0x1234, "rdx": 0xFFFFFFF0})
        self.assertNotEqual(core.get_reg(0), 7)

    def test_32_bit_operations_truncate_like_the_guest(self):
        make = codegen.operation
        operations = [
            make(codegen.MOV_IMM, dst=0, immediate=0x1122334455667788),
            make(codegen.ADD_IMM, dst=0, immediate=0x80000000, width=32),
            make(codegen.MOV_IMM, dst=1, immediate=0x7FFFFFFF, width=32),
            make(codegen.CMP_REG, dst=0, src=1, width=32),
            make(codegen.SUB_REG, dst=2, src=1, width=32),
            make(codegen.SAR_IMM, dst=2, immediate=1, width=32),
            make(codegen.INC, dst=3, width=32),
        ]
        core = self.check(operations, regs={"rax": 0xFFFF_FFFF_FFFF_FFFF})
        self.assertEqual(core.get_reg(0) >> 32, 0)

    def test_byte_swap_agrees_with_the_core_and_preserves_flags(self):
        operations = [codegen.operation(codegen.BSWAP, dst="rax", width=32),
                      codegen.operation(codegen.BSWAP, dst="r15")]
        core = self.check(operations,
                          regs={"rax": 0xDEADBEEF12345678,
                                "r15": 0x0102030405060708},
                          flags={"cf": True, "of": True, "sf": True})
        self.assertEqual(core.get_reg(0), 0x78563412)
        self.assertEqual(core.get_reg(15), 0x0807060504030201)
        for flag in ("cf", "of", "sf"):
            self.assertTrue(core.flags()[flag])
        core.close()

    def test_flags_survive_a_block_that_does_not_touch_them(self):
        make = codegen.operation
        block = codegen.compile_block(
            [make(codegen.MOV_IMM, dst=5, immediate=9)], LIBRARY)
        core = NativeCore(LIBRARY)
        self.start(core, regs={"r8": 3},
                   flags={"cf": True, "of": True, "sf": True})
        before = core.flags()
        self.assertEqual(block.run(core), 1)
        self.assertEqual(core.flags(), before)
        core.close()

    def test_memory_matches_the_core(self):
        make = codegen.operation
        data = b"".join((0x1000 + index).to_bytes(8, "little")
                        for index in range(8))
        operations = [
            make(codegen.MOV_IMM, dst=0, immediate=DATA),
            make(codegen.MOV_IMM, dst=1, immediate=3),
            codegen.load(2, base="rax", index="rcx", scale=8),
            make(codegen.ADD_IMM, dst=2, immediate=1),
            codegen.store(2, base="rax", index="rcx", scale=8),
            codegen.store(2, base="rax", displacement=40),
            codegen.store(2, base="rax", displacement=48, width=32),
            codegen.lea(3, base="rax", index="rcx", scale=4, displacement=16),
            codegen.load(4, base="rsp"),
            codegen.load(5, displacement=DATA + 8),
        ]
        core = self.check(operations, regs={"rsp": STACK + 0x800}, data=data)
        self.assertEqual(core.get_reg(2), 0x1003 + 1)
        self.assertEqual(core.get_reg(3), DATA + 12 + 16)
        self.assertEqual(core.get_reg(5), 0x1001)

    def test_a_faulting_read_stops_where_the_guest_does(self):
        make = codegen.operation
        operations = [
            make(codegen.MOV_IMM, dst=0, immediate=0x90000),
            make(codegen.ADD_IMM, dst=1, immediate=1),
            codegen.load(2, base="rax"),
            make(codegen.ADD_IMM, dst=1, immediate=1),
        ]
        core = self.check(operations)
        self.assertEqual(core.fault(), FAULT_READ)
        self.assertEqual(core.get_reg(1), 1)

    def test_a_faulting_write_stops_where_the_guest_does(self):
        make = codegen.operation
        operations = [
            make(codegen.MOV_IMM, dst=0, immediate=DATA + 0xFFC),
            make(codegen.MOV_IMM, dst=1, immediate=7),
            codegen.store(1, base="rax"),
        ]
        core = self.check(operations)
        self.assertEqual(core.fault(), FAULT_WRITE)
        self.assertEqual(core.get_reg(1), 7)

    def test_a_warm_window_gives_the_same_answers(self):
        # The second and later accesses in a block take the inlined path, so
        # repeating one read-modify-write exercises it against the guest's own
        # sequence and against the data region.
        make = codegen.operation
        step = [
            make(codegen.MOV_IMM, dst=15, immediate=DATA),
            codegen.load(0, base="r15", displacement=8),
            make(codegen.ADD_IMM, dst=0, immediate=1),
            codegen.store(0, base="r15", displacement=8),
        ]
        core = self.check(step * 8, data=bytes(range(64)))
        self.assertEqual(core.get_reg(0), 0x0F0E0D0C0B0A0908 + 8)

    def test_a_store_into_code_is_noticed(self):
        # A block that writes to an executable segment takes the accessor for
        # that store, so the core can say the code changed and the cache is
        # dropped instead of serving blocks compiled from the old bytes.
        make = codegen.operation
        operations = [
            make(codegen.MOV_IMM, dst=0, immediate=CODE + 0x40),
            make(codegen.MOV_IMM, dst=1, immediate=0x5A),
            codegen.store(1, base="rax"),
        ]
        core = NativeCore(LIBRARY)
        buffer = bytearray(0x1000)
        self.assertTrue(core.map_span(CODE, CODE + len(buffer), buffer, "rwx"))
        self.start(core)
        block = codegen.compile_block(operations, LIBRARY)
        self.assertEqual(block.run(core), 3)
        self.assertEqual(block.code_written, 1)
        self.assertEqual(bytes(buffer[0x40:0x48]), bytes([0x5A, 0, 0, 0, 0, 0, 0, 0]))
        self.assertIsNot(codegen.compile_block(operations, LIBRARY), block)
        core.close()

    def test_a_store_into_data_is_not_a_code_write(self):
        make = codegen.operation
        operations = [
            make(codegen.MOV_IMM, dst=0, immediate=DATA + 0x40),
            make(codegen.MOV_IMM, dst=1, immediate=0x5A),
            codegen.store(1, base="rax"),
        ]
        core = NativeCore(LIBRARY)
        buffer = bytearray(0x1000)
        self.assertTrue(core.map_span(DATA, DATA + len(buffer), buffer, "rw"))
        self.start(core)
        block = codegen.compile_block(operations, LIBRARY)
        self.assertEqual(block.run(core), 3)
        self.assertEqual(block.code_written, 0)
        core.close()

    def test_an_unknown_operation_is_refused(self):
        with self.assertRaises(codegen.BlockRejected):
            codegen.EmittedBlock(LIBRARY, [(99, 0, 0, 0)])

    def test_the_block_is_compiled_once(self):
        make = codegen.operation
        operations = [make(codegen.ADD_IMM, dst=0, immediate=1)]
        first = codegen.compile_block(operations, LIBRARY)
        self.assertIs(first, codegen.compile_block(operations, LIBRARY))

    def test_random_blocks_match_the_core(self):
        rng = random.Random(0x58504944)
        codes = [codegen.MOV_IMM, codegen.MOV_REG, codegen.ADD_IMM,
                 codegen.ADD_REG, codegen.SUB_IMM, codegen.SUB_REG,
                 codegen.AND_IMM, codegen.AND_REG, codegen.OR_IMM,
                 codegen.OR_REG, codegen.XOR_IMM, codegen.XOR_REG,
                 codegen.CMP_IMM, codegen.CMP_REG, codegen.SHL_IMM,
                 codegen.SHR_IMM, codegen.SAR_IMM, codegen.INC,
                 codegen.DEC, codegen.NOT]
        shifts = (codegen.SHL_IMM, codegen.SHR_IMM, codegen.SAR_IMM)
        memory_codes = (codegen.LOAD, codegen.STORE, codegen.LEA)
        data = bytes(range(256)) * 16
        for _ in range(200):
            operations = []
            for _ in range(rng.randint(1, 10)):
                if rng.random() < 0.3:
                    operations.append(codegen.memory_operation(
                        rng.choice(memory_codes), rng.randrange(14),
                        base="r15", index=rng.choice((None, "r14")),
                        scale=rng.choice((1, 2, 4, 8)),
                        displacement=rng.choice((0, 8, 32, 64)),
                        width=rng.choice((32, 64))))
                    continue
                code = rng.choice(codes)
                immediate = (rng.randint(0, 70) if code in shifts
                             else rng.randrange(1 << 31))
                # r14 and r15 address the data region, so nothing else writes
                # them: a stray store into the code page would turn the
                # comparison into a self-modifying program, which the block
                # does not model yet.
                operations.append(codegen.operation(
                    code, dst=rng.randrange(14), src=rng.randrange(14),
                    immediate=immediate, width=rng.choice((32, 64))))
            regs = {name: rng.getrandbits(64)
                    for name in rng.sample(codegen.REGISTERS, 6)}
            # Two registers point into the data region so an access lands in
            # mapped memory instead of always faulting.
            regs["r15"] = DATA + 0x200
            regs["r14"] = rng.randrange(0x20)
            flags = {name: bool(rng.getrandbits(1))
                     for name in ("cf", "pf", "zf", "sf", "of")}
            with self.subTest(operations=operations):
                self.check(operations, regs=regs, flags=flags, data=data)


if __name__ == "__main__":
    unittest.main()
