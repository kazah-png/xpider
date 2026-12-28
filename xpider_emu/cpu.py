"""A deliberately small x86-64 interpreter, not an Xbox One emulator.

Supports NOP (including 0F 1F /0), HLT, MOV, LEA, ADD, ADC, SUB, SBB, INC, DEC, AND, OR, XOR, CMP, TEST, SHL, SHR, SAR,
CMOVcc, MUL, IMUL, DIV, IDIV, CMPXCHG, CMPXCHG8B/16B, XADD, MOVNTI,
BSF, BSR, BSWAP, POPCNT,
TZCNT, LZCNT, BT, BTS, BTR, BTC, and the VEX-encoded BMI1/BMI2 scalar forms
(ANDN, BEXTR, BLSI, BLSMSK, BLSR, BZHI, SHLX, SARX, SHRX, PEXT, PDEP, MULX,
RORX),
ROL, ROR, RCL, RCR, SHLD, SHRD,
CWDE/CDQE, CDQ/CQO, XCHG, LAHF, SAHF, ENTER, LEAVE,
NOT, NEG, SETcc, MOVZX, MOVSX, MOVSXD (32-to-64 bit),
short/near JMP and conditional branches, LOOP/LOOPE/LOOPNE/JRCXZ,
PUSH/POP registers, PUSH/POP r/m64 and immediate constants, PUSHFQ/POPFQ,
near CALL, and RET. UD2, INT3 and INT n raise terminal traps (INT n
carries its vector); PAUSE, WAIT and fence/CLFLUSH hints are no-ops.
CLD/STD and the MOVS/STOS/LODS/SCAS/CMPS string instructions execute one
element per step, honoring REP, REPE and REPNE repetition. DF is modeled
separately and included in PUSHFQ/POPFQ.
Byte ALU forms (ADD, OR, ADC, SBB, AND, SUB, XOR, CMP and TEST) are
supported for register and memory operands; 32/64-bit forms use the usual
long-mode widths. A lone 66 prefix selects the 16-bit operand size for the
same integer instructions, and 16-bit writes preserve the upper 48 bits.
Only CF, PF, ZF, SF and OF are modeled; RFLAGS bits outside that set are
neither stored nor restored, and AF is always reported as clear.
SSE/SSE2 support covers 128-bit aligned/unaligned moves (including packed
double forms), bitwise MOVSS/MOVSD and half-register moves, MOVD/MOVQ,
packed pack/unpack and word multiplies, per-lane shifts, logical operations,
and packed integer add/subtract/compares, scalar and packed single/double
arithmetic and comparisons, and integer/float conversions. The 0F 38 and
0F 3A maps add PSHUFB, PTEST, PABS, PMOVSX/PMOVZX, SSE4.1 min/max, PMULDQ,
PMULLD, PHMINPOSUW, PCMPEQQ/PCMPGTQ, PACKUSDW, PEXTR/PINSR, PALIGNR, ROUND*, the
immediate and variable blends, all four packed string fragment compare forms, PCLMULQDQ, MOVBE and CRC32. Non-temporal
MOVNTPS/MOVNTPD/MOVNTDQ stores and MOVNTDQA loads are accepted with alignment checks. Rounding
is fixed to round-to-nearest-even and MXCSR exceptions are not modeled. x87
is absent.
VEX-encoded AVX forms of the supported instructions are available for 128-
and 256-bit operands, including vector moves, packed and scalar floating
point, conversions, packed integer operations, lane-local shuffles, unpack
and pack, per-lane shifts, broadcasts, 128-bit lane insert/extract, the VEX
0F 38/3A integer widening/min/max/multiply/compare subset, roundings,
permutes and variable blends; VZEROUPPER and VZEROALL manage the upper YMM
halves. An AVX2 subset adds broadcasts, VPERMD/VPERMPS, variable shifts,
VPBLENDD, VPERM2I128 and the I128 insert/extract forms. FMA3 scalar and
packed MADD/MSUB/NMADD/NMSUB and the packed ADDSUB/SUBADD lane variants use
exact single-rounding arithmetic. AVX2 adds VSIB gathers (VPGATHER*,
VGATHER*) and the VPMASKMOVD/Q and VMASKMOVPS/PD masked moves. VEX also
covers the bitwise AND/ANDN/OR/XOR families, VMOVD/VMOVQ, VPHADD/VPHSUB,
VPMADDUBSW, VPSIGN, VPMULHRSW, VPHMINPOSUW, VMOVNTDQA, VCVTPH2PS/VCVTPS2PH
binary16 conversion, VEX.128 packed string fragment compares and the is4-masked VPBLENDVB/VBLENDVPS/
VBLENDVPD. Explicitly aligned moves and non-temporal loads/stores
check alignment; other SSE/AVX memory operands may be unaligned.
The scalar BMI1 subset (ANDN, BEXTR, BLSI/BLSMSK/BLSR) and BMI2 subset
(BZHI, SHLX/SARX/SHRX, PEXT/PDEP, MULX, RORX) are decoded from their VEX 0F 38/3A
encodings; only the VEX.L=0 form is accepted and the flag-only variants leave
RFLAGS untouched. CPUID returns a documented synthetic identity with a
conservative feature set, and RDTSC reads a deterministic per-instruction
counter. Neither value represents real hardware. No interrupts, OS services,
or privilege modes.
"""

import math
import struct
from fractions import Fraction

from .memory import Memory, MemoryFault


# The single synthetic logical CPU is also reported by the opt-in Win32
# topology services. No host CPU properties are queried.
SYNTHETIC_CPU_SIGNATURE = 0x000006F0
SYNTHETIC_LOGICAL_PROCESSORS = 1


# Both legacy and VEX widening consume only the low source elements.
_WIDEN_PAIRS = ((8, 16), (8, 32), (8, 64), (16, 32), (16, 64), (32, 64))
PACKED_WIDEN_SIZES = {base + i: pair for base in (0x20, 0x30)
                      for i, pair in enumerate(_WIDEN_PAIRS)}


# Uniform register or m128 count: the complete low qword applies to every lane.
PACKED_COUNT_SHIFTS = {
    0xD1: (16, "right"), 0xE1: (16, "arith"), 0xF1: (16, "left"),
    0xD2: (32, "right"), 0xE2: (32, "arith"), 0xF2: (32, "left"),
    0xD3: (64, "right"), 0xF3: (64, "left"),
}


# AVX2 lane-specific counts: VEX.W selects dword/qword, but the
# arithmetic qword form exists only with EVEX, not VEX.
VEX_VARIABLE_SHIFTS = {
    (0x45, False): (32, "right"), (0x45, True): (64, "right"),
    (0x46, False): (32, "arith"),
    (0x47, False): (32, "left"), (0x47, True): (64, "left"),
}


# VEX 0F 71..73 /digit ib register-only shifts. Byte shifts move
# within each whole 128-bit lane; the other forms shift integer elements.
VEX_IMMEDIATE_SHIFTS = {
    (0x71, 2): (16, "right"), (0x71, 4): (16, "arith"), (0x71, 6): (16, "left"),
    (0x72, 2): (32, "right"), (0x72, 4): (32, "arith"), (0x72, 6): (32, "left"),
    (0x73, 2): (64, "right"), (0x73, 6): (64, "left"),
    (0x73, 3): (128, "right"), (0x73, 7): (128, "left"),
}


# Scalar VEX.0F38 pp=0 flag-changing forms. F3 uses an opcode extension.
BMI_FLAG_FORMS = {0xF2: "andn", 0xF5: "bzhi", 0xF7: "bextr"}
BMI_FLAG_GROUP = {1: "blsr", 2: "blsmsk", 3: "blsi"}


# Flag-neutral general-purpose BMI2 forms (map, pp, opcode).
BMI2_NEUTRAL_FORMS = {
    (2, 1, 0xF7): "shlx", (2, 2, 0xF7): "sarx", (2, 3, 0xF7): "shrx",
    (2, 2, 0xF5): "pext", (2, 3, 0xF5): "pdep",
    (2, 3, 0xF6): "mulx", (3, 3, 0xF0): "rorx",
}


class CPUError(Exception):
    pass


class CPUFaulted(CPUError):
    """An instruction error left this CPU instance non-resumable."""


class UnsupportedInstruction(CPUError):
    pass


class DivideError(CPUError):
    """The divisor was zero or the quotient did not fit its destination."""


class InstructionTrap(CPUError):
    """A defined processor trap that this runtime cannot deliver."""


class InvalidOpcodeTrap(InstructionTrap):
    """The UD2 instruction requested an invalid-opcode trap (#UD)."""


class BreakpointTrap(InstructionTrap):
    """The INT3 instruction requested a breakpoint trap (#BP)."""


class SoftwareInterruptTrap(InstructionTrap):
    """An INT n instruction requested software interrupt vector n."""

    def __init__(self, vector: int, message: str) -> None:
        super().__init__(message)
        self.vector = vector


class StepLimitExceeded(CPUError):
    pass


REGISTERS = ("rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
             "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15")
MASK64 = (1 << 64) - 1
LEGACY_PREFIXES = frozenset((0x66, 0x67, 0xF0, 0xF2, 0xF3,
                             0x2E, 0x36, 0x3E, 0x26, 0x64, 0x65))

# RFLAGS bit positions for the status flags this interpreter models. Bit 1
# reads as one and is the only architecturally fixed bit in the model.
MODELED_RFLAGS = (("cf", 0), ("pf", 2), ("zf", 6), ("sf", 7), ("of", 11))
RFLAGS_RESERVED_ONE = 0x2


class CPU:
    def __init__(self, memory: Memory, rip: int = 0) -> None:
        self.memory = memory
        self.regs = {name: 0 for name in REGISTERS}
        # XMM registers are represented as unsigned 128-bit integers.
        self.xmm = {f"xmm{i}": 0 for i in range(16)}
        # Upper 128 bits of the YMM registers. Legacy SSE leaves them
        # untouched; VEX.128 instructions clear them.
        self.ymm_high = {i: 0 for i in range(16)}
        self.rip = rip
        self.flags = {"cf": False, "pf": False, "zf": False, "sf": False, "of": False}
        # DF is kept outside the modeled arithmetic flags because no
        # arithmetic instruction reads it, but PUSHFQ/POPFQ expose it.
        self.df = False
        # FS/GS segment bases used by FS:/GS: memory operands. They are zero
        # unless a caller installs them, as the PE runner does for its
        # synthetic thread environment block.
        self.fs_base = 0
        self.gs_base = 0
        self._segment_base = 0
        # Deterministic per-step timestamp counter exposed by RDTSC.
        self.tsc = 0
        # Address of the instruction most recently attempted, which stays put
        # when a step faults part-way through.
        self.last_instruction_address = rip
        self.halted = False
        self._fault: Exception | None = None
        # Optional block recompiler; the runner installs one for --jit.
        self.jit_runner = None
        # Optional native backend; installed for --backend native.
        self.native_runner = None

    @property
    def fault(self) -> Exception | None:
        """Return the instruction error that made this CPU non-resumable."""
        return self._fault

    @property
    def faulted(self) -> bool:
        """Whether an instruction error has latched this CPU."""
        return self._fault is not None

    def clear_fault(self) -> None:
        """Allow this CPU to run again after a latched instruction fault.

        Exception dispatch uses it to run guest handlers and to resume from a
        handler-supplied CONTEXT.
        """
        self._fault = None

    def latch_fault(self, error: BaseException) -> None:
        """Restore a latched fault when dispatch decides not to handle it."""
        self._fault = error

    def _raise_if_terminal(self) -> None:
        if self._fault is not None:
            raise CPUFaulted("CPU cannot resume after an instruction fault") from self._fault
        if self.halted:
            raise CPUError("CPU is halted")

    def _fetch(self, size: int, signed: bool = False) -> int:
        value = int.from_bytes(self.memory.read(self.rip, size, execute=True), "little", signed=signed)
        self.rip = (self.rip + size) & MASK64
        return value

    def _read_reg(self, index: int, width: int) -> int:
        return self.regs[REGISTERS[index]] & ((1 << width) - 1)

    def _write_reg(self, index: int, value: int, width: int) -> None:
        name = REGISTERS[index]
        if width == 16:
            # A 16-bit write leaves the upper 48 bits unchanged, unlike the
            # zero-extending 32-bit form.
            self.regs[name] = (self.regs[name] & ~0xFFFF) | (value & 0xFFFF)
        else:
            self.regs[name] = value & ((1 << width) - 1)

    def _arithmetic(self, kind: str, a: int, b: int, width: int) -> int:
        mask = (1 << width) - 1
        sign = 1 << (width - 1)
        minimum, maximum = -sign, sign - 1
        if kind == "add":
            full = a + b
            result = full & mask
            self.flags["cf"] = full > mask
            self.flags["of"] = bool((~(a ^ b) & (a ^ result)) & sign)
        elif kind == "adc":
            carry = int(self.flags["cf"])
            full = a + b + carry
            result = full & mask
            signed_total = self._as_signed(a, width) + self._as_signed(b, width) + carry
            self.flags["cf"] = full > mask
            self.flags["of"] = not minimum <= signed_total <= maximum
        elif kind in ("sub", "cmp"):
            result = (a - b) & mask
            self.flags["cf"] = a < b
            self.flags["of"] = bool(((a ^ b) & (a ^ result)) & sign)
        elif kind == "sbb":
            borrow = int(self.flags["cf"])
            right = b + borrow
            result = (a - right) & mask
            signed_total = self._as_signed(a, width) - self._as_signed(b, width) - borrow
            self.flags["cf"] = a < right
            self.flags["of"] = not minimum <= signed_total <= maximum
        elif kind in ("and", "test", "or", "xor"):
            result = {"and": a & b, "test": a & b, "or": a | b, "xor": a ^ b}[kind]
            self.flags["cf"] = self.flags["of"] = False
        else:
            raise ValueError(f"unknown operation: {kind}")
        self.flags["zf"] = result == 0
        self.flags["sf"] = bool(result & sign)
        # PF reflects even parity of the low result byte for these operations.
        self.flags["pf"] = (result & 0xff).bit_count() % 2 == 0
        return result

    def _shift(self, kind: int, value: int, count: int, width: int) -> int:
        """Apply a nonzero masked shift and update its defined status flags.

        OF is architecturally undefined for counts above one; we preserve its
        prior value rather than claiming a particular processor's behavior.
        """
        mask = (1 << width) - 1
        sign = 1 << (width - 1)
        if count >= width:
            # The result of a shift whose count reaches the operand size is
            # architecturally undefined. This runtime uses zero for SHL/SHR,
            # a full sign fill for SAR, and preserves CF.
            result = mask if kind == 6 and value & sign else 0
            self.flags["zf"] = result == 0
            self.flags["sf"] = bool(result & sign)
            self.flags["pf"] = (result & 0xff).bit_count() % 2 == 0
            return result
        if kind == 4:  # SHL / SAL
            carry = bool((value >> (width - count)) & 1)
            result = (value << count) & mask
            if count == 1:
                self.flags["of"] = bool(result & sign) ^ carry
        elif kind == 5:  # SHR
            carry = bool((value >> (count - 1)) & 1)
            result = value >> count
            if count == 1:
                self.flags["of"] = bool(value & sign)
        else:  # SAR
            carry = bool((value >> (count - 1)) & 1)
            signed = value - (1 << width) if value & sign else value
            result = (signed >> count) & mask
            if count == 1:
                self.flags["of"] = False
        self.flags["cf"] = carry
        self.flags["zf"] = result == 0
        self.flags["sf"] = bool(result & sign)
        self.flags["pf"] = (result & 0xff).bit_count() % 2 == 0
        return result

    def _rotate(self, kind: int, value: int, count: int, width: int) -> int:
        """Apply a nonzero masked rotate and update its defined flags.

        Rotates leave ZF, SF and PF unchanged; only CF (and OF for a count of
        one) is updated. RCL/RCR rotate through CF in a width+1 bit window.
        """
        mask = (1 << width) - 1
        sign = 1 << (width - 1)
        if kind in (0, 1):
            count %= width
            if kind == 0:  # ROL
                result = ((value << count) | (value >> (width - count))) & mask
                carry = bool(result & 1)
                if count == 1:
                    self.flags["of"] = bool(result & sign) ^ carry
            else:  # ROR
                result = ((value >> count) | (value << (width - count))) & mask
                carry = bool(result & sign)
                if count == 1:
                    self.flags["of"] = bool(result & sign) ^ bool(result & (sign >> 1))
            self.flags["cf"] = carry
            return result

        total = width + 1
        count %= total
        combined = (int(self.flags["cf"]) << width) | value
        if kind == 2:  # RCL
            combined = ((combined << count) | (combined >> (total - count))) & (
                (1 << total) - 1)
            result = combined & mask
            self.flags["cf"] = bool(combined & (1 << width))
            if count == 1:
                self.flags["of"] = bool(result & sign) ^ self.flags["cf"]
        else:  # RCR
            combined = ((combined >> count) | (combined << (total - count))) & (
                (1 << total) - 1)
            result = combined & mask
            self.flags["cf"] = bool(combined & (1 << width))
            if count == 1:
                self.flags["of"] = bool(result & sign) ^ bool(result & (sign >> 1))
        return result

    CPUID_VENDOR = b"Xpider      "
    CPUID_BRAND = b"Xpider Virtual CPU".ljust(48, b"\0")[:48]

    def _cpuid(self) -> None:
        """Return the documented synthetic identity, not real hardware data."""
        leaf = self._read_reg(0, 32)
        if leaf == 0:
            values = (1,
                      int.from_bytes(self.CPUID_VENDOR[0:4], "little"),
                      int.from_bytes(self.CPUID_VENDOR[8:12], "little"),
                      int.from_bytes(self.CPUID_VENDOR[4:8], "little"))
        elif leaf == 1:
            # TSC, CMPXCHG8B, CMOV, SSE and SSE2; CX16 and POPCNT in ECX.
            edx = (1 << 4) | (1 << 8) | (1 << 15) | (1 << 25) | (1 << 26)
            ecx = (1 << 13) | (1 << 23)
            values = (SYNTHETIC_CPU_SIGNATURE, (SYNTHETIC_LOGICAL_PROCESSORS << 16) | 0x800, ecx, edx)
        elif leaf == 0x80000000:
            values = (0x80000004, 0, 0, 0)
        elif leaf == 0x80000001:
            # Long mode, LAHF/SAHF in 64-bit mode and LZCNT/TZCNT (ABM).
            values = (0, 0, (1 << 0) | (1 << 5), 1 << 29)
        elif 0x80000002 <= leaf <= 0x80000004:
            offset = (leaf - 0x80000002) * 16
            chunk = self.CPUID_BRAND[offset:offset + 16]
            values = tuple(int.from_bytes(chunk[index:index + 4], "little")
                           for index in (0, 4, 8, 12))
        else:
            values = (0, 0, 0, 0)
        self._write_reg(0, values[0], 32)
        self._write_reg(3, values[1], 32)
        self._write_reg(1, values[2], 32)
        self._write_reg(2, values[3], 32)

    def _rdtsc(self) -> None:
        """Read the deterministic per-instruction timestamp counter."""
        self._write_reg(0, self.tsc, 32)
        self._write_reg(2, self.tsc >> 32, 32)

    def _bit_test(self, operation: str, operand: tuple[str, int],
                  offset: int, width: int) -> None:
        """Apply BT/BTS/BTR/BTC with a signed bit offset.

        A memory operand addresses a bit string: the offset selects a
        width-sized word relative to the operand address, including negative
        offsets. Only CF is defined; the other status flags are preserved.
        """
        if operand[0] == "reg":
            address = None
            bit = offset & (width - 1)
            value = self._read_reg(operand[1], width)
        else:
            block, bit = divmod(offset, width)
            address = (self._operand_address(operand) + block * (width // 8)) & MASK64
            value = int.from_bytes(self.memory.read(address, width // 8), "little")
            if operation != "bt":
                self.memory.check_write(address, width // 8)
        self.flags["cf"] = bool((value >> bit) & 1)
        if operation == "bt":
            return
        mask = 1 << bit
        if operation == "bts":
            value |= mask
        elif operation == "btr":
            value &= ~mask
        else:
            value ^= mask
        value &= (1 << width) - 1
        if address is None:
            self._write_reg(operand[1], value, width)
        else:
            self.memory.write(address, value.to_bytes(width // 8, "little"))

    STRING_OPCODES = (0xa4, 0xa5, 0xa6, 0xa7, 0xaa, 0xab, 0xac, 0xad, 0xae, 0xaf)

    def _string_op(self, opcode: int, rex: int, prefix: int, start: int) -> None:
        """Execute one string element, rewinding RIP to honor REP.

        One element per step keeps work bounded by the caller's step limit.
        A REP/REPE/REPNE prefix rewinds RIP to the first prefix byte while
        repetitions remain; RCX is decremented once per element.
        """
        count = self.regs["rcx"]
        if prefix and count == 0:
            return
        if opcode in (0xa4, 0xaa, 0xac, 0xae, 0xa6):
            size = 1
        else:
            size = 8 if rex & 8 else 4
        bits = size * 8
        delta = -size if self.df else size

        if opcode in (0xa4, 0xa5):  # MOVS
            data = self.memory.read(self.regs["rsi"], size)
            self.memory.write(self.regs["rdi"], data)
            self.regs["rsi"] = (self.regs["rsi"] + delta) & MASK64
            self.regs["rdi"] = (self.regs["rdi"] + delta) & MASK64
        elif opcode in (0xaa, 0xab):  # STOS
            value = self._read_reg(0, bits)
            self.memory.write(self.regs["rdi"], value.to_bytes(size, "little"))
            self.regs["rdi"] = (self.regs["rdi"] + delta) & MASK64
        elif opcode in (0xac, 0xad):  # LODS
            value = int.from_bytes(self.memory.read(self.regs["rsi"], size), "little")
            if bits == 8:
                self._write_byte_reg(0, value, rex)
            else:
                self._write_reg(0, value, bits)
            self.regs["rsi"] = (self.regs["rsi"] + delta) & MASK64
        elif opcode in (0xae, 0xaf):  # SCAS
            value = int.from_bytes(self.memory.read(self.regs["rdi"], size), "little")
            self._arithmetic("cmp", self._read_reg(0, bits), value, bits)
            self.regs["rdi"] = (self.regs["rdi"] + delta) & MASK64
        else:  # CMPS compares [RSI] with [RDI].
            source = int.from_bytes(self.memory.read(self.regs["rsi"], size), "little")
            target = int.from_bytes(self.memory.read(self.regs["rdi"], size), "little")
            self._arithmetic("cmp", source, target, bits)
            self.regs["rsi"] = (self.regs["rsi"] + delta) & MASK64
            self.regs["rdi"] = (self.regs["rdi"] + delta) & MASK64

        if not prefix:
            return
        remaining = (count - 1) & MASK64
        self.regs["rcx"] = remaining
        if remaining and opcode in (0xa6, 0xa7, 0xae, 0xaf):
            matched = self.flags["zf"]
            if (prefix == 0xf3 and not matched) or (prefix == 0xf2 and matched):
                return
        if remaining:
            self.rip = start

    def _modrm(self, rex: int) -> tuple[int, int, tuple[str, int]]:
        value = self._fetch(1)
        mod = value >> 6
        extension = (value >> 3) & 7
        reg = extension | (8 if rex & 4 else 0)
        rm_bits = value & 7
        rm = rm_bits | (8 if rex & 1 else 0)
        if mod == 3:
            return extension, reg, ("reg", rm)

        base = 0
        rip_relative = False
        if rm_bits == 4:
            sib = self._fetch(1)
            scale = 1 << (sib >> 6)
            index_bits = (sib >> 3) & 7
            base_bits = sib & 7
            if index_bits != 4 or rex & 2:
                base += self._read_reg(index_bits | (8 if rex & 2 else 0), 64) * scale
            if mod == 0 and base_bits == 5:
                base += self._fetch(4, signed=True)
            else:
                base += self._read_reg(base_bits | (8 if rex & 1 else 0), 64)
        elif mod == 0 and rm_bits == 5:
            rip_relative = True
            base += self._fetch(4, signed=True)
        else:
            base += self._read_reg(rm, 64)
        if mod == 1:
            base += self._fetch(1, signed=True)
        elif mod == 2:
            base += self._fetch(4, signed=True)
        return extension, reg, ("rip" if rip_relative else "mem", base)

    def _operand_address(self, operand: tuple[str, int]) -> int:
        kind, value = operand
        address = value + (self.rip if kind == "rip" else 0) + self._segment_base
        return address & MASK64

    def _read_operand(self, operand: tuple[str, int], width: int) -> int:
        if operand[0] == "reg":
            return self._read_reg(operand[1], width)
        return int.from_bytes(self.memory.read(self._operand_address(operand), width // 8), "little")

    def _read_extend_source(self, operand: tuple[str, int], width: int, rex: int) -> int:
        # Without a REX prefix, byte register encodings 4..7 select AH..BH.
        # With any REX prefix they select SPL..DIL (or R8B..R15B with REX.B).
        if width == 8 and operand[0] == "reg":
            return self._read_byte_reg(operand[1], rex)
        return self._read_operand(operand, width)

    def _read_byte_reg(self, index: int, rex: int) -> int:
        if not rex and 4 <= index <= 7:
            return (self.regs[REGISTERS[index - 4]] >> 8) & 0xff
        return self.regs[REGISTERS[index]] & 0xff

    def _write_byte_reg(self, index: int, value: int, rex: int) -> None:
        if not rex and 4 <= index <= 7:
            name = REGISTERS[index - 4]
            self.regs[name] = (self.regs[name] & ~0xff00) | ((value & 0xff) << 8)
        else:
            name = REGISTERS[index]
            self.regs[name] = (self.regs[name] & ~0xff) | (value & 0xff)

    def _read_byte_operand(self, operand: tuple[str, int], rex: int) -> int:
        if operand[0] == "reg":
            return self._read_byte_reg(operand[1], rex)
        return int.from_bytes(self.memory.read(self._operand_address(operand), 1), "little")

    def _write_byte_operand(self, operand: tuple[str, int], value: int, rex: int) -> None:
        if operand[0] == "reg":
            self._write_byte_reg(operand[1], value, rex)
        else:
            self.memory.write(self._operand_address(operand), bytes((value & 0xff,)))

    @staticmethod
    def _sign_extend(value: int, source_width: int, target_width: int) -> int:
        if value & (1 << (source_width - 1)):
            value -= 1 << source_width
        return value & ((1 << target_width) - 1)

    @staticmethod
    def _as_signed(value: int, width: int) -> int:
        sign = 1 << (width - 1)
        return value - (sign << 1) if value & sign else value

    def _write_operand(self, operand: tuple[str, int], value: int, width: int) -> None:
        if operand[0] == "reg":
            self._write_reg(operand[1], value, width)
        else:
            self.memory.write(self._operand_address(operand), value.to_bytes(width // 8, "little"))

    def _check_operand_write(self, operand: tuple[str, int], width: int) -> None:
        if operand[0] != "reg":
            self.memory.check_write(self._operand_address(operand), width // 8)

    def _xmm_address(self, operand: tuple[str, int], aligned: bool) -> int:
        address = self._operand_address(operand)
        if aligned and address & 15:
            raise MemoryFault(f"unaligned 128-bit SIMD memory operand at {address:#x}")
        return address

    @staticmethod
    def _xmm_lane_combine(target: int, source: int, bits: int, operation: str,
                          total_bits: int = 128) -> int:
        """Combine two vector values lane by lane with wrapping arithmetic."""
        mask = (1 << bits) - 1
        result = 0
        for shift in range(0, total_bits, bits):
            left = (target >> shift) & mask
            right = (source >> shift) & mask
            if operation == "add":
                value = (left + right) & mask
            elif operation == "sub":
                value = (left - right) & mask
            elif operation == "eq":
                value = mask if left == right else 0
            elif operation == "gt":
                sign = 1 << (bits - 1)
                value = mask if (left ^ sign) > (right ^ sign) else 0
            elif operation == "and":
                value = left & right
            elif operation == "andn":
                value = (~left) & right & mask
            elif operation == "or":
                value = left | right
            elif operation == "mul":
                value = (left * right) & mask
            else:
                value = left ^ right
            result |= value << shift
        return result

    @staticmethod
    def _fp_is_nan(bits: int, width: int) -> bool:
        if width == 32:
            return (bits & 0x7F800000) == 0x7F800000 and bool(bits & 0x007FFFFF)
        return ((bits & 0x7FF0000000000000) == 0x7FF0000000000000
                and bool(bits & 0x000FFFFFFFFFFFFF))

    @staticmethod
    def _fp_quiet(bits: int, width: int) -> int:
        return bits | (0x00400000 if width == 32 else 0x0008000000000000)

    @staticmethod
    def _fp_indefinite(width: int) -> int:
        return 0xFFC00000 if width == 32 else 0xFFF8000000000000

    @staticmethod
    def _fp_from_bits(bits: int, width: int) -> float:
        return struct.unpack("<f" if width == 32 else "<d",
                             bits.to_bytes(width // 8, "little"))[0]

    @staticmethod
    def _fraction_to_fp32_bits(value: Fraction) -> int:
        """Round an exact rational to float32 with nearest-even."""
        sign = 0x80000000 if value < 0 else 0
        if value == 0:
            return sign
        value = abs(value)
        numerator, denominator = value.numerator, value.denominator
        exponent = numerator.bit_length() - denominator.bit_length()
        if exponent >= 0:
            if numerator < (denominator << exponent):
                exponent -= 1
        elif (numerator << -exponent) < denominator:
            exponent -= 1
        if exponent > 127:
            return sign | 0x7F800000
        if exponent >= -126:
            scale = 23 - exponent
            if scale >= 0:
                scaled, divisor = numerator << scale, denominator
            else:
                scaled, divisor = numerator, denominator << -scale
            significand, remainder = divmod(scaled, divisor)
            twice = remainder << 1
            if twice > divisor or (twice == divisor and significand & 1):
                significand += 1
            if significand == 1 << 24:
                significand >>= 1
                exponent += 1
                if exponent > 127:
                    return sign | 0x7F800000
            return (sign | ((exponent + 127) << 23)
                    | (significand & 0x7FFFFF))
        significand, remainder = divmod(numerator << 149, denominator)
        twice = remainder << 1
        if twice > denominator or (twice == denominator and significand & 1):
            significand += 1
        if significand >= 1 << 23:
            return sign | (1 << 23)
        return sign | significand

    @staticmethod
    def _fp_to_bits(value: float, width: int) -> int:
        if width == 32:
            try:
                return int.from_bytes(struct.pack("<f", value), "little")
            except OverflowError:
                return 0x7F800000 | (0x80000000 if value < 0 else 0)
        return int.from_bytes(struct.pack("<d", value), "little")

    @staticmethod
    def _int_to_fp_bits(value: int, width: int) -> int:
        """Convert a signed integer to float bits with round-to-nearest-even."""
        sign = 0
        if value < 0:
            sign = 1
            value = -value
        sign_bit = sign << (width - 1)
        if value == 0:
            return sign_bit
        precision = 24 if width == 32 else 53
        exponent_shift = 8 if width == 32 else 11
        bias = 127 if width == 32 else 1023
        exponent = value.bit_length() - 1
        if exponent <= precision - 1:
            significand = value << (precision - 1 - exponent)
        else:
            shift = exponent - (precision - 1)
            significand = value >> shift
            remainder = value & ((1 << shift) - 1)
            half = 1 << (shift - 1)
            if remainder > half or (remainder == half and significand & 1):
                significand += 1
                if significand == 1 << precision:
                    significand >>= 1
                    exponent += 1
        maximum_exponent = (1 << exponent_shift) - 1
        if exponent + bias >= maximum_exponent:
            return sign_bit | (maximum_exponent << (width - 1 - exponent_shift))
        mantissa_bits = precision - 1
        return (sign_bit | ((exponent + bias) << mantissa_bits)
                | (significand & ((1 << mantissa_bits) - 1)))

    @staticmethod
    def _fp_to_int(bits: int, fp_width: int, dest_width: int, truncate: bool) -> int:
        """Convert float bits to a signed integer, returning the indefinite value."""
        indefinite = 1 << (dest_width - 1)
        if CPU._fp_is_nan(bits, fp_width):
            return indefinite
        value = CPU._fp_from_bits(bits, fp_width)
        if math.isinf(value):
            return indefinite
        integer = math.trunc(value) if truncate else round(value)
        if integer < -(1 << (dest_width - 1)) or integer > (1 << (dest_width - 1)) - 1:
            return indefinite
        return integer & ((1 << dest_width) - 1)

    def _convert_packed_int_to_float(self, operand: tuple[str, int], reg: int,
                                     source_bits: int, target_bits: int) -> None:
        source = self._read_xmm_operand(operand, aligned=False)
        result = 0
        for lane in range(128 // source_bits):
            value = (source >> (lane * source_bits)) & ((1 << source_bits) - 1)
            value = self._as_signed(value, source_bits)
            result |= self._int_to_fp_bits(value, target_bits) << (lane * target_bits)
        self.xmm[f"xmm{reg}"] = result

    def _convert_packed_float_to_int(self, operand: tuple[str, int], reg: int,
                                     source_bits: int, target_bits: int,
                                     truncate: bool) -> None:
        source = self._read_xmm_operand(operand, aligned=False)
        result = 0
        for lane in range(128 // source_bits):
            bits = (source >> (lane * source_bits)) & ((1 << source_bits) - 1)
            value = self._fp_to_int(bits, source_bits, target_bits, truncate)
            result |= (value & ((1 << target_bits) - 1)) << (lane * target_bits)
        self.xmm[f"xmm{reg}"] = result

    def _read_sized_xmm_source(self, operand: tuple[str, int], size: int,
                               aligned: bool) -> int:
        if operand[0] == "reg":
            return self.xmm[f"xmm{operand[1]}"]
        address = self._operand_address(operand)
        if aligned and address & 15:
            raise MemoryFault(f"unaligned 128-bit SIMD memory operand at {address:#x}")
        return int.from_bytes(self.memory.read(address, size), "little")

    def _convert_dword_double(self, operand: tuple[str, int], reg: int,
                              to_double: bool, truncate: bool = False) -> None:
        source = self._read_sized_xmm_source(operand, 8 if to_double else 16,
                                             aligned=False)
        result = 0
        if to_double:
            for lane in range(2):
                value = self._as_signed((source >> (32 * lane)) & 0xFFFFFFFF, 32)
                result |= self._int_to_fp_bits(value, 64) << (64 * lane)
        else:
            for lane in range(2):
                bits = (source >> (64 * lane)) & ((1 << 64) - 1)
                value = self._fp_to_int(bits, 64, 32, truncate)
                result |= (value & 0xFFFFFFFF) << (32 * lane)
        self.xmm[f"xmm{reg}"] = result

    @staticmethod
    def _blend_immediate(destination: int, source: int, bits: int,
                         immediate: int, total_bits: int = 128) -> int:
        result = destination
        for lane in range(total_bits // bits):
            if immediate & (1 << lane):
                mask = ((1 << bits) - 1) << (bits * lane)
                result = (result & ~mask) | (source & mask)
        return result

    @staticmethod
    def _xmm_pshufb(source: int, mask: int) -> int:
        result = 0
        for lane in range(16):
            index = (mask >> (8 * lane)) & 0xFF
            if index & 0x80:
                continue
            result |= ((source >> (8 * (index & 0x0F))) & 0xFF) << (8 * lane)
        return result

    @staticmethod
    def _packed_widen(source: int, source_bits: int, target_bits: int,
                      signed: bool, total_bits: int = 128) -> int:
        """Expand the low source elements, with no lane-local reset at 128 bits."""
        source_mask = (1 << source_bits) - 1
        target_mask = (1 << target_bits) - 1
        sign = 1 << (source_bits - 1)
        result = 0
        for lane in range(total_bits // target_bits):
            value = (source >> (lane * source_bits)) & source_mask
            if signed and value & sign:
                value -= 1 << source_bits
            result |= (value & target_mask) << (lane * target_bits)
        return result

    @staticmethod
    def _packed_abs(source: int, lane_bits: int, total_bits: int = 128) -> int:
        """Unsigned lane magnitudes, including the signed minimum bit pattern."""
        mask = (1 << lane_bits) - 1
        sign = 1 << (lane_bits - 1)
        result = 0
        for shift in range(0, total_bits, lane_bits):
            value = (source >> shift) & mask
            if value & sign:
                value = (-value) & mask
            result |= value << shift
        return result

    @staticmethod
    def _packed_mpsad(left: int, source: int, immediate: int, bits: int) -> int:
        """Eight four-byte SADs per independent 128-bit lane."""
        result = 0
        for half in range(bits // 128):
            control = (immediate >> (3 * half)) & 7
            a = 16 * half + (4 if control & 4 else 0)
            b = 16 * half + 4 * (control & 3)
            for lane in range(8):
                total = sum(abs(((left >> (8 * (a + lane + j))) & 255)
                                - ((source >> (8 * (b + j))) & 255))
                            for j in range(4))
                result |= total << (128 * half + 16 * lane)
        return result

    @staticmethod
    def _xmm_blend(left: int, source: int, control: int, lane_bits: int,
                   *, variable: bool = False) -> int:
        """Select complete bit-pattern lanes; a variable mask uses sign bits."""
        result = left
        for lane in range(128 // lane_bits):
            shift = lane * lane_bits
            bit = shift + lane_bits - 1 if variable else lane
            if control & (1 << bit):
                mask = ((1 << lane_bits) - 1) << shift
                result = (result & ~mask) | (source & mask)
        return result

    @staticmethod
    def _xmm_alignr(destination: int, source: int, immediate: int) -> int:
        shift = (immediate & 0xFF) * 8
        if shift >= 256:
            return 0
        combined = (destination << 128) | source
        return (combined >> shift) & ((1 << 128) - 1)

    @staticmethod
    def _shuffle_ps(destination: int, source: int, immediate: int) -> int:
        result = 0
        for lane in range(4):
            index = (immediate >> (2 * lane)) & 3
            group = destination if lane < 2 else source
            result |= ((group >> (32 * index)) & 0xFFFFFFFF) << (32 * lane)
        return result

    @staticmethod
    def _shuffle_pd(destination: int, source: int, immediate: int) -> int:
        low = (destination >> (64 * (immediate & 1))) & ((1 << 64) - 1)
        high = (source >> (64 * ((immediate >> 1) & 1))) & ((1 << 64) - 1)
        return low | (high << 64)

    def _convert_int_to_fp(self, operand: tuple[str, int], reg: int,
                           source_width: int, fp_width: int) -> None:
        value = self._as_signed(self._read_operand(operand, source_width),
                                source_width)
        bits = self._int_to_fp_bits(value, fp_width)
        self.xmm[f"xmm{reg}"] = self._merge_lane(self.xmm[f"xmm{reg}"],
                                                  bits, fp_width)

    def _convert_fp_to_int(self, operand: tuple[str, int], reg: int,
                           fp_width: int, dest_width: int, truncate: bool) -> None:
        bits = self._fp_source(operand, fp_width)
        self._write_reg(reg, self._fp_to_int(bits, fp_width, dest_width, truncate),
                        dest_width)

    @staticmethod
    def _fp_precision_bits(source: int, source_width: int,
                           target_width: int) -> int:
        """Widen or narrow one floating-point lane, canonicalizing NaNs."""
        if source_width == 32:
            if CPU._fp_is_nan(source, 32):
                mantissa = (source & 0x7FFFFF) << 29
                return ((source & 0x80000000) << 32 | 0x7FF0000000000000
                        | mantissa | (1 << 51))
            return CPU._fp_to_bits(CPU._fp_from_bits(source, 32), 64)
        if CPU._fp_is_nan(source, 64):
            mantissa = ((source & 0xFFFFFFFFFFFFF) >> 29) & 0x7FFFFF
            return (((source >> 32) & 0x80000000) | 0x7F800000
                    | 0x400000 | mantissa)
        return CPU._fp_to_bits(CPU._fp_from_bits(source, 64), 32)

    @staticmethod
    def _half_to_single(source: int) -> int:
        """Expand one IEEE binary16 lane exactly, quieting NaN payloads."""
        sign = (source & 0x8000) << 16
        exponent = (source >> 10) & 31
        fraction = source & 1023
        if exponent == 31:
            return sign | 0x7F800000 | (fraction << 13) | (0x400000 if fraction else 0)
        if exponent:
            return sign | ((exponent + 112) << 23) | (fraction << 13)
        if not fraction:
            return sign
        # Every nonzero binary16 subnormal normalizes exactly in binary32.
        top = fraction.bit_length() - 1
        return sign | ((top + 103) << 23) | ((fraction ^ (1 << top)) << (23 - top))

    def _vex_half_to_single(self, reg: int, operand, bits: int) -> None:
        source = self._read_sized_xmm_source(operand, bits // 16, aligned=False)
        result = sum(self._half_to_single((source >> (16 * lane)) & 0xFFFF) << (32 * lane)
                     for lane in range(bits // 32))
        self._write_vector(reg, result, bits)

    @staticmethod
    def _single_to_half(source: int, mode: int) -> int:
        """Narrow one binary32 bit pattern with a single explicit rounding."""
        sign = (source >> 16) & 0x8000
        exponent = (source >> 23) & 255
        fraction = source & 0x7FFFFF
        if exponent == 255:
            return sign | 0x7C00 | ((fraction >> 13) | 0x200 if fraction else 0)
        if exponent == 0 and not fraction:
            return sign
        away = (mode == 1 and bool(sign)) or (mode == 2 and not sign)
        if exponent >= 143:
            return sign | (0x7C00 if mode == 0 or away else 0x7BFF)
        mantissa = fraction | (0x800000 if exponent else 0)
        if exponent >= 113:
            shift, base = 13, (exponent - 113) << 10
        else:
            # One half subnormal unit equals 2**-24. Float subnormals
            # share the effective exponent of the smallest normal.
            shift, base = 126 - max(exponent, 1), 0
        whole, remainder = divmod(mantissa, 1 << shift)
        if remainder:
            halfway = 1 << (shift - 1)
            if away or (mode == 0 and (remainder > halfway or
                                       (remainder == halfway and whole & 1))):
                whole += 1
        return sign | (base + whole)

    def _vex_single_to_half(self, reg: int, operand, bits: int, immediate: int) -> None:
        # Bit two selects the synthetic fixed MXCSR direction (nearest).
        mode = 0 if immediate & 4 else immediate & 3
        source = self._read_vector(reg, bits)
        result = sum(self._single_to_half((source >> (32 * lane)) & 0xFFFFFFFF, mode)
                     << (16 * lane) for lane in range(bits // 32))
        if operand[0] == "reg":
            self._write_vector(operand[1], result, 128)
        else:
            self.memory.write(self._operand_address(operand), result.to_bytes(bits // 16, "little"))

    def _convert_fp_precision(self, operand: tuple[str, int], reg: int,
                              source_width: int, target_width: int) -> None:
        source = self._fp_source(operand, source_width)
        bits = self._fp_precision_bits(source, source_width, target_width)
        self.xmm[f"xmm{reg}"] = self._merge_lane(self.xmm[f"xmm{reg}"],
                                                  bits, target_width)

    def _convert_packed_fp_precision(self, operand: tuple[str, int], reg: int,
                                     to_double: bool) -> None:
        source = self._read_sized_xmm_source(operand, 8 if to_double else 16,
                                             aligned=False)
        result = 0
        if to_double:
            for lane in range(2):
                bits = (source >> (32 * lane)) & 0xFFFFFFFF
                result |= self._fp_precision_bits(bits, 32, 64) << (64 * lane)
        else:
            for lane in range(2):
                bits = (source >> (64 * lane)) & ((1 << 64) - 1)
                result |= self._fp_precision_bits(bits, 64, 32) << (32 * lane)
        self.xmm[f"xmm{reg}"] = result

    @staticmethod
    def _fp_predicate(predicate: int, left_bits: int, right_bits: int,
                      width: int) -> bool:
        """Evaluate one legacy CMPPS/CMPPD predicate for a lane."""
        unordered = (CPU._fp_is_nan(left_bits, width)
                     or CPU._fp_is_nan(right_bits, width))
        left = CPU._fp_from_bits(left_bits, width)
        right = CPU._fp_from_bits(right_bits, width)
        if predicate == 0:
            return not unordered and left == right
        if predicate == 1:
            return not unordered and left < right
        if predicate == 2:
            return not unordered and left <= right
        if predicate == 3:
            return unordered
        if predicate == 4:
            return unordered or left != right
        if predicate == 5:
            return unordered or not left < right
        if predicate == 6:
            return unordered or not left <= right
        return not unordered

    def _packed_fp_compare(self, operand: tuple[str, int], reg: int,
                           width: int, predicate: int) -> None:
        """Apply a legacy CMPPS/CMPPD predicate to every lane."""
        source = self._read_xmm_operand(operand, aligned=False)
        destination = self.xmm[f"xmm{reg}"]
        lane_mask = (1 << width) - 1
        predicate &= 7
        result = 0
        for shift in range(0, 128, width):
            matched = self._fp_predicate(
                predicate, (destination >> shift) & lane_mask,
                (source >> shift) & lane_mask, width)
            result |= (lane_mask if matched else 0) << shift
        self.xmm[f"xmm{reg}"] = result

    def _fp_source(self, operand: tuple[str, int], width: int) -> int:
        if operand[0] == "reg":
            return self.xmm[f"xmm{operand[1]}"] & ((1 << width) - 1)
        address = self._operand_address(operand)
        return int.from_bytes(self.memory.read(address, width // 8), "little")

    @staticmethod
    def _fp_operation(operation: int, destination: int, source: int,
                      width: int) -> int:
        """Compute one scalar floating-point lane, returning result bits."""
        if operation == 0x51:
            # SQRT reads only its source; the destination is pure output.
            if CPU._fp_is_nan(source, width):
                return CPU._fp_quiet(source, width)
            value = CPU._fp_from_bits(source, width)
            if value < 0.0:
                return CPU._fp_indefinite(width)
            return CPU._fp_to_bits(math.sqrt(value), width)
        if operation in (0x5D, 0x5F):
            # MIN/MAX return the source operand unchanged when either input is
            # NaN, and also for signed-zero or equal-value ties.
            if CPU._fp_is_nan(destination, width) or CPU._fp_is_nan(source, width):
                return source
            left = CPU._fp_from_bits(destination, width)
            right = CPU._fp_from_bits(source, width)
            magnitude_mask = (1 << (width - 1)) - 1
            if not destination & magnitude_mask and not source & magnitude_mask:
                return source
            if operation == 0x5D:
                return destination if left < right else source
            return destination if left > right else source
        if CPU._fp_is_nan(destination, width) or CPU._fp_is_nan(source, width):
            chosen = destination if CPU._fp_is_nan(destination, width) else source
            return CPU._fp_quiet(chosen, width)
        left = CPU._fp_from_bits(destination, width)
        right = CPU._fp_from_bits(source, width)
        if operation == 0x58:
            value = left + right
        elif operation == 0x59:
            value = left * right
        elif operation == 0x5C:
            value = left - right
        elif right == 0.0:
            if left == 0.0:
                return CPU._fp_indefinite(width)
            value = math.copysign(math.inf, left)
            if math.copysign(1.0, right) < 0:
                value = -value
        else:
            value = left / right
        if math.isnan(value):
            return CPU._fp_indefinite(width)
        return CPU._fp_to_bits(value, width)

    def _fma_bits(self, kind: int, a_bits: int, b_bits: int, c_bits: int,
                  width: int) -> int:
        """Compute a fused multiply-add lane with one final rounding.

        ``kind`` is 0 for a*b+c, 1 for a*b-c, 2 for -(a*b)+c and 3 for
        -(a*b)-c. All finite inputs use exact rational arithmetic so the
        result is rounded only once. NaN quieting and the indefinite QNaN are
        deterministic choices, not hardware NaN payload guarantees.
        """
        for bits in (a_bits, b_bits, c_bits):
            if self._fp_is_nan(bits, width):
                return self._fp_quiet(bits, width)
        a = self._fp_from_bits(a_bits, width)
        b = self._fp_from_bits(b_bits, width)
        c = self._fp_from_bits(c_bits, width)
        if math.isinf(a) or math.isinf(b):
            if a == 0.0 or b == 0.0:
                return self._fp_indefinite(width)
            product_sign = math.copysign(1.0, a) * math.copysign(1.0, b)
            if kind in (2, 3):
                product_sign = -product_sign
            if math.isinf(c):
                c_sign = -math.copysign(1.0, c) if kind in (1, 3) else math.copysign(1.0, c)
                if c_sign != product_sign:
                    return self._fp_indefinite(width)
            return self._fp_to_bits(math.copysign(math.inf, product_sign), width)
        if math.isinf(c):
            return self._fp_to_bits(-c if kind in (1, 3) else c, width)
        exact = Fraction.from_float(a) * Fraction.from_float(b)
        if kind in (2, 3):
            exact = -exact
        exact += Fraction.from_float(-c if kind in (1, 3) else c)
        if exact == 0:
            effective_c = -c if kind in (1, 3) else c
            product = a * b
            if kind in (2, 3):
                product = -product
            sign = 0
            if product == 0.0 and effective_c == 0.0:
                if math.copysign(1.0, product) == math.copysign(1.0, effective_c):
                    sign = 1 if math.copysign(1.0, product) < 0 else 0
            return sign << (width - 1)
        if width == 32:
            return self._fraction_to_fp32_bits(exact)
        try:
            return int.from_bytes(struct.pack("<d", float(exact)), "little")
        except OverflowError:
            return ((0x8000000000000000 if exact < 0 else 0)
                    | 0x7FF0000000000000)

    def _scalar_fp_arithmetic(self, operation: int, operand: tuple[str, int],
                              reg: int, width: int) -> None:
        """Apply a legacy scalar SSE floating-point operation.

        Arithmetic uses host IEEE-754 doubles for intermediate results; single
        precision is rounded once on packing, which is exact for +, -, *, /
        and sqrt. NaN rules and the indefinite QNaN follow the behavior
        verified against the host processor. MXCSR exceptions and rounding
        modes are not modeled.
        """
        source = self._fp_source(operand, width)
        destination = self.xmm[f"xmm{reg}"] & ((1 << width) - 1)
        result = self._fp_operation(operation, destination, source, width)
        self.xmm[f"xmm{reg}"] = self._merge_lane(self.xmm[f"xmm{reg}"],
                                                  result, width)

    def _packed_fp_arithmetic(self, operation: int, operand: tuple[str, int],
                              reg: int, width: int) -> None:
        """Apply a legacy packed SSE operation to every lane independently."""
        source = self._read_xmm_operand(operand, aligned=False)
        destination = self.xmm[f"xmm{reg}"]
        lane_mask = (1 << width) - 1
        result = 0
        for shift in range(0, 128, width):
            lane = self._fp_operation(operation,
                                      (destination >> shift) & lane_mask,
                                      (source >> shift) & lane_mask, width)
            result |= lane << shift
        self.xmm[f"xmm{reg}"] = result

    @staticmethod
    def _crc32c(crc: int, data: bytes) -> int:
        """CRC-32C (Castagnoli) as used by the CRC32 instruction."""
        crc ^= 0xFFFFFFFF
        for byte in data:
            crc ^= byte
            for _ in range(8):
                crc = (crc >> 1) ^ (0x82F63B78 if crc & 1 else 0)
        return crc ^ 0xFFFFFFFF

    def _crc32(self, opcode: int, rex: int) -> None:
        _, reg, rm = self._modrm(rex)
        size = 1 if opcode == 0xF0 else (8 if rex & 8 else 4)
        value = self._read_operand(rm, size * 8)
        result = self._crc32c(self._read_reg(reg, 32),
                              value.to_bytes(size, "little"))
        # CRC32 always produces a 32-bit value, zero-extended into r64.
        self._write_reg(reg, result, 32)

    def _sse_three_byte(self, map_byte: int, opcode: int, rex: int,
                        start: int, prefix: int) -> None:
        """Decode the 0F 38 and 0F 3A SSE/SSE4 subsets."""
        if map_byte == 0x3A:
            if prefix != 0x66:
                raise UnsupportedInstruction(
                    f"unsupported opcode 0f 3a {opcode:02x} at {start:#x}")
            self._sse_three_byte_3a(opcode, rex, start)
            return
        if map_byte != 0x38:
            raise UnsupportedInstruction(
                f"unsupported opcode 0f {map_byte:02x} {opcode:02x} at {start:#x}")
        if opcode in (0xF0, 0xF1):
            # MOVBE loads or stores a byte-swapped integer; no alignment rule.
            _, reg, rm = self._modrm(rex)
            if rm[0] == "reg":
                raise UnsupportedInstruction(
                    f"MOVBE requires memory at {start:#x}")
            address = self._operand_address(rm)
            size = 8 if rex & 8 else 4
            if opcode == 0xF0:
                raw = self.memory.read(address, size)
                self._write_reg(reg, int.from_bytes(raw[::-1], "little"), size * 8)
            else:
                raw = self._read_reg(reg, size * 8).to_bytes(size, "little")
                self.memory.write(address, raw[::-1])
            return
        if prefix != 0x66:
            raise UnsupportedInstruction(
                f"unsupported opcode 0f 38 {opcode:02x} at {start:#x}")
        if opcode in (0x01, 0x02, 0x03, 0x05, 0x06, 0x07):
            # PHADDW/PHADDD/PHADDSW and the corresponding subtracts.
            _, reg, rm = self._modrm(rex)
            source = self._read_xmm_operand(rm, aligned=False)
            bits = 16 if opcode in (0x01, 0x03, 0x05, 0x07) else 32
            self.xmm[f"xmm{reg}"] = self._xmm_horizontal(
                self.xmm[f"xmm{reg}"], source, bits,
                subtract=opcode >= 0x05, saturate=opcode in (0x03, 0x07))
            return
        if opcode == 0x04:
            # PMADDUBSW: unsigned destination bytes times signed source bytes.
            _, reg, rm = self._modrm(rex)
            source = self._read_xmm_operand(rm, aligned=False)
            self.xmm[f"xmm{reg}"] = self._xmm_pmaddubsw(
                self.xmm[f"xmm{reg}"], source)
            return
        if opcode in (0x08, 0x09, 0x0A):
            # PSIGNB/W/D apply the source lane sign to the destination lane.
            bits = {0x08: 8, 0x09: 16, 0x0A: 32}[opcode]
            _, reg, rm = self._modrm(rex)
            source = self._read_xmm_operand(rm, aligned=False)
            self.xmm[f"xmm{reg}"] = self._xmm_psign(
                self.xmm[f"xmm{reg}"], source, bits)
            return
        if opcode == 0x0B:
            # PMULHRSW: rounded high half of signed word products.
            _, reg, rm = self._modrm(rex)
            source = self._read_xmm_operand(rm, aligned=False)
            self.xmm[f"xmm{reg}"] = self._xmm_pmulhrsw(
                self.xmm[f"xmm{reg}"], source)
            return
        if opcode in (0x10, 0x14, 0x15):
            # PBLENDVB/BLENDVPS/BLENDVPD use XMM0 as the lane mask.
            _, reg, rm = self._modrm(rex)
            source = self._read_xmm_operand(rm, aligned=False)
            bits = {0x10: 8, 0x14: 32, 0x15: 64}[opcode]
            self.xmm[f"xmm{reg}"] = self._xmm_blend(
                self.xmm[f"xmm{reg}"], source, self.xmm["xmm0"], bits,
                variable=True)
            return
        if opcode == 0x00:
            # PSHUFB: each mask byte selects a source byte or zeroes it.
            _, reg, rm = self._modrm(rex)
            mask = self._read_xmm_operand(rm, aligned=False)
            self.xmm[f"xmm{reg}"] = self._xmm_pshufb(
                self.xmm[f"xmm{reg}"], mask)
            return
        if opcode == 0x17:
            # PTEST sets ZF when the AND is zero and CF when the source is a
            # subset of the destination.
            _, reg, rm = self._modrm(rex)
            source = self._read_xmm_operand(rm, aligned=True)
            self._ptest(reg, source)
            return
        if opcode in (0x1C, 0x1D, 0x1E):
            # PABSB/PABSW/PABSD take signed lane magnitudes.
            bits = {0x1C: 8, 0x1D: 16, 0x1E: 32}[opcode]
            _, reg, rm = self._modrm(rex)
            source = self._read_xmm_operand(rm, aligned=False)
            self.xmm[f"xmm{reg}"] = self._packed_abs(source, bits)
            return
        if opcode in PACKED_WIDEN_SIZES:
            source_bits, target_bits = PACKED_WIDEN_SIZES[opcode]
            size = (128 // target_bits) * source_bits // 8
            _, reg, rm = self._modrm(rex)
            source = self._read_sized_xmm_source(rm, size, aligned=False)
            self.xmm[f"xmm{reg}"] = self._packed_widen(
                source, source_bits, target_bits, opcode < 0x30)
            return
        if opcode == 0x2A:
            # MOVNTDQA is a memory-only, aligned load. The cache hint has
            # no effect in the synthetic memory model.
            _, reg, rm = self._modrm(rex)
            if rm[0] == "reg":
                raise UnsupportedInstruction(f"MOVNTDQA requires memory at {start:#x}")
            self.xmm[f"xmm{reg}"] = self._read_xmm_operand(rm, aligned=True)
            return
        if opcode in (0x28, 0x29, 0x2B, 0x37, 0x40):
            _, reg, rm = self._modrm(rex)
            source = self._read_xmm_operand(rm, aligned=False)
            destination = self.xmm[f"xmm{reg}"]
            if opcode == 0x28:  # PMULDQ: signed dwords 0 and 2
                result = self._xmm_multiply_signed_dwords(destination, source)
            elif opcode == 0x29:  # PCMPEQQ
                result = self._xmm_lane_combine(destination, source, 64, "eq")
            elif opcode == 0x2B:  # PACKUSDW
                result = self._xmm_pack(destination, source, 32, False)
            elif opcode == 0x37:  # PCMPGTQ
                result = self._xmm_lane_combine(destination, source, 64, "gt")
            else:  # PMULLD
                result = self._xmm_lane_combine(destination, source, 32, "mul")
            self.xmm[f"xmm{reg}"] = result
            return
        if opcode == 0x41:
            _, reg, rm = self._modrm(rex)
            source = self._read_xmm_operand(rm, aligned=False)
            self.xmm[f"xmm{reg}"] = self._xmm_minposuw(source)
            return
        if 0x38 <= opcode <= 0x3F:
            bits, signed = {0x38: (8, True), 0x39: (32, True),
                            0x3A: (16, False), 0x3B: (32, False),
                            0x3C: (8, True), 0x3D: (32, True),
                            0x3E: (16, False), 0x3F: (32, False)}[opcode]
            _, reg, rm = self._modrm(rex)
            source = self._read_xmm_operand(rm, aligned=False)
            self.xmm[f"xmm{reg}"] = self._xmm_lane_minmax(
                self.xmm[f"xmm{reg}"], source, bits, signed,
                maximum=opcode >= 0x3C)
            return
        raise UnsupportedInstruction(
            f"unsupported opcode 66 0f 38 {opcode:02x} at {start:#x}")

    @staticmethod
    def _xmm_minposuw(source: int) -> int:
        """Reduce eight unsigned words, retaining the first minimum's index."""
        lanes = [(source >> (16 * i)) & 0xFFFF for i in range(8)]
        minimum = min(lanes)
        return minimum | (lanes.index(minimum) << 16)

    @staticmethod
    def _xmm_horizontal(target: int, source: int, bits: int,
                        subtract: bool, saturate: bool) -> int:
        lanes = 128 // bits
        half = lanes // 2
        mask = (1 << bits) - 1
        result = 0
        for group_index, group in enumerate((target, source)):
            for lane in range(half):
                left = (group >> (2 * lane * bits)) & mask
                right = (group >> ((2 * lane + 1) * bits)) & mask
                if saturate:
                    left = CPU._as_signed(left, bits)
                    right = CPU._as_signed(right, bits)
                value = left - right if subtract else left + right
                if saturate:
                    minimum = -(1 << (bits - 1))
                    maximum = (1 << (bits - 1)) - 1
                    value = max(minimum, min(maximum, value))
                shift = (group_index * half + lane) * bits
                result |= (value & mask) << shift
        return result

    @staticmethod
    def _xmm_pmaddubsw(target: int, source: int) -> int:
        result = 0
        for half in range(2):
            for pair in range(4):
                shift = half * 64 + pair * 16
                first = (target >> shift) & 0xFF
                second = (target >> (shift + 8)) & 0xFF
                value = (first * CPU._as_signed((source >> shift) & 0xFF, 8)
                         + second * CPU._as_signed((source >> (shift + 8)) & 0xFF, 8))
                value = max(-32768, min(32767, value))
                result |= (value & 0xFFFF) << shift
        return result

    @staticmethod
    def _xmm_psign(target: int, source: int, bits: int) -> int:
        mask = (1 << bits) - 1
        result = 0
        for shift in range(0, 128, bits):
            value = (target >> shift) & mask
            sign = CPU._as_signed((source >> shift) & mask, bits)
            if sign < 0:
                value = (-value) & mask
            elif sign == 0:
                value = 0
            result |= value << shift
        return result

    @staticmethod
    def _xmm_pmulhrsw(target: int, source: int) -> int:
        result = 0
        for lane in range(8):
            shift = 16 * lane
            left = CPU._as_signed((target >> shift) & 0xFFFF, 16)
            right = CPU._as_signed((source >> shift) & 0xFFFF, 16)
            value = (left * right) >> 14
            value = (value + 1) >> 1
            result |= (value & 0xFFFF) << shift
        return result

    def _packed_string_compare(self, opcode, first, operand, immediate, width, *, vex=False):
        """Compare two complete 128-bit string fragments, then publish flags/result."""
        source = self._read_xmm_operand(operand, aligned=False)
        left = self.xmm[f"xmm{first}"]
        element_bytes = 2 if immediate & 1 else 1
        lanes = 16 // element_bytes
        signed = bool(immediate & 2)

        def elements(value):
            data = value.to_bytes(16, "little")
            return [int.from_bytes(data[i:i+element_bytes], "little", signed=signed)
                    for i in range(0, 16, element_bytes)]

        a, b = elements(left), elements(source)
        if opcode in (0x60, 0x61):
            al, bl = (min(lanes, abs(self._as_signed(self._read_reg(reg, width), width)))
                      for reg in (0, 2))
        else:
            al, bl = (values.index(0) if 0 in values else lanes for values in (a, b))

        aggregate = (immediate >> 2) & 3
        result = 0
        for i in range(lanes):
            if aggregate == 0:  # equal any
                matches = i < bl and b[i] in a[:al]
            elif aggregate == 1:  # inclusive ranges, complete valid pairs only
                matches = i < bl and any(a[j] <= b[i] <= a[j+1] for j in range(0, al-1, 2))
            elif aggregate == 2:  # equal each; two invalid elements compare true
                matches = ((i >= al and i >= bl) or
                           (i < al and i < bl and a[i] == b[i]))
            else:  # equal ordered, including partial matches at the fragment boundary
                matches = all(j >= al or (i+j < bl and a[j] == b[i+j])
                              for j in range(lanes-i))
            result |= int(matches) << i
        if immediate & 0x10:
            result ^= (1 << (bl if immediate & 0x20 else lanes)) - 1

        if opcode & 1:
            index = (result.bit_length() - 1 if immediate & 0x40 else
                     (result & -result).bit_length() - 1) if result else lanes
            self._write_reg(1, index, 32)
        else:
            if immediate & 0x40:
                bits = element_bytes * 8
                result_mask = sum(((1 << bits) - 1) << (i * bits)
                                  for i in range(lanes) if result & (1 << i))
            else:
                result_mask = result
            if vex:
                self._write_vector(0, result_mask, 128)
            else:
                self.xmm["xmm0"] = result_mask
        self.flags.update(cf=bool(result), zf=bl < lanes, sf=al < lanes,
                          of=bool(result & 1), pf=False)

    def _sse_three_byte_3a(self, opcode: int, rex: int, start: int) -> None:
        """Decode the 66-prefixed 0F 3A SSE map subset."""
        if 0x60 <= opcode <= 0x63:
            _, reg, rm = self._modrm(rex)
            immediate = self._fetch(1)
            self._packed_string_compare(opcode, reg, rm, immediate, 64 if rex & 8 else 32)
            return
        if opcode == 0x42:
            _, reg, rm = self._modrm(rex)
            immediate = self._fetch(1)
            source = self._read_xmm_operand(rm, aligned=False)
            self.xmm[f"xmm{reg}"] = self._packed_mpsad(
                self.xmm[f"xmm{reg}"], source, immediate, 128)
            return
        if opcode == 0x44:
            # PCLMULQDQ multiplies two selected qwords without carries.
            _, reg, rm = self._modrm(rex)
            immediate = self._fetch(1)
            source = self._read_xmm_operand(rm, aligned=False)
            mask64 = (1 << 64) - 1
            left = (self.xmm[f"xmm{reg}"] >> (64 * (immediate & 1))) & mask64
            right = (source >> (64 * ((immediate >> 4) & 1))) & mask64
            product = 0
            for bit in range(64):
                if (right >> bit) & 1:
                    product ^= left << bit
            self.xmm[f"xmm{reg}"] = product & ((1 << 128) - 1)
            return
        if opcode in (0x14, 0x15, 0x16, 0x17):
            # PEXTRB/PEXTRW/PEXTRD-Q/EXTRACTPS extract one lane.
            _, reg, rm = self._modrm(rex)
            lane = self._fetch(1)
            if opcode == 0x14:
                bits, lanes = 8, 16
            elif opcode == 0x15:
                bits, lanes = 16, 8
            elif opcode == 0x16:
                bits, lanes = (64, 2) if rex & 8 else (32, 4)
            else:
                bits, lanes = 32, 4
            value = (self.xmm[f"xmm{reg}"] >> (bits * (lane & (lanes - 1)))) & (
                (1 << bits) - 1)
            if rm[0] == "reg":
                self._write_reg(rm[1], value, 64 if bits == 64 else 32)
            else:
                self.memory.write(self._operand_address(rm), value.to_bytes(bits // 8, "little"))
            return
        if opcode in (0x20, 0x22):
            # PINSRB/PINSRD-Q insert the low byte, dword or qword of the source.
            _, reg, rm = self._modrm(rex)
            lane = self._fetch(1)
            if opcode == 0x20:
                bits, lanes = 8, 16
            else:
                bits, lanes = (64, 2) if rex & 8 else (32, 4)
            value = self._read_operand(rm, bits)
            shift = bits * (lane & (lanes - 1))
            mask = ((1 << bits) - 1) << shift
            self.xmm[f"xmm{reg}"] = (self.xmm[f"xmm{reg}"] & ~mask) | (value << shift)
            return
        if opcode == 0x0F:
            # PALIGNR concatenates destination:source and shifts right by bytes.
            _, reg, rm = self._modrm(rex)
            immediate = self._fetch(1)
            source = self._read_xmm_operand(rm, aligned=False)
            self.xmm[f"xmm{reg}"] = self._xmm_alignr(
                self.xmm[f"xmm{reg}"], source, immediate)
            return
        if opcode in (0x08, 0x09, 0x0A, 0x0B):
            # ROUNDPS/PD/SS/SD round each lane to an integer value.
            _, reg, rm = self._modrm(rex)
            immediate = self._fetch(1)
            width = 32 if opcode in (0x08, 0x0A) else 64
            scalar = opcode in (0x0A, 0x0B)
            mode = immediate & 3
            if immediate & 8:
                mode = 0
            if scalar:
                source = self._read_sized_xmm_source(rm, width // 8,
                                                     aligned=False)
            else:
                source = self._read_xmm_operand(rm, aligned=False)
            result = 0
            lane_count = 1 if scalar else 128 // width
            for lane in range(lane_count):
                shift = lane * width
                bits = (source >> shift) & ((1 << width) - 1)
                rounded = self._round_fp_bits(bits, width, mode)
                result |= rounded << shift
            if scalar:
                self.xmm[f"xmm{reg}"] = self._merge_lane(
                    self.xmm[f"xmm{reg}"], result, width)
            else:
                self.xmm[f"xmm{reg}"] = result
            return
        if opcode in (0x0C, 0x0D, 0x0E):
            # BLENDPS/BLENDPD/PBLENDW select lanes with an immediate mask.
            _, reg, rm = self._modrm(rex)
            immediate = self._fetch(1)
            bits = {0x0C: 32, 0x0D: 64, 0x0E: 16}[opcode]
            source = self._read_xmm_operand(rm, aligned=False)
            self.xmm[f"xmm{reg}"] = self._xmm_blend(
                self.xmm[f"xmm{reg}"], source, immediate, bits)
            return
        raise UnsupportedInstruction(
            f"unsupported opcode 66 0f 3a {opcode:02x} at {start:#x}")

    @staticmethod
    def _round_fp_bits(bits: int, width: int, mode: int) -> int:
        if CPU._fp_is_nan(bits, width) or math.isinf(CPU._fp_from_bits(bits, width)):
            return bits
        value = CPU._fp_from_bits(bits, width)
        if mode == 1:
            rounded = math.floor(value)
        elif mode == 2:
            rounded = math.ceil(value)
        elif mode == 3:
            rounded = math.trunc(value)
        else:
            rounded = round(value)
        result = float(rounded)
        if result == 0.0:
            result = math.copysign(0.0, value)
        return CPU._fp_to_bits(result, width)

    def _fp_compare(self, operand: tuple[str, int], reg: int, width: int) -> None:
        """Apply COMISS/UCOMISS or COMISD/UCOMISD flag semantics."""
        source = self._fp_source(operand, width)
        destination = self.xmm[f"xmm{reg}"] & ((1 << width) - 1)
        if self._fp_is_nan(destination, width) or self._fp_is_nan(source, width):
            self.flags["zf"] = self.flags["pf"] = self.flags["cf"] = True
        else:
            left = self._fp_from_bits(destination, width)
            right = self._fp_from_bits(source, width)
            self.flags["zf"] = left == right
            self.flags["pf"] = False
            self.flags["cf"] = left < right
        self.flags["sf"] = self.flags["of"] = False

    @staticmethod
    def _merge_lane(current: int, value: int, bits: int, high: bool = False) -> int:
        """Replace one 32- or 64-bit lane of a register, preserving the rest."""
        mask = (1 << bits) - 1
        shift = 64 if high else 0
        return (current & ~(mask << shift)) | ((value & mask) << shift)

    def _scalar_move(self, second: int, reg: int, rm: tuple[str, int], bits: int) -> None:
        """Apply MOVSS/MOVSD bitwise, without interpreting floating point."""
        mask = (1 << bits) - 1
        if second == 0x10:
            if rm[0] == "reg":
                self.xmm[f"xmm{reg}"] = self._merge_lane(
                    self.xmm[f"xmm{reg}"], self.xmm[f"xmm{rm[1]}"], bits)
            else:
                address = self._operand_address(rm)
                value = int.from_bytes(self.memory.read(address, bits // 8), "little")
                self.xmm[f"xmm{reg}"] = value
            return
        value = self.xmm[f"xmm{reg}"] & mask
        if rm[0] == "reg":
            self.xmm[f"xmm{rm[1]}"] = self._merge_lane(
                self.xmm[f"xmm{rm[1]}"], value, bits)
        else:
            self.memory.write(self._operand_address(rm), value.to_bytes(bits // 8, "little"))

    @staticmethod
    def _xmm_lane_shift(value: int, bits: int, count: int, kind: str) -> int:
        """Shift each lane independently, saturating the count at the width."""
        mask = (1 << bits) - 1
        count = min(count, bits)
        result = 0
        for shift in range(0, 128, bits):
            lane = (value >> shift) & mask
            if kind == "right":
                lane >>= count
            elif kind == "arith":
                signed = lane - (1 << bits) if lane & (1 << (bits - 1)) else lane
                lane = (signed >> count) & mask
            else:
                lane = (lane << count) & mask
            result |= lane << shift
        return result

    def _vex_immediate_shift(self, dest: int, src: int, width: int,
                             lane_bits: int, kind: str, count: int) -> None:
        self._vex_lane_shift(dest, src, width, lane_bits, kind,
                             count * 8 if lane_bits == 128 else count)

    def _vex_count_shift(self, dest: int, src: int, operand, width: int,
                         lane_bits: int, kind: str) -> None:
        # Even with a YMM data source, load exactly m128/XMM for the count.
        # Both inputs must be captured before a potentially aliased write.
        count = self._read_vex_operand(operand, 128, aligned=False) & ((1 << 64)-1)
        self._vex_lane_shift(dest, src, width, lane_bits, kind, count)

    def _vex_lane_shift(self, dest: int, src: int, width: int,
                        lane_bits: int, kind: str, count: int) -> None:
        source = self._read_vector(src, width)
        result = self._lane128_binary(
            lambda _dest, value: self._xmm_lane_shift(value, lane_bits, count, kind),
            source, source, width)
        self._write_vector(dest, result, width)

    def _vex_variable_shift(self, dest: int, src: int, operand, width: int,
                            lane_bits: int, kind: str) -> None:
        # Unlike a uniform count, every full-width element is a separate
        # unsigned count, including elements in the upper 128-bit half.
        source = self._read_vector(src, width)
        counts = self._read_vex_operand(operand, width, aligned=False)
        mask = (1 << lane_bits) - 1
        sign = 1 << (lane_bits - 1)
        result = 0
        for offset in range(0, width, lane_bits):
            value = (source >> offset) & mask
            count = min((counts >> offset) & mask, lane_bits)
            if kind == "right":
                value >>= count
            elif kind == "arith":
                signed = value - (1 << lane_bits) if value & sign else value
                value = (signed >> count) & mask
            else:
                value = (value << count) & mask
            result |= value << offset
        self._write_vector(dest, result, width)

    @staticmethod
    def _xmm_pack(target: int, source: int, source_bits: int, signed: bool) -> int:
        """Pack word/dword lanes into bytes/words with saturation."""
        target_bits = source_bits // 2
        lanes = 128 // source_bits
        source_mask = (1 << source_bits) - 1
        sign = 1 << (source_bits - 1)
        if signed:
            low, high = -(1 << (target_bits - 1)), (1 << (target_bits - 1)) - 1
        else:
            low, high = 0, (1 << target_bits) - 1
        result = 0
        for group, base in ((target, 0), (source, 64)):
            for lane in range(lanes):
                value = (group >> (lane * source_bits)) & source_mask
                if value & sign:
                    value -= 1 << source_bits
                value = max(low, min(high, value))
                shift = base + lane * target_bits
                result |= (value & ((1 << target_bits) - 1)) << shift
        return result

    @staticmethod
    def _xmm_unpack(target: int, source: int, bits: int, high: bool) -> int:
        """Interleave the low or high halves of two 128-bit values."""
        lanes = 128 // bits
        half = lanes // 2
        mask = (1 << bits) - 1
        result = 0
        for lane in range(lanes):
            index = (half + lane // 2) if high else (lane // 2)
            group = target if lane % 2 == 0 else source
            element = (group >> (index * bits)) & mask
            result |= element << (lane * bits)
        return result

    @staticmethod
    def _xmm_multiply_words(target: int, source: int, high: bool, signed: bool,
                            total_bits: int = 128) -> int:
        """Multiply 16-bit lanes, keeping the low or high half of each product."""
        mask = 0xffff
        result = 0
        for lane in range(total_bits // 16):
            left = (target >> (16 * lane)) & mask
            right = (source >> (16 * lane)) & mask
            if signed:
                left = left - 0x10000 if left & 0x8000 else left
                right = right - 0x10000 if right & 0x8000 else right
            product = left * right
            value = ((product >> 16) if high else product) & mask
            result |= value << (16 * lane)
        return result

    @staticmethod
    def _xmm_sign_mask(value: int, lanes: int, bits: int) -> int:
        """Collect the sign bit of each lane into a low-order integer mask."""
        mask = 0
        for lane in range(lanes):
            if value & (1 << (bits - 1 + lane * bits)):
                mask |= 1 << lane
        return mask

    @staticmethod
    def _xmm_shuffle_words(value: int, immediate: int, high: bool) -> int:
        base = 64 if high else 0
        result = value
        for lane in range(4):
            index = (immediate >> (2 * lane)) & 3
            element = (value >> (base + 16 * index)) & 0xFFFF
            shift = base + 16 * lane
            result = (result & ~(0xFFFF << shift)) | (element << shift)
        return result

    @staticmethod
    def _xmm_lane_minmax(target: int, source: int, bits: int,
                          signed: bool, maximum: bool,
                          total_bits: int = 128) -> int:
        mask = (1 << bits) - 1
        sign = 1 << (bits - 1)
        result = 0
        for shift in range(0, total_bits, bits):
            left = (target >> shift) & mask
            right = (source >> shift) & mask
            if signed:
                left = left - (1 << bits) if left & sign else left
                right = right - (1 << bits) if right & sign else right
            chosen = max(left, right) if maximum else min(left, right)
            result |= (chosen & mask) << shift
        return result

    @staticmethod
    def _xmm_average(target: int, source: int, bits: int) -> int:
        mask = (1 << bits) - 1
        result = 0
        for shift in range(0, 128, bits):
            left = (target >> shift) & mask
            right = (source >> shift) & mask
            result |= (((left + right + 1) >> 1) & mask) << shift
        return result

    @staticmethod
    def _xmm_sad_bytes(target: int, source: int) -> int:
        """Sum absolute byte differences into words 0 and 4."""
        result = 0
        for half in range(2):
            total = 0
            for lane in range(8):
                shift = half * 64 + lane * 8
                left = (target >> shift) & 0xFF
                right = (source >> shift) & 0xFF
                total += abs(left - right)
            result |= total << (half * 64)
        return result

    @staticmethod
    def _xmm_shuffle_dwords(value: int, immediate: int) -> int:
        result = 0
        for lane in range(4):
            source_lane = (immediate >> (2 * lane)) & 3
            result |= ((value >> (32 * source_lane)) & 0xffffffff) << (32 * lane)
        return result

    @staticmethod
    def _xmm_duplicate(value: int, kind: int) -> int:
        if kind == 2:
            low = value & MASK64
            return low | (low << 64)
        return CPU._xmm_shuffle_dwords(value, 0xF5 if kind else 0xA0)

    def _ptest(self, reg: int, source: int) -> None:
        """Publish the five modeled PTEST flags without modifying either vector."""
        destination = self.xmm[f"xmm{reg}"]
        self.flags["zf"] = (destination & source) == 0
        self.flags["cf"] = (source & ~destination) == 0
        self.flags["pf"] = self.flags["sf"] = self.flags["of"] = False

    def _read_xmm_operand(self, operand: tuple[str, int], *, aligned: bool) -> int:
        if operand[0] == "reg":
            return self.xmm[f"xmm{operand[1]}"]
        address = self._xmm_address(operand, aligned)
        return int.from_bytes(self.memory.read(address, 16), "little")

    def _write_xmm_operand(self, operand: tuple[str, int], value: int, *, aligned: bool) -> None:
        if operand[0] == "reg":
            self.xmm[f"xmm{operand[1]}"] = value
        else:
            address = self._xmm_address(operand, aligned)
            self.memory.write(address, value.to_bytes(16, "little"))

    def _push(self, value: int) -> None:
        address = (self.regs["rsp"] - 8) & MASK64
        self.memory.write(address, value.to_bytes(8, "little"))
        self.regs["rsp"] = address

    def _pop(self) -> int:
        address = self.regs["rsp"]
        value = int.from_bytes(self.memory.read(address, 8), "little")
        self.regs["rsp"] = (address + 8) & MASK64
        return value

    def _read_rflags(self) -> int:
        """Compose the modeled RFLAGS value pushed by PUSHFQ.

        Only the modeled status flags, DF and the reserved bit 1 are
        represented; every other bit, including IF, reads as zero.
        """
        value = RFLAGS_RESERVED_ONE | sum(
            int(self.flags[name]) << bit for name, bit in MODELED_RFLAGS
        )
        if self.df:
            value |= 1 << 10
        return value

    def _write_rflags(self, value: int) -> None:
        """Load the modeled status flags from a POPFQ operand.

        Unmodeled bits are ignored rather than stored, so a later PUSHFQ does
        not round-trip them.
        """
        for name, bit in MODELED_RFLAGS:
            self.flags[name] = bool(value & (1 << bit))
        self.df = bool(value & (1 << 10))

    def _condition(self, code: int, start: int) -> bool:
        """Evaluate a Jcc condition using the flags modeled by this CPU."""
        cf, pf, zf, sf, of = (self.flags[name] for name in ("cf", "pf", "zf", "sf", "of"))
        return {
            0x0: of, 0x1: not of,
            0x2: cf, 0x3: not cf,
            0x4: zf, 0x5: not zf,
            0x6: cf or zf, 0x7: not cf and not zf,
            0x8: sf, 0x9: not sf,
            0xa: pf, 0xb: not pf,
            0xc: sf != of, 0xd: sf == of,
            0xe: zf or sf != of, 0xf: not zf and sf == of,
        }[code]

    def _multi_byte_nop(self, rex: int, start: int) -> None:
        # Decode the entire effective-address encoding but never access its
        # target. Multi-byte NOP uses the ModRM reg field as opcode /0.
        extension, _, _ = self._modrm(rex)
        if extension != 0:
            raise UnsupportedInstruction(f"unsupported 0f 1f /{extension} at {start:#x}")

    def step(self) -> None:
        """Execute one instruction or latch its error as terminal state."""
        self._raise_if_terminal()
        self.tsc = (self.tsc + 1) & MASK64
        try:
            self._step_impl()
        except Exception as exc:
            self._fault = exc
            raise

    def _read_vector(self, index: int, bits: int) -> int:
        value = self.xmm[f"xmm{index}"]
        if bits == 256:
            value |= self.ymm_high[index] << 128
        return value

    def _write_vector(self, index: int, value: int, bits: int) -> None:
        """Write a VEX destination, clearing the YMM upper half for VEX.128."""
        self.xmm[f"xmm{index}"] = value & ((1 << 128) - 1)
        if bits == 256:
            self.ymm_high[index] = (value >> 128) & ((1 << 128) - 1)
        else:
            self.ymm_high[index] = 0

    def _read_vex_operand(self, operand: tuple[str, int], bits: int,
                          aligned: bool) -> int:
        if operand[0] == "reg":
            return self._read_vector(operand[1], bits)
        address = self._operand_address(operand)
        if aligned and address & (bits // 8 - 1):
            raise MemoryFault(
                f"unaligned {bits}-bit vector operand at {address:#x}")
        return int.from_bytes(self.memory.read(address, bits // 8), "little")

    def _write_vex_operand(self, operand: tuple[str, int], value: int,
                           bits: int, aligned: bool) -> None:
        if operand[0] == "reg":
            self._write_vector(operand[1], value, bits)
            return
        address = self._operand_address(operand)
        if aligned and address & (bits // 8 - 1):
            raise MemoryFault(
                f"unaligned {bits}-bit vector operand at {address:#x}")
        self.memory.write(address, value.to_bytes(bits // 8, "little"))

    def _read_vex_scalar(self, operand: tuple[str, int], bits: int) -> int:
        if operand[0] == "reg":
            return self.xmm[f"xmm{operand[1]}"] & ((1 << bits) - 1)
        return int.from_bytes(
            self.memory.read(self._operand_address(operand), bits // 8), "little")

    def _vsib_addresses(self, rex: int, lanes: int,
                        index_bits: int) -> tuple[int, list[int]]:
        """Decode a VSIB operand into one address per gather lane."""
        modrm = self._fetch(1)
        mod = modrm >> 6
        reg = ((modrm >> 3) & 7) | (8 if rex & 4 else 0)
        if mod == 3 or (modrm & 7) != 4:
            raise UnsupportedInstruction(
                f"gather requires a SIB memory operand at {self.rip - 1:#x}")
        sib = self._fetch(1)
        scale = 1 << (sib >> 6)
        index_reg = ((sib >> 3) & 7) | (8 if rex & 2 else 0)
        base_bits = sib & 7
        base = 0
        if not (mod == 0 and base_bits == 5):
            base = self._read_reg(base_bits | (8 if rex & 1 else 0), 64)
        if mod == 0:
            displacement = (self._fetch(4, signed=True)
                            if base_bits == 5 else 0)
        elif mod == 1:
            displacement = self._fetch(1, signed=True)
        else:
            displacement = self._fetch(4, signed=True)
        index_value = self.xmm[f"xmm{index_reg}"]
        if lanes * index_bits > 128:
            index_value |= self.ymm_high[index_reg] << 128
        mask_bits = (1 << index_bits) - 1
        sign = 1 << (index_bits - 1)
        addresses = []
        for lane in range(lanes):
            element = (index_value >> (lane * index_bits)) & mask_bits
            if element & sign:
                element -= 1 << index_bits
            addresses.append((base + element * scale + displacement) & MASK64)
        return reg, addresses

    @staticmethod
    def _lane128_binary(function, left: int, right: int, bits: int) -> int:
        """Apply a 128-bit lane function across a 128- or 256-bit value."""
        mask = (1 << 128) - 1
        if bits == 128:
            return function(left, right) & mask
        low = function(left & mask, right & mask)
        high = function((left >> 128) & mask, (right >> 128) & mask)
        return (low & mask) | ((high & mask) << 128)

    @staticmethod
    def _xmm_lane_compare(target: int, source: int, bits: int,
                          operation: str) -> int:
        """Compare 128-bit lanes and produce all-ones masks for matches."""
        mask = (1 << bits) - 1
        sign = 1 << (bits - 1)
        result = 0
        for shift in range(0, 128, bits):
            left = (target >> shift) & mask
            right = (source >> shift) & mask
            if operation == "gt":
                left = left - (1 << bits) if left & sign else left
                right = right - (1 << bits) if right & sign else right
                matched = left > right
            elif operation == "gtu":
                matched = left > right
            else:
                matched = left == right
            result |= (mask if matched else 0) << shift
        return result

    @staticmethod
    def _xmm_lane_saturate(target: int, source: int, bits: int,
                           operation: str) -> int:
        """Saturating lane add or subtract, signed or unsigned."""
        mask = (1 << bits) - 1
        sign = 1 << (bits - 1)
        signed = operation in ("add", "sub")
        result = 0
        for shift in range(0, 128, bits):
            left = (target >> shift) & mask
            right = (source >> shift) & mask
            if operation in ("add", "sub"):
                left_value = left - (1 << bits) if left & sign else left
                right_value = right - (1 << bits) if right & sign else right
                value = (left_value + right_value if operation == "add"
                         else left_value - right_value)
                low, high = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
                value = max(low, min(high, value))
            else:
                value = (left + right if operation == "addu"
                         else left - right)
                value = max(0, min(mask, value))
            result |= (value & mask) << shift
        return result

    @staticmethod
    def _xmm_madd_words(target: int, source: int) -> int:
        """PMADDWD: multiply signed words and add pairs into dwords."""
        result = 0
        for lane in range(4):
            total = 0
            for pair in range(2):
                index = lane * 2 + pair
                left = (target >> (16 * index)) & 0xFFFF
                right = (source >> (16 * index)) & 0xFFFF
                left = left - 0x10000 if left & 0x8000 else left
                right = right - 0x10000 if right & 0x8000 else right
                total += left * right
            # The +2^31 result wraps rather than saturating.
            result |= (total & 0xFFFFFFFF) << (32 * lane)
        return result

    @staticmethod
    def _xmm_multiply_unsigned_dwords(target: int, source: int) -> int:
        """PMULUDQ: the low dword of each qword lane, multiplied into 64 bits."""
        result = 0
        for lane in range(2):
            left = (target >> (64 * lane)) & 0xFFFFFFFF
            right = (source >> (64 * lane)) & 0xFFFFFFFF
            result |= ((left * right) & ((1 << 64) - 1)) << (64 * lane)
        return result

    @staticmethod
    def _xmm_multiply_signed_dwords(target: int, source: int, total_bits: int = 128) -> int:
        """PMULDQ: multiply the signed low dword of each qword into 64 bits."""
        result = 0
        for shift in range(0, total_bits, 64):
            left = CPU._as_signed((target >> shift) & 0xFFFFFFFF, 32)
            right = CPU._as_signed((source >> shift) & 0xFFFFFFFF, 32)
            result |= ((left * right) & ((1 << 64) - 1)) << shift
        return result

    @classmethod
    def _xmm_fp_horizontal(cls, target: int, source: int, lane_bits: int,
                           subtract: bool) -> int:
        """HADDPS/HSUBPS and HADDPD/HSUBPD inside one 128-bit lane."""
        lanes = 128 // lane_bits
        half = lanes // 2
        operation = 0x5C if subtract else 0x58
        lane_mask = (1 << lane_bits) - 1
        result = 0
        for group_index, group in enumerate((target, source)):
            for lane in range(half):
                left = (group >> (2 * lane * lane_bits)) & lane_mask
                right = (group >> ((2 * lane + 1) * lane_bits)) & lane_mask
                value = cls._fp_operation(operation, left, right, lane_bits)
                result |= value << ((group_index * half + lane) * lane_bits)
        return result

    @classmethod
    def _xmm_fp_addsub(cls, target: int, source: int, lane_bits: int) -> int:
        """ADDSUBPS/ADDSUBP subtract the even lanes and add the odd ones."""
        result = 0
        lane_mask = (1 << lane_bits) - 1
        for lane in range(128 // lane_bits):
            left = (target >> (lane * lane_bits)) & lane_mask
            right = (source >> (lane * lane_bits)) & lane_mask
            operation = 0x5C if lane % 2 == 0 else 0x58
            result |= cls._fp_operation(operation, left, right,
                                        lane_bits) << (lane * lane_bits)
        return result

    @classmethod
    def _xmm_dot_product(cls, target: int, source: int,
                         immediate: int) -> int:
        """DPPS: multiply the lanes selected by imm8[7:4] and sum them."""
        products = []
        for lane in range(4):
            if (immediate >> (4 + lane)) & 1:
                left = (target >> (32 * lane)) & 0xFFFFFFFF
                right = (source >> (32 * lane)) & 0xFFFFFFFF
                products.append(cls._fp_operation(0x59, left, right, 32))
            else:
                products.append(0)
        masked = 0
        for lane in range(4):
            if (immediate >> lane) & 1:
                masked = cls._fp_operation(0x58, masked, products[lane], 32)
        total = 0
        for value in products:
            total = cls._fp_operation(0x58, total, value, 32)
        return (masked & 0xFFFFFFFF) | ((total & 0xFFFFFFFF) << 32)

    def _bmi_flags(self, kind, dest, other, rm, width):
        """Read the complete scalar operand, then publish result and defined flags."""
        mask = (1 << width) - 1
        source = self._read_operand(rm, width)
        control = self._read_reg(other, width)
        carry = False
        if kind == "andn":
            result = ~control & source
        elif kind == "bextr":
            begin, length = control & 0xFF, (control >> 8) & 0xFF
            result = (source >> begin) & ((1 << length) - 1) if begin < width else 0
        elif kind == "bzhi":
            count = control & 0xFF
            carry = count >= width
            result = source if carry else source & ((1 << count) - 1)
        elif kind == "blsr":
            result = source & (source - 1)
            carry = source == 0
        elif kind == "blsmsk":
            result = source ^ (source - 1)
            carry = source == 0
        else:  # blsi
            result = source & -source
            carry = source != 0
        result &= mask
        self._write_reg(dest, result, width)
        self.flags["cf"], self.flags["of"] = carry, False
        self.flags["zf"] = result == 0  # BLSMSK is never zero.
        # Undefined flags retain their old values in the deterministic model.
        if kind != "bextr":
            self.flags["sf"] = bool(result & (1 << (width - 1)))

    def _bmi2_neutral(self, kind, reg, vvvv, rm, width, immediate=0):
        """Execute checked scalar BMI2 operands without touching flags."""
        mask = (1 << width) - 1
        source = self._read_operand(rm, width)
        if kind == "mulx":
            product = self._read_reg(2, width) * source
            # Snapshot both operands and write low first: if the two
            # destinations alias, MULX architecturally retains the high half.
            self._write_reg(vvvv, product & mask, width)
            self._write_reg(reg, product >> width, width)
            return
        other = self._read_reg(vvvv, width)
        if kind == "rorx":
            count = immediate & (width - 1)
            result = source if not count else (source >> count) | (source << (width-count))
        elif kind in ("shlx", "sarx", "shrx"):
            count = other & (width - 1)
            if kind == "shlx":
                result = source << count
            elif kind == "sarx":
                result = self._as_signed(source, width) >> count
            else:
                result = source >> count
        else:
            # In PEXT/PDEP, vvvv is data and r/m is the selection mask.
            result = 0
            selected = 0
            for index in range(width):
                if source >> index & 1:
                    if kind == "pext":
                        result |= ((other >> index) & 1) << selected
                    else:
                        result |= ((other >> selected) & 1) << index
                    selected += 1
        self._write_reg(reg, result & mask, width)

    def _step_vex(self, prefix_byte: int, start: int) -> None:
        """Decode a VEX prefix and dispatch the supported AVX subset."""
        if prefix_byte == 0xC5:
            first = self._fetch(1)
            rex = 0 if first & 0x80 else 4
            map_id = 1
            vvvv = (~(first >> 3)) & 0xF
            bits = 256 if first & 4 else 128
            prefix = first & 3
        else:
            first = self._fetch(1)
            second = self._fetch(1)
            rex = (0 if first & 0x80 else 4) | (0 if first & 0x40 else 2) | (
                0 if first & 0x20 else 1)
            map_id = first & 0x1F
            rex |= 8 if second & 0x80 else 0
            vvvv = (~(second >> 3)) & 0xF
            bits = 256 if second & 4 else 128
            prefix = second & 3
        opcode = self._fetch(1)
        if map_id == 1 and prefix == 0 and opcode == 0x77:
            # VZEROUPPER clears the upper halves; VZEROALL clears everything.
            if bits == 256:
                for index in range(16):
                    self.xmm[f"xmm{index}"] = 0
                    self.ymm_high[index] = 0
            else:
                for index in range(16):
                    self.ymm_high[index] = 0
            return
        if map_id == 1:
            if prefix == 0 and opcode in (0x10, 0x11, 0x28, 0x29):
                # VMOVUPS/VMOVAPS in 128- or 256-bit form.
                aligned = opcode in (0x28, 0x29)
                _, reg, rm = self._modrm(rex)
                if opcode in (0x10, 0x28):
                    self._write_vector(reg, self._read_vex_operand(rm, bits, aligned), bits)
                else:
                    self._write_vex_operand(rm, self._read_vector(reg, bits),
                                            bits, aligned)
                return
            if prefix == 1 and opcode in (0x6E, 0x7E):
                # VMOVD/VMOVQ move one integer between a GPR or memory and
                # the low end of an XMM register.
                if bits != 128:
                    raise UnsupportedInstruction(
                        f"VMOVD/VMOVQ requires 128 bits at {start:#x}")
                _, reg, rm = self._modrm(rex)
                width = 64 if rex & 8 else 32
                if opcode == 0x6E:
                    self._write_vector(reg, self._read_operand(rm, width), 128)
                else:
                    value = self._read_vector(reg, 128) & ((1 << width) - 1)
                    self._write_operand(rm, value, width)
                return
            if prefix == 2 and opcode == 0x7E:
                # VMOVQ loads 64 bits and clears the rest of the register.
                if bits != 128:
                    raise UnsupportedInstruction(
                        f"VMOVQ requires 128 bits at {start:#x}")
                _, reg, rm = self._modrm(rex)
                self._write_vector(reg, self._read_vex_scalar(rm, 64), 128)
                return
            if prefix in (1, 2) and opcode in (0x6F, 0x7F):
                # VMOVDQA (66) and VMOVDQU (F3).
                aligned = prefix == 1
                _, reg, rm = self._modrm(rex)
                if opcode == 0x6F:
                    self._write_vector(reg, self._read_vex_operand(rm, bits, aligned), bits)
                else:
                    self._write_vex_operand(rm, self._read_vector(reg, bits),
                                            bits, aligned)
                return
            if prefix in (2, 3) and opcode in (0x10, 0x11):
                # VMOVSS (F3) and VMOVSD (F2); scalar forms are 128-bit only.
                if bits != 128:
                    raise UnsupportedInstruction(
                        f"unsupported 256-bit scalar VEX move at {start:#x}")
                scalar_bits = 32 if prefix == 2 else 64
                _, reg, rm = self._modrm(rex)
                if opcode == 0x10:
                    value = self._read_vex_scalar(rm, scalar_bits)
                    merged = (self.xmm[f"xmm{vvvv}"]
                              & ~((1 << scalar_bits) - 1)) | value
                    self._write_vector(reg, merged, 128)
                else:
                    value = self.xmm[f"xmm{reg}"] & ((1 << scalar_bits) - 1)
                    if rm[0] == "reg":
                        merged = (self.xmm[f"xmm{rm[1]}"]
                                  & ~((1 << scalar_bits) - 1)) | value
                        self._write_vector(rm[1], merged, 128)
                    else:
                        self.memory.write(self._operand_address(rm),
                                          value.to_bytes(scalar_bits // 8, "little"))
                return
            if prefix in (0, 1) and opcode in (0x51, 0x58, 0x59, 0x5C,
                                               0x5D, 0x5E, 0x5F):
                # Packed floating-point arithmetic in 128 or 256 bits.
                lane_bits = 32 if prefix == 0 else 64
                _, reg, rm = self._modrm(rex)
                source = self._read_vex_operand(rm, bits, aligned=False)
                left = self._read_vector(vvvv, bits)
                lane_mask = (1 << lane_bits) - 1
                result = 0
                for shift in range(0, bits, lane_bits):
                    lane = self._fp_operation(
                        opcode, (left >> shift) & lane_mask,
                        (source >> shift) & lane_mask, lane_bits)
                    result |= lane << shift
                self._write_vector(reg, result, bits)
                return
            if prefix in (2, 3) and opcode in (0x51, 0x58, 0x59, 0x5C,
                                               0x5D, 0x5E, 0x5F):
                # Scalar single/double arithmetic clears the upper bits.
                if bits != 128:
                    raise UnsupportedInstruction(
                        f"unsupported 256-bit scalar VEX op at {start:#x}")
                lane_bits = 32 if prefix == 2 else 64
                _, reg, rm = self._modrm(rex)
                left = self.xmm[f"xmm{vvvv}"] & ((1 << lane_bits) - 1)
                source = self._read_vex_scalar(rm, lane_bits)
                result = self._fp_operation(opcode, left, source, lane_bits)
                self._write_vector(reg, result, 128)
                return
            if prefix in (0, 1) and opcode in (0x54, 0x55, 0x56, 0x57):
                # Bitwise packed logical operations across the whole register.
                _, reg, rm = self._modrm(rex)
                source = self._read_vex_operand(rm, bits, aligned=False)
                left = self._read_vector(vvvv, bits)
                if opcode == 0x54:
                    result = left & source
                elif opcode == 0x55:
                    result = (~left) & source & ((1 << bits) - 1)
                elif opcode == 0x56:
                    result = left | source
                else:
                    result = left ^ source
                self._write_vector(reg, result, bits)
                return
            if prefix in (2, 3) and opcode == 0x57:
                # VXORSS/VXORSD merge the low lane with the destination.
                if bits != 128:
                    raise UnsupportedInstruction(
                        f"unsupported 256-bit scalar VEX logic at {start:#x}")
                lane_bits = 32 if prefix == 2 else 64
                _, reg, rm = self._modrm(rex)
                source = self._read_vex_scalar(rm, lane_bits)
                left = self.xmm[f"xmm{vvvv}"] & ((1 << lane_bits) - 1)
                lane_mask = (1 << lane_bits) - 1
                merged = (self.xmm[f"xmm{reg}"] & ~lane_mask) | (left ^ source)
                self._write_vector(reg, merged, 128)
                return
            if prefix == 1 and opcode in (0x64, 0x65, 0x66):
                # VPCMPGT compares signed lanes and produces all-ones masks.
                lane_bits = {0x64: 8, 0x65: 16, 0x66: 32}[opcode]
                _, reg, rm = self._modrm(rex)
                source = self._read_vex_operand(rm, bits, aligned=False)
                left = self._read_vector(vvvv, bits)
                result = self._lane128_binary(
                    lambda dest, src: self._xmm_lane_compare(
                        dest, src, lane_bits, "gt"),
                    left, source, bits)
                self._write_vector(reg, result, bits)
                return
            if prefix == 1 and opcode in (0xEC, 0xED, 0xDC, 0xDD,
                                          0xE8, 0xE9, 0xD8, 0xD9):
                # VPADDSB/W, VPADDUSB/W, VPSUBSB/W and VPSUBUSB/W saturate.
                lane_bits = 8 if opcode in (0xEC, 0xDC, 0xE8, 0xD8) else 16
                operation = {0xEC: "add", 0xED: "add", 0xDC: "addu",
                             0xDD: "addu", 0xE8: "sub", 0xE9: "sub",
                             0xD8: "subu", 0xD9: "subu"}[opcode]
                _, reg, rm = self._modrm(rex)
                source = self._read_vex_operand(rm, bits, aligned=False)
                left = self._read_vector(vvvv, bits)
                result = self._lane128_binary(
                    lambda dest, src: self._xmm_lane_saturate(
                        dest, src, lane_bits, operation),
                    left, source, bits)
                self._write_vector(reg, result, bits)
                return
            if prefix == 1 and opcode in (0xE0, 0xE3):
                # VPAVGB/PAVGW round lane averages up.
                lane_bits = 8 if opcode == 0xE0 else 16
                _, reg, rm = self._modrm(rex)
                source = self._read_vex_operand(rm, bits, aligned=False)
                left = self._read_vector(vvvv, bits)
                result = self._lane128_binary(
                    lambda dest, src: self._xmm_average(dest, src, lane_bits),
                    left, source, bits)
                self._write_vector(reg, result, bits)
                return
            if prefix == 1 and opcode in (0xF5, 0xF4):
                # VPMADDWD multiplies signed words in pairs; VPMULUDQ widens
                # the low dword of each qword lane.
                _, reg, rm = self._modrm(rex)
                source = self._read_vex_operand(rm, bits, aligned=False)
                left = self._read_vector(vvvv, bits)
                combine = (self._xmm_madd_words if opcode == 0xF5
                           else self._xmm_multiply_unsigned_dwords)
                result = self._lane128_binary(combine, left, source, bits)
                self._write_vector(reg, result, bits)
                return
            if opcode == 0x5B and prefix in (0, 1, 2):
                # VCVTDQ2PS, VCVTPS2DQ and VCVTTPS2DQ convert dword lanes.
                _, reg, rm = self._modrm(rex)
                source = self._read_vex_operand(rm, bits, aligned=False)
                result = 0
                for lane in range(bits // 32):
                    part = (source >> (32 * lane)) & 0xFFFFFFFF
                    if prefix == 0:
                        value = self._int_to_fp_bits(
                            part - (1 << 32) if part & 0x80000000 else part, 32)
                    else:
                        value = self._fp_to_int(part, 32, 32, prefix == 2)
                    result |= (value & 0xFFFFFFFF) << (32 * lane)
                self._write_vector(reg, result, bits)
                return
            if prefix in (1, 3) and opcode == 0xD0:
                # VADDSUBPD (66) and VADDSUBPS (F2 = pp 3) subtract the even
                # lanes and add the odd ones.
                lane_bits = 32 if prefix == 3 else 64
                _, reg, rm = self._modrm(rex)
                source = self._read_vex_operand(rm, bits, aligned=False)
                left = self._read_vector(vvvv, bits)
                result = self._lane128_binary(
                    lambda dest, src: self._xmm_fp_addsub(dest, src, lane_bits),
                    left, source, bits)
                self._write_vector(reg, result, bits)
                return
            if prefix in (1, 3) and opcode in (0x7C, 0x7D):
                # VHADDPD/PS and VHSUBPD/PS add or subtract pairs inside each
                # 128-bit lane; the single-precision forms carry F2 (pp 3).
                lane_bits = 32 if prefix == 3 else 64
                _, reg, rm = self._modrm(rex)
                source = self._read_vex_operand(rm, bits, aligned=False)
                left = self._read_vector(vvvv, bits)
                result = self._lane128_binary(
                    lambda dest, src: self._xmm_fp_horizontal(
                        dest, src, lane_bits, opcode == 0x7D),
                    left, source, bits)
                self._write_vector(reg, result, bits)
                return
            if prefix == 0 and opcode in (0x52, 0x53):
                # VRCPPS and VRSQRTPS are approximations on hardware; this
                # runtime computes the exact 1/x and 1/sqrt(x) and rounds once,
                # so the results are deterministic but not bit-identical.
                _, reg, rm = self._modrm(rex)
                source = self._read_vex_operand(rm, bits, aligned=False)
                result = 0
                for lane in range(bits // 32):
                    part = (source >> (32 * lane)) & 0xFFFFFFFF
                    if self._fp_is_nan(part, 32):
                        value = self._fp_quiet(part, 32)
                    else:
                        one = self._fp_to_bits(1.0, 32)
                        if opcode == 0x53:
                            value = self._fp_operation(0x5E, one, part, 32)
                        else:
                            root = self._fp_operation(0x51, one, part, 32)
                            value = self._fp_operation(0x5E, one, root, 32)
                    result |= value << (32 * lane)
                self._write_vector(reg, result, bits)
                return
            if prefix in (0, 1) and opcode == 0x5A:
                # VCVTPS2PD widens single lanes to doubles; VCVTPD2PS narrows.
                _, reg, rm = self._modrm(rex)
                if prefix == 0:
                    source_bits = bits // 2
                    source = self._read_vex_operand(rm, source_bits,
                                                   aligned=False)
                    result = 0
                    for lane in range(bits // 64):
                        part = (source >> (32 * lane)) & 0xFFFFFFFF
                        value = self._fp_precision_bits(part, 32, 64)
                        result |= value << (64 * lane)
                    self._write_vector(reg, result, bits)
                    return
                source = self._read_vex_operand(rm, bits, aligned=False)
                result = 0
                for lane in range(bits // 64):
                    part = (source >> (64 * lane)) & ((1 << 64) - 1)
                    value = self._fp_precision_bits(part, 64, 32)
                    result |= value << (32 * lane)
                self._write_vector(reg, result, bits // 2)
                return
            if opcode == 0xE6 and prefix in (1, 2, 3):
                # VCVTDQ2PD (F3) widens dwords to doubles; VCVTPD2DQ (F2) and
                # VCVTTPD2DQ (66) narrow doubles to dwords, rounding or
                # truncating.
                _, reg, rm = self._modrm(rex)
                if prefix == 2:
                    source = self._read_vex_operand(rm, bits // 2,
                                                   aligned=False)
                    result = 0
                    for lane in range(bits // 64):
                        part = (source >> (32 * lane)) & 0xFFFFFFFF
                        value = self._int_to_fp_bits(
                            part - (1 << 32) if part & 0x80000000 else part, 64)
                        result |= value << (64 * lane)
                    self._write_vector(reg, result, bits)
                    return
                source = self._read_vex_operand(rm, bits, aligned=False)
                result = 0
                for lane in range(bits // 64):
                    part = (source >> (64 * lane)) & ((1 << 64) - 1)
                    value = self._fp_to_int(part, 64, 32, prefix == 1)
                    result |= (value & 0xFFFFFFFF) << (32 * lane)
                self._write_vector(reg, result, bits // 2)
                return
            if prefix in (0, 1) and opcode in (0x2E, 0x2F):
                if bits != 128:
                    raise UnsupportedInstruction(
                        f"unsupported 256-bit scalar compare at {start:#x}")
                _, reg, rm = self._modrm(rex)
                self._fp_compare(rm, reg, 32 if prefix == 0 else 64)
                return
            if prefix in (0, 1) and opcode == 0xC2:
                # VCMPPS/VCMPPD produce lane masks from an imm8 predicate.
                lane_bits = 32 if prefix == 0 else 64
                _, reg, rm = self._modrm(rex)
                immediate = self._fetch(1)
                source = self._read_vex_operand(rm, bits, aligned=False)
                left = self._read_vector(vvvv, bits)
                lane_mask = (1 << lane_bits) - 1
                result = 0
                for shift in range(0, bits, lane_bits):
                    matched = self._fp_predicate(
                        immediate & 7, (left >> shift) & lane_mask,
                        (source >> shift) & lane_mask, lane_bits)
                    result |= (lane_mask if matched else 0) << shift
                self._write_vector(reg, result, bits)
                return
            if prefix in (2, 3) and opcode == 0x2A and bits == 128:
                # VCVTSI2SS/SD merges the converted low lane with vvvv.
                lane_bits = 32 if prefix == 2 else 64
                _, reg, rm = self._modrm(rex)
                source_width = 64 if rex & 8 else 32
                value = self._as_signed(self._read_operand(rm, source_width),
                                        source_width)
                converted = self._int_to_fp_bits(value, lane_bits)
                merged = (self.xmm[f"xmm{vvvv}"]
                          & ~((1 << lane_bits) - 1)) | converted
                self._write_vector(reg, merged, 128)
                return
            if prefix in (2, 3) and opcode in (0x2C, 0x2D) and bits == 128:
                # VCVT[T]SS2SI/SD2SI produce a general-purpose integer.
                lane_bits = 32 if prefix == 2 else 64
                dest_width = 64 if rex & 8 else 32
                _, reg, rm = self._modrm(rex)
                source = self._read_vex_scalar(rm, lane_bits)
                result = self._fp_to_int(source, lane_bits, dest_width,
                                         opcode == 0x2C)
                self._write_reg(reg, result, dest_width)
                return
            lane_ops = {0xFC: (8, "add"), 0xFD: (16, "add"),
                        0xFE: (32, "add"), 0xD4: (64, "add"),
                        0xF8: (8, "sub"), 0xF9: (16, "sub"),
                        0xFA: (32, "sub"), 0xFB: (64, "sub"),
                        0x74: (8, "eq"), 0x75: (16, "eq"),
                        0x76: (32, "eq"), 0xDB: (128, "and"),
                        0xDF: (128, "andn"), 0xEB: (128, "or"),
                        0xEF: (128, "xor")}
            if prefix == 1 and opcode in lane_ops:
                lane_bits, operation = lane_ops[opcode]
                _, reg, rm = self._modrm(rex)
                source = self._read_vex_operand(rm, bits, aligned=False)
                left = self._read_vector(vvvv, bits)
                result = self._xmm_lane_combine(left, source, lane_bits,
                                                operation, total_bits=bits)
                self._write_vector(reg, result, bits)
                return
            minmax_ops = {0xDA: (8, False, False), 0xDE: (8, False, True),
                          0xEA: (16, True, False), 0xEE: (16, True, True)}
            if prefix == 1 and opcode in minmax_ops:
                lane_bits, signed, maximum = minmax_ops[opcode]
                _, reg, rm = self._modrm(rex)
                source = self._read_vex_operand(rm, bits, aligned=False)
                left = self._read_vector(vvvv, bits)
                result = self._xmm_lane_minmax(left, source, lane_bits, signed,
                                               maximum, total_bits=bits)
                self._write_vector(reg, result, bits)
                return
            if prefix == 1 and opcode in (0xD5, 0xE4, 0xE5):
                _, reg, rm = self._modrm(rex)
                source = self._read_vex_operand(rm, bits, aligned=False)
                left = self._read_vector(vvvv, bits)
                result = self._xmm_multiply_words(
                    left, source, high=opcode != 0xD5,
                    signed=opcode != 0xE4, total_bits=bits)
                self._write_vector(reg, result, bits)
                return
            if prefix in (1, 2, 3) and opcode == 0x70:
                # VPSHUFD permutes dwords; VPSHUFHW/LW permute only the
                # selected half of each 128-bit lane. Encoded vvvv is reserved.
                if vvvv != 0:
                    raise UnsupportedInstruction(
                        f"VPSHUF requires encoded VEX.vvvv=1111 at {start:#x}")
                _, reg, rm = self._modrm(rex)
                immediate = self._fetch(1)
                source = self._read_vex_operand(rm, bits, aligned=False)
                if prefix == 1:
                    shuffle = lambda dest, src: self._xmm_shuffle_dwords(src, immediate)
                else:
                    shuffle = lambda dest, src: self._xmm_shuffle_words(
                        src, immediate, high=prefix == 2)
                result = self._lane128_binary(shuffle, source, source, bits)
                self._write_vector(reg, result, bits)
                return
            if prefix in (0, 1) and opcode == 0xC6:
                # VSHUFPS/VSHUFPD select lanes within each 128-bit lane.
                _, reg, rm = self._modrm(rex)
                immediate = self._fetch(1)
                source = self._read_vex_operand(rm, bits, aligned=False)
                left = self._read_vector(vvvv, bits)
                if prefix == 0:
                    result = self._lane128_binary(
                        lambda dest, src: self._shuffle_ps(dest, src, immediate),
                        left, source, bits)
                else:
                    result = self._shuffle_pd(left, source, immediate)
                    if bits == 256:
                        result |= self._shuffle_pd(left >> 128, source >> 128,
                                                   immediate >> 2) << 128
                self._write_vector(reg, result, bits)
                return
            unpack_ops = {0x60: (8, False), 0x61: (16, False),
                          0x62: (32, False), 0x68: (8, True),
                          0x69: (16, True), 0x6A: (32, True),
                          0x6C: (64, False), 0x6D: (64, True)}
            if prefix == 1 and opcode in unpack_ops:
                lane_bits, high = unpack_ops[opcode]
                _, reg, rm = self._modrm(rex)
                source = self._read_vex_operand(rm, bits, aligned=False)
                left = self._read_vector(vvvv, bits)
                result = self._lane128_binary(
                    lambda dest, src: self._xmm_unpack(dest, src, lane_bits, high),
                    left, source, bits)
                self._write_vector(reg, result, bits)
                return
            pack_ops = {0x63: (16, True), 0x67: (16, False),
                        0x6B: (32, True)}
            if prefix == 1 and opcode in pack_ops:
                source_bits, signed = pack_ops[opcode]
                _, reg, rm = self._modrm(rex)
                source = self._read_vex_operand(rm, bits, aligned=False)
                left = self._read_vector(vvvv, bits)
                result = self._lane128_binary(
                    lambda dest, src: self._xmm_pack(dest, src, source_bits, signed),
                    left, source, bits)
                self._write_vector(reg, result, bits)
                return
            if prefix == 1 and opcode in PACKED_COUNT_SHIFTS:
                _, reg, rm = self._modrm(rex)
                self._vex_count_shift(reg, vvvv, rm, bits, *PACKED_COUNT_SHIFTS[opcode])
                return
            if prefix == 1 and opcode in (0x71, 0x72, 0x73):
                # ModRM.reg is the opcode extension; VEX.vvvv names
                # the destination and ModRM.r/m must name a register.
                # Memory forms and arithmetic qword right shift require
                # other encodings (not VEX 0F 71..73).
                extension, _, rm = self._modrm(rex)
                shift = VEX_IMMEDIATE_SHIFTS.get((opcode, extension))
                if shift is None or rm[0] != "reg":
                    raise UnsupportedInstruction(
                        f"unsupported VEX shift {opcode:02x} /{extension} at {start:#x}")
                immediate = self._fetch(1)
                self._vex_immediate_shift(vvvv, rm[1], bits, *shift, immediate)
                return
            if prefix in (2, 3) and opcode == 0x5A and bits == 128:
                # VCVTSS2SD/VCVTSD2SS merge with the vvvv upper bits.
                source_bits = 32 if prefix == 2 else 64
                target_bits = 64 if prefix == 2 else 32
                _, reg, rm = self._modrm(rex)
                source = self._read_vex_scalar(rm, source_bits)
                converted = self._fp_precision_bits(source, source_bits,
                                                    target_bits)
                merged = (self.xmm[f"xmm{vvvv}"]
                          & ~((1 << target_bits) - 1)) | converted
                self._write_vector(reg, merged, 128)
                return
        if map_id == 2 and prefix == 0 and (opcode in BMI_FLAG_FORMS or opcode == 0xF3):
            if bits != 128:
                raise UnsupportedInstruction(f"BMI instruction requires VEX.L=0 at {start:#x}")
            width = 64 if rex & 8 else 32
            extension, reg, rm = self._modrm(rex)
            if opcode == 0xF3:
                kind = BMI_FLAG_GROUP.get(extension)
                if kind is None:
                    raise UnsupportedInstruction(
                        f"unsupported BLS extension /{extension} at {start:#x}")
                reg = vvvv
            else:
                kind = BMI_FLAG_FORMS[opcode]
            self._bmi_flags(kind, reg, vvvv, rm, width)
            return
        bmi2 = BMI2_NEUTRAL_FORMS.get((map_id, prefix, opcode))
        if bmi2 is not None:
            if bits != 128 or (bmi2 == "rorx" and vvvv != 0):
                raise UnsupportedInstruction(f"reserved BMI2 encoding at {start:#x}")
            width = 64 if rex & 8 else 32
            _, reg, rm = self._modrm(rex)
            immediate = self._fetch(1) if bmi2 == "rorx" else 0
            self._bmi2_neutral(bmi2, reg, vvvv, rm, width, immediate)
            return
        if map_id == 2 and opcode in (0xF5, 0xF6) and prefix in (1, 2, 3):
            raise UnsupportedInstruction(f"reserved BMI2 prefix at {start:#x}")
        if map_id == 2 and prefix == 1:
            if opcode == 0x13:
                # VCVTPH2PS consumes m64/m128 or the low XMM lanes.
                if vvvv != 0 or rex & 8:
                    raise UnsupportedInstruction(f"reserved VCVTPH2PS encoding at {start:#x}")
                _, reg, rm = self._modrm(rex)
                self._vex_half_to_single(reg, rm, bits)
                return
            if opcode == 0x00:
                # VPSHUFB shuffles bytes within each 128-bit lane.
                _, reg, rm = self._modrm(rex)
                source = self._read_vex_operand(rm, bits, aligned=False)
                left = self._read_vector(vvvv, bits)
                result = self._lane128_binary(self._xmm_pshufb, left, source, bits)
                self._write_vector(reg, result, bits)
                return
            if opcode in (0x01, 0x02, 0x03, 0x05, 0x06, 0x07):
                # VPHADD/VPHSUB halve each 128-bit lane horizontally.
                _, reg, rm = self._modrm(rex)
                source = self._read_vex_operand(rm, bits, aligned=False)
                left = self._read_vector(vvvv, bits)
                lane_bits = 16 if opcode in (0x01, 0x03, 0x05, 0x07) else 32
                subtract = opcode >= 0x05
                saturate = opcode in (0x03, 0x07)
                result = self._lane128_binary(
                    lambda dest, src: self._xmm_horizontal(
                        dest, src, lane_bits, subtract=subtract,
                        saturate=saturate),
                    left, source, bits)
                self._write_vector(reg, result, bits)
                return
            if opcode in (0x04, 0x0B):
                # Both packed products operate within each 128-bit lane.
                _, reg, rm = self._modrm(rex)
                source = self._read_vex_operand(rm, bits, aligned=False)
                left = self._read_vector(vvvv, bits)
                operation = (self._xmm_pmaddubsw if opcode == 0x04
                             else self._xmm_pmulhrsw)
                result = self._lane128_binary(operation, left, source, bits)
                self._write_vector(reg, result, bits)
                return
            if opcode in (0x08, 0x09, 0x0A):
                # VPSIGNB/W/D apply the source lane sign to each lane.
                lane_bits = {0x08: 8, 0x09: 16, 0x0A: 32}[opcode]
                _, reg, rm = self._modrm(rex)
                source = self._read_vex_operand(rm, bits, aligned=False)
                left = self._read_vector(vvvv, bits)
                result = self._lane128_binary(
                    lambda dest, src: self._xmm_psign(dest, src, lane_bits),
                    left, source, bits)
                self._write_vector(reg, result, bits)
                return
            if opcode in (0x0E, 0x0F, 0x17):
                # VPTEST examines every bit; VTESTPS/PD only examine signs.
                # Neither source is written, even in the 128-bit forms.
                if vvvv != 0 or (opcode != 0x17 and rex & 8):
                    raise UnsupportedInstruction(f"reserved vector test encoding at {start:#x}")
                _, reg, rm = self._modrm(rex)
                source = self._read_vex_operand(rm, bits, aligned=False)
                destination = self._read_vector(reg, bits)
                if opcode != 0x17:
                    lane_bits = 32 if opcode == 0x0E else 64
                    source &= sum(1 << (i + lane_bits - 1)
                                  for i in range(0, bits, lane_bits))
                self.flags["zf"] = (destination & source) == 0
                self.flags["cf"] = (source & ~destination) == 0
                self.flags["pf"] = self.flags["sf"] = self.flags["of"] = False
                return
            if opcode in (0x1C, 0x1D, 0x1E):
                # Encoded VEX.vvvv must be all ones for this unary input.
                if vvvv != 0:
                    raise UnsupportedInstruction(f"reserved VPABS VEX.vvvv at {start:#x}")
                lane_bits = {0x1C: 8, 0x1D: 16, 0x1E: 32}[opcode]
                _, reg, rm = self._modrm(rex)
                source = self._read_vex_operand(rm, bits, aligned=False)
                self._write_vector(reg, self._packed_abs(source, lane_bits, bits), bits)
                return
            if opcode == 0x41:
                if bits != 128 or vvvv != 0:
                    raise UnsupportedInstruction(f"reserved VPHMINPOSUW encoding at {start:#x}")
                _, reg, rm = self._modrm(rex)
                source = self._read_vex_operand(rm, 128, aligned=False)
                self._write_vector(reg, self._xmm_minposuw(source), 128)
                return
            if opcode in PACKED_WIDEN_SIZES:
                if vvvv != 0:
                    raise UnsupportedInstruction(f"reserved VPMOVSX/ZX VEX.vvvv at {start:#x}")
                source_bits, target_bits = PACKED_WIDEN_SIZES[opcode]
                size = (bits // target_bits) * source_bits // 8
                _, reg, rm = self._modrm(rex)
                source = self._read_sized_xmm_source(rm, size, aligned=False)
                result = self._packed_widen(source, source_bits, target_bits, opcode < 0x30, bits)
                self._write_vector(reg, result, bits)
                return
            if opcode == 0x2A:
                if vvvv != 0:
                    raise UnsupportedInstruction(f"reserved VMOVNTDQA VEX.vvvv at {start:#x}")
                _, reg, rm = self._modrm(rex)
                if rm[0] == "reg":
                    raise UnsupportedInstruction(f"VMOVNTDQA requires memory at {start:#x}")
                self._write_vector(reg, self._read_vex_operand(rm, bits, aligned=True), bits)
                return
            if opcode == 0x28:
                # VPMULDQ multiplies signed dwords 0, 2, 4 and 6.
                _, reg, rm = self._modrm(rex)
                source = self._read_vex_operand(rm, bits, aligned=False)
                left = self._read_vector(vvvv, bits)
                result = self._xmm_multiply_signed_dwords(left, source, bits)
                self._write_vector(reg, result, bits)
                return
            if opcode == 0x29:
                # VPCMPEQQ produces qword equality masks.
                _, reg, rm = self._modrm(rex)
                source = self._read_vex_operand(rm, bits, aligned=False)
                left = self._read_vector(vvvv, bits)
                result = self._xmm_lane_combine(left, source, 64, "eq", bits)
                self._write_vector(reg, result, bits)
                return
            if opcode == 0x2B:
                # VPACKUSDW saturates per 128-bit lane.
                _, reg, rm = self._modrm(rex)
                source = self._read_vex_operand(rm, bits, aligned=False)
                left = self._read_vector(vvvv, bits)
                result = self._lane128_binary(
                    lambda dest, src: self._xmm_pack(dest, src, 32, False),
                    left, source, bits)
                self._write_vector(reg, result, bits)
                return
            if opcode == 0x37:
                # VPCMPGTQ compares signed qword lanes.
                _, reg, rm = self._modrm(rex)
                source = self._read_vex_operand(rm, bits, aligned=False)
                left = self._read_vector(vvvv, bits)
                result = self._xmm_lane_combine(left, source, 64, "gt", bits)
                self._write_vector(reg, result, bits)
                return
            if 0x38 <= opcode <= 0x3F:
                bits_lane, signed = {0x38: (8, True), 0x39: (32, True),
                                     0x3A: (16, False), 0x3B: (32, False),
                                     0x3C: (8, True), 0x3D: (32, True),
                                     0x3E: (16, False), 0x3F: (32, False)}[opcode]
                _, reg, rm = self._modrm(rex)
                source = self._read_vex_operand(rm, bits, aligned=False)
                left = self._read_vector(vvvv, bits)
                result = self._xmm_lane_minmax(
                    left, source, bits_lane, signed, maximum=opcode >= 0x3C,
                    total_bits=bits)
                self._write_vector(reg, result, bits)
                return
            if opcode == 0x40:
                # VPMULLD multiplies dword lanes, keeping the low halves.
                _, reg, rm = self._modrm(rex)
                source = self._read_vex_operand(rm, bits, aligned=False)
                left = self._read_vector(vvvv, bits)
                result = self._xmm_lane_combine(left, source, 32, "mul",
                                                total_bits=bits)
                self._write_vector(reg, result, bits)
                return
            if opcode in (0x18, 0x19, 0x1A):
                # VBROADCASTSS/SD/F128 replicate one scalar or 128-bit value.
                _, reg, rm = self._modrm(rex)
                if opcode == 0x18:
                    value = self._read_vex_scalar(rm, 32)
                    lane_bits = 32
                elif opcode == 0x19:
                    if bits != 256:
                        raise UnsupportedInstruction(
                            f"VBROADCASTSD requires 256 bits at {start:#x}")
                    value = self._read_vex_scalar(rm, 64)
                    lane_bits = 64
                else:
                    if bits != 256 or rm[0] == "reg":
                        raise UnsupportedInstruction(
                            f"VBROADCASTF128 requires memory at {start:#x}")
                    value = int.from_bytes(
                        self.memory.read(self._operand_address(rm), 16), "little")
                    lane_bits = 128
                result = 0
                for shift in range(0, bits, lane_bits):
                    result |= value << shift
                self._write_vector(reg, result, bits)
                return
        if map_id == 2 and prefix == 1:
            if opcode in (0x78, 0x79, 0x58, 0x59):
                # VPBROADCASTB/W/D/Q replicate one scalar lane.
                lane_bits = {0x78: 8, 0x79: 16, 0x58: 32, 0x59: 64}[opcode]
                _, reg, rm = self._modrm(rex)
                value = self._read_vex_scalar(rm, lane_bits)
                result = 0
                for shift in range(0, bits, lane_bits):
                    result |= value << shift
                self._write_vector(reg, result, bits)
                return
            if opcode in (0x36, 0x16):
                # VPERMD/VPERMPS permute 256-bit lanes by vector indices.
                if bits != 256:
                    raise UnsupportedInstruction(
                        f"VPERMD/VPERMPS requires 256 bits at {start:#x}")
                _, reg, rm = self._modrm(rex)
                source = self._read_vex_operand(rm, 256, aligned=False)
                mask = self._read_vector(vvvv, 256)
                result = 0
                for lane in range(8):
                    index = (mask >> (32 * lane)) & 7
                    result |= ((source >> (32 * index)) & 0xFFFFFFFF) << (32 * lane)
                self._write_vector(reg, result, 256)
                return
            if opcode in (0x45, 0x46, 0x47):
                shift = VEX_VARIABLE_SHIFTS.get((opcode, bool(rex & 8)))
                if shift is None:
                    raise UnsupportedInstruction(
                        f"reserved VEX variable shift at {start:#x}")
                _, reg, rm = self._modrm(rex)
                self._vex_variable_shift(reg, vvvv, rm, bits, *shift)
                return
            if prefix == 1 and (0x96 <= opcode <= 0x9F or 0xA6 <= opcode <= 0xAF
                                or 0xB6 <= opcode <= 0xBF):
                # FMA3 groups 132, 213 and 231. The 6/7 opcodes alternate
                # subtract/add (or add/subtract) between adjacent lanes; the
                # remaining odd opcodes are scalar.
                base = 0x96 if opcode <= 0x9F else (0xA6 if opcode <= 0xAF else 0xB6)
                offset = opcode - base
                order = (opcode - 0x96) // 0x10
                alternate = offset in (0, 1)
                if alternate:
                    kind = 0
                    scalar = False
                else:
                    kind = (offset - 2) >> 1
                    scalar = (offset - 2) & 1
                lane_bits = 64 if rex & 8 else 32
                if scalar and bits != 128:
                    raise UnsupportedInstruction(
                        f"unsupported 256-bit scalar FMA at {start:#x}")
                _, reg, rm = self._modrm(rex)
                if scalar:
                    destination = self.xmm[f"xmm{reg}"] & ((1 << lane_bits) - 1)
                    source = self._read_vex_scalar(rm, lane_bits)
                    third = self.xmm[f"xmm{vvvv}"] & ((1 << lane_bits) - 1)
                    if order == 0:
                        a, b, c = destination, source, third
                    elif order == 1:
                        a, b, c = third, destination, source
                    else:
                        a, b, c = third, source, destination
                    self._write_vector(reg, self._fma_bits(kind, a, b, c, lane_bits), 128)
                else:
                    destination = self._read_vector(reg, bits)
                    source = self._read_vex_operand(rm, bits, aligned=False)
                    third = self._read_vector(vvvv, bits)
                    lane_mask = (1 << lane_bits) - 1
                    result = 0
                    for lane in range(bits // lane_bits):
                        shift = lane * lane_bits
                        d = (destination >> shift) & lane_mask
                        s = (source >> shift) & lane_mask
                        t = (third >> shift) & lane_mask
                        if order == 0:
                            a, b, c = d, s, t
                        elif order == 1:
                            a, b, c = t, d, s
                        else:
                            a, b, c = t, s, d
                        lane_kind = kind
                        if alternate:
                            lane_kind = 1 if (lane & 1) == offset else 0
                        result |= self._fma_bits(lane_kind, a, b, c, lane_bits) << shift
                    self._write_vector(reg, result, bits)
                return
            if opcode in (0x90, 0x91, 0x92, 0x93):
                # AVX2 gather: index vector in a VSIB operand, mask in vvvv.
                data_bits = 64 if rex & 8 else 32
                index_bits = 64 if opcode in (0x91, 0x93) else 32
                lanes = bits // data_bits
                reg, addresses = self._vsib_addresses(rex, lanes, index_bits)
                mask = self._read_vector(vvvv, bits)
                destination = self._read_vector(reg, bits)
                lane_mask = (1 << data_bits) - 1
                high_bit = 1 << (data_bits - 1)
                for lane, address in enumerate(addresses):
                    shift = lane * data_bits
                    if not mask & (high_bit << shift):
                        continue
                    value = int.from_bytes(
                        self.memory.read(address, data_bits // 8), "little")
                    destination = (destination & ~(lane_mask << shift)) | (value << shift)
                    mask &= ~(lane_mask << shift)
                    # The mask is destroyed as lanes are loaded. When it is the
                    # same register as the destination, the write to the mask
                    # would erase the values just gathered, so only the
                    # destination is written; its masked-off lanes already
                    # hold the zero mask.
                    self._write_vector(reg, destination, bits)
                    if vvvv != reg:
                        self._write_vector(vvvv, mask, bits)
                return
            if opcode in (0x8C, 0x8E, 0x2C, 0x2D, 0x2E, 0x2F):
                # Masked moves: only lanes whose mask high bit is set access
                # memory. Loads zero masked-off lanes.
                if opcode in (0x8C, 0x8E):
                    data_bits = 64 if rex & 8 else 32
                    store = opcode == 0x8E
                else:
                    data_bits = 64 if opcode in (0x2D, 0x2F) else 32
                    store = opcode in (0x2E, 0x2F)
                _, reg, rm = self._modrm(rex)
                if rm[0] == "reg":
                    raise UnsupportedInstruction(
                        f"masked move requires memory at {start:#x}")
                address = self._operand_address(rm)
                mask = self._read_vector(vvvv, bits)
                source = self._read_vector(reg, bits)
                lane_mask = (1 << data_bits) - 1
                high_bit = 1 << (data_bits - 1)
                result = source if store else 0
                for lane in range(bits // data_bits):
                    shift = lane * data_bits
                    if not mask & (high_bit << shift):
                        continue
                    lane_address = address + lane * (data_bits // 8)
                    if store:
                        value = (source >> shift) & lane_mask
                        self.memory.write(lane_address,
                                          value.to_bytes(data_bits // 8, "little"))
                    else:
                        value = int.from_bytes(
                            self.memory.read(lane_address, data_bits // 8), "little")
                        result = (result & ~(lane_mask << shift)) | (value << shift)
                        self._write_vector(reg, result, bits)
                if not store:
                    self._write_vector(reg, result, bits)
                return
            if opcode in (0x0C, 0x0D):
                # VPERMILPS/VPERMILPD use a per-lane index vector.
                lane_bits = 32 if opcode == 0x0C else 64
                _, reg, rm = self._modrm(rex)
                mask = self._read_vex_operand(rm, bits, aligned=False)
                left = self._read_vector(vvvv, bits)

                def permil(dest, mask_lanes, lane_bits=lane_bits):
                    result = 0
                    lane_mask = (1 << lane_bits) - 1
                    for lane in range(128 // lane_bits):
                        index = (mask_lanes >> (lane * lane_bits)) & (
                            3 if lane_bits == 32 else 1)
                        result |= ((dest >> (index * lane_bits)) & lane_mask) << (
                            lane * lane_bits)
                    return result

                result = self._lane128_binary(permil, left, mask, bits)
                self._write_vector(reg, result, bits)
                return
        if map_id == 3 and prefix == 1 and opcode in (0x00, 0x01):
            # VPERMQ/VPERMPD permute the 64-bit lanes across the whole
            # register; each 2-bit field of the immediate selects a source
            # lane, and the 128-bit form only has two lanes to choose from.
            _, reg, rm = self._modrm(rex)
            immediate = self._fetch(1)
            source = self._read_vex_operand(rm, bits, aligned=False)
            lanes = bits // 64
            result = 0
            for lane in range(lanes):
                index = (immediate >> (2 * lane)) & (lanes - 1)
                result |= ((source >> (64 * index)) & ((1 << 64) - 1)) << (64 * lane)
            self._write_vector(reg, result, bits)
            return
        if map_id == 3 and prefix == 1 and 0x60 <= opcode <= 0x63:
            if bits != 128 or vvvv != 0:
                raise UnsupportedInstruction(f"reserved VPCMPxSTR encoding at {start:#x}")
            _, reg, rm = self._modrm(rex)
            immediate = self._fetch(1)
            self._packed_string_compare(opcode, reg, rm, immediate, 64 if rex & 8 else 32,
                                        vex=True)
            return
        if map_id == 3 and prefix == 1 and opcode == 0x40:
            # VDPPS computes a dot product selected by the imm8 mask.
            _, reg, rm = self._modrm(rex)
            immediate = self._fetch(1)
            source = self._read_vex_operand(rm, bits, aligned=False)
            left = self._read_vector(vvvv, bits)
            result = self._lane128_binary(
                lambda dest, src: self._xmm_dot_product(dest, src, immediate),
                left, source, bits)
            self._write_vector(reg, result, bits)
            return
        if map_id == 3 and prefix == 1:
            if opcode == 0x1D:
                # The ModRM reg field is the XMM/YMM source, r/m is the
                # narrow destination. Fetch imm8 before RIP-relative access.
                if vvvv != 0 or rex & 8:
                    raise UnsupportedInstruction(f"reserved VCVTPS2PH encoding at {start:#x}")
                _, reg, rm = self._modrm(rex)
                immediate = self._fetch(1)
                self._vex_single_to_half(reg, rm, bits, immediate)
                return
            if opcode in (0x10, 0x14, 0x15):
                # VPBLENDVB/VBLENDVPS/VBLENDVPD read their mask from is4.
                _, reg, rm = self._modrm(rex)
                is4 = self._fetch(1)
                lane_bits = {0x10: 8, 0x14: 32, 0x15: 64}[opcode]
                source = self._read_vex_operand(rm, bits, aligned=False)
                left = self._read_vector(vvvv, bits)
                mask = self._read_vector((is4 >> 4) & 0xF, bits)
                lane_mask = (1 << lane_bits) - 1
                result = left
                for lane in range(bits // lane_bits):
                    shift = lane * lane_bits
                    if mask & (1 << (lane_bits - 1 + shift)):
                        result = (result & ~(lane_mask << shift)) | (
                            ((source >> shift) & lane_mask) << shift)
                self._write_vector(reg, result, bits)
                return
            if opcode == 0x02:
                # VPBLENDD selects dword lanes with an immediate mask.
                _, reg, rm = self._modrm(rex)
                immediate = self._fetch(1)
                source = self._read_vex_operand(rm, bits, aligned=False)
                left = self._read_vector(vvvv, bits)
                self._write_vector(
                    reg, self._blend_immediate(left, source, 32, immediate,
                                               total_bits=bits), bits)
                return
            if opcode in (0x06, 0x46):
                # VPERM2F128/VPERM2I128 select from both sources, or zero
                # each destination half independently of its selector.
                if bits != 256 or rex & 8:
                    raise UnsupportedInstruction(
                        f"VPERM2 requires VEX.L=1 and W=0 at {start:#x}")
                _, reg, rm = self._modrm(rex)
                immediate = self._fetch(1)
                source = self._read_vex_operand(rm, 256, aligned=False)
                left = self._read_vector(vvvv, 256)
                lane_mask = (1 << 128) - 1
                lanes = (left & lane_mask, left >> 128,
                         source & lane_mask, source >> 128)
                low = 0 if immediate & 8 else lanes[immediate & 3]
                high = 0 if immediate & 128 else lanes[(immediate >> 4) & 3]
                self._write_vector(reg, low | (high << 128), 256)
                return
            if opcode in (0x38, 0x39):
                # VINSERTI128/VEXTRACTI128 mirror the F128 lane transfers.
                if bits != 256:
                    raise UnsupportedInstruction(
                        f"VINSERTI128/VEXTRACTI128 requires 256 bits at {start:#x}")
                _, reg, rm = self._modrm(rex)
                immediate = self._fetch(1)
                lane_mask = (1 << 128) - 1
                if opcode == 0x38:
                    source = self._read_vex_operand(rm, 128, aligned=False)
                    left = self._read_vector(vvvv, 256)
                    if immediate & 1:
                        result = (left & lane_mask) | ((source & lane_mask) << 128)
                    else:
                        result = (left & ~lane_mask) | (source & lane_mask)
                    self._write_vector(reg, result, 256)
                else:
                    source = self._read_vector(reg, 256)
                    value = (source >> (128 * (immediate & 1))) & lane_mask
                    if rm[0] == "reg":
                        self._write_vector(rm[1], value, 128)
                    else:
                        self.memory.write(self._operand_address(rm),
                                          value.to_bytes(16, "little"))
                return
            if opcode in (0x4A, 0x4B, 0x4C):
                # VBLENDVPS/VBLENDVPD/VPBLENDVB read the mask from is4.
                _, reg, rm = self._modrm(rex)
                is4 = self._fetch(1)
                mask_reg = (is4 >> 4) & 0xF
                lane_bits = {0x4A: 32, 0x4B: 64, 0x4C: 8}[opcode]
                source = self._read_vex_operand(rm, bits, aligned=False)
                left = self._read_vector(vvvv, bits)
                mask = self._read_vector(mask_reg, bits)
                result = left
                lane_mask = (1 << lane_bits) - 1
                for lane in range(bits // lane_bits):
                    if mask & (1 << (lane_bits - 1 + lane * lane_bits)):
                        shift = lane * lane_bits
                        result = (result & ~(lane_mask << shift)) | (
                            ((source >> shift) & lane_mask) << shift)
                self._write_vector(reg, result, bits)
                return
            if opcode in (0x08, 0x09, 0x0A, 0x0B):
                # VROUNDPS/PD/SS/SD round lanes; scalar forms merge vvvv.
                width = 32 if opcode in (0x08, 0x0A) else 64
                scalar = opcode in (0x0A, 0x0B)
                if scalar and bits != 128:
                    raise UnsupportedInstruction(
                        f"unsupported 256-bit VROUND at {start:#x}")
                _, reg, rm = self._modrm(rex)
                immediate = self._fetch(1)
                mode = immediate & 3
                if immediate & 8:
                    mode = 0
                if scalar:
                    source = self._read_vex_scalar(rm, width)
                    rounded = self._round_fp_bits(source, width, mode)
                    merged = (self.xmm[f"xmm{vvvv}"]
                              & ~((1 << width) - 1)) | rounded
                    self._write_vector(reg, merged, 128)
                else:
                    source = self._read_vex_operand(rm, bits, aligned=False)
                    result = 0
                    lane_mask = (1 << width) - 1
                    for shift in range(0, bits, width):
                        result |= self._round_fp_bits(
                            (source >> shift) & lane_mask, width, mode) << shift
                    self._write_vector(reg, result, bits)
                return
            if opcode in (0x14, 0x15, 0x16, 0x17):
                # VPEXTRB/W/D and VEXTRACTPS read one lane.
                _, reg, rm = self._modrm(rex)
                lane = self._fetch(1)
                if opcode == 0x14:
                    lane_bits, lanes = 8, 16
                elif opcode == 0x15:
                    lane_bits, lanes = 16, 8
                elif opcode == 0x16:
                    lane_bits, lanes = (64, 2) if rex & 8 else (32, 4)
                else:
                    lane_bits, lanes = 32, 4
                value = (self.xmm[f"xmm{reg}"] >> (
                    lane_bits * (lane & (lanes - 1)))) & ((1 << lane_bits) - 1)
                if rm[0] == "reg":
                    self._write_reg(rm[1], value, 64 if lane_bits == 64 else 32)
                else:
                    self.memory.write(self._operand_address(rm),
                                      value.to_bytes(lane_bits // 8, "little"))
                return
            if opcode in (0x20, 0x22):
                # VPINSRB/D insert into the vvvv destination.
                if bits != 128:
                    raise UnsupportedInstruction(
                        f"unsupported 256-bit VPINSR at {start:#x}")
                _, reg, rm = self._modrm(rex)
                lane = self._fetch(1)
                if opcode == 0x20:
                    lane_bits, lanes = 8, 16
                else:
                    lane_bits, lanes = (64, 2) if rex & 8 else (32, 4)
                value = self._read_operand(rm, lane_bits)
                shift = lane_bits * (lane & (lanes - 1))
                mask = ((1 << lane_bits) - 1) << shift
                result = (self.xmm[f"xmm{vvvv}"] & ~mask) | (value << shift)
                self._write_vector(reg, result, 128)
                return
            if opcode in (0x04, 0x05):
                # VPERMILPS/PD with an immediate index mask.
                _, reg, rm = self._modrm(rex)
                immediate = self._fetch(1)
                source = self._read_vex_operand(rm, bits, aligned=False)
                if opcode == 0x04:
                    def permute(src, immediate=immediate):
                        result = 0
                        for lane in range(4):
                            index = (immediate >> (2 * lane)) & 3
                            result |= ((src >> (32 * index)) & 0xFFFFFFFF) << (
                                32 * lane)
                        return result
                else:
                    def permute(src, immediate=immediate):
                        low = src & ((1 << 64) - 1)
                        high = (src >> 64) & ((1 << 64) - 1)
                        first = high if immediate & 1 else low
                        second = high if immediate & 2 else low
                        return first | (second << 64)
                result = self._lane128_binary(
                    lambda dest, src: permute(src), source, source, bits)
                self._write_vector(reg, result, bits)
                return
            if opcode == 0x42:
                _, reg, rm = self._modrm(rex)
                immediate = self._fetch(1)
                source = self._read_vex_operand(rm, bits, aligned=False)
                left = self._read_vector(vvvv, bits)
                self._write_vector(reg, self._packed_mpsad(left, source, immediate, bits), bits)
                return
            if opcode == 0x0F:
                # VPALIGNR concatenates and shifts each 128-bit lane.
                _, reg, rm = self._modrm(rex)
                immediate = self._fetch(1)
                source = self._read_vex_operand(rm, bits, aligned=False)
                left = self._read_vector(vvvv, bits)
                result = self._lane128_binary(
                    lambda dest, src: self._xmm_alignr(dest, src, immediate),
                    left, source, bits)
                self._write_vector(reg, result, bits)
                return
            if opcode in (0x0C, 0x0D, 0x0E):
                # VBLENDPS/VBLENDPD/VPBLENDW select lanes by immediate.
                _, reg, rm = self._modrm(rex)
                immediate = self._fetch(1)
                lane_bits = {0x0C: 32, 0x0D: 64, 0x0E: 16}[opcode]
                source = self._read_vex_operand(rm, bits, aligned=False)
                left = self._read_vector(vvvv, bits)
                if opcode == 0x0E:
                    result = self._lane128_binary(
                        lambda dest, src: self._blend_immediate(
                            dest, src, 16, immediate), left, source, bits)
                else:
                    result = self._blend_immediate(left, source, lane_bits,
                                                   immediate, total_bits=bits)
                self._write_vector(reg, result, bits)
                return
            if opcode == 0x18:
                # VINSERTF128 replaces one 128-bit lane of a 256-bit value.
                if bits != 256:
                    raise UnsupportedInstruction(
                        f"VINSERTF128 requires 256 bits at {start:#x}")
                _, reg, rm = self._modrm(rex)
                immediate = self._fetch(1)
                source = self._read_vex_operand(rm, 128, aligned=False)
                left = self._read_vector(vvvv, 256)
                lane_mask = (1 << 128) - 1
                if immediate & 1:
                    result = (left & lane_mask) | ((source & lane_mask) << 128)
                else:
                    result = (left & ~lane_mask) | (source & lane_mask)
                self._write_vector(reg, result, 256)
                return
            if opcode == 0x19:
                # VEXTRACTF128 stores one 128-bit lane.
                if bits != 256:
                    raise UnsupportedInstruction(
                        f"VEXTRACTF128 requires 256 bits at {start:#x}")
                _, reg, rm = self._modrm(rex)
                immediate = self._fetch(1)
                source = self._read_vector(reg, 256)
                value = (source >> (128 * (immediate & 1))) & ((1 << 128) - 1)
                if rm[0] == "reg":
                    self._write_vector(rm[1], value, 128)
                else:
                    self.memory.write(self._operand_address(rm),
                                      value.to_bytes(16, "little"))
                return
        raise UnsupportedInstruction(
            f"unsupported VEX map {map_id} prefix {prefix} opcode {opcode:#x} at {start:#x}")

    def _step_impl(self) -> None:
        start = self.rip
        self.last_instruction_address = start
        self._segment_base = 0
        opcode = self._fetch(1)
        if opcode in (0xC4, 0xC5):
            self._step_vex(opcode, start)
            return
        # Legacy prefixes may repeat and be combined, as in the multi-byte NOP
        # padding emitted by some compilers. LOCK and segment prefixes are
        # accepted but have no additional effect in this single-threaded
        # interpreter; address-size overrides would change addressing and are
        # rejected instead of being silently misdecoded.
        mandatory_prefix = 0
        prefix_count = 0
        while opcode in LEGACY_PREFIXES:
            if opcode == 0x67:
                raise UnsupportedInstruction(
                    f"address-size override is not supported at {start:#x}")
            if opcode in (0x66, 0xF2, 0xF3):
                mandatory_prefix = opcode
            elif opcode in (0x64, 0x65):
                # In 64-bit mode only FS and GS carry a usable base; the DS,
                # ES, SS and CS prefixes are accepted and ignored.
                self._segment_base = (self.fs_base if opcode == 0x64
                                      else self.gs_base)
            prefix_count += 1
            if prefix_count > 14:
                raise UnsupportedInstruction(f"too many prefixes at {start:#x}")
            opcode = self._fetch(1)
        rex = 0
        if 0x40 <= opcode <= 0x4F:
            rex = opcode
            opcode = self._fetch(1)
        width = 64 if rex & 8 else (16 if mandatory_prefix == 0x66 else 32)
        # Immediate sizes follow the operand size; REX.W keeps the
        # sign-extended imm32 form (MOV r64, imm64 is handled separately).
        immediate_size = 4 if width == 64 else width // 8
        if mandatory_prefix:
            if opcode == 0x90:
                # PAUSE (F3 90) and the operand-size NOP (66 90) are hints
                # with no architectural register, memory or flag effect.
                return
            if opcode in self.STRING_OPCODES:
                if mandatory_prefix == 0x66:
                    raise UnsupportedInstruction(
                        f"16-bit string forms are not implemented at {start:#x}")
                if mandatory_prefix == 0xf2 and opcode not in (0xa6, 0xa7, 0xae, 0xaf):
                    raise UnsupportedInstruction(
                        f"REPNE is undefined for opcode {opcode:02x} at {start:#x}")
                self._string_op(opcode, rex, mandatory_prefix, start)
                return
            if opcode != 0x0f:
                if mandatory_prefix != 0x66:
                    raise UnsupportedInstruction(
                        f"unsupported prefixed opcode {opcode:#x} at {start:#x}")
                # A lone 66 prefix only selects the 16-bit operand size,
                # which the shared integer handlers below implement. The
                # F2/F3 prefixes and the 0F maps need the SIMD dispatch.
            else:
                second = self._fetch(1)
                if second in (0x38, 0x3A):
                    if mandatory_prefix == 0xF2 and second == 0x38:
                        third = self._fetch(1)
                        if third in (0xF0, 0xF1):
                            self._crc32(third, rex)
                            return
                        raise UnsupportedInstruction(
                            f"unsupported opcode f2 0f 38 {third:02x} at {start:#x}")
                    if mandatory_prefix != 0x66:
                        raise UnsupportedInstruction(
                            f"unsupported opcode 0f {second:02x} at {start:#x}")
                    third = self._fetch(1)
                    self._sse_three_byte(second, third, rex, start, mandatory_prefix)
                    return
                if ((mandatory_prefix, second) in
                        ((0xf3, 0x12), (0xf3, 0x16), (0xf2, 0x12))):
                    # SSE3 duplication: the double form reads only m64.
                    _, reg, rm = self._modrm(rex)
                    kind = 2 if mandatory_prefix == 0xf2 else int(second == 0x16)
                    if kind == 2 and rm[0] != "reg":
                        value = int.from_bytes(self.memory.read(self._operand_address(rm), 8),
                                               "little")
                    else:
                        value = self._read_xmm_operand(rm, aligned=False)
                    self.xmm[f"xmm{reg}"] = self._xmm_duplicate(value, kind)
                    return
                if mandatory_prefix == 0xf2:
                    if second in (0x10, 0x11):
                        # MOVSD transfers 64 bits without floating-point semantics.
                        _, reg, rm = self._modrm(rex)
                        self._scalar_move(second, reg, rm, 64)
                        return
                    if second == 0x70:
                        # PSHUFLW permutes the low four word lanes.
                        _, reg, rm = self._modrm(rex)
                        immediate = self._fetch(1)
                        source = self._read_xmm_operand(rm, aligned=False)
                        self.xmm[f"xmm{reg}"] = self._xmm_shuffle_words(
                            source, immediate, high=False)
                        return
                    if second in (0x51, 0x58, 0x59, 0x5C, 0x5D, 0x5E, 0x5F):
                        # Scalar double-precision arithmetic.
                        _, reg, rm = self._modrm(rex)
                        self._scalar_fp_arithmetic(second, rm, reg, 64)
                        return
                    if second == 0x2A:
                        # CVTSI2SD converts a signed 32- or 64-bit integer.
                        _, reg, rm = self._modrm(rex)
                        self._convert_int_to_fp(rm, reg, width, 64)
                        return
                    if second in (0x2C, 0x2D):
                        # CVTTSD2SI truncates; CVTSD2SI rounds to nearest even.
                        _, reg, rm = self._modrm(rex)
                        self._convert_fp_to_int(rm, reg, 64, width, second == 0x2C)
                        return
                    if second == 0x5A:
                        _, reg, rm = self._modrm(rex)
                        self._convert_fp_precision(rm, reg, 64, 32)
                        return
                    if second == 0xE6:
                        # CVTPD2DQ rounds each double to a signed dword.
                        _, reg, rm = self._modrm(rex)
                        self._convert_dword_double(rm, reg, to_double=False)
                        return
                    raise UnsupportedInstruction(
                        f"unsupported prefixed opcode 0f {second:02x} at {start:#x}")
                if mandatory_prefix == 0xf3 and second in (0x10, 0x11):
                    # MOVSS transfers 32 bits; a memory load clears the upper 96.
                    _, reg, rm = self._modrm(rex)
                    self._scalar_move(second, reg, rm, 32)
                    return
                if mandatory_prefix == 0xf3 and second == 0x70:
                    # PSHUFHW permutes the high four word lanes.
                    _, reg, rm = self._modrm(rex)
                    immediate = self._fetch(1)
                    source = self._read_xmm_operand(rm, aligned=False)
                    self.xmm[f"xmm{reg}"] = self._xmm_shuffle_words(
                        source, immediate, high=True)
                    return
                if mandatory_prefix == 0xf3 and second == 0x7E:
                    # MOVQ xmm, xmm/m64 moves the low qword and clears the upper.
                    _, reg, rm = self._modrm(rex)
                    if rm[0] == "reg":
                        value = self.xmm[f"xmm{rm[1]}"] & ((1 << 64) - 1)
                    else:
                        value = int.from_bytes(
                            self.memory.read(self._operand_address(rm), 8), "little")
                    self.xmm[f"xmm{reg}"] = value
                    return
                if mandatory_prefix == 0xf3 and second in (0x51, 0x58, 0x59, 0x5C, 0x5D, 0x5E, 0x5F):
                    # Scalar single-precision arithmetic.
                    _, reg, rm = self._modrm(rex)
                    self._scalar_fp_arithmetic(second, rm, reg, 32)
                    return
                if mandatory_prefix == 0xf3 and second == 0x2A:
                    # CVTSI2SS converts a signed 32- or 64-bit integer.
                    _, reg, rm = self._modrm(rex)
                    self._convert_int_to_fp(rm, reg, width, 32)
                    return
                if mandatory_prefix == 0xf3 and second in (0x2C, 0x2D):
                    # CVTTSS2SI truncates; CVTSS2SI rounds to nearest even.
                    _, reg, rm = self._modrm(rex)
                    self._convert_fp_to_int(rm, reg, 32, width, second == 0x2C)
                    return
                if mandatory_prefix == 0xf3 and second == 0x5A:
                    _, reg, rm = self._modrm(rex)
                    self._convert_fp_precision(rm, reg, 32, 64)
                    return
                if mandatory_prefix == 0xf3 and second == 0xE6:
                    # CVTDQ2PD converts the two low dwords to doubles.
                    _, reg, rm = self._modrm(rex)
                    self._convert_dword_double(rm, reg, to_double=True)
                    return
                if mandatory_prefix == 0xf3 and second == 0x5B:
                    # CVTTPS2DQ truncates each packed single to a signed dword.
                    _, reg, rm = self._modrm(rex)
                    self._convert_packed_float_to_int(rm, reg, 32, 32, True)
                    return
                if mandatory_prefix == 0x66 and second == 0x1f:
                    self._multi_byte_nop(rex, start)
                    return
                if mandatory_prefix == 0xf3 and second in (0xb8, 0xbc, 0xbd):
                    # POPCNT, TZCNT and LZCNT reuse the BSF/BSR opcodes behind an
                    # F3 hint prefix. Trailing/leading counts are defined by their
                    # BMI semantics rather than by the legacy BSF/BSR behavior.
                    _, reg, rm = self._modrm(rex)
                    source = self._read_operand(rm, width)
                    if second == 0xb8:
                        result = source.bit_count()
                        self.flags["cf"] = self.flags["of"] = False
                        self.flags["sf"] = self.flags["pf"] = False
                        self.flags["zf"] = result == 0
                    elif second == 0xbc:
                        result = width if source == 0 else (source & -source).bit_length() - 1
                        self.flags["cf"] = source == 0
                        self.flags["zf"] = result == 0
                    else:
                        result = width if source == 0 else width - source.bit_length()
                        self.flags["cf"] = source == 0
                        self.flags["zf"] = result == 0
                    self._write_reg(reg, result, width)
                    return
                if second in (0x6f, 0x7f):
                    _, reg, rm = self._modrm(rex)
                    aligned = mandatory_prefix == 0x66
                    if second == 0x6f:
                        self.xmm[f"xmm{reg}"] = self._read_xmm_operand(rm, aligned=aligned)
                    else:
                        self._write_xmm_operand(rm, self.xmm[f"xmm{reg}"], aligned=aligned)
                    return
                if mandatory_prefix == 0x66:
                    if second in (0x2B, 0xE7):
                        # MOVNTPD/MOVNTDQ store a full aligned register.
                        _, reg, rm = self._modrm(rex)
                        self._write_xmm_operand(rm, self.xmm[f"xmm{reg}"],
                                                aligned=True)
                        return
                    if second in (0x2E, 0x2F):
                        # COMISD/UCOMISD set unordered/ordered comparison flags.
                        _, reg, rm = self._modrm(rex)
                        self._fp_compare(rm, reg, 64)
                        return
                    if second in (0xF4, 0xF5):
                        # PMULUDQ widens even dwords; PMADDWD sums word products.
                        _, reg, rm = self._modrm(rex)
                        source = self._read_xmm_operand(rm, aligned=False)
                        combine = (self._xmm_madd_words if second == 0xF5
                                   else self._xmm_multiply_unsigned_dwords)
                        self.xmm[f"xmm{reg}"] = combine(self.xmm[f"xmm{reg}"], source)
                        return
                    if second == 0x5B:
                        # CVTPS2DQ rounds each packed single to a signed dword.
                        _, reg, rm = self._modrm(rex)
                        self._convert_packed_float_to_int(rm, reg, 32, 32, False)
                        return
                    if second == 0xE6:
                        # CVTTPD2DQ truncates each double to a signed dword.
                        _, reg, rm = self._modrm(rex)
                        self._convert_dword_double(rm, reg, to_double=False,
                                                   truncate=True)
                        return
                    if second == 0xC6:
                        # SHUFPD selects one lane from each source.
                        _, reg, rm = self._modrm(rex)
                        immediate = self._fetch(1)
                        source = self._read_xmm_operand(rm, aligned=False)
                        self.xmm[f"xmm{reg}"] = self._shuffle_pd(
                            self.xmm[f"xmm{reg}"], source, immediate)
                        return
                    if second in (0x51, 0x58, 0x59, 0x5C, 0x5D, 0x5E, 0x5F):
                        # Packed double-precision arithmetic.
                        _, reg, rm = self._modrm(rex)
                        self._packed_fp_arithmetic(second, rm, reg, 64)
                        return
                    if second == 0xC2:
                        # CMPPD compares two double lanes with an imm8 predicate.
                        _, reg, rm = self._modrm(rex)
                        immediate = self._fetch(1)
                        self._packed_fp_compare(rm, reg, 64, immediate)
                        return
                    if second == 0x5A:
                        # CVTPD2PS narrows to two singles and clears the upper half.
                        _, reg, rm = self._modrm(rex)
                        self._convert_packed_fp_precision(rm, reg, to_double=False)
                        return
                    if second in (0x10, 0x11, 0x28, 0x29):
                        # MOVUPD (unaligned) and MOVAPD (aligned) move the full
                        # 128-bit register, identical bitwise to MOVUPS/MOVAPS.
                        _, reg, rm = self._modrm(rex)
                        aligned = second in (0x28, 0x29)
                        if second in (0x10, 0x28):
                            self.xmm[f"xmm{reg}"] = self._read_xmm_operand(rm, aligned=aligned)
                        else:
                            self._write_xmm_operand(rm, self.xmm[f"xmm{reg}"], aligned=aligned)
                        return
                    if second in (0x12, 0x13, 0x16, 0x17):
                        # MOVLPD/MOVHPD merge or store one 64-bit half.
                        _, reg, rm = self._modrm(rex)
                        if rm[0] == "reg":
                            raise UnsupportedInstruction(
                                f"unsupported 66 0f {second:02x} register form at {start:#x}")
                        address = self._operand_address(rm)
                        high = second in (0x16, 0x17)
                        if second in (0x12, 0x16):
                            value = int.from_bytes(self.memory.read(address, 8), "little")
                            self.xmm[f"xmm{reg}"] = self._merge_lane(
                                self.xmm[f"xmm{reg}"], value, 64, high=high)
                        else:
                            value = (self.xmm[f"xmm{reg}"] >> (64 if high else 0)) & ((1 << 64) - 1)
                            self.memory.write(address, value.to_bytes(8, "little"))
                        return
                    # Packed logical/integer operations do not affect the
                    # scalar flags. Keep the existing relaxed alignment model.
                    lane_ops = {0xdb: ("and", 128), 0xdf: ("andn", 128),
                                0xeb: ("or", 128), 0xef: ("xor", 128),
                                0x54: ("and", 128), 0x55: ("andn", 128),
                                0x56: ("or", 128), 0x57: ("xor", 128),  # PD
                                0xfc: ("add", 8), 0xfd: ("add", 16),
                                0xfe: ("add", 32), 0xd4: ("add", 64),
                                0xf8: ("sub", 8), 0xf9: ("sub", 16),
                                0xfa: ("sub", 32), 0xfb: ("sub", 64),
                                0x74: ("eq", 8), 0x75: ("eq", 16),
                                0x76: ("eq", 32), 0x64: ("gt", 8),
                                0x65: ("gt", 16), 0x66: ("gt", 32)}
                    if second in lane_ops:
                        _, reg, rm = self._modrm(rex)
                        operation, bits = lane_ops[second]
                        source = self._read_xmm_operand(rm, aligned=False)
                        self.xmm[f"xmm{reg}"] = self._xmm_lane_combine(
                            self.xmm[f"xmm{reg}"], source, bits, operation)
                        return
                    if second == 0x70:
                        # PSHUFD selects four dword lanes from the source.
                        _, reg, rm = self._modrm(rex)
                        immediate = self._fetch(1)
                        source = self._read_xmm_operand(rm, aligned=False)
                        self.xmm[f"xmm{reg}"] = self._xmm_shuffle_dwords(source, immediate)
                        return
                    if second in (0x6e, 0x7e):
                        # MOVD/MOVQ transfer one integer between a GPR or memory
                        # location and the low end of an XMM register. The 66
                        # prefix belongs to the opcode, not the operand size.
                        move_width = 64 if rex & 8 else 32
                        _, reg, rm = self._modrm(rex)
                        if second == 0x6e:
                            self.xmm[f"xmm{reg}"] = self._read_operand(rm, move_width)
                        else:
                            value = self.xmm[f"xmm{reg}"] & ((1 << move_width) - 1)
                            self._write_operand(rm, value, move_width)
                        return
                    if second in (0xda, 0xde, 0xea, 0xee):
                        # PMINUB/PMAXUB (byte, unsigned) and PMINSW/PMAXSW
                        # (word, signed) select per-lane minima or maxima.
                        _, reg, rm = self._modrm(rex)
                        source = self._read_xmm_operand(rm, aligned=False)
                        bits, signed = (8, False) if second in (0xda, 0xde) else (16, True)
                        self.xmm[f"xmm{reg}"] = self._xmm_lane_minmax(
                            self.xmm[f"xmm{reg}"], source, bits, signed,
                            maximum=second in (0xde, 0xee))
                        return
                    if second in (0xec, 0xed, 0xdc, 0xdd, 0xe8, 0xe9, 0xd8, 0xd9):
                        # PADDS/PSUBS and PADDUS/PSUBUS saturate byte/word lanes.
                        bits = 16 if second & 1 else 8
                        operation = {0xec: "add", 0xed: "add", 0xdc: "addu",
                                     0xdd: "addu", 0xe8: "sub", 0xe9: "sub",
                                     0xd8: "subu", 0xd9: "subu"}[second]
                        _, reg, rm = self._modrm(rex)
                        source = self._read_xmm_operand(rm, aligned=False)
                        self.xmm[f"xmm{reg}"] = self._xmm_lane_saturate(
                            self.xmm[f"xmm{reg}"], source, bits, operation)
                        return
                    if second in (0xe0, 0xe3):
                        # PAVGB/PAVGW round each lane average up.
                        _, reg, rm = self._modrm(rex)
                        source = self._read_xmm_operand(rm, aligned=False)
                        self.xmm[f"xmm{reg}"] = self._xmm_average(
                            self.xmm[f"xmm{reg}"], source, 8 if second == 0xe0 else 16)
                        return
                    if second == 0xf6:
                        # PSADBW sums absolute byte differences into words 0 and 4.
                        _, reg, rm = self._modrm(rex)
                        source = self._read_xmm_operand(rm, aligned=False)
                        self.xmm[f"xmm{reg}"] = self._xmm_sad_bytes(
                            self.xmm[f"xmm{reg}"], source)
                        return
                    if second == 0xd7:
                        # PMOVMSKB collects the sixteen byte sign bits.
                        _, reg, rm = self._modrm(rex)
                        if rm[0] != "reg":
                            raise UnsupportedInstruction(
                                f"PMOVMSKB requires a register source at {start:#x}")
                        mask = self._xmm_sign_mask(self.xmm[f"xmm{rm[1]}"], 16, 8)
                        self._write_reg(reg, mask, 32)
                        return
                    if second == 0x50:
                        # MOVMSKPD collects the two qword sign bits.
                        _, reg, rm = self._modrm(rex)
                        if rm[0] != "reg":
                            raise UnsupportedInstruction(
                                f"MOVMSKPD requires a register source at {start:#x}")
                        mask = self._xmm_sign_mask(self.xmm[f"xmm{rm[1]}"], 2, 64)
                        self._write_reg(reg, mask, 32)
                        return
                    if second in (0x63, 0x67, 0x6b):
                        # PACKSSWB/PACKUSWB/PACKSSDW saturate and pack lane pairs.
                        _, reg, rm = self._modrm(rex)
                        source = self._read_xmm_operand(rm, aligned=False)
                        self.xmm[f"xmm{reg}"] = self._xmm_pack(
                            self.xmm[f"xmm{reg}"], source,
                            32 if second == 0x6b else 16, second != 0x67)
                        return
                    if second in (0x60, 0x61, 0x62, 0x68, 0x69, 0x6a, 0x6c, 0x6d):
                        # PUNPCKL/H interleave the low or high halves of lanes.
                        _, reg, rm = self._modrm(rex)
                        source = self._read_xmm_operand(rm, aligned=False)
                        bits = {0x60: 8, 0x61: 16, 0x62: 32,
                                0x68: 8, 0x69: 16, 0x6a: 32,
                                0x6c: 64, 0x6d: 64}[second]
                        self.xmm[f"xmm{reg}"] = self._xmm_unpack(
                            self.xmm[f"xmm{reg}"], source, bits,
                            second in (0x68, 0x69, 0x6a, 0x6d))
                        return
                    if second in (0x14, 0x15):
                        # UNPCKLPD/UNPCKHPD interleave qword halves.
                        _, reg, rm = self._modrm(rex)
                        source = self._read_xmm_operand(rm, aligned=False)
                        self.xmm[f"xmm{reg}"] = self._xmm_unpack(
                            self.xmm[f"xmm{reg}"], source, 64, second == 0x15)
                        return
                    if second == 0xc4:
                        # PINSRW inserts the low word of r32/m16 into one lane.
                        _, reg, rm = self._modrm(rex)
                        lane = self._fetch(1) & 7
                        value = self._read_operand(rm, 16) << (16 * lane)
                        mask = 0xFFFF << (16 * lane)
                        self.xmm[f"xmm{reg}"] = (self.xmm[f"xmm{reg}"] & ~mask) | value
                        return
                    if second == 0xc5:
                        # PEXTRW extracts one word lane into a 32-bit register.
                        _, reg, rm = self._modrm(rex)
                        if rm[0] != "reg":
                            raise UnsupportedInstruction(
                                f"PEXTRW requires an XMM source at {start:#x}")
                        lane = self._fetch(1) & 7
                        value = (self.xmm[f"xmm{rm[1]}"] >> (16 * lane)) & 0xFFFF
                        self._write_reg(reg, value, 32)
                        return
                    if second == 0xd6:
                        # MOVQ xmm/m64, xmm stores the low qword and clears the
                        # upper half of a register destination.
                        _, reg, rm = self._modrm(rex)
                        value = self.xmm[f"xmm{reg}"] & ((1 << 64) - 1)
                        if rm[0] == "reg":
                            self.xmm[f"xmm{rm[1]}"] = value
                        else:
                            self.memory.write(self._operand_address(rm),
                                              value.to_bytes(8, "little"))
                        return
                    if second in (0xd5, 0xe4, 0xe5):
                        # PMULLW, PMULHUW and PMULHW operate on 16-bit lanes.
                        _, reg, rm = self._modrm(rex)
                        source = self._read_xmm_operand(rm, aligned=False)
                        self.xmm[f"xmm{reg}"] = self._xmm_multiply_words(
                            self.xmm[f"xmm{reg}"], source,
                            high=second != 0xd5, signed=second != 0xe4)
                        return
                    if second in PACKED_COUNT_SHIFTS:
                        # SSE2 variable count reads all 128 source bits,
                        # but uses only its full unsigned low qword.
                        _, reg, rm = self._modrm(rex)
                        count = self._read_xmm_operand(rm, aligned=False) & ((1 << 64)-1)
                        bits, kind = PACKED_COUNT_SHIFTS[second]
                        name = f"xmm{reg}"
                        self.xmm[name] = self._xmm_lane_shift(self.xmm[name], bits,
                                                             count, kind)
                        return
                    if second in (0x71, 0x72, 0x73):
                        # Lane shifts (PSRL/PSRA/PSLL for word, dword and qword)
                        # and the whole-register PSRLDQ/PSLLDQ byte shifts.
                        extension, _, rm = self._modrm(rex)
                        if rm[0] != "reg":
                            raise UnsupportedInstruction(
                                f"packed immediate shift requires a register at {start:#x}")
                        if second == 0x73 and extension in (3, 7):
                            count = (self._fetch(1) & 0xff) * 8
                            value = self._read_xmm_operand(rm, aligned=False)
                            if extension == 3:
                                result = value >> count
                            else:
                                result = (value << count) & ((1 << 128) - 1)
                            self._write_xmm_operand(rm, result, aligned=False)
                            return
                        kinds = {2: "right", 4: "arith", 6: "left"}
                        if extension not in kinds or (second == 0x73 and extension == 4):
                            raise UnsupportedInstruction(
                                f"unsupported 66 0f {second:02x} /{extension} at {start:#x}")
                        bits = {0x71: 16, 0x72: 32, 0x73: 64}[second]
                        count = self._fetch(1) & 0xff
                        value = self._read_xmm_operand(rm, aligned=False)
                        result = self._xmm_lane_shift(value, bits, count,
                                                      kinds[extension])
                        self._write_xmm_operand(rm, result, aligned=False)
                        return
                raise UnsupportedInstruction(f"unsupported prefixed opcode 0f {second:02x} at {start:#x}")
        if opcode == 0x98:
            # CWDE (default) and CDQE (REX.W) sign-extend into the accumulator.
            if rex & 8:
                value = self._sign_extend(self._read_reg(0, 32), 32, 64)
                self._write_reg(0, value, 64)
            else:
                value = self._sign_extend(self._read_reg(0, 16), 16, 32)
                self._write_reg(0, value, 32)
            return
        if opcode == 0x99:
            # CDQ (default) and CQO (REX.W) form the high dividend half.
            sign = 1 << (width - 1)
            value = ((1 << width) - 1
                     if self._read_reg(0, width) & sign else 0)
            self._write_reg(2, value, width)
            return
        if opcode in (0x04, 0x0C, 0x14, 0x1C, 0x24, 0x2C, 0x34, 0x3C):
            # Accumulator byte-immediate forms. AL is always the destination.
            kind = {0x04: "add", 0x0C: "or", 0x14: "adc", 0x1C: "sbb",
                    0x24: "and", 0x2C: "sub", 0x34: "xor",
                    0x3C: "cmp"}[opcode]
            result = self._arithmetic(kind, self._read_byte_reg(0, rex),
                                     self._fetch(1), 8)
            if kind != "cmp":
                self._write_byte_reg(0, result, rex)
            return
        if opcode in (0x05, 0x0D, 0x15, 0x1D, 0x25, 0x2D, 0x35, 0x3D):
            # Accumulator-sized immediate forms; REX.W sign-extends imm32.
            kind = {0x05: "add", 0x0D: "or", 0x15: "adc", 0x1D: "sbb",
                    0x25: "and", 0x2D: "sub", 0x35: "xor",
                    0x3D: "cmp"}[opcode]
            immediate = (self._fetch(immediate_size, signed=width == 64)
                         & ((1 << width) - 1))
            result = self._arithmetic(kind, self._read_reg(0, width), immediate, width)
            if kind != "cmp":
                self._write_reg(0, result, width)
            return
        if opcode == 0xA8:
            # TEST AL, imm8 always has byte width; a REX prefix does not
            # promote it to the accumulator-sized A9 form.
            self._arithmetic("test", self._read_byte_reg(0, rex), self._fetch(1), 8)
            return
        if opcode == 0xA9:
            # TEST accumulator, imm32. REX.W selects RAX and sign-extends the
            # immediate; the default long-mode form uses EAX.
            immediate = (self._fetch(immediate_size, signed=width == 64)
                         & ((1 << width) - 1))
            self._arithmetic("test", self._read_reg(0, width), immediate, width)
            return
        if 0x90 <= opcode <= 0x97:
            # Short XCHG forms: 90 is the canonical NOP, and REX.B extends the
            # encoded register to R8..R15.
            reg = (opcode - 0x90) | (8 if rex & 1 else 0)
            if reg:
                a, b = self._read_reg(0, width), self._read_reg(reg, width)
                self._write_reg(0, b, width)
                self._write_reg(reg, a, width)
            return
        if opcode in (0x86, 0x87):
            # XCHG r/m, r. Both sources are read before either destination is
            # touched so a memory fault cannot leave the register half-updated.
            _, reg, rm = self._modrm(rex)
            if opcode == 0x86:
                rm_value = self._read_byte_operand(rm, rex)
                reg_value = self._read_byte_reg(reg, rex)
                self._check_operand_write(rm, 8)
                self._write_byte_operand(rm, reg_value, rex)
                self._write_byte_reg(reg, rm_value, rex)
            else:
                rm_value = self._read_operand(rm, width)
                reg_value = self._read_reg(reg, width)
                self._check_operand_write(rm, width)
                self._write_operand(rm, reg_value, width)
                self._write_reg(reg, rm_value, width)
            return
        if opcode in self.STRING_OPCODES:
            self._string_op(opcode, rex, 0, start)
            return
        if opcode == 0xFC:
            self.df = False
            return
        if opcode == 0xFD:
            self.df = True
            return
        if opcode == 0xCC:
            raise BreakpointTrap(f"INT3 requested #BP at {start:#x}")
        if opcode == 0xCD:
            vector = self._fetch(1)
            if vector == 3:
                raise BreakpointTrap(f"INT 3 requested #BP at {start:#x}")
            raise SoftwareInterruptTrap(
                vector, f"INT {vector:#x} requested at {start:#x}")
        if opcode == 0xF4:
            self.halted = True
            return
        if opcode in (0xF5, 0xF8, 0xF9):
            # CMC, CLC and STC only touch the carry flag.
            if opcode == 0xF5:
                self.flags["cf"] = not self.flags["cf"]
            else:
                self.flags["cf"] = opcode == 0xF9
            return
        if opcode == 0x9B:
            # WAIT/FWAIT has no effect because no x87 state is modeled.
            return
        if opcode == 0xC8:
            # ENTER allocates a stack frame. Nesting levels above zero copy a
            # chain of frame pointers and are not implemented.
            allocation = self._fetch(2)
            level = self._fetch(1) & 0x1F
            if level:
                raise UnsupportedInstruction(
                    f"ENTER nesting level {level} at {start:#x}")
            self._push(self.regs["rbp"])
            self.regs["rbp"] = self.regs["rsp"]
            self.regs["rsp"] = (self.regs["rsp"] - allocation) & MASK64
            return
        if opcode == 0x9C:
            self._push(self._read_rflags())
            return
        if opcode == 0x9D:
            self._write_rflags(self._pop())
            return
        if opcode == 0x9E:
            # LAHF loads AH from SF:ZF:0:AF:0:PF:1:CF. AF is unmodeled and
            # therefore reported as clear, like PUSHFQ.
            value = (RFLAGS_RESERVED_ONE
                     | (int(self.flags["cf"]))
                     | (int(self.flags["pf"]) << 2)
                     | (int(self.flags["zf"]) << 6)
                     | (int(self.flags["sf"]) << 7))
            self._write_byte_reg(4, value, 0)
            return
        if opcode == 0x9F:
            # SAHF only updates CF, PF, ZF and SF. AF and the arithmetic flags
            # outside the modeled set are ignored, and OF is preserved.
            value = (self.regs["rax"] >> 8) & 0xff
            self.flags["cf"] = bool(value & 0x01)
            self.flags["pf"] = bool(value & 0x04)
            self.flags["zf"] = bool(value & 0x40)
            self.flags["sf"] = bool(value & 0x80)
            return
        if opcode == 0xC9:
            # LEAVE is MOV RSP, RBP followed by POP RBP.
            self.regs["rsp"] = self.regs["rbp"]
            self.regs["rbp"] = self._pop()
            return
        if 0xB0 <= opcode <= 0xB7:
            # MOV r8, imm8. Without REX, encodings 4..7 select AH..BH; any
            # REX prefix switches them to SPL..DIL instead.
            reg = (opcode - 0xB0) | (8 if rex & 1 else 0)
            self._write_byte_reg(reg, self._fetch(1), rex)
            return
        if 0xB8 <= opcode <= 0xBF:
            reg = (opcode - 0xB8) | (8 if rex & 1 else 0)
            self._write_reg(reg, self._fetch(8 if width == 64 else width // 8),
                            width)
            return
        if 0x50 <= opcode <= 0x57:
            reg = (opcode - 0x50) | (8 if rex & 1 else 0)
            self._push(self._read_reg(reg, 64))
            return
        if 0x58 <= opcode <= 0x5F:
            reg = (opcode - 0x58) | (8 if rex & 1 else 0)
            self._write_reg(reg, self._pop(), 64)
            return
        if opcode in (0x68, 0x6A):
            # In 64-bit mode, PUSH imm8 and PUSH imm32 sign-extend to the
            # eight-byte stack operand size. REX.W does not change that size.
            immediate = self._fetch(1 if opcode == 0x6A else 4, signed=True)
            self._push(immediate & MASK64)
            return
        if opcode == 0x8D:
            _, reg, rm = self._modrm(rex)
            if rm[0] == "reg":
                raise UnsupportedInstruction(f"LEA requires a memory operand at {start:#x}")
            # LEA computes the address only; it does not access guest memory.
            self._write_reg(reg, self._operand_address(rm), width)
            return
        if opcode == 0x63:
            if width != 64:
                raise UnsupportedInstruction(f"MOVSXD requires REX.W at {start:#x}")
            _, reg, rm = self._modrm(rex)
            value = self._read_operand(rm, 32)
            self._write_reg(reg, self._sign_extend(value, 32, 64), 64)
            return
        if opcode in (0x88, 0x8a):
            _, reg, rm = self._modrm(rex)
            if opcode == 0x88:
                self._write_byte_operand(rm, self._read_byte_reg(reg, rex), rex)
            else:
                self._write_byte_reg(reg, self._read_byte_operand(rm, rex), rex)
            return
        if opcode == 0xc6:
            extension, _, rm = self._modrm(rex)
            if extension != 0:
                raise UnsupportedInstruction(f"unsupported c6 /{extension} at {start:#x}")
            value = self._fetch(1)
            self._write_byte_operand(rm, value, rex)
            return
        if opcode == 0x84:
            # TEST r/m8, r8. This is commonly emitted for signed-byte branches.
            _, reg, rm = self._modrm(rex)
            self._arithmetic("test", self._read_byte_operand(rm, rex), self._read_byte_reg(reg, rex), 8)
            return
        if opcode == 0xC7:
            extension, _, rm = self._modrm(rex)
            if extension != 0:
                raise UnsupportedInstruction(f"unsupported c7 /{extension} at {start:#x}")
            # REX.W encodes a sign-extended imm32, not an eight-byte immediate.
            value = self._fetch(immediate_size, signed=width == 64) & (
                (1 << width) - 1)
            self._write_operand(rm, value, width)
            return
        if opcode in (0x00, 0x02, 0x08, 0x0A, 0x10, 0x12, 0x18, 0x1A,
                      0x20, 0x22, 0x28, 0x2A, 0x30, 0x32, 0x38, 0x3A):
            # Byte ALU group. Bit 1 of the opcode selects whether the register
            # or the r/m8 operand is written; the other one is the source.
            _, reg, rm = self._modrm(rex)
            kind = {0x00: "add", 0x08: "or", 0x10: "adc", 0x18: "sbb",
                    0x20: "and", 0x28: "sub", 0x30: "xor",
                    0x38: "cmp"}[opcode & 0xf8]
            reverse = bool(opcode & 2)
            rm_value = self._read_byte_operand(rm, rex)
            reg_value = self._read_byte_reg(reg, rex)
            left, right = (reg_value, rm_value) if reverse else (rm_value, reg_value)
            if kind != "cmp" and not reverse:
                self._check_operand_write(rm, 8)
            result = self._arithmetic(kind, left, right, 8)
            if kind != "cmp":
                if reverse:
                    self._write_byte_reg(reg, result, rex)
                else:
                    self._write_byte_operand(rm, result, rex)
            return
        if opcode == 0x80:
            # Group 1 with a byte immediate; the ModRM reg field selects the
            # operation and is not REX.R-extended.
            extension, _, rm = self._modrm(rex)
            immediate = self._fetch(1)
            kind = {0: "add", 1: "or", 2: "adc", 3: "sbb", 4: "and",
                    5: "sub", 6: "xor", 7: "cmp"}[extension]
            value = self._read_byte_operand(rm, rex)
            if kind != "cmp":
                self._check_operand_write(rm, 8)
            result = self._arithmetic(kind, value, immediate, 8)
            if kind != "cmp":
                self._write_byte_operand(rm, result, rex)
            return
        if opcode in (0x89, 0x8B, 0x01, 0x03, 0x09, 0x0B, 0x11, 0x13,
                      0x19, 0x1B, 0x21, 0x23, 0x29, 0x2B, 0x31, 0x33,
                      0x39, 0x3B, 0x85):
            _, reg, rm = self._modrm(rex)
            if opcode == 0x89:
                self._write_operand(rm, self._read_reg(reg, width), width)
            elif opcode == 0x8B:
                self._write_reg(reg, self._read_operand(rm, width), width)
            else:
                kind = {0x01: "add", 0x03: "add", 0x09: "or", 0x0B: "or",
                        0x11: "adc", 0x13: "adc", 0x19: "sbb", 0x1B: "sbb",
                        0x21: "and", 0x23: "and", 0x29: "sub", 0x2B: "sub",
                        0x31: "xor", 0x33: "xor", 0x39: "cmp", 0x3B: "cmp",
                        0x85: "test"}[opcode]
                reverse = opcode in (0x03, 0x0B, 0x13, 0x1B, 0x23, 0x2B, 0x33, 0x3B)
                rm_value = self._read_operand(rm, width)
                reg_value = self._read_reg(reg, width)
                left, right = (reg_value, rm_value) if reverse else (rm_value, reg_value)
                if kind not in ("cmp", "test") and not reverse:
                    self._check_operand_write(rm, width)
                result = self._arithmetic(kind, left, right, width)
                if kind not in ("cmp", "test"):
                    if reverse:
                        self._write_reg(reg, result, width)
                    else:
                        self._write_operand(rm, result, width)
            return
        if opcode in (0x69, 0x6B):
            # IMUL r, r/m, imm: source and immediate are both signed. The
            # immediate is sign-extended from imm8 or imm32 even with REX.W.
            _, reg, rm = self._modrm(rex)
            immediate = self._fetch(
                1 if opcode == 0x6B else immediate_size, signed=True)
            source = self._as_signed(self._read_operand(rm, width), width)
            product = source * immediate
            minimum = -(1 << (width - 1))
            maximum = (1 << (width - 1)) - 1
            overflow = not minimum <= product <= maximum
            self._write_reg(reg, product, width)
            # PF, ZF, and SF are undefined for IMUL and remain stable here,
            # matching the existing two-operand IMUL behavior.
            self.flags["cf"] = self.flags["of"] = overflow
            return
        if opcode in (0x81, 0x83):
            extension, _, rm = self._modrm(rex)
            if extension not in (0, 1, 2, 3, 4, 5, 6, 7):
                raise UnsupportedInstruction(f"unsupported {opcode:02x} /{extension} at {start:#x}")
            kind = {0: "add", 1: "or", 2: "adc", 3: "sbb", 4: "and",
                    5: "sub", 6: "xor", 7: "cmp"}[extension]
            immediate = self._fetch(
                1 if opcode == 0x83 else immediate_size, signed=True) & (
                    (1 << width) - 1)
            left = self._read_operand(rm, width)
            if kind != "cmp":
                self._check_operand_write(rm, width)
            result = self._arithmetic(kind, left, immediate, width)
            if kind != "cmp":
                self._write_operand(rm, result, width)
            return
        if opcode == 0x8F:
            # POP r/m64. When the destination is memory, the ISA computes its
            # effective address after RSP has been incremented; re-decode the
            # ModRM at that point instead of using the pre-pop address.
            modrm_start = self.rip
            extension, _, rm = self._modrm(rex)
            if extension != 0:
                raise UnsupportedInstruction(f"unsupported 8f /{extension} at {start:#x}")
            instruction_end = self.rip
            value = self._pop()
            if rm[0] == "reg":
                self._write_reg(rm[1], value, 64)
                return
            self.rip = modrm_start
            _, _, fresh = self._modrm(rex)
            self.rip = instruction_end
            self._write_operand(fresh, value, 64)
            return
        if opcode == 0xFE:
            # Byte INC/DEC update the arithmetic flags except CF.
            extension, _, rm = self._modrm(rex)
            if extension not in (0, 1):
                raise UnsupportedInstruction(f"unsupported fe /{extension} at {start:#x}")
            value = self._read_byte_operand(rm, rex)
            self._check_operand_write(rm, 8)
            carry = self.flags["cf"]
            result = self._arithmetic("add" if extension == 0 else "sub", value, 1, 8)
            self.flags["cf"] = carry
            self._write_byte_operand(rm, result, rex)
            return
        if opcode in (0xC0, 0xD0, 0xD2):
            # Byte shift/rotate group. The count is masked to five bits for an
            # eight-bit operand, exactly like the 32-bit forms.
            extension, _, rm = self._modrm(rex)
            if extension not in (0, 1, 2, 3, 4, 5, 7):
                raise UnsupportedInstruction(f"unsupported {opcode:02x} /{extension} at {start:#x}")
            raw_count = (self._fetch(1) if opcode == 0xC0 else
                         1 if opcode == 0xD0 else self.regs["rcx"] & 0xff)
            count = raw_count & 0x1f
            value = self._read_byte_operand(rm, rex)
            self._check_operand_write(rm, 8)
            if count and extension <= 3:
                result = self._rotate(extension, value, count, 8)
            elif count:
                result = self._shift(extension, value, count, 8)
            else:
                result = value
            self._write_byte_operand(rm, result, rex)
            return
        if opcode in (0xC1, 0xD1, 0xD3):
            extension, _, rm = self._modrm(rex)
            if extension not in (0, 1, 2, 3, 4, 5, 7):
                raise UnsupportedInstruction(f"unsupported {opcode:02x} /{extension} at {start:#x}")
            raw_count = (self._fetch(1) if opcode == 0xC1 else
                         1 if opcode == 0xD1 else self.regs["rcx"] & 0xff)
            count = raw_count & (0x3f if width == 64 else 0x1f)
            # Memory shifts and rotates still access the destination even if
            # count is zero. A zero-count r32 operation also zero-extends it.
            value = self._read_operand(rm, width)
            self._check_operand_write(rm, width)
            if count and extension <= 3:
                result = self._rotate(extension, value, count, width)
            elif count:
                result = self._shift(extension, value, count, width)
            else:
                result = value
            self._write_operand(rm, result, width)
            return
        if opcode == 0xF6:
            extension, _, rm = self._modrm(rex)
            if extension in (2, 3):
                # Byte NOT/NEG: NOT preserves every flag; NEG defines the
                # arithmetic flags. Validate the destination before any change.
                value = self._read_byte_operand(rm, rex)
                self._check_operand_write(rm, 8)
                if extension == 2:
                    self._write_byte_operand(rm, (~value) & 0xff, rex)
                    return
                result = (-value) & 0xff
                self._write_byte_operand(rm, result, rex)
                self.flags["cf"] = value != 0
                self.flags["of"] = value == 0x80
                self.flags["zf"] = result == 0
                self.flags["sf"] = bool(result & 0x80)
                self.flags["pf"] = result.bit_count() % 2 == 0
                return
            if extension in (4, 5):
                # One-operand MUL/IMUL: AX = AL * r/m8. Read the multiplier
                # before replacing AX so a source fault has no effect.
                source = self._read_byte_operand(rm, rex)
                accumulator = self._read_byte_reg(0, rex)
                if extension == 4:
                    product = accumulator * source
                    overflow = product > 0xff
                else:
                    product = self._as_signed(accumulator, 8) * self._as_signed(source, 8)
                    overflow = not -0x80 <= product <= 0x7f
                # Writing AX preserves the upper 48 bits of RAX.
                self.regs["rax"] = (self.regs["rax"] & ~0xffff) | (product & 0xffff)
                # PF, ZF and SF are architecturally undefined here; this
                # interpreter preserves them deterministically.
                self.flags["cf"] = self.flags["of"] = overflow
                return
            # TEST r/m8, imm8 is needed for controlled byte predicates. The
            # immediate comes before resolving a RIP-relative source.
            if extension != 0:
                raise UnsupportedInstruction(f"unsupported f6 /{extension} at {start:#x}")
            immediate = self._fetch(1)
            self._arithmetic("test", self._read_byte_operand(rm, rex), immediate, 8)
            return
        if opcode == 0xF7:
            # The ModRM extension is not REX.R-extended for group opcodes.
            extension, _, rm = self._modrm(rex)
            if extension == 0:
                # Fetch the immediate before resolving a RIP-relative source:
                # RIP must point past the full instruction. In 64-bit form,
                # the imm32 is sign-extended before TEST.
                immediate = self._fetch(4, signed=True) & ((1 << width) - 1)
                value = self._read_operand(rm, width)
                self._arithmetic("test", value, immediate, width)
                return
            if extension in (4, 5):
                # One-operand MUL/IMUL: RDX:RAX = RAX * r/m. The source is
                # read before either result register changes.
                source = self._read_operand(rm, width)
                accumulator = self._read_reg(0, width)
                if extension == 4:
                    product = accumulator * source
                    overflow = product > (1 << width) - 1
                else:
                    product = self._as_signed(accumulator, width) * self._as_signed(source, width)
                    minimum = -(1 << (width - 1))
                    overflow = not minimum <= product <= (1 << (width - 1)) - 1
                self._write_reg(0, product, width)
                self._write_reg(2, product >> width, width)
                # As with byte MUL, undefined PF/ZF/SF values are preserved.
                self.flags["cf"] = self.flags["of"] = overflow
                return
            if extension in (6, 7):
                # DIV/IDIV consume r/m32 or r/m64 and the implicit RDX:RAX
                # dividend. Read the divisor before touching either result.
                divisor = self._read_operand(rm, width)
                if extension == 6:
                    if divisor == 0:
                        raise DivideError("division by zero")
                    dividend = (self._read_reg(2, width) << width) | self._read_reg(0, width)
                    quotient, remainder = divmod(dividend, divisor)
                    if quotient > (1 << width) - 1:
                        raise DivideError("unsigned quotient does not fit")
                else:
                    signed_divisor = self._as_signed(divisor, width)
                    if signed_divisor == 0:
                        raise DivideError("division by zero")
                    double_width = width * 2
                    dividend = (self._read_reg(2, width) << width) | self._read_reg(0, width)
                    if dividend & (1 << (double_width - 1)):
                        dividend -= 1 << double_width
                    quotient_magnitude = abs(dividend) // abs(signed_divisor)
                    quotient = (-quotient_magnitude if
                                (dividend < 0) != (signed_divisor < 0) else quotient_magnitude)
                    minimum = -(1 << (width - 1))
                    maximum = (1 << (width - 1)) - 1
                    if not minimum <= quotient <= maximum:
                        raise DivideError("signed quotient does not fit")
                    remainder = dividend - quotient * signed_divisor
                # Status flags are undefined architecturally. Preserve this
                # runtime's modeled flags deterministically.
                self._write_reg(0, quotient, width)
                self._write_reg(2, remainder, width)
                return
            # This small interpreter intentionally implements only selected
            # unary r/m32 and r/m64 group members for controlled test code.
            if extension not in (2, 3):
                raise UnsupportedInstruction(f"unsupported f7 /{extension} at {start:#x}")
            value = self._read_operand(rm, width)
            self._check_operand_write(rm, width)
            if extension == 2:  # NOT leaves all flags unchanged.
                self._write_operand(rm, (~value) & ((1 << width) - 1), width)
                return
            # NEG is 0 - r/m. Compute its flag values without mutating state
            # before the destination write has been validated and completed.
            result = (-value) & ((1 << width) - 1)
            self._write_operand(rm, result, width)
            sign = 1 << (width - 1)
            self.flags["cf"] = value != 0
            self.flags["of"] = value == sign
            self.flags["zf"] = result == 0
            self.flags["sf"] = bool(result & sign)
            self.flags["pf"] = (result & 0xff).bit_count() % 2 == 0
            return
        if opcode == 0xFF:
            extension, _, rm = self._modrm(rex)
            if extension in (0, 1):
                # INC and DEC affect the arithmetic status flags except CF.
                # Validate memory writes before updating any flags.
                value = self._read_operand(rm, width)
                self._check_operand_write(rm, width)
                carry = self.flags["cf"]
                result = self._arithmetic("add" if extension == 0 else "sub", value, 1, width)
                self.flags["cf"] = carry
                self._write_operand(rm, result, width)
                return
            if extension == 6:
                # PUSH r/m64 reads the operand before updating RSP, so a
                # stack-based source still sees the old stack pointer.
                self._push(self._read_operand(rm, 64))
                return
            if extension not in (2, 4):
                raise UnsupportedInstruction(f"unsupported ff /{extension} at {start:#x}")
            # In 64-bit mode, near indirect calls and jumps use 64-bit targets,
            # even without REX.W. Read before pushing in case the operand uses RSP.
            target = self._read_operand(rm, 64)
            if extension == 2:
                self._push(self.rip)
            self.rip = target
            return
        if 0x70 <= opcode <= 0x7f:
            take_branch = self._condition(opcode & 0xf, start)
            displacement = self._fetch(1, signed=True)
            if take_branch:
                self.rip = (self.rip + displacement) & MASK64
            return
        if opcode == 0x0f:
            second = self._fetch(1)
            if second in (0x28, 0x29, 0x10, 0x11):
                # MOVAPS uses aligned operands; MOVUPS allows unaligned ones.
                # Both move an entire 128-bit XMM register.
                _, reg, rm = self._modrm(rex)
                aligned = second in (0x28, 0x29)
                if second in (0x28, 0x10):
                    self.xmm[f"xmm{reg}"] = self._read_xmm_operand(rm, aligned=aligned)
                else:
                    self._write_xmm_operand(rm, self.xmm[f"xmm{reg}"], aligned=aligned)
                return
            if second in (0x12, 0x13, 0x16, 0x17):
                # MOVLPS/MOVHPS merge or store a 64-bit half when the source is
                # memory; the register forms are MOVHLPS/MOVLHPS.
                _, reg, rm = self._modrm(rex)
                if second == 0x12:
                    if rm[0] == "reg":
                        value = self.xmm[f"xmm{rm[1]}"] >> 64
                        self.xmm[f"xmm{reg}"] = self._merge_lane(
                            self.xmm[f"xmm{reg}"], value, 64)
                    else:
                        value = int.from_bytes(
                            self.memory.read(self._operand_address(rm), 8), "little")
                        self.xmm[f"xmm{reg}"] = self._merge_lane(
                            self.xmm[f"xmm{reg}"], value, 64)
                    return
                if second == 0x16:
                    if rm[0] == "reg":
                        value = self.xmm[f"xmm{rm[1]}"]
                    else:
                        value = int.from_bytes(
                            self.memory.read(self._operand_address(rm), 8), "little")
                    self.xmm[f"xmm{reg}"] = self._merge_lane(
                        self.xmm[f"xmm{reg}"], value, 64, high=True)
                    return
                if rm[0] == "reg":
                    raise UnsupportedInstruction(
                        f"unsupported 0f {second:02x} register form at {start:#x}")
                shift = 64 if second == 0x17 else 0
                value = (self.xmm[f"xmm{reg}"] >> shift) & ((1 << 64) - 1)
                self.memory.write(self._operand_address(rm), value.to_bytes(8, "little"))
                return
            if second in (0x51, 0x58, 0x59, 0x5C, 0x5D, 0x5E, 0x5F):
                # Packed single-precision arithmetic.
                _, reg, rm = self._modrm(rex)
                self._packed_fp_arithmetic(second, rm, reg, 32)
                return
            if second == 0xC2:
                # CMPPS compares four single lanes with an imm8 predicate.
                _, reg, rm = self._modrm(rex)
                immediate = self._fetch(1)
                self._packed_fp_compare(rm, reg, 32, immediate)
                return
            if second == 0x5A:
                # CVTPS2PD widens the two low singles to two doubles.
                _, reg, rm = self._modrm(rex)
                self._convert_packed_fp_precision(rm, reg, to_double=True)
                return
            if second == 0xA2:
                self._cpuid()
                return
            if second == 0x31:
                self._rdtsc()
                return
            if second in (0x14, 0x15):
                # UNPCKLPS/UNPCKHPS interleave dword lanes.
                _, reg, rm = self._modrm(rex)
                source = self._read_xmm_operand(rm, aligned=False)
                self.xmm[f"xmm{reg}"] = self._xmm_unpack(
                    self.xmm[f"xmm{reg}"], source, 32, second == 0x15)
                return
            if second == 0xC6:
                # SHUFPS selects two lanes from each source.
                _, reg, rm = self._modrm(rex)
                immediate = self._fetch(1)
                source = self._read_xmm_operand(rm, aligned=False)
                self.xmm[f"xmm{reg}"] = self._shuffle_ps(
                    self.xmm[f"xmm{reg}"], source, immediate)
                return
            if second in (0x38, 0x3A):
                # Unprefixed 0F 38 is valid for MOVBE; other entries require 66.
                third = self._fetch(1)
                self._sse_three_byte(second, third, rex, start, 0)
                return
            if second == 0x2B:
                # MOVNTPS stores a full aligned register with a non-temporal
                # hint; cache effects are not modeled.
                _, reg, rm = self._modrm(rex)
                self._write_xmm_operand(rm, self.xmm[f"xmm{reg}"], aligned=True)
                return
            if second == 0x5B:
                # CVTDQ2PS converts four packed signed dwords to singles.
                _, reg, rm = self._modrm(rex)
                self._convert_packed_int_to_float(rm, reg, 32, 32)
                return
            if second in (0x2E, 0x2F):
                # COMISS/UCOMISS set unordered/ordered comparison flags.
                _, reg, rm = self._modrm(rex)
                self._fp_compare(rm, reg, 32)
                return
            if second == 0x50:
                # MOVMSKPS collects the four dword sign bits into r32.
                _, reg, rm = self._modrm(rex)
                if rm[0] != "reg":
                    raise UnsupportedInstruction(
                        f"MOVMSKPS requires a register source at {start:#x}")
                mask = self._xmm_sign_mask(self.xmm[f"xmm{rm[1]}"], 4, 32)
                self._write_reg(reg, mask, 32)
                return
            if second == 0xc3:
                # MOVNTI stores a general-purpose register with a non-temporal
                # hint. Cache effects are not modeled, but the memory access
                # and its permissions are.
                _, reg, rm = self._modrm(rex)
                if rm[0] == "reg":
                    raise UnsupportedInstruction(
                        f"MOVNTI requires memory at {start:#x}")
                self._write_operand(rm, self._read_reg(reg, width), width)
                return
            if second in (0x54, 0x55, 0x56, 0x57):
                # ANDPS/ANDNPS/ORPS/XORPS are bitwise XMM operations that do
                # not depend on the floating-point interpretation of the data.
                _, reg, rm = self._modrm(rex)
                source = self._read_xmm_operand(rm, aligned=False)
                operation = {0x54: "and", 0x55: "andn", 0x56: "or",
                             0x57: "xor"}[second]
                self.xmm[f"xmm{reg}"] = self._xmm_lane_combine(
                    self.xmm[f"xmm{reg}"], source, 128, operation)
                return
            if second == 0x0b:
                # UD2 is a deliberate invalid-opcode trap, not an encoding
                # this runtime failed to decode.
                raise InvalidOpcodeTrap(f"UD2 requested #UD at {start:#x}")
            if second == 0x1f:
                self._multi_byte_nop(rex, start)
                return
            if 0x40 <= second <= 0x4f:
                # CMOVcc always reads r/m first: a false condition does not
                # suppress a faulting source-memory access.
                _, reg, rm = self._modrm(rex)
                source = self._read_operand(rm, width)
                if self._condition(second & 0xf, start):
                    self._write_reg(reg, source, width)
                elif width == 32:
                    # CMOV r32 clears the high half even on a false condition.
                    self._write_reg(reg, self._read_reg(reg, 32), 32)
                return
            if 0x90 <= second <= 0x9f:
                # SETcc writes a byte result and deliberately preserves flags.
                # Its ModRM.reg field is ignored; REX still selects r/m8.
                _, _, rm = self._modrm(rex)
                self._write_byte_operand(
                    rm, int(self._condition(second & 0xf, start)), rex
                )
                return
            if second == 0xaf:
                # IMUL r, r/m: fetch before changing either result or flags.
                _, reg, rm = self._modrm(rex)
                left = self._as_signed(self._read_reg(reg, width), width)
                right = self._as_signed(self._read_operand(rm, width), width)
                product = left * right
                minimum = -(1 << (width - 1))
                maximum = (1 << (width - 1)) - 1
                overflow = not minimum <= product <= maximum
                self._write_reg(reg, product, width)
                self.flags["cf"] = self.flags["of"] = overflow
                return
            if second == 0xae:
                # Fence hints and CLFLUSH have no architectural effect in this
                # single-threaded interpreter. The register forms must use the
                # canonical rm=0 encoding; memory forms decode their address
                # without accessing it.
                extension, _, rm = self._modrm(rex)
                if extension not in (5, 6, 7):
                    raise UnsupportedInstruction(
                        f"unsupported 0f ae /{extension} at {start:#x}")
                if rm[0] == "reg" and rm[1] != 0:
                    raise UnsupportedInstruction(
                        f"unsupported 0f ae /{extension} register form at {start:#x}")
                return
            if second in (0xa4, 0xa5, 0xac, 0xad):
                # SHLD/SHRD combine the destination with part of the source.
                # The count is masked like a shift and a zero count leaves the
                # destination (and flags) unchanged while still checking writes.
                _, reg, rm = self._modrm(rex)
                raw_count = (self._fetch(1) if second in (0xa4, 0xac)
                             else self.regs["rcx"] & 0xff)
                count = raw_count & (0x3f if width == 64 else 0x1f)
                value = self._read_operand(rm, width)
                source = self._read_reg(reg, width)
                self._check_operand_write(rm, width)
                if count == 0:
                    self._write_operand(rm, value, width)
                    return
                mask = (1 << width) - 1
                sign = 1 << (width - 1)
                if second in (0xa4, 0xa5):
                    carry_bit = width - count
                    result = ((value << count) | (source >> carry_bit)) & mask
                else:
                    carry_bit = count - 1
                    result = ((value >> count) | (source << (width - count))) & mask
                self.flags["cf"] = bool((value >> carry_bit) & 1)
                self.flags["zf"] = result == 0
                self.flags["sf"] = bool(result & sign)
                self.flags["pf"] = (result & 0xff).bit_count() % 2 == 0
                if count == 1:
                    # OF reports whether the destination's sign bit changed.
                    self.flags["of"] = bool(result & sign) ^ bool(value & sign)
                self._write_operand(rm, result, width)
                return
            if second in (0xa3, 0xab, 0xb3, 0xbb):
                # BT/BTS/BTR/BTC with a register bit offset. A register
                # destination masks the offset; a memory destination uses a
                # signed bit-string index instead.
                _, reg, rm = self._modrm(rex)
                offset = self._read_reg(reg, width)
                if offset & (1 << (width - 1)):
                    offset -= 1 << width
                self._bit_test({0xa3: "bt", 0xab: "bts", 0xb3: "btr",
                                0xbb: "btc"}[second], rm, offset, width)
                return
            if second == 0xba:
                # Group 8: BT/BTS/BTR/BTC with an unsigned imm8 bit offset.
                extension, _, rm = self._modrm(rex)
                if extension not in (4, 5, 6, 7):
                    raise UnsupportedInstruction(f"unsupported 0f ba /{extension} at {start:#x}")
                offset = self._fetch(1)
                self._bit_test({4: "bt", 5: "bts", 6: "btr", 7: "btc"}[extension],
                               rm, offset, width)
                return
            if second == 0xc7:
                # CMPXCHG8B (/1, m64) and CMPXCHG16B (/1 with REX.W, m128)
                # compare RDX:RAX with memory and swap RCX:RBX on equality.
                extension, _, rm = self._modrm(rex)
                if extension != 1:
                    raise UnsupportedInstruction(
                        f"unsupported 0f c7 /{extension} at {start:#x}")
                if rm[0] == "reg":
                    raise UnsupportedInstruction(
                        f"CMPXCHG8B/16B requires memory at {start:#x}")
                address = self._operand_address(rm)
                size = 16 if rex & 8 else 8
                self.memory.check_write(address, size)
                current = int.from_bytes(self.memory.read(address, size), "little")
                half = size * 4
                accumulator = (self._read_reg(2, half) << half) | self._read_reg(0, half)
                replacement = (self._read_reg(1, half) << half) | self._read_reg(3, half)
                if accumulator == current:
                    self.memory.write(address, replacement.to_bytes(size, "little"))
                    self.flags["zf"] = True
                else:
                    self._write_reg(2, current >> half, half)
                    self._write_reg(0, current, half)
                    self.flags["zf"] = False
                return
            if second in (0xb0, 0xb1):
                # CMPXCHG compares the accumulator with the destination and
                # writes the source on equality, or the destination into the
                # accumulator otherwise. A memory destination is a locked
                # read-modify-write, so its write permission is always checked.
                _, reg, rm = self._modrm(rex)
                if second == 0xb0:
                    destination = self._read_byte_operand(rm, rex)
                    source = self._read_byte_reg(reg, rex)
                    accumulator = self._read_byte_reg(0, rex)
                    self._check_operand_write(rm, 8)
                    self._arithmetic("cmp", accumulator, destination, 8)
                    if accumulator == destination:
                        self._write_byte_operand(rm, source, rex)
                    else:
                        self._write_byte_reg(0, destination, rex)
                    return
                destination = self._read_operand(rm, width)
                source = self._read_reg(reg, width)
                accumulator = self._read_reg(0, width)
                self._check_operand_write(rm, width)
                self._arithmetic("cmp", accumulator, destination, width)
                if accumulator == destination:
                    self._write_operand(rm, source, width)
                else:
                    self._write_reg(0, destination, width)
                return
            if second in (0xc0, 0xc1):
                # XADD exchanges first, then stores the sum in the destination
                # and the original destination value in the source register.
                _, reg, rm = self._modrm(rex)
                byte = second == 0xc0
                if byte:
                    destination = self._read_byte_operand(rm, rex)
                    source = self._read_byte_reg(reg, rex)
                    self._check_operand_write(rm, 8)
                    result = self._arithmetic("add", destination, source, 8)
                    self._write_byte_operand(rm, result, rex)
                    self._write_byte_reg(reg, destination, rex)
                else:
                    destination = self._read_operand(rm, width)
                    source = self._read_reg(reg, width)
                    self._check_operand_write(rm, width)
                    result = self._arithmetic("add", destination, source, width)
                    self._write_operand(rm, result, width)
                    self._write_reg(reg, destination, width)
                return
            if second in (0xbc, 0xbd):
                # BSF/BSR write the bit index. A zero source sets ZF and leaves
                # the destination architecturally undefined; this runtime keeps
                # its prior value. Only ZF is defined here.
                _, reg, rm = self._modrm(rex)
                source = self._read_operand(rm, width)
                if source == 0:
                    self.flags["zf"] = True
                    return
                if second == 0xbc:
                    result = (source & -source).bit_length() - 1
                else:
                    result = source.bit_length() - 1
                self._write_reg(reg, result, width)
                self.flags["zf"] = False
                return
            if 0xc8 <= second <= 0xcf:
                # BSWAP reverses the bytes of a 32- or 64-bit register. A
                # 32-bit result zero-extends, and no flags are affected.
                reg = (second - 0xc8) | (8 if rex & 1 else 0)
                raw = self._read_reg(reg, width).to_bytes(width // 8, "little")
                self._write_reg(reg, int.from_bytes(raw[::-1], "little"), width)
                return
            if second in (0xb6, 0xb7, 0xbe, 0xbf):
                _, reg, rm = self._modrm(rex)
                source_width = 8 if second in (0xb6, 0xbe) else 16
                value = self._read_extend_source(rm, source_width, rex)
                if second in (0xbe, 0xbf):
                    value = self._sign_extend(value, source_width, width)
                self._write_reg(reg, value, width)
                return
            if 0x80 <= second <= 0x8f:
                take_branch = self._condition(second & 0xf, start)
                displacement = self._fetch(4, signed=True)
                if take_branch:
                    self.rip = (self.rip + displacement) & MASK64
                return
            raise UnsupportedInstruction(f"unsupported opcode 0f {second:02x} at {start:#x}")
        if opcode in (0xE0, 0xE1, 0xE2, 0xE3):
            # LOOP/LOOPE/LOOPNE decrement RCX and branch while it is nonzero;
            # JRCXZ branches when RCX is already zero. Flags are unchanged.
            displacement = self._fetch(1, signed=True)
            if opcode == 0xE3:
                if self.regs["rcx"] == 0:
                    self.rip = (self.rip + displacement) & MASK64
                return
            self.regs["rcx"] = (self.regs["rcx"] - 1) & MASK64
            taken = self.regs["rcx"] != 0
            if opcode == 0xE1:
                taken = taken and self.flags["zf"]
            elif opcode == 0xE0:
                taken = taken and not self.flags["zf"]
            if taken:
                self.rip = (self.rip + displacement) & MASK64
            return
        if opcode in (0xEB, 0xE9, 0xE8):
            displacement = self._fetch(4 if opcode in (0xE9, 0xE8) else 1, signed=True)
            if opcode == 0xE8:
                self._push(self.rip)
            self.rip = (self.rip + displacement) & MASK64
            return
        if opcode == 0xC3:
            self.rip = self._pop()
            return
        raise UnsupportedInstruction(f"unsupported opcode {opcode:#x} at {start:#x}")

    def run(self, max_steps: int = 100_000) -> int:
        if self.native_runner is not None:
            return self.native_runner.run(max_steps)
        if self.jit_runner is not None:
            if not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps <= 0:
                raise ValueError("max_steps must be positive")
            return self.jit_runner.run(max_steps)
        if max_steps <= 0:
            raise ValueError("max_steps must be positive")
        steps = 0
        while not self.halted and steps < max_steps:
            self.step()
            steps += 1
        if not self.halted:
            raise StepLimitExceeded(f"execution exceeded {max_steps} instructions")
        return steps
