"""Check the same freestanding C workload as native Linux code and guest PE."""

import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from pe_loader import parse_pe
from tests.test_cpu import cpu_for
from xpider_emu import codegen
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu

SOURCE = Path(__file__).with_name("fixtures") / "gcc_histogram.c"
OPT_LEVELS = ("-O2", "-Os")


def run_tool(*args):
    result = subprocess.run(args, capture_output=True, timeout=30, text=True)
    if result.returncode:
        raise RuntimeError(f"{args[0]} exited with {result.returncode}: {result.stderr}")
    return result.stdout


def gnu_tools_available():
    if not sys.platform.startswith("linux") or platform.machine() != "x86_64":
        return False
    if not shutil.which("gcc") or not shutil.which("ld"):
        return False
    return "i386pep" in run_tool("ld", "-V").split()


@unittest.skipUnless(gnu_tools_available(), "requires Linux x86-64 GCC and GNU PE linker")
class GccWorkloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory(prefix="xpider-gcc-")
        cls.addClassCleanup(directory.cleanup)
        work = Path(directory.name)

        # The oracle is an ordinary Linux program. The guest has no runtime
        # library or imports; GNU ld places its ELF object's sections in a PE.
        host = work / "host"
        run_tool("gcc", "-O0", "-DHOST_ORACLE", str(SOURCE), "-o", str(host))
        score, *bins = map(int, run_tool(str(host)).split())
        cls.reference = (score, tuple(bins))
        cls.images = {}
        for optimization in OPT_LEVELS:
            obj = work / ("guest" + optimization + ".o")
            exe = obj.with_suffix(".exe")
            # Keep the freestanding guest on the baseline ISA even when the
            # distribution's GCC defaults to CET. The Linux oracle keeps
            # the toolchain's defaults.
            run_tool("gcc", optimization, "-ffreestanding", "-fno-stack-protector",
                     "-fno-asynchronous-unwind-tables", "-fno-tree-vectorize",
                     "-fno-ident", "-mno-red-zone", "-fcf-protection=none",
                     "-c", str(SOURCE), "-o", str(obj))
            run_tool("ld", "-mi386pep", "--entry=entry", "--subsystem=console",
                     "--image-base=0x140000000", "-o", str(exe), str(obj))
            cls.images[optimization] = parse_pe(exe.read_bytes())

    def guest_result(self, image, backend):
        guest = create_pe_cpu(image, return_from_entry=True, backend=backend)
        steps = guest.run(max_steps=100_000)
        # The fixture has exactly one object in .bss: its 16 histogram bins.
        bss = next(section for section in image.sections if section.name == ".bss")
        bins = struct.unpack("<16I", guest.memory.read(
            image.image_base + bss.virtual_address, 16 * 4))
        return (guest.regs["rax"], bins), steps

    def check_backend(self, backend):
        for optimization, image in self.images.items():
            with self.subTest(backend=backend, optimization=optimization):
                result, steps = self.guest_result(image, backend)
                self.assertEqual(result, self.reference)
                if backend != "interpreter":
                    self.assertEqual(steps, self.guest_result(image, "interpreter")[1])

    def test_interpreter_matches_linux_execution(self):
        self.assertEqual(sum(self.reference[1]), 31 * 23)
        self.check_backend("interpreter")

    @unittest.skipUnless(load_library(), "the native core is unavailable")
    def test_native_matches_linux_execution(self):
        self.check_backend("native")

    @unittest.skipUnless(codegen.available(), "the block emitter is unavailable")
    def test_blocks_match_linux_execution(self):
        self.check_backend("block")


@unittest.skipUnless(sys.platform.startswith("linux") and platform.machine() == "x86_64"
                     and shutil.which("gcc"), "requires Linux x86-64 GCC")
class GccAvxPermutationTests(unittest.TestCase):
    def test_permutation_controls_match_host_instructions(self):
        # Assemble each immediate literally, not a C expression which a
        # compiler could constant-fold. The baseline C entry checks usable
        # AVX2 before calling the assembly and emits raw vector bytes.
        inputs = bytes(range(1, 65))
        harness = r"""
#include <stdint.h>
#include <stdio.h>
extern void permute_controls(uint8_t *, const uint8_t *);
int main(void) {
    if (!__builtin_cpu_supports("avx2")) return 77;
    uint8_t input[64], output[512 * 32];
    for (unsigned i = 0; i < 64; ++i) input[i] = i + 1;
    permute_controls(output, input);
    return fwrite(output, 1, sizeof(output), stdout) == sizeof(output) ? 0 : 1;
}
"""
        assembly = [".text", ".globl permute_controls", "permute_controls:",
                    "vmovups (%rsi), %ymm1", "vmovups 32(%rsi), %ymm2"]
        for group, mnemonic in enumerate(("vperm2f128", "vperm2i128")):
            for imm in range(256):
                assembly.append(f"{mnemonic} ${imm}, %ymm2, %ymm1, %ymm0")
                assembly.append(f"vmovups %ymm0, {(group * 256 + imm) * 32}(%rdi)")
        assembly.extend(("vzeroupper", "ret", '.section .note.GNU-stack,"",@progbits'))
        with tempfile.TemporaryDirectory(prefix="xpider-avx-") as directory:
            work = Path(directory)
            (work / "host.c").write_text(harness, encoding="utf-8")
            (work / "controls.S").write_text("\n".join(assembly) + "\n", encoding="utf-8")
            host = work / "host"
            run_tool("gcc", "-O2", "-march=x86-64", str(work / "host.c"),
                     str(work / "controls.S"), "-o", str(host))
            result = subprocess.run([str(host)], capture_output=True, timeout=30)
        if result.returncode == 77:
            self.skipTest("host AVX2 unavailable")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(result.stdout), 512 * 32)
        for group, opcode in enumerate((0x06, 0x46)):
            for imm in range(256):
                with self.subTest(opcode=opcode, imm=imm):
                    cpu = cpu_for(bytes((0xC4, 0xE3, 0x75, opcode, 0xC2, imm, 0xF4)))
                    for reg, offset in ((1, 0), (2, 32)):
                        cpu.xmm[f"xmm{reg}"] = int.from_bytes(inputs[offset:offset + 16], "little")
                        cpu.ymm_high[reg] = int.from_bytes(inputs[offset + 16:offset + 32], "little")
                    cpu.run()
                    actual = (cpu.xmm["xmm0"].to_bytes(16, "little")
                              + cpu.ymm_high[0].to_bytes(16, "little"))
                    offset = (group * 256 + imm) * 32
                    self.assertEqual(actual, result.stdout[offset:offset + 32])


if __name__ == "__main__":
    unittest.main()
