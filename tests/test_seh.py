import struct
import unittest

from pe_loader import parse_pe
from tests.test_unwind import TEXT_RVA, build_image
from xpider_emu.cpu import CPUError
from xpider_emu.pe_runner import create_pe_cpu


IMAGE_BASE = 0x140000000
ENTRY_RVA = 0x1000
FUNC_RVA = 0x1080
HANDLER_RVA = 0x10A0
RECOVERY_RVA = 0x10C0


def handler_code(resume_at=None, result=1):
    """Return a handler that optionally redirects RIP and reports ``result``."""
    code = bytearray()
    if resume_at is not None:
        code += b"\x48\xb8" + (IMAGE_BASE + resume_at).to_bytes(8, "little")
        code += b"\x49\x89\x80\xf8\x00\x00\x00"      # mov [r8+0xF8], rax
    code += b"\xb8" + result.to_bytes(4, "little")    # mov eax, result
    code += b"\xc3"                                   # ret
    return bytes(code)


def build_fault_image(handler: bytes, *, handler_rva=HANDLER_RVA,
                      recovery_rva=RECOVERY_RVA) -> bytes:
    text = bytearray(bytes([0x90]) * 0x200)
    text[0:5] = bytes.fromhex("e8 7b 00 00 00")       # call 0x1080
    text[5] = 0xF4                                    # hlt (not reached)
    text[0x80:0x82] = bytes.fromhex("0f 0b")          # ud2
    text[handler_rva - TEXT_RVA:handler_rva - TEXT_RVA + len(handler)] = handler
    text[recovery_rva - TEXT_RVA:recovery_rva - TEXT_RVA + 6] = (
        bytes.fromhex("b8 63 00 00 00") + bytes([0xF4]))   # mov eax, 99; hlt
    entry_info = struct.pack("<BBBB", 1, 0, 0, 0)
    func_info = (struct.pack("<BBBB", 1 | (0x1 << 3), 0, 0, 0)
                 + struct.pack("<I", handler_rva))
    return build_image([(ENTRY_RVA, ENTRY_RVA + 0x10, entry_info),
                        (FUNC_RVA, FUNC_RVA + 0x10, func_info)],
                       text=bytes(text))


class StructuredExceptionTests(unittest.TestCase):
    def test_handler_resumes_from_the_context_it_edits(self):
        image = parse_pe(build_fault_image(handler_code(RECOVERY_RVA, 1)))
        cpu = create_pe_cpu(image, return_from_entry=True)
        cpu.run(max_steps=200)
        self.assertTrue(cpu.halted)
        self.assertEqual(cpu.regs["rax"], 99)
        # The exception record describes the faulting instruction.
        self.assertIsNone(cpu.fault)

    def test_continue_search_leaves_the_fault_terminal(self):
        image = parse_pe(build_fault_image(handler_code(None, 0)))
        cpu = create_pe_cpu(image, return_from_entry=True)
        with self.assertRaises(CPUError):
            cpu.run(max_steps=200)
        self.assertIsNotNone(cpu.fault)

    def test_a_faulting_handler_does_not_hijack_the_original_error(self):
        image = parse_pe(build_fault_image(bytes.fromhex("0f 0b")))
        cpu = create_pe_cpu(image, return_from_entry=True)
        with self.assertRaises(CPUError):
            cpu.run(max_steps=200)
        self.assertIn("#ud", str(cpu.fault).lower())

    def test_an_unexpected_handler_result_ends_the_search(self):
        image = parse_pe(build_fault_image(handler_code(None, 2)))
        cpu = create_pe_cpu(image, return_from_entry=True)
        with self.assertRaises(CPUError):
            cpu.run(max_steps=200)

    def test_images_without_handlers_keep_the_plain_fault(self):
        image = parse_pe(build_image([(ENTRY_RVA, ENTRY_RVA + 0x10,
                                       struct.pack("<BBBB", 1, 0, 0, 0))],
                                     text=bytes.fromhex("0f 0b")))
        cpu = create_pe_cpu(image, return_from_entry=True)
        self.assertIsNone(cpu.fault_hook)
        with self.assertRaises(CPUError):
            cpu.run(max_steps=20)


if __name__ == "__main__":
    unittest.main()
