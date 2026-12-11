import random
import struct
import unittest

from pe_loader import PEFormatError, parse_pe
from xpider_emu.cpu import CPUError
from xpider_emu.pe_runner import PEExecutionError, create_pe_cpu
from xpider_emu.unwind import (UNWIND_FLAG_CHAIN_INFO,
                               UNWIND_FLAG_EXCEPTION_HANDLER,
                               describe_unwind, unwind_directory,
                               unwind_frames, unwind_functions)


TEXT_RVA = 0x1000
RDATA_RVA = 0x2000
RDATA_SIZE = 0x200


def build_image(entries=(), *, pdata_override=None, directory=None,
                text=b"\x90\xc3", rdata_size=RDATA_SIZE):
    """Build a tiny PE32+ fixture with an optional exception directory.

    ``entries`` holds ``(begin, end, unwind_info_bytes_or_None)`` triples; the
    unwind blobs are laid out right after the .pdata table. Nothing here is a
    real application.
    """
    table_size = 12 * len(entries)
    rdata = bytearray()
    table = bytearray()
    for begin, end, info in entries:
        if info is None:
            table += struct.pack("<III", begin, end, 0)
            continue
        while len(rdata) % 4:
            rdata.append(0)
        info_rva = RDATA_RVA + table_size + len(rdata)
        rdata += info
        table += struct.pack("<III", begin, end, info_rva)
    if pdata_override is not None:
        table = bytearray(pdata_override)
    assert len(table) + len(rdata) <= rdata_size

    if directory is None:
        directory = (RDATA_RVA, len(table)) if table else (0, 0)

    data = bytearray(0x400 + rdata_size)
    data[:2] = b"MZ"
    struct.pack_into("<I", data, 0x3c, 0x80)
    data[0x80:0x84] = b"PE\0\0"
    struct.pack_into("<HHIIIHH", data, 0x84, 0x8664, 2, 0, 0, 0, 0xf0, 0x22)
    opt = 0x98
    struct.pack_into("<H", data, opt, 0x20b)
    struct.pack_into("<I", data, opt + 16, TEXT_RVA)
    struct.pack_into("<Q", data, opt + 24, 0x140000000)
    struct.pack_into("<II", data, opt + 32, 0x1000, 0x200)
    struct.pack_into("<II", data, opt + 56, 0x3000, 0x200)
    struct.pack_into("<I", data, opt + 108, 16)
    struct.pack_into("<II", data, opt + 112 + 3 * 8, *directory)

    section = opt + 0xf0
    data[section:section + 8] = b".text\0\0\0"
    struct.pack_into("<IIII", data, section + 8, 0x100, TEXT_RVA, 0x200, 0x200)
    struct.pack_into("<I", data, section + 36, 0x60000020)
    section += 40
    data[section:section + 8] = b".rdata\0\0"
    struct.pack_into("<IIII", data, section + 8, rdata_size, RDATA_RVA,
                     rdata_size, 0x400)
    struct.pack_into("<I", data, section + 36, 0x40000040)

    data[0x200:0x200 + len(text)] = text
    data[0x400:0x400 + len(table)] = table
    data[0x400 + table_size:0x400 + table_size + len(rdata)] = rdata
    return data


def unwind_info(*codes, version=1, flags=0, prolog=4, frame=0, extra=b""):
    """Assemble an UNWIND_INFO header plus the given 16-bit code slots."""
    payload = b"".join(struct.pack("<H", offset | (operation << 8))
                       for offset, operation in codes)
    payload += bytes(-len(payload) % 4)   # the ABI pads before the handler RVA
    return struct.pack("<BBBB", version | (flags << 3), prolog,
                       len(codes), frame) + payload + extra


class UnwindParserTests(unittest.TestCase):
    def test_absent_directory_is_not_metadata(self):
        image = parse_pe(build_image())
        self.assertEqual(unwind_directory(image), (0, 0))
        self.assertEqual(unwind_functions(image), ())
        self.assertEqual(describe_unwind(image), "no unwind metadata")

    def test_valid_function_with_codes(self):
        info = unwind_info((3, 0x00), (1, 0x22))
        image = parse_pe(build_image([(TEXT_RVA, TEXT_RVA + 16, info)]))
        self.assertEqual(unwind_directory(image), (RDATA_RVA, 12))
        functions = unwind_functions(image)
        self.assertEqual(len(functions), 1)
        function = functions[0]
        self.assertEqual((function.begin_address, function.end_address),
                         (TEXT_RVA, TEXT_RVA + 16))
        self.assertEqual(function.info.version, 1)
        self.assertEqual(function.info.prolog_size, 4)
        self.assertEqual(function.info.frame_register, 0)
        self.assertEqual([(code.offset, code.name, code.info)
                          for code in function.info.codes],
                         [(3, "PUSH_NONVOL", 0), (1, "ALLOC_SMALL", 2)])
        self.assertFalse(function.info.has_handler)
        self.assertEqual(describe_unwind(image), "1 runtime function, version 1")

    def test_alloc_large_consumes_two_operand_slots(self):
        raw = (struct.pack("<BBBB", 1, 8, 5, 0)
               + struct.pack("<HH", 7 | (0x00 << 8), 6 | (0x11 << 8))
               + struct.pack("<HH", 0x1234, 0x5678)
               + struct.pack("<H", 1 | (0x22 << 8)))
        image = parse_pe(build_image([(TEXT_RVA, TEXT_RVA + 32, raw)]))
        codes = unwind_functions(image)[0].info.codes
        self.assertEqual([(code.offset, code.name, code.info) for code in codes],
                         [(7, "PUSH_NONVOL", 0), (6, "ALLOC_LARGE", 1),
                          (1, "ALLOC_SMALL", 2)])
        self.assertEqual(codes[1].operands, (0x1234, 0x5678))
        self.assertEqual(codes[0].operands, ())

    def test_handler_flags_are_reported(self):
        info = unwind_info((3, 0x00), flags=UNWIND_FLAG_EXCEPTION_HANDLER,
                           extra=struct.pack("<I", 0x1234))
        image = parse_pe(build_image([(TEXT_RVA, TEXT_RVA + 16, info)]))
        function = unwind_functions(image)[0]
        self.assertTrue(function.info.has_handler)
        self.assertEqual(describe_unwind(image),
                         "1 runtime function, version 1, 1 with handlers")

    def test_chained_info_is_followed(self):
        leaf = unwind_info((3, 0x00))
        chained_info = (struct.pack("<BBBB", 1 | (UNWIND_FLAG_CHAIN_INFO << 3), 2, 1, 0)
                        + struct.pack("<H", 0x0001) + b"\0\0")
        # Append the chained RUNTIME_FUNCTION, pointing at the leaf blob.
        leaf_rva = RDATA_RVA + 24 + len(chained_info) + 12
        chained_info += struct.pack("<III", TEXT_RVA + 8, TEXT_RVA + 16, leaf_rva)
        image = parse_pe(build_image([(TEXT_RVA, TEXT_RVA + 16, chained_info),
                                      (TEXT_RVA + 8, TEXT_RVA + 16, leaf)]))
        function = unwind_functions(image)[0]
        self.assertIsNotNone(function.info.chained)
        self.assertEqual(function.info.chained.begin_address, TEXT_RVA + 8)
        self.assertEqual(function.info.chained.info.prolog_size, 4)

    def patch_directory(self, image, size):
        data = bytearray(image._source)
        struct.pack_into("<II", data, 0x98 + 112 + 3 * 8, RDATA_RVA, size)
        return parse_pe(data)

    def test_rejects_malformed_directory(self):
        info = unwind_info((3, 0x00))
        image = parse_pe(build_image([(TEXT_RVA, TEXT_RVA + 16, info)]))
        for size, message in ((13, "not a multiple of 12"),
                              (0x1800, "extends beyond the image")):
            with self.subTest(size=size):
                with self.assertRaisesRegex(PEFormatError, message):
                    unwind_functions(self.patch_directory(image, size))
        with self.assertRaisesRegex(PEFormatError, "RVA but no size"):
            unwind_functions(parse_pe(build_image(directory=(RDATA_RVA, 0))))

    def test_rejects_inconsistent_functions(self):
        cases = [
            ((TEXT_RVA, TEXT_RVA, unwind_info()), "empty or inverted"),
            ((TEXT_RVA, 0x3000, unwind_info()), "leaves its section"),
            ((0x1800, 0x1900, unwind_info()), "does not start in an executable"),
            ((TEXT_RVA, TEXT_RVA + 16, unwind_info(version=3)),
             "unsupported unwind info version"),
            ((TEXT_RVA, TEXT_RVA + 16, unwind_info((3, 0x00), prolog=0)),
             "empty prolog"),
            ((TEXT_RVA, TEXT_RVA + 16, unwind_info((9, 0x00), prolog=4)),
             "outside the 4-byte prolog"),
            ((TEXT_RVA, TEXT_RVA + 16, unwind_info((1, 0x00), (3, 0x00))),
             "not in descending prolog order"),
            ((TEXT_RVA, TEXT_RVA + 16, unwind_info((3, 0x21))),
             "invalid unwind operation 1 with info 2"),
            ((TEXT_RVA, TEXT_RVA + 16,
              struct.pack("<BBBB", 1, 4, 1, 0) + struct.pack("<H", 3 | (0x44 << 8))),
             "overruns the code array"),
        ]
        for (begin, end, info), message in cases:
            with self.subTest(message=message):
                image = parse_pe(build_image([(begin, end, info)]))
                with self.assertRaisesRegex(PEFormatError, message):
                    unwind_functions(image)

    def test_rejects_chained_function_outside_parent(self):
        chained = (struct.pack("<BBBB", 1 | (UNWIND_FLAG_CHAIN_INFO << 3), 2, 0, 0)
                   + struct.pack("<III", TEXT_RVA + 0x40, TEXT_RVA + 0x60, 0))
        image = parse_pe(build_image([(TEXT_RVA, TEXT_RVA + 16, chained),
                                      (TEXT_RVA + 0x40, TEXT_RVA + 0x60, unwind_info())]))
        with self.assertRaisesRegex(PEFormatError, "outside its parent"):
            unwind_functions(image)

    def test_fuzzed_metadata_only_raises_format_errors(self):
        rng = random.Random(1234)
        for _ in range(200):
            info = bytes(rng.randrange(256) for _ in range(rng.randrange(1, 40)))
            image = parse_pe(build_image([(TEXT_RVA, TEXT_RVA + 16, info)]))
            try:
                unwind_functions(image)
            except PEFormatError:
                pass
        for _ in range(100):
            table = bytes(rng.randrange(256) for _ in range(12 * rng.randrange(1, 4)))
            image = parse_pe(build_image(pdata_override=table))
            try:
                unwind_functions(image)
            except PEFormatError:
                pass

    def test_unwind_frames_walk_a_call_chain(self):
        text = bytearray(b"\x90" * 0x100)
        text[0:5] = bytes.fromhex("e8 4b 00 00 00")   # call 0x1050
        text[5] = 0xC3                               # ret
        text[0x50:0x54] = bytes.fromhex("48 83 ec 28")
        text[0x54:0x56] = bytes.fromhex("0f 0b")      # ud2
        image = parse_pe(build_image(
            [(TEXT_RVA, TEXT_RVA + 0x10, struct.pack("<BBBB", 1, 0, 0, 0)),
             (TEXT_RVA + 0x50, TEXT_RVA + 0x60,
              struct.pack("<BBBB", 1, 4, 1, 0)
              + struct.pack("<H", 4 | (0x42 << 8)))],
            text=bytes(text)))
        cpu = create_pe_cpu(image, return_from_entry=True)
        with self.assertRaises(CPUError):
            cpu.run(max_steps=100)
        self.assertEqual(cpu.last_instruction_address, 0x140001054)
        frames = unwind_frames(
            unwind_functions(image), load_base=0x140000000,
            image_size=image.size_of_image,
            rip=cpu.last_instruction_address, rsp=cpu.regs["rsp"],
            read_qword=lambda address: int.from_bytes(
                cpu.memory.read(address, 8), "little"))
        self.assertEqual([frame.range for frame in frames],
                         ["0x1050-0x1060", "0x1000-0x1010",
                          "outside known functions"])

    def test_unwind_frames_follow_a_frame_pointer(self):
        text = bytearray(bytes([0x90]) * 0x100)
        text[0:5] = bytes.fromhex("e8 4b 00 00 00")      # call 0x1050
        text[5] = 0xC3                                  # ret
        # push rbp; mov rbp, rsp; sub rsp, 0x20; ud2
        text[0x50:0x5A] = bytes.fromhex("55 48 89 e5 48 83 ec 20 0f 0b")
        info = (struct.pack("<BBBB", 1, 8, 3, 0x05)     # prolog 8, frame rbp
                + struct.pack("<HHH", 8 | (0x32 << 8),   # alloc_small 32
                              4 | (0x03 << 8),          # set_fpreg
                              1 | (0x50 << 8)))         # push rbp
        image = parse_pe(build_image(
            [(TEXT_RVA, TEXT_RVA + 0x10, struct.pack("<BBBB", 1, 0, 0, 0)),
             (TEXT_RVA + 0x50, TEXT_RVA + 0x60, info)],
            text=bytes(text)))
        cpu = create_pe_cpu(image, return_from_entry=True)
        with self.assertRaises(CPUError):
            cpu.run(max_steps=100)
        functions = unwind_functions(image)

        def walk(registers):
            return unwind_frames(
                functions, load_base=0x140000000,
                image_size=image.size_of_image,
                rip=cpu.last_instruction_address, rsp=cpu.regs["rsp"],
                read_qword=lambda address: int.from_bytes(
                    cpu.memory.read(address, 8), "little"),
                registers=registers)

        self.assertEqual([frame.range for frame in walk(dict(cpu.regs))],
                         ["0x1050-0x1060", "0x1000-0x1010",
                          "outside known functions"])
        # Without the frame register the walk stops at the faulting frame.
        self.assertEqual([frame.range for frame in walk(None)],
                         ["0x1050-0x1060"])

    def test_runner_accepts_valid_metadata_and_rejects_invalid(self):
        info = unwind_info((3, 0x00))
        cpu = create_pe_cpu(parse_pe(build_image(
            [(TEXT_RVA, TEXT_RVA + 16, info)])), return_from_entry=True)
        from xpider_emu.pe_runner import STACK_BASE, STACK_SIZE
        self.assertEqual(cpu.regs["rsp"], STACK_BASE + STACK_SIZE - 40)

        broken = parse_pe(build_image([(TEXT_RVA, TEXT_RVA, unwind_info())]))
        with self.assertRaisesRegex(PEExecutionError, "invalid exception directory"):
            create_pe_cpu(broken, return_from_entry=True)

        # The explicit opt-out keeps the previous behavior for test fixtures.
        cpu = create_pe_cpu(broken, return_from_entry=True,
                            ignore_exception_directory=True)
        self.assertEqual(cpu.rip, 0x140001000)


if __name__ == "__main__":
    unittest.main()
