import struct
import unittest

from pe_loader import PEFormatError, parse_pe
from xpider_emu.cpu import StepLimitExceeded
from xpider_emu.pe_runner import (PEExecutionError, TEB_BASE, TLS_BLOCK_BASE,
                                  TLS_SLOTS_BASE, create_pe_cpu)
from xpider_emu.tls import describe_tls, parse_tls, tls_directory


TEXT_RVA = 0x1000
RDATA_RVA = 0x2000
DATA_RVA = 0x3000
IMAGE_BASE = 0x140000000
CALLBACKS_RVA = 0x2040
TEMPLATE_RVA = 0x2080
TEMPLATE = bytes((5, 0, 0, 0, 7, 0, 0, 0))

SECTIONS = (
    (b".text", TEXT_RVA, 0x200, 0x200, 0x60000020),
    (b".rdata", RDATA_RVA, 0x600, 0x400, 0x40000040),
    (b".data", DATA_RVA, 0x200, 0xA00, 0xC0000040),
)


def build_image(*, directory=(RDATA_RVA, 40), callbacks=None,
                callbacks_address=None, code=None, callback_code=None, **fields):
    """Build a PE32+ fixture with a TLS directory, .rdata and .data sections."""
    rdata = bytearray(0x600)
    data_section = bytearray(0x200)
    text = bytearray(bytes.fromhex("c3") if code is None else code)
    if callback_code:
        for index, blob in enumerate(callback_code):
            offset = 0x40 + index * 0x40
            text.extend(bytes(offset - len(text)))
            text[offset:offset + len(blob)] = blob
        if callbacks is None:
            callbacks = tuple(TEXT_RVA + 0x40 + index * 0x40
                              for index in range(len(callback_code)))
    if callbacks is None:
        callbacks = ()

    array = b"".join(struct.pack("<Q", IMAGE_BASE + value) for value in callbacks)
    array += struct.pack("<Q", 0)
    rdata[CALLBACKS_RVA - RDATA_RVA:CALLBACKS_RVA - RDATA_RVA + len(array)] = array
    rdata[TEMPLATE_RVA - RDATA_RVA:TEMPLATE_RVA - RDATA_RVA + len(TEMPLATE)] = TEMPLATE

    values = {
        "start": IMAGE_BASE + TEMPLATE_RVA,
        "end": IMAGE_BASE + TEMPLATE_RVA + len(TEMPLATE),
        "index": IMAGE_BASE + DATA_RVA,
        "callbacks": (IMAGE_BASE + CALLBACKS_RVA if callbacks_address is None
                      else callbacks_address),
        "zero_fill": 0,
        "characteristics": 0,
    }
    values.update(fields)
    struct.pack_into("<QQQQII", rdata, 0, values["start"], values["end"],
                     values["index"], values["callbacks"], values["zero_fill"],
                     values["characteristics"])

    size = max(raw + mapped for _, _, mapped, raw, _ in SECTIONS)
    data = bytearray(size)
    data[:2] = b"MZ"
    struct.pack_into("<I", data, 0x3c, 0x80)
    data[0x80:0x84] = b"PE" + bytes(2)
    struct.pack_into("<HHIIIHH", data, 0x84, 0x8664, len(SECTIONS), 0, 0, 0, 0xf0, 0x22)
    opt = 0x98
    struct.pack_into("<H", data, opt, 0x20b)
    struct.pack_into("<I", data, opt + 16, TEXT_RVA)
    struct.pack_into("<Q", data, opt + 24, IMAGE_BASE)
    struct.pack_into("<II", data, opt + 32, 0x1000, 0x200)
    struct.pack_into("<II", data, opt + 56, 0x4000, 0x200)
    struct.pack_into("<I", data, opt + 108, 16)
    struct.pack_into("<II", data, opt + 112 + 9 * 8, *directory)

    section = opt + 0xf0
    for name, rva, mapped, raw, characteristics in SECTIONS:
        data[section:section + 8] = name.ljust(8, bytes(1))
        struct.pack_into("<IIII", data, section + 8, mapped, rva, mapped, raw)
        struct.pack_into("<I", data, section + 36, characteristics)
        section += 40

    data[0x200:0x200 + len(text)] = text
    data[0x400:0x400 + len(rdata)] = rdata
    data[0xA00:0xA00 + len(data_section)] = data_section
    return data


class TLSParserTests(unittest.TestCase):
    def test_absent_directory_is_not_metadata(self):
        image = parse_pe(build_image(directory=(0, 0)))
        self.assertEqual(tls_directory(image), (0, 0))
        self.assertIsNone(parse_tls(image))
        self.assertEqual(describe_tls(image), "no TLS directory")

    def test_valid_directory_is_parsed(self):
        image = parse_pe(build_image(callbacks=(TEXT_RVA, TEXT_RVA + 4)))
        directory = parse_tls(image)
        self.assertEqual(directory.template_size, len(TEMPLATE))
        self.assertEqual(directory.callbacks,
                         (IMAGE_BASE + TEXT_RVA, IMAGE_BASE + TEXT_RVA + 4))
        self.assertEqual(directory.index_address, IMAGE_BASE + DATA_RVA)
        self.assertEqual(describe_tls(image), "8-byte template, 2 callbacks")

    def test_zero_fill_is_reported(self):
        image = parse_pe(build_image(zero_fill=64, callbacks=(TEXT_RVA,)))
        self.assertEqual(describe_tls(image),
                         "8-byte template, 64 bytes of zero fill, 1 callback")

    def test_rejects_malformed_metadata(self):
        cases = [
            (dict(directory=(RDATA_RVA, 39)), "truncated"),
            (dict(directory=(RDATA_RVA, 0)), "RVA but no size"),
            (dict(start=IMAGE_BASE + TEMPLATE_RVA + 8,
                  end=IMAGE_BASE + TEMPLATE_RVA), "inverted"),
            (dict(start=IMAGE_BASE + 0x9000, end=IMAGE_BASE + 0x9010),
             "outside the image"),
            (dict(index=IMAGE_BASE + TEXT_RVA), "not in a writable section"),
            (dict(callbacks=(DATA_RVA,)), "does not point into code"),
            (dict(callbacks_address=IMAGE_BASE + 0x9000), "outside the image"),
        ]
        for overrides, message in cases:
            with self.subTest(message=message):
                image = parse_pe(build_image(**overrides))
                with self.assertRaisesRegex(PEFormatError, message):
                    parse_tls(image)

    def test_rejects_unterminated_callback_array(self):
        data = build_image()
        # Fill the callback array region with self-pointers and no terminator.
        fill = struct.pack("<Q", IMAGE_BASE + TEXT_RVA) * 64
        start = 0x400 + CALLBACKS_RVA - RDATA_RVA
        data[start:start + len(fill)] = fill
        with self.assertRaisesRegex(PEFormatError, "unterminated"):
            parse_tls(parse_pe(data))

    def test_runner_installs_thread_local_storage(self):
        image = parse_pe(build_image())
        cpu = create_pe_cpu(image, return_from_entry=True)
        self.assertEqual(cpu.memory.read(TEB_BASE + 0x58, 8),
                         TLS_SLOTS_BASE.to_bytes(8, "little"))
        self.assertEqual(cpu.memory.read(TLS_SLOTS_BASE, 8),
                         TLS_BLOCK_BASE.to_bytes(8, "little"))
        self.assertEqual(cpu.memory.read(TLS_BLOCK_BASE, len(TEMPLATE)), TEMPLATE)
        self.assertEqual(cpu.memory.read(IMAGE_BASE + DATA_RVA, 4), bytes(4))

        # Guest code walks gs:[0x58] -> slot[0] -> template[0].
        code = bytes.fromhex("65 48 8b 04 25 58 00 00 00"   # mov rax, gs:[0x58]
                             "48 8b 00"                       # mov rax, [rax]
                             "8b 00"                          # mov eax, [rax]
                             "f4")
        cpu = create_pe_cpu(parse_pe(build_image(code=code)),
                            return_from_entry=True)
        cpu.run(max_steps=20)
        self.assertEqual(cpu.regs["rax"], 5)

    def test_compiler_thread_local_access_pattern(self):
        # The sequence MSVC emits for __declspec(thread): read _tls_index,
        # load the slot array from gs:[0x58], index it, then touch the block.
        code = bytes.fromhex(
            "8b 0d fa 1f 00 00"                # mov ecx, [_tls_index]
            "31 d2"                            # xor edx, edx
            "65 48 8b 04 25 58 00 00 00"       # mov rax, gs:[0x58]
            "48 8b 04 c8"                      # mov rax, [rax+rcx*8]
            "83 04 10 25"                      # add dword ptr [rax+rdx], 37
            "8b 04 10"                         # mov eax, [rax+rdx]
            "f4")
        cpu = create_pe_cpu(parse_pe(build_image(code=code)),
                            return_from_entry=True)
        cpu.run(max_steps=20)
        self.assertEqual(cpu.regs["rax"], 42)
        self.assertEqual(cpu.memory.read(TLS_BLOCK_BASE, 4), (42).to_bytes(4, "little"))

    def test_loader_stub_runs_callbacks_before_entry(self):
        # Callback: store RCX and RDX, then return. Entry returns the reason.
        callback = bytes.fromhex("48 89 0d b9 20 00 00"    # mov [0x3100], rcx
                                 "48 89 15 ba 20 00 00"    # mov [0x3108], rdx
                                 "48 89 25 bb 20 00 00"    # mov [0x3110], rsp
                                 "c3")
        entry = bytes.fromhex("8b 05 02 21 00 00"          # mov eax, [0x3108]
                              "c3")
        cpu = create_pe_cpu(parse_pe(build_image(code=entry,
                                                 callback_code=[callback])),
                            return_from_entry=True)
        cpu.run(max_steps=50)
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertEqual(cpu.memory.read(IMAGE_BASE + DATA_RVA + 0x100, 8),
                         IMAGE_BASE.to_bytes(8, "little"))
        # The callee sees the Windows x64 alignment: RSP is 8 mod 16.
        stack = int.from_bytes(
            cpu.memory.read(IMAGE_BASE + DATA_RVA + 0x110, 8), "little")
        self.assertEqual(stack & 0xF, 8)

    def test_callbacks_run_in_order_before_entry(self):
        first = bytes.fromhex("ff 05 ba 20 00 00" "c3")   # inc dword [0x3100]
        second = bytes.fromhex("ff 05 7a 20 00 00" "c3")  # inc dword [0x3100]
        entry = bytes.fromhex("8b 05 fa 20 00 00" "c3")   # mov eax, [0x3100]
        cpu = create_pe_cpu(parse_pe(build_image(code=entry,
                                                 callback_code=[first, second])),
                            return_from_entry=True)
        cpu.run(max_steps=50)
        self.assertEqual(cpu.regs["rax"], 2)

    def test_detach_callbacks_run_after_the_guest_halts(self):
        # Callback: store the reason, then bump the counter. Entry bumps the
        # counter and halts, so attach + entry + detach add up to three.
        callback = bytes.fromhex("48 89 15 c1 20 00 00"    # mov [0x3108], rdx
                                 "ff 05 b3 20 00 00"       # inc dword [0x3100]
                                 "c3")
        entry = bytes.fromhex("ff 05 fa 20 00 00"          # inc dword [0x3100]
                              "f4")
        cpu = create_pe_cpu(parse_pe(build_image(code=entry,
                                                 callback_code=[callback])))
        steps = cpu.run(max_steps=50)
        self.assertEqual(int.from_bytes(
            cpu.memory.read(IMAGE_BASE + DATA_RVA + 0x100, 4), "little"), 3)
        # The last reason code observed is DLL_PROCESS_DETACH.
        self.assertEqual(int.from_bytes(
            cpu.memory.read(IMAGE_BASE + DATA_RVA + 0x108, 8), "little"), 0)
        self.assertTrue(cpu.halted)
        self.assertGreater(steps, 3)

    def test_detach_callbacks_are_skipped_on_a_step_limit(self):
        callback = bytes.fromhex("ff 05 ba 20 00 00"       # inc dword [0x3100]
                                 "c3")
        entry = bytes.fromhex("eb fe")                     # jmp $
        cpu = create_pe_cpu(parse_pe(build_image(code=entry,
                                                 callback_code=[callback])))
        with self.assertRaises(StepLimitExceeded):
            cpu.run(max_steps=20)
        self.assertEqual(int.from_bytes(
            cpu.memory.read(IMAGE_BASE + DATA_RVA + 0x100, 4), "little"), 1)
        self.assertIsNotNone(cpu.exit_hook)

    def test_invalid_metadata_blocks_execution(self):
        image = parse_pe(build_image(index=IMAGE_BASE + TEXT_RVA))
        with self.assertRaisesRegex(PEExecutionError, "invalid TLS directory"):
            create_pe_cpu(image, return_from_entry=True)


if __name__ == "__main__":
    unittest.main()
