"""Build and run a synthetic PE calling a deliberately invented service.

Run from the project root with ``python -m examples.import_service_demo``.
This is an educational fixture, not an Xbox executable or Xbox API.
"""

import struct

from pe_loader import parse_pe
from xpider_emu.host_services import GuestMemoryService
from xpider_emu.pe_runner import create_pe_cpu


def make_example_pe() -> bytes:
    """Create a tiny AMD64 PE image with one import and no external files."""
    data = bytearray(0x400)
    data[:2] = b"MZ"
    struct.pack_into("<I", data, 0x3C, 0x80)
    data[0x80:0x84] = b"PE\0\0"
    struct.pack_into("<HHIIIHH", data, 0x84, 0x8664, 1, 0, 0, 0, 0xF0, 0x22)
    opt = 0x98
    struct.pack_into("<H", data, opt, 0x20B)
    struct.pack_into("<I", data, opt + 16, 0x1000)
    struct.pack_into("<Q", data, opt + 24, 0x140000000)
    struct.pack_into("<II", data, opt + 32, 0x1000, 0x200)
    struct.pack_into("<II", data, opt + 56, 0x2000, 0x200)
    struct.pack_into("<I", data, opt + 108, 16)
    # Import descriptors and IAT are inside the read/execute section.
    struct.pack_into("<II", data, opt + 112 + 8, 0x1040, 40)
    struct.pack_into("<II", data, opt + 112 + 12 * 8, 0x10A0, 16)
    section = opt + 0xF0
    data[section:section + 8] = b".text\0\0\0"
    struct.pack_into("<IIII", data, section + 8, 0x300, 0x1000, 0x200, 0x200)
    struct.pack_into("<I", data, section + 36, 0x60000020)

    # sub rsp,40; mov rcx,rsp; mov edx,5; call [rip+0x8e]; add rsp,40; hlt.
    # The 40 bytes reserve the 32-byte home area and keep RSP 16-aligned for
    # the call, because the entry point starts with RSP = 8 mod 16.
    code = bytes.fromhex("48 83 ec 28 48 89 e1 ba 05 00 00 00 ff 15 8e 00 00 00 48 83 c4 28 f4")
    data[0x200:0x200 + len(code)] = code
    struct.pack_into("<IIIII", data, 0x240, 0x1080, 0, 0, 0x10C0, 0x10A0)
    struct.pack_into("<QQ", data, 0x280, 0x10D0, 0)
    struct.pack_into("<QQ", data, 0x2A0, 0x10D0, 0)
    data[0x2C0:0x2CD] = b"example.dll\0\0"
    struct.pack_into("<H", data, 0x2D0, 0)
    data[0x2D2:0x2DE] = b"WriteHello\0\0"
    return bytes(data)


def main() -> int:
    def write_hello(memory, address, size, _unused1, _unused2):
        message = b"hello"
        if size < len(message):
            return 0
        memory.write(address, message)
        return len(message)

    image = parse_pe(make_example_pe())
    services = {("example.dll", "WriteHello"): GuestMemoryService(write_hello)}
    cpu = create_pe_cpu(image, services)
    initial_rsp = cpu.regs["rsp"]
    steps = cpu.run(max_steps=100)
    guest_output = cpu.memory.read(initial_rsp - 40, 5)
    if cpu.regs["rax"] != 5 or guest_output != b"hello" or cpu.regs["rsp"] != initial_rsp:
        raise RuntimeError("synthetic PE example produced an unexpected result")
    print("Synthetic PE import example completed")
    print(f"Guest memory: {guest_output.decode('ascii')}")
    print(f"Return value: {cpu.regs['rax']}")
    print(f"Instructions: {steps}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
