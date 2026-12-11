import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image
from xpider_emu.heap import (GRANULARITY, HEAP_BASE, HEAP_SIZE, GuestHeap,
                             memory_services)
from xpider_emu.memory import Memory, MemoryFault
from xpider_emu.pe_runner import create_pe_cpu


IAT_RVAS = {"VirtualAlloc": 0x20A0, "VirtualFree": 0x20A8}
NAME_RVAS = {"VirtualAlloc": 0x2100, "VirtualFree": 0x2120}
DLL_RVA = 0x20E0


class HeapTests(unittest.TestCase):
    def test_allocate_write_free_and_reuse(self):
        memory = Memory()
        heap = GuestHeap(memory)
        first = heap.allocate(size=0x1000)
        self.assertEqual(first, HEAP_BASE)
        self.assertEqual(first % GRANULARITY, 0)
        memory.write(first, b"hello")
        self.assertEqual(memory.read(first, 5), b"hello")
        second = heap.allocate(size=0x2000)
        self.assertEqual(second, first + GRANULARITY)
        self.assertEqual(heap.release(second), 1)
        self.assertEqual(heap.release(second), 0)
        with self.assertRaises(MemoryFault):
            memory.read(second, 1)
        self.assertEqual(heap.allocate(size=0x2000), second)   # reused

    def test_requested_address_and_alignment(self):
        memory = Memory()
        heap = GuestHeap(memory)
        target = HEAP_BASE + 0x100000
        self.assertEqual(heap.allocate(address=target, size=0x100), target)
        self.assertEqual(heap.allocate(address=target + 1), 0)        # misaligned
        self.assertEqual(heap.allocate(address=HEAP_BASE + 0x100), 0)  # inside
        self.assertEqual(heap.allocate(address=HEAP_BASE + HEAP_SIZE), 0)

    def test_limits_and_release(self):
        memory = Memory()
        heap = GuestHeap(memory)
        self.assertEqual(heap.allocate(size=HEAP_SIZE + 1), 0)
        self.assertEqual(heap.allocate(size=-1), 0)
        block = heap.allocate(size=HEAP_SIZE)
        self.assertEqual(block, HEAP_BASE)
        self.assertEqual(heap.allocate(size=GRANULARITY), 0)          # exhausted
        self.assertEqual(heap.release(block), 1)
        self.assertEqual(heap.allocate(size=HEAP_SIZE), HEAP_BASE)

    def test_services_allocate_and_release(self):
        memory = Memory()
        heap = GuestHeap(memory)
        services = memory_services(heap)
        allocate = services[("kernel32.dll", "VirtualAlloc")]
        free = services[("kernel32.dll", "VirtualFree")]
        base = allocate(0, 0x1000, 0x3000, 4)
        self.assertEqual(base, HEAP_BASE)
        self.assertEqual(free(base, 0, 0x8000), 1)
        self.assertEqual(heap.live_regions, ())


def assemble_entry():
    code = bytearray()
    patches = []

    def emit(data):
        code.extend(bytes.fromhex(data))

    def call(name):
        start = len(code)
        emit("ff 15")
        at = len(code)
        code.extend(bytes(4))
        patches.append((at, start + 6, IAT_RVAS[name]))

    emit("48 83 ec 28")
    emit("31 c9")                       # address = 0
    emit("ba 00 10 00 00")              # size = 0x1000
    emit("41 b8 00 30 00 00")           # MEM_COMMIT | MEM_RESERVE
    emit("41 b9 04 00 00 00")           # PAGE_READWRITE
    call("VirtualAlloc")
    emit("48 89 c3")                    # mov rbx, rax
    emit("c7 03 78 56 34 12")           # mov dword [rbx], 0x12345678
    emit("44 8b 23")                    # mov r12d, [rbx]
    emit("48 89 d9")                    # mov rcx, rbx
    emit("31 d2 45 31 c0")              # size, type = 0
    call("VirtualFree")
    emit("44 89 e0")                    # mov eax, r12d
    emit("f4")
    for at, next_offset, target in patches:
        code[at:at + 4] = (target - (0x1000 + next_offset)).to_bytes(
            4, "little", signed=True)
    return bytes(code)


def make_heap_pe():
    data = build_image(code=assemble_entry(), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98 + 112 + 8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, DLL_RVA, 0x20A0)
    for index, symbol in enumerate(IAT_RVAS):
        struct.pack_into("<Q", data, 0x480 + index * 8, NAME_RVAS[symbol])
        struct.pack_into("<Q", data, 0x4A0 + index * 8, NAME_RVAS[symbol])
        offset = 0x400 + (NAME_RVAS[symbol] - 0x2000)
        struct.pack_into("<H", data, offset, 0)
        data[offset + 2:offset + 2 + len(symbol) + 1] = (
            symbol.encode("ascii") + bytes(1))
    data[0x4E0:0x4ED] = b"kernel32.dll" + bytes(1)
    return data


class HeapRunnerTests(unittest.TestCase):
    def test_guest_allocates_writes_reads_and_frees(self):
        cpu = create_pe_cpu(parse_pe(make_heap_pe()), return_from_entry=True,
                            win32_memory=True)
        cpu.run(max_steps=500)
        self.assertEqual(cpu.regs["rax"], 0x12345678)
        self.assertEqual(cpu.heap.live_regions, ())


if __name__ == "__main__":
    unittest.main()
