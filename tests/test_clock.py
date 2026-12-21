import struct
import tempfile
import unittest
from pathlib import Path

from pe_loader import parse_pe
from tests.test_cli import run_cli
from tests.test_tls import build_image
from xpider_emu.clock import QUERY_FREQUENCY, clock_services
from xpider_emu.cpu import CPU
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.sync import Blocked
from xpider_emu.threads import TICKS_PER_MILLISECOND, Scheduler


IAT_RVAS = {"GetTickCount64": 0x20A0, "Sleep": 0x20A8}
NAME_RVAS = (0x2100, 0x2120)
DLL_RVA = 0x20E0


def make_host():
    memory = Memory()
    memory.map(0x1000, 0x1000, "rw")
    cpu = CPU(memory, rip=0x1000)
    return cpu, memory


class ClockServiceTests(unittest.TestCase):
    def test_tick_count_and_performance_counters(self):
        cpu, memory = make_host()
        services = clock_services(cpu, None, memory)
        cpu.tsc = 12_345
        self.assertEqual(services[("kernel32.dll", "GetTickCount64")](),
                         12_345 // TICKS_PER_MILLISECOND)
        pointer = 0x1000
        self.assertEqual(
            services[("kernel32.dll", "QueryPerformanceCounter")](pointer), 1)
        self.assertEqual(int.from_bytes(memory.read(pointer, 8), "little"), 12_345)
        self.assertEqual(
            services[("kernel32.dll", "QueryPerformanceFrequency")](pointer), 1)
        self.assertEqual(int.from_bytes(memory.read(pointer, 8), "little"),
                         QUERY_FREQUENCY)
        self.assertEqual(
            services[("kernel32.dll", "QueryPerformanceCounter")](0), 0)

    def test_32_bit_tick_count_wraps_in_milliseconds(self):
        cpu, memory = make_host()
        services = clock_services(cpu, None, memory)
        tick32 = services[("kernel32.dll", "GetTickCount")]
        tick64 = services[("kernel32.dll", "GetTickCount64")]
        wrap = (1 << 32) * TICKS_PER_MILLISECOND
        for tsc, expected in ((wrap - 1, 0xFFFFFFFF), (wrap, 0),
                              (wrap + TICKS_PER_MILLISECOND, 1)):
            with self.subTest(tsc=tsc):
                cpu.tsc = tsc
                self.assertEqual(tick32(), expected)
                self.assertEqual(tick64(), tsc // TICKS_PER_MILLISECOND)

    def test_sleep_without_a_scheduler_is_a_no_op(self):
        cpu, memory = make_host()
        services = clock_services(cpu, None, memory)
        self.assertEqual(services[("kernel32.dll", "Sleep")](10), 0)


class SleepSchedulingTests(unittest.TestCase):
    def test_sleeper_wakes_when_the_clock_advances(self):
        memory = Memory()
        memory.map(0x1000, 0x1000, "rw")
        cpu = CPU(memory, rip=0x1000)
        scheduler = Scheduler(memory, cpu)
        scheduler.create_thread(0x1000)
        services = clock_services(cpu, scheduler, memory)
        sleep = services[("kernel32.dll", "Sleep")]
        cpu.tsc = 100
        with self.assertRaises(Blocked):
            sleep(2)                          # blocks and switches away
        self.assertTrue(scheduler.threads[0].blocked)
        self.assertEqual(scheduler.threads[0].sleeping_until,
                         100 + 2 * TICKS_PER_MILLISECOND)
        scheduler.wake_sleepers(100 + 2 * TICKS_PER_MILLISECOND)
        self.assertFalse(scheduler.threads[0].blocked)

    def test_a_lone_thread_never_sleeps_forever(self):
        memory = Memory()
        memory.map(0x1000, 0x1000, "rw")
        cpu = CPU(memory, rip=0x1000)
        scheduler = Scheduler(memory, cpu)
        services = clock_services(cpu, scheduler, memory)
        self.assertEqual(services[("kernel32.dll", "Sleep")](5), 0)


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
    call("GetTickCount64")
    emit("48 89 c3")                     # mov rbx, rax
    emit("b9 f4 01 00 00")               # mov ecx, 500
    emit("ff c9")                        # dec ecx
    emit("75 fc")                        # jnz back to dec
    call("GetTickCount64")
    emit("48 39 d8")                     # cmp rax, rbx
    emit("0f 93 c0")                     # setae al
    emit("0f b6 c0")                     # movzx eax, al
    emit("89 c6")                        # mov esi, eax
    emit("31 c9")                        # xor ecx, ecx
    call("Sleep")
    emit("89 f0")                        # mov eax, esi
    emit("f4")
    for at, next_offset, target in patches:
        code[at:at + 4] = (target - (0x1000 + next_offset)).to_bytes(
            4, "little", signed=True)
    return bytes(code)


def make_clock_pe(tick_symbol="GetTickCount64"):
    data = build_image(code=assemble_entry(), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98 + 112 + 8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, DLL_RVA, 0x20A0)
    for index, (symbol, rva) in enumerate(zip((tick_symbol, "Sleep"), NAME_RVAS)):
        struct.pack_into("<Q", data, 0x480 + index * 8, rva)
        struct.pack_into("<Q", data, 0x4A0 + index * 8, rva)
        offset = 0x400 + (rva - 0x2000)
        struct.pack_into("<H", data, offset, 0)
        data[offset + 2:offset + 2 + len(symbol) + 1] = (
            symbol.encode("ascii") + bytes(1))
    data[0x4E0:0x4ED] = b"kernel32.dll" + bytes(1)
    return data


class ClockRunnerTests(unittest.TestCase):
    def test_win32_all_enables_the_service_sets(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "clock.exe"
            path.write_bytes(make_clock_pe())
            enabled = run_cli("check-pe", str(path), "--win32-all")
            disabled = run_cli("check-pe", str(path))
        self.assertEqual(enabled.returncode, 0, enabled.stdout + enabled.stderr)
        self.assertNotEqual(disabled.returncode, 0)

    def test_guest_reads_a_monotonic_clock(self):
        for symbol in ("GetTickCount64", "GetTickCount"):
            with self.subTest(symbol=symbol):
                cpu = create_pe_cpu(parse_pe(make_clock_pe(symbol)),
                                    return_from_entry=True, win32_clock=True)
                cpu.run(max_steps=5000)
                self.assertEqual(cpu.regs["rax"], 1)

    def test_32_bit_tick_count_requires_clock_opt_in(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "clock32.exe"
            path.write_bytes(make_clock_pe("GetTickCount"))
            denied = run_cli("check-pe", str(path))
            enabled = run_cli("check-pe", str(path), "--win32-clock")
        self.assertNotEqual(denied.returncode, 0)
        self.assertIn("GetTickCount", denied.stdout + denied.stderr)
        self.assertEqual(enabled.returncode, 0, enabled.stdout + enabled.stderr)


if __name__ == "__main__":
    unittest.main()
