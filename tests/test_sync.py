import struct
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path

from pe_loader import parse_pe
from tests.test_cli import run_cli
from tests.test_tls import build_image
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.memory import Memory
from xpider_emu.cpu import CPUError, StepLimitExceeded
from xpider_emu.threads import TICKS_PER_MILLISECOND
from xpider_emu.sync import (MAX_HANDLES_PER_WAIT, MAX_OBJECTS, WAIT_FAILED,
                             WAIT_OBJECT_0, WAIT_TIMEOUT, Blocked, EventTable,
                             Mutex, Semaphore, event_services)


IMAGE_BASE = 0x140000000
FLAG_RVA = 0x3100
WAIT_RESULT_RVA = 0x3110
WORKER_RVA = 0x1100
IAT_RVAS = {"CreateEventW": 0x20B0, "CreateThread": 0x20B8,
            "SetEvent": 0x20C0, "WaitForSingleObject": 0x20C8}
ILT_RVA = 0x2080
DLL_RVA = 0x20E0
NAME_RVAS = {"CreateEventW": 0x2100, "CreateThread": 0x2120,
             "SetEvent": 0x2140, "WaitForSingleObject": 0x2160}

def assemble_entry(worker_va: int, timeout=0xFFFFFFFF, record_wait=False):
    """Assemble the fixture entry, computing RIP-relative fixups."""
    code = bytearray()
    patches = []

    def emit(data: str) -> None:
        code.extend(bytes.fromhex(data))

    def call(name: str) -> None:
        start = len(code)
        emit("ff 15")
        disp_at = len(code)
        code.extend(bytes(4))
        patches.append((disp_at, start + 6, IAT_RVAS[name]))

    def load_flag(prefix: str, tail: str = "") -> None:
        start = len(code)
        emit(prefix)
        disp_at = len(code)
        code.extend(bytes(4))
        code.extend(bytes.fromhex(tail))
        patches.append((disp_at, start + len(bytes.fromhex(prefix)) + 4
                        + len(bytes.fromhex(tail)), FLAG_RVA))

    emit("48 83 ec 38")
    emit("31 c9 31 d2 45 31 c0 45 31 c9")
    call("CreateEventW")
    emit("48 89 c3")
    emit("31 c9 31 d2")
    emit(f"49 b8 {worker_va.to_bytes(8, 'little').hex()}")
    emit("49 89 d9")
    emit("48 c7 44 24 20 00 00 00 00 48 c7 44 24 28 00 00 00 00")
    call("CreateThread")
    emit("48 89 d9")
    emit("ba " + timeout.to_bytes(4, "little").hex())
    call("WaitForSingleObject")
    if record_wait:
        start = len(code)
        emit("89 05 00 00 00 00")
        patches.append((start + 2, start + 6, WAIT_RESULT_RVA))
    load_flag("8b 05")
    emit("f4")
    return code, patches


def assemble_worker(delay=0, signal=True):
    code = bytearray()
    patches = []

    def emit(data: str) -> None:
        code.extend(bytes.fromhex(data))

    def call(name: str) -> None:
        start = len(code)
        emit("ff 15")
        disp_at = len(code)
        code.extend(bytes(4))
        patches.append((disp_at, start + 6, IAT_RVAS[name]))

    emit("48 83 ec 28")
    if delay:
        emit("b8 " + delay.to_bytes(4, "little").hex() + " ff c8 75 fc")
    if signal:
        call("SetEvent")
    start = len(code)
    emit("c7 05")
    disp_at = len(code)
    code.extend(bytes(4))
    code.extend(bytes.fromhex("01 00 00 00"))
    patches.append((disp_at, start + 10, FLAG_RVA))
    emit("48 83 c4 28")
    emit("c3")
    return code, patches


def apply_patches(code, patches, base_rva):
    for disp_at, next_offset, target in patches:
        displacement = target - (base_rva + next_offset)
        code[disp_at:disp_at + 4] = displacement.to_bytes(4, "little", signed=True)


def make_sync_pe(timeout=0xFFFFFFFF, delay=0, record_wait=False, signal=True):
    """Build a fixture that waits on an event set by a worker thread."""
    text = bytearray(bytes([0x90]) * 0x200)
    entry, entry_patches = assemble_entry(IMAGE_BASE + WORKER_RVA, timeout, record_wait)
    apply_patches(entry, entry_patches, 0x1000)
    text[0:len(entry)] = entry
    worker, worker_patches = assemble_worker(delay, signal)
    apply_patches(worker, worker_patches, WORKER_RVA)
    offset = WORKER_RVA - 0x1000
    text[offset:offset + len(worker)] = worker

    data = build_image(code=bytes(text), callbacks=(), directory=(0, 0))
    names = list(IAT_RVAS)
    struct.pack_into("<II", data, 0x98 + 112 + 8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, ILT_RVA, 0, 0, DLL_RVA,
                     IAT_RVAS[names[0]])
    for index, name in enumerate(names):
        struct.pack_into("<Q", data, 0x480 + index * 8, NAME_RVAS[name])
        struct.pack_into("<Q", data, 0x4B0 + index * 8, NAME_RVAS[name])
        target = NAME_RVAS[name]
        offset = 0x400 + (target - 0x2000)
        struct.pack_into("<H", data, offset, 0)
        data[offset + 2:offset + 2 + len(name) + 1] = name.encode("ascii") + b"\0"
    data[0x4E0:0x4ED] = b"kernel32.dll\0"
    return data


class EventTableTests(unittest.TestCase):
    class FakeScheduler:
        def __init__(self):
            self.index = 0
            self.cpu = SimpleNamespace(tsc=0)
            self.threads = [SimpleNamespace(waiting_until=None) for _ in range(2)]
            self.woken = []
            self.blocked = False
            self.switches = 0
            self.halt_observers = []

        def add_halt_observer(self, callback):
            self.halt_observers.append(callback)

        def block_current(self):
            self.blocked = True

        def switch(self):
            self.switches += 1
            return False

        def wake(self, index):
            self.woken.append(index)

    def test_manual_and_auto_reset_semantics(self):
        table = EventTable(self.FakeScheduler())
        manual = table.create(manual_reset=True, signaled=False)
        auto = table.create(manual_reset=False, signaled=True)
        self.assertEqual(table.wait(auto, 0), WAIT_OBJECT_0)
        self.assertEqual(table.wait(auto, 0), WAIT_TIMEOUT)     # consumed
        self.assertEqual(table.wait(manual, 0), WAIT_TIMEOUT)
        self.assertEqual(table.set(manual), 1)
        self.assertEqual(table.wait(manual, 0), WAIT_OBJECT_0)
        self.assertEqual(table.wait(manual, 0), WAIT_OBJECT_0)  # stays set
        self.assertEqual(table.reset(manual), 1)
        self.assertEqual(table.wait(manual, 0), WAIT_TIMEOUT)

    def test_blocking_wait_registers_the_thread(self):
        scheduler = self.FakeScheduler()
        table = EventTable(scheduler)
        handle = table.create()
        with self.assertRaises(Blocked):
            table.wait(handle, 100)
        event = table.get(handle)
        self.assertEqual(event.waiters, {0})
        table.set(handle)
        self.assertEqual(scheduler.woken, [0])
        self.assertEqual(event.waiters, set())

    def test_invalid_handles_and_limits(self):
        table = EventTable(self.FakeScheduler())
        self.assertEqual(table.wait(99, 0), WAIT_FAILED)
        self.assertEqual(table.set(99), 0)
        self.assertEqual(table.reset(99), 0)
        handles = [table.create() for _ in range(MAX_OBJECTS)]
        self.assertTrue(all(handles))
        self.assertEqual(table.create(), 0)


    def test_close_releases_capacity_and_never_reuses_handle(self):
        table = EventTable(self.FakeScheduler())
        handles = [table.create() for _ in range(MAX_OBJECTS)]
        self.assertEqual(table.create(), 0)
        self.assertEqual(table.close(handles[0]), 1)
        self.assertEqual(table.close(handles[0]), 0)
        self.assertEqual(table.wait(handles[0], 0), WAIT_FAILED)
        new = table.create_mutex()
        self.assertGreater(new, max(handles))
        self.assertEqual(table.close(new), 1)
        semaphore = table.create_semaphore(1, 2)
        self.assertEqual(table.close(semaphore), 1)
        self.assertEqual(table.release_semaphore(semaphore, 1), None)

    def test_mutex_is_owned_and_recursive(self):
        table = EventTable(self.FakeScheduler())
        handle = table.create_mutex()
        self.assertEqual(table.wait(handle, 0), WAIT_OBJECT_0)
        self.assertEqual(table.wait(handle, 0), WAIT_OBJECT_0)   # recursion
        self.assertEqual(table.release_mutex(handle), 1)
        self.assertEqual(table.release_mutex(handle), 1)
        self.assertEqual(table.release_mutex(handle), 0)         # not owned
        self.assertEqual(table.wait(handle, 0), WAIT_OBJECT_0)

    def test_mutex_blocks_another_thread(self):
        scheduler = self.FakeScheduler()
        table = EventTable(scheduler)
        handle = table.create_mutex()
        table.wait(handle, 0)                     # thread 0 owns it
        scheduler.index = 1
        self.assertEqual(table.wait(handle, 0), WAIT_TIMEOUT)
        with self.assertRaises(Blocked):
            table.wait(handle, 100)
        self.assertEqual(table.get(handle).waiters, {1})
        scheduler.index = 0
        self.assertEqual(table.release_mutex(handle), 1)
        self.assertEqual(scheduler.woken, [1])
        scheduler.index = 1
        self.assertEqual(table.wait(handle, 0), WAIT_OBJECT_0)

    def test_semaphore_counts_and_maximum(self):
        table = EventTable(self.FakeScheduler())
        handle = table.create_semaphore(2, 3)
        self.assertEqual(table.wait(handle, 0), WAIT_OBJECT_0)
        self.assertEqual(table.wait(handle, 0), WAIT_OBJECT_0)
        self.assertEqual(table.wait(handle, 0), WAIT_TIMEOUT)
        self.assertEqual(table.release_semaphore(handle, 4), None)   # above max
        self.assertEqual(table.release_semaphore(handle, -1), None)
        self.assertEqual(table.release_semaphore(handle, 1), 0)      # previous
        self.assertEqual(table.wait(handle, 0), WAIT_OBJECT_0)
        self.assertEqual(table.create_semaphore(5, 2), 0)            # bad range

    def test_wait_multiple_first_and_all(self):
        table = EventTable(self.FakeScheduler())
        first = table.create(manual_reset=True, signaled=True)
        second = table.create()
        self.assertEqual(table.wait_multiple([first, second], False, 0),
                         WAIT_OBJECT_0)
        self.assertEqual(table.wait_multiple([second, first], False, 0),
                         WAIT_OBJECT_0 + 1)
        self.assertEqual(table.wait_multiple([first, second], True, 0),
                         WAIT_TIMEOUT)
        self.assertEqual(table.set(first), 1)
        self.assertEqual(table.set(second), 1)
        self.assertEqual(table.wait_multiple([first, second], True, 0),
                         WAIT_OBJECT_0)
        self.assertEqual(table.wait_multiple([], False, 0), 0xFFFFFFFF)
        self.assertEqual(table.wait_multiple([first, 99], False, 0), 0xFFFFFFFF)


    def test_wait_all_rejects_duplicate_handles_without_consuming_objects(self):
        table = EventTable(self.FakeScheduler())
        semaphore = table.create_semaphore(1, 2)
        event = table.create(signaled=True)
        for wait_all in (False, True):
            self.assertEqual(table.wait_multiple([semaphore, semaphore], wait_all), WAIT_FAILED)
        self.assertEqual(table.wait_multiple([semaphore, 99], True), WAIT_FAILED)
        self.assertEqual(table.get(semaphore).count, 1)
        self.assertEqual(table.wait_multiple([event, semaphore], True), WAIT_OBJECT_0)
        self.assertEqual(table.get(semaphore).count, 0)
        self.assertFalse(table.get(event).signaled)

    def test_finite_wait_keeps_deadline_across_partial_wakes(self):
        scheduler = self.FakeScheduler()
        table = EventTable(scheduler)
        first, second = table.create(), table.create()
        scheduler.cpu.tsc = 12
        with self.assertRaises(Blocked):
            table.wait_multiple([first, second], True, 2)
        deadline = 12 + 2 * TICKS_PER_MILLISECOND
        self.assertEqual(scheduler.threads[0].waiting_until, deadline)
        scheduler.cpu.tsc = deadline - 1
        table.set(first)
        with self.assertRaises(Blocked):
            table.wait_multiple([first, second], True, 2)
        self.assertEqual(scheduler.threads[0].waiting_until, deadline)
        scheduler.cpu.tsc = deadline
        table.set(second)
        self.assertEqual(table.wait_multiple([first, second], True, 2), WAIT_TIMEOUT)
        self.assertTrue(table.get(first).signaled)
        self.assertTrue(table.get(second).signaled)
        self.assertIsNone(scheduler.threads[0].waiting_until)
        self.assertEqual(table.get(first).waiters, set())
        self.assertEqual(table.wait_multiple([first, second], True, 2), WAIT_OBJECT_0)

    def test_wait_all_does_not_consume_partial_success(self):
        scheduler = self.FakeScheduler()
        table = EventTable(scheduler)
        first, second = table.create(signaled=True), table.create()
        with self.assertRaises(Blocked):
            table.wait_multiple([first, second], True, 0xFFFFFFFF)
        self.assertTrue(table.get(first).signaled)
        self.assertEqual(table.get(second).waiters, {0})
        table.set(second)
        self.assertEqual(table.wait_multiple([first, second], True), WAIT_OBJECT_0)
        self.assertFalse(table.get(first).signaled)
        self.assertFalse(table.get(second).signaled)
        self.assertEqual(table.get(first).waiters, set())

    def test_wait_any_completion_removes_other_object_registrations(self):
        scheduler = self.FakeScheduler()
        table = EventTable(scheduler)
        first, second = table.create(), table.create()
        with self.assertRaises(Blocked):
            table.wait_multiple([first, second], False, 0xFFFFFFFF)
        self.assertEqual(table.get(first).waiters, {0})
        self.assertEqual(table.get(second).waiters, {0})
        table.set(second)
        self.assertEqual(scheduler.woken, [0])
        self.assertEqual(table.wait_multiple([first, second], False), WAIT_OBJECT_0 + 1)
        self.assertEqual(table.get(first).waiters, set())
        table.set(first)
        self.assertEqual(scheduler.woken, [0])

    def test_win64_handle_array_and_dword_arguments(self):
        table = EventTable(self.FakeScheduler())
        memory = Memory()
        memory.map(0x1000, 0x100, "rw")
        first, second = table.create(), table.create(signaled=True)
        wait = event_services(table, memory)[("kernel32.dll", "WaitForMultipleObjects")]
        memory.write(0x1000, struct.pack("<QQ", first, second))
        # High halves of DWORD and BOOL arguments do not participate.
        self.assertEqual(wait((1 << 32) + 2, 0x1000, 1 << 32, 1 << 32), WAIT_OBJECT_0 + 1)
        table.set(second)
        memory.write(0x1000, struct.pack("<QQ", first + (1 << 32), second))
        self.assertEqual(wait(2, 0x1000, 0, 0), WAIT_FAILED)
        self.assertTrue(table.get(second).signaled)
        memory.write(0x10F8, struct.pack("<Q", second))
        self.assertEqual(wait(2, 0x10F8, 0, 0), WAIT_FAILED)
        self.assertEqual(wait(2, 0, 0, 0), WAIT_FAILED)
        self.assertEqual(wait(MAX_HANDLES_PER_WAIT + 1, 0x1000, 0, 0), WAIT_FAILED)
        self.assertTrue(table.get(second).signaled)
        self.assertEqual(wait(1, 0x10F8, 0, 0), WAIT_OBJECT_0)


WAIT_IAT = {"CreateThread": 0x20A0, "WaitForSingleObject": 0x20A8}
WAIT_NAMES = {"CreateThread": 0x2100, "WaitForSingleObject": 0x2120}


def assemble_thread_wait():
    """Entry creates a worker, waits on its handle, then reads the flag."""
    code = bytearray()
    patches = []

    def emit(data):
        code.extend(bytes.fromhex(data))

    def call(name):
        start = len(code)
        emit("ff 15")
        at = len(code)
        code.extend(bytes(4))
        patches.append((at, start + 6, WAIT_IAT[name]))

    def address(prefix, value):
        emit(prefix + " " + value.to_bytes(8, "little").hex())

    def load_flag(prefix, tail=""):
        start = len(code)
        emit(prefix)
        at = len(code)
        code.extend(bytes(4))
        code.extend(bytes.fromhex(tail))
        patches.append((at, start + len(bytes.fromhex(prefix)) + 4
                        + len(bytes.fromhex(tail)), FLAG_RVA))

    emit("48 83 ec 38")
    emit("31 c9 31 d2")
    address("49 b8", IMAGE_BASE + WORKER_RVA)
    emit("45 31 c9")
    emit("48 c7 44 24 20 00 00 00 00 48 c7 44 24 28 00 00 00 00")
    call("CreateThread")
    emit("48 89 c1")                 # mov rcx, rax (thread handle)
    emit("ba ff ff ff ff")           # mov edx, -1
    call("WaitForSingleObject")
    load_flag("8b 05")               # mov eax, [flag]
    emit("f4")
    code.extend(bytes(WORKER_RVA - 0x1000 - len(code)))
    emit("48 83 ec 28")
    load_flag("c7 05", "01 00 00 00")   # mov dword [flag], 1
    emit("48 83 c4 28")
    emit("c3")
    return code, patches


def make_thread_wait_pe():
    code, patches = assemble_thread_wait()
    for at, next_offset, target in patches:
        code[at:at + 4] = (target - (0x1000 + next_offset)).to_bytes(
            4, "little", signed=True)
    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98 + 112 + 8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, DLL_RVA, 0x20A0)
    for index, symbol in enumerate(WAIT_IAT):
        struct.pack_into("<Q", data, 0x480 + index * 8, WAIT_NAMES[symbol])
        struct.pack_into("<Q", data, 0x4A0 + index * 8, WAIT_NAMES[symbol])
        offset = 0x400 + (WAIT_NAMES[symbol] - 0x2000)
        struct.pack_into("<H", data, offset, 0)
        data[offset + 2:offset + 2 + len(symbol) + 1] = symbol.encode("ascii") + bytes(1)
    data[0x4E0:0x4ED] = b"kernel32.dll" + bytes(1)
    return data


def make_multiple_wait_pe(wait_all=False, timeout=0):
    code = bytearray.fromhex("48 83 ec 28")
    iat = {"CreateEventW": 0x20A0, "WaitForMultipleObjects": 0x20A8}
    names = {"CreateEventW": 0x2100, "WaitForMultipleObjects": 0x2120}

    def call(symbol):
        code.extend(bytes.fromhex("ff 15"))
        code.extend(struct.pack("<i", iat[symbol] - (0x1000 + len(code) + 4)))

    code.extend(bytes.fromhex("48 bb"))
    code.extend(struct.pack("<Q", IMAGE_BASE + FLAG_RVA))
    code.extend(bytes.fromhex("31 c9 31 d2 45 31 c0 45 31 c9"))
    call("CreateEventW")
    code.extend(bytes.fromhex("48 89 03"))  # mov [rbx], rax
    code.extend(bytes.fromhex("31 c9 31 d2 41 b8 01 00 00 00 45 31 c9"))
    call("CreateEventW")
    code.extend(bytes.fromhex("48 89 43 08"))  # mov [rbx+8], rax
    code.extend(bytes.fromhex("b9 02 00 00 00 48 89 da 41 b8"))
    code.extend(struct.pack("<I", int(wait_all)))
    code.extend(bytes.fromhex("41 b9"))
    code.extend(struct.pack("<I", timeout))
    call("WaitForMultipleObjects")
    code.extend(bytes.fromhex("f4"))
    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98 + 112 + 8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, DLL_RVA, 0x20A0)
    for index, symbol in enumerate(iat):
        struct.pack_into("<Q", data, 0x480 + index * 8, names[symbol])
        struct.pack_into("<Q", data, 0x4A0 + index * 8, names[symbol])
        offset = 0x400 + names[symbol] - 0x2000
        data[offset + 2:offset + 2 + len(symbol) + 1] = symbol.encode("ascii") + bytes(1)
    data[0x4E0:0x4ED] = b"kernel32.dll" + bytes(1)
    return data


class SyncRunnerTests(unittest.TestCase):
    def test_guest_waits_on_a_win64_handle_array(self):
        data = make_multiple_wait_pe()
        cpu = create_pe_cpu(parse_pe(data), return_from_entry=True, win32_sync=True)
        cpu.run(max_steps=100)
        self.assertEqual(cpu.regs["rax"], WAIT_OBJECT_0 + 1)
        self.assertEqual(cpu.memory.read(IMAGE_BASE + FLAG_RVA, 16), struct.pack("<QQ", 1, 2))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wait.exe"
            path.write_bytes(data)
            result = run_cli("check-pe", str(path), "--win32-sync")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


    def test_idle_wait_advances_virtual_time_without_spending_instruction_budget(self):
        for timeout in (1, 20000):
            with self.subTest(timeout=timeout):
                data = make_multiple_wait_pe(wait_all=True, timeout=timeout)
                cpu = create_pe_cpu(parse_pe(data), return_from_entry=True, win32_sync=True)
                steps = cpu.run(max_steps=100)
                self.assertEqual(cpu.regs["rax"], WAIT_TIMEOUT)
                self.assertLess(steps, 100)
                self.assertGreaterEqual(cpu.tsc, timeout * TICKS_PER_MILLISECOND)
                self.assertLess(cpu.tsc, timeout * TICKS_PER_MILLISECOND + 100)
                self.assertIsNone(cpu.scheduler.threads[0].waiting_until)
                self.assertFalse(cpu.scheduler.threads[0].blocked)

    def test_halted_worker_does_not_prevent_idle_timeout(self):
        cpu = create_pe_cpu(parse_pe(make_sync_pe(2, 0, True, False)),
                            return_from_entry=True, win32_threads=True, win32_sync=True)
        steps = cpu.run(max_steps=100)
        self.assertLess(steps, 100)
        self.assertEqual(cpu.memory.read(IMAGE_BASE + WAIT_RESULT_RVA, 4),
                         struct.pack("<I", WAIT_TIMEOUT))
        self.assertTrue(all(thread.halted for thread in cpu.scheduler.threads))

    def test_timed_wait_still_enforces_the_instruction_budget(self):
        data = make_multiple_wait_pe(wait_all=True, timeout=100)
        cpu = create_pe_cpu(parse_pe(data), return_from_entry=True, win32_sync=True)
        steps = cpu.run(max_steps=100)
        limited = create_pe_cpu(parse_pe(data), return_from_entry=True, win32_sync=True)
        with self.assertRaises(StepLimitExceeded):
            limited.run(max_steps=steps - 1)
        self.assertFalse(limited.halted)

    def test_infinite_idle_wait_is_a_deadlock_not_a_busy_loop(self):
        data = make_multiple_wait_pe(wait_all=True, timeout=0xFFFFFFFF)
        cpu = create_pe_cpu(parse_pe(data), return_from_entry=True, win32_sync=True)
        with self.assertRaisesRegex(CPUError, "every guest thread is blocked"):
            cpu.run(max_steps=100)
        self.assertLess(cpu.tsc, 100)

    def test_finite_wait_returns_success_before_and_timeout_after_deadline(self):
        for delay, expected in ((0, WAIT_OBJECT_0), (1000, WAIT_TIMEOUT)):
            with self.subTest(delay=delay):
                cpu = create_pe_cpu(parse_pe(make_sync_pe(1, delay, True)),
                                    return_from_entry=True, win32_threads=True,
                                    win32_sync=True)
                cpu.run(max_steps=5000)
                actual = int.from_bytes(cpu.memory.read(IMAGE_BASE + WAIT_RESULT_RVA, 4), "little")
                self.assertEqual(actual, expected)
                self.assertTrue(all(thread.halted for thread in cpu.scheduler.threads))

    def test_waiter_is_woken_by_the_worker_thread(self):
        cpu = create_pe_cpu(parse_pe(make_sync_pe()), return_from_entry=True,
                            win32_threads=True, win32_sync=True)
        cpu.run(max_steps=20000)
        self.assertEqual(int.from_bytes(
            cpu.memory.read(IMAGE_BASE + FLAG_RVA, 4), "little"), 1)
        self.assertEqual([thread.halted for thread in cpu.scheduler.threads],
                         [True, True])

    def test_thread_handle_can_be_waited_on(self):
        cpu = create_pe_cpu(parse_pe(make_thread_wait_pe()), return_from_entry=True,
                            win32_threads=True, win32_sync=True)
        cpu.run(max_steps=20000)
        self.assertEqual(int.from_bytes(
            cpu.memory.read(IMAGE_BASE + FLAG_RVA, 4), "little"), 1)
        self.assertEqual(cpu.regs["rax"], 1)
        self.assertEqual([thread.halted for thread in cpu.scheduler.threads],
                         [True, True])

    def test_cli_flag_enables_the_event_services(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sync.exe"
            path.write_bytes(make_sync_pe())
            enabled = run_cli("run-pe", str(path), "--win32-threads", "--win32-sync")
            disabled = run_cli("run-pe", str(path))
        self.assertEqual(enabled.returncode, 0, enabled.stderr)
        self.assertNotEqual(disabled.returncode, 0)


if __name__ == "__main__":
    unittest.main()
