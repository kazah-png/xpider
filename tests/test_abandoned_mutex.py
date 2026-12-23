"""Abandoned mutex ownership and wait results in the cooperative scheduler."""

import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image
from xpider_emu.cpu import CPU
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.sync import Blocked, EventTable, WAIT_OBJECT_0, WAIT_TIMEOUT
from xpider_emu.threads import Scheduler, TICKS_PER_MILLISECOND

ABANDONED = 0x80
IMAGE_BASE = 0x140000000
RESULT_RVA = 0x3100
WORKER_RVA = 0x1180


class AbandonedMutexTests(unittest.TestCase):
    def make(self):
        memory = Memory()
        cpu = CPU(memory, rip=0x1000)
        scheduler = Scheduler(memory, cpu)
        table = EventTable(scheduler)
        self.assertEqual(scheduler.create_thread(0x1000), 2)
        return cpu, scheduler, table

    def test_dead_owner_discards_recursion_and_transfers_to_waiter_once(self):
        cpu, scheduler, table = self.make()
        lock = table.create_mutex(initial_owner=True)
        other = table.create_mutex()
        self.assertEqual(table.wait(lock), WAIT_OBJECT_0)  # recursive owner
        self.assertEqual(table.wait(other), WAIT_OBJECT_0)
        scheduler.switch()
        with self.assertRaises(Blocked):
            table.wait(lock, 0xFFFFFFFF)
        self.assertEqual(scheduler.index, 0)
        cpu.halted = True
        self.assertTrue(scheduler.switch())
        self.assertEqual(scheduler.index, 1)
        self.assertEqual(table.wait(lock), ABANDONED)
        self.assertEqual((table.get(lock).owner, table.get(lock).recursion), (1, 1))
        self.assertEqual(table.wait(lock), WAIT_OBJECT_0)
        self.assertEqual(table.release_mutex(lock), 1)
        self.assertEqual(table.release_mutex(lock), 1)
        self.assertEqual(table.release_mutex(lock), 0)
        self.assertEqual(table.wait(other), ABANDONED)
        self.assertEqual(table.release_mutex(other), 1)
        self.assertEqual(table.wait(other), WAIT_OBJECT_0)

    def test_wait_all_preserves_abandonment_until_every_object_is_ready(self):
        cpu, scheduler, table = self.make()
        lock = table.create_mutex(initial_owner=True)
        event = table.create()
        sem = table.create_semaphore(1, 1)
        cpu.halted = True
        scheduler.switch()
        self.assertEqual(table.wait_multiple([sem, lock, event], True), WAIT_TIMEOUT)
        self.assertEqual(table.get(sem).count, 1)
        self.assertIsNone(table.get(lock).owner)
        self.assertEqual(table.set(event), 1)
        self.assertEqual(table.wait_multiple([sem, lock, event], True), ABANDONED)
        self.assertEqual(table.get(sem).count, 0)
        self.assertFalse(table.get(event).signaled)
        self.assertEqual(table.get(lock).owner, 1)
        self.assertEqual(table.release_mutex(lock), 1)
        self.assertEqual(table.wait(lock), WAIT_OBJECT_0)

    def test_wait_any_returns_selected_index_and_only_consumes_that_object(self):
        cpu, scheduler, table = self.make()
        lock = table.create_mutex(initial_owner=True)
        first = table.create(signaled=True)
        never = table.create()
        cpu.halted = True
        scheduler.switch()
        self.assertEqual(table.wait_multiple([first, lock]), WAIT_OBJECT_0)
        self.assertEqual(table.wait_multiple([never, lock]), ABANDONED + 1)
        self.assertEqual(table.get(lock).owner, 1)
        self.assertEqual(table.release_mutex(lock), 1)
        self.assertEqual(table.wait_multiple([never, lock]), 1)

    def test_suspended_owner_not_abandoned_and_deadline_does_not_consume(self):
        cpu, scheduler, table = self.make()
        lock = table.create_mutex(initial_owner=True)
        scheduler.threads[0].suspend_count = 1
        scheduler.switch()
        self.assertEqual(table.wait(lock), WAIT_TIMEOUT)
        # Resume owner, then wait with a finite deadline.
        scheduler.threads[0].suspend_count = 0
        with self.assertRaises(Blocked):
            table.wait(lock, 1)
        self.assertEqual(scheduler.index, 0)
        cpu.tsc = TICKS_PER_MILLISECOND
        scheduler.exit_current(77)
        scheduler.switch()
        self.assertEqual(table.wait(lock, 1), WAIT_TIMEOUT)
        self.assertEqual(table.wait(lock, 0), ABANDONED)

    def test_worker_owner_abandons_even_after_completion_handle_was_closed(self):
        cpu, scheduler, table = self.make()
        handle = 0x10002
        scheduler.thread_handles[handle] = 1
        table.add_thread(handle)
        scheduler.set_halt_notifier(1, lambda: table.signal_thread(handle))
        scheduler.switch()
        lock = table.create_mutex(initial_owner=True)
        scheduler.switch()
        self.assertEqual(table.close(handle), 1)
        self.assertEqual(table.wait(lock), WAIT_TIMEOUT)
        scheduler.switch()
        scheduler.exit_current(42)
        scheduler.switch()
        self.assertEqual(table.wait(lock), ABANDONED)
        self.assertEqual(scheduler.threads[1].exit_code, 42)


def make_abandon_pe(explicit):
    """Main owns recursively; worker blocks then observes main's termination."""
    names = ("CreateMutexW", "CreateThread", "WaitForSingleObject",
             "ReleaseMutex", "SwitchToThread", "ExitThread")
    iat = {name: 0x20C0 + i * 8 for i, name in enumerate(names)}
    code = bytearray()

    def emit(hexstr):
        code.extend(bytes.fromhex(hexstr))

    def rel(prefix, target):
        emit(prefix)
        code.extend(struct.pack("<i", target - (0x1000 + len(code) + 4)))

    def call(name):
        rel("ff 15", iat[name])

    emit("48 83 ec 38 31 c9 ba 01 00 00 00 45 31 c0")
    call("CreateMutexW")
    emit("48 89 c3 48 89 d9 31 d2")
    call("WaitForSingleObject")   # owner acquires twice
    emit("31 c9 31 d2 49 b8")
    code.extend(struct.pack("<Q", IMAGE_BASE + WORKER_RVA))
    emit("49 89 d9 48 c7 44 24 20 00 00 00 00 48 c7 44 24 28 00 00 00 00")
    call("CreateThread")
    call("SwitchToThread")       # worker attempts mutex and blocks
    if explicit:
        emit("b9 2a 00 00 00")
        call("ExitThread")
        emit("cc")              # must not return
    else:
        emit("f4")
    assert len(code) < WORKER_RVA - 0x1000
    code.extend(bytes(WORKER_RVA - 0x1000 - len(code)))
    emit("48 83 ec 28 48 89 cb")
    for slot, name, args in (
            (0, "WaitForSingleObject", "48 89 d9 ba ff ff ff ff"),
            (1, "WaitForSingleObject", "48 89 d9 31 d2"),
            (2, "ReleaseMutex", "48 89 d9"),
            (3, "ReleaseMutex", "48 89 d9"),
            (4, "ReleaseMutex", "48 89 d9"),
            (5, "WaitForSingleObject", "48 89 d9 31 d2"),
            (6, "ReleaseMutex", "48 89 d9")):
        emit(args)
        call(name)
        rel("89 05", RESULT_RVA + 4 * slot)
    emit("48 83 c4 28 31 c0 c3")
    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98 + 112 + 8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, 0x2100, 0x20C0)
    data[0x500:0x50D] = b"kernel32.dll\0"
    for i, name in enumerate(names):
        rva = 0x2120 + 0x20 * i
        struct.pack_into("<Q", data, 0x480 + i * 8, rva)
        struct.pack_into("<Q", data, 0x4C0 + i * 8, rva)
        at = 0x400 + rva - 0x2000
        record = bytes(2) + name.encode("ascii") + bytes(1)
        data[at:at + len(record)] = record
    return data


class AbandonedMutexGuestTests(unittest.TestCase):
    def test_guest_worker_resumes_after_main_halt_or_explicit_exit(self):
        for explicit in (False, True):
            with self.subTest(explicit=explicit):
                cpu = create_pe_cpu(parse_pe(make_abandon_pe(explicit)),
                                    return_from_entry=True, win32_threads=True,
                                    win32_sync=True, win32_clock=True)
                cpu.run(max_steps=1000)
                self.assertEqual(struct.unpack("<7I", cpu.memory.read(
                    IMAGE_BASE + RESULT_RVA, 28)), (ABANDONED, 0, 1, 1, 0, 0, 1))
                self.assertTrue(all(t.halted for t in cpu.scheduler.threads))
                if explicit:
                    self.assertEqual(cpu.scheduler.threads[0].exit_code, 42)
