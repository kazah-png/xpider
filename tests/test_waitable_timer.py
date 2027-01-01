"""Virtual-clock timers with wait-object and Win64 ABI tests."""
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image
from xpider_emu.cpu import CPU
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.sync import (Blocked, EventTable, INFINITE, MAX_OBJECTS,
                             WAIT_TIMEOUT, WAIT_FAILED, event_services)
from xpider_emu.threads import Scheduler

BASE = 0x140000000
RESULT = 0x3100
DUE = 0x3170


class WaitableTimerTests(unittest.TestCase):
    def make(self):
        memory = Memory()
        memory.map(0x1000, 0x100, "rw")
        cpu = CPU(memory, rip=0x1000)
        scheduler = Scheduler(memory, cpu)
        return cpu, scheduler, EventTable(scheduler)

    def test_round_up_subtick_delay_and_manual_auto_reset(self):
        for manual in (False, True):
            with self.subTest(manual=manual):
                cpu, scheduler, table = self.make()
                timer = table.create_timer(manual)
                self.assertEqual(table.wait(timer), WAIT_TIMEOUT)
                cpu.tsc = 12
                self.assertEqual(table.set_timer(timer, -11), 1)
                self.assertEqual(scheduler.next_deadline(), 14)
                cpu.tsc = 13
                self.assertEqual(table.wait(timer), WAIT_TIMEOUT)
                cpu.tsc = 14
                self.assertEqual(table.wait(timer), 0)
                self.assertIsNone(scheduler.next_deadline())
                self.assertEqual(table.wait(timer), 0 if manual else WAIT_TIMEOUT)
                self.assertEqual(table.cancel_timer(timer), 1)
                self.assertEqual(table.wait(timer), 0 if manual else WAIT_TIMEOUT)
                self.assertEqual(table.set_timer(timer, -1), 1)
                self.assertEqual(table.wait(timer), WAIT_TIMEOUT)
                self.assertEqual(scheduler.next_deadline(), 15)
                cpu.tsc = 15
                self.assertEqual(table.wait(timer), 0)

    def test_timer_wakes_blocked_thread_and_wait_all_is_atomic(self):
        cpu, scheduler, table = self.make()
        scheduler.create_thread(0x1000)
        timer = table.create_timer()
        event = table.create()
        self.assertEqual(table.set_timer(timer, -20000), 1)
        with self.assertRaises(Blocked):
            table.wait_multiple([timer, event], True, INFINITE)
        self.assertEqual(scheduler.index, 1)
        self.assertEqual(scheduler.next_deadline(), 2000)
        cpu.tsc = 1999
        self.assertFalse(scheduler.wake_sleepers(cpu.tsc))
        cpu.tsc = 2000
        self.assertTrue(scheduler.wake_sleepers(cpu.tsc))
        self.assertTrue(scheduler.switch())
        self.assertEqual(scheduler.index, 0)
        self.assertEqual(table.wait_multiple([timer, event], True), WAIT_TIMEOUT)
        self.assertTrue(table.get(timer).signaled)
        self.assertEqual(table.set(event), 1)
        self.assertEqual(table.wait_multiple([timer, event], True), 0)
        self.assertFalse(table.get(timer).signaled)
        self.assertFalse(table.get(event).signaled)

    def test_deadlines_rearm_cancel_close_and_expiration_tie(self):
        cpu, scheduler, table = self.make()
        timer = table.create_timer()
        other = table.create_timer()
        table.set_timer(timer, -10000)
        table.set_timer(other, -30000)
        with self.assertRaises(Blocked):
            table.wait(timer, 1)
        self.assertEqual(scheduler.next_deadline(), 1000)
        cpu.tsc = 1000
        self.assertTrue(scheduler.wake_sleepers(cpu.tsc))
        # As for every finite wait in this runtime, deadline wins a tie.
        self.assertEqual(table.wait(timer, 1), WAIT_TIMEOUT)
        self.assertTrue(table.get(timer).signaled)
        self.assertEqual(table.wait(timer), 0)
        table.set_timer(timer, -123)
        self.assertEqual(scheduler.next_deadline(), 1013)
        table.set_timer(timer, -99999)
        self.assertEqual(scheduler.next_deadline(), 3000)
        self.assertEqual(table.cancel_timer(other), 1)
        self.assertEqual(scheduler.next_deadline(), 11000)
        self.assertEqual(table.close(timer), 1)
        self.assertIsNone(scheduler.next_deadline())
        self.assertEqual(table.wait(timer), WAIT_FAILED)
        self.assertEqual(table.wait(other), WAIT_TIMEOUT)

    def test_cancel_active_timer_leaves_waiter_registered_and_unsignaled(self):
        cpu, scheduler, table = self.make()
        scheduler.create_thread(0x1000)
        timer = table.create_timer()
        table.set_timer(timer, -1000)
        with self.assertRaises(Blocked):
            table.wait(timer, INFINITE)
        self.assertEqual(scheduler.index, 1)
        self.assertEqual(table.cancel_timer(timer), 1)
        self.assertEqual(table.get(timer).waiters, {0})
        self.assertIsNone(scheduler.next_deadline())
        self.assertFalse(table.get(timer).signaled)
        cpu.tsc = 200
        self.assertFalse(scheduler.wake_sleepers(cpu.tsc))
        self.assertTrue(scheduler.threads[0].blocked)
        self.assertEqual(table.set_timer(timer, -20), 1)
        cpu.tsc = 202
        self.assertTrue(scheduler.wake_sleepers(cpu.tsc))
        self.assertTrue(scheduler.switch())
        self.assertEqual(table.wait(timer), 0)

    def test_service_rejects_bad_options_without_changing_timer(self):
        cpu, scheduler, table = self.make()
        errors = []
        svc = event_services(table, cpu.memory, set_last_error=errors.append)
        create = svc[("kernel32.dll", "CreateWaitableTimerW")]
        arm = svc[("kernel32.dll", "SetWaitableTimer")]
        self.assertEqual(create(0, 0, 0x2000), 0)
        self.assertEqual(create(0x1000, 0, 0), 0)
        timer = create(0, (1<<32), 0)
        self.assertEqual(timer, 1)
        self.assertFalse(table.get(timer).manual_reset)
        cpu.memory.write(0x1000, struct.pack("<q", -240))
        self.assertEqual(arm(timer, 0x1000, 1<<32, 0, 0, 1<<32), 1)
        original = table.get(timer).deadline
        for args in ((timer, 0, 0, 0, 0, 0), (timer, 0x10F9, 0, 0, 0, 0),
                     (timer, 0x1000, 0x80000000, 0, 0, 0), (timer, 0x1000, -1, 0, 0, 0),
                     (timer, 0x1000, 0, 0x1234, 0, 0),
                     (timer, 0x1000, 0, 0, 0x1234, 0),
                     (timer, 0x1000, 0, 0, 0, 1)):
            self.assertEqual(arm(*args), 0)
            self.assertEqual(errors[-1], 87)
            self.assertEqual(table.get(timer).deadline, original)
        # Every signed due-time bit pattern is now defined. Direct calls
        # can still reject values outside that ABI without disturbing state.
        for due in (-(1<<63)-1, 1<<63, 1.0, True):
            self.assertEqual(table.set_timer(timer, due), 0)
            self.assertEqual(table.get(timer).deadline, original)
        cpu.tsc = (1 << 64) - 1
        self.assertEqual(table.set_timer(timer, -1), 0)
        self.assertEqual(table.get(timer).deadline, original)
        cpu.tsc = 0
        event = table.create()
        self.assertEqual(arm(event, 0x1000, 0, 0, 0, 0), 0)
        self.assertEqual(errors[-1], 6)
        self.assertEqual(table.set(timer), 0)
        self.assertEqual(table.reset(timer), 0)
        for _ in range(MAX_OBJECTS-2):
            self.assertNotEqual(create(0, 1, 0), 0)
        self.assertEqual(create(0, 0, 0), 0)
        self.assertEqual(errors[-1], 8)


    def test_periodic_auto_and_manual_reset_keep_phase_without_queued_signals(self):
        for manual in (False, True):
            with self.subTest(manual=manual):
                cpu, scheduler, table = self.make()
                timer = table.create_timer(manual)
                self.assertEqual(table.set_timer(timer, -11, 3), 1)
                obj = table.get(timer)
                self.assertEqual((obj.deadline, obj.period_ticks), (2, 3000))
                # A repeating timer without a waiter cannot keep an idle
                # scheduler busy forever. It will catch up when polled.
                self.assertIsNone(scheduler.next_deadline())
                cpu.tsc = 1
                self.assertEqual(table.wait(timer), WAIT_TIMEOUT)
                cpu.tsc = 2
                self.assertEqual(table.wait(timer), 0)
                self.assertEqual(obj.deadline, 3002)
                self.assertEqual(table.wait(timer), 0 if manual else WAIT_TIMEOUT)
                cpu.tsc = 10025
                self.assertEqual(table.wait(timer), 0)
                self.assertEqual(obj.deadline, 12002)
                self.assertEqual(table.wait(timer), 0 if manual else WAIT_TIMEOUT)
                cpu.tsc = 12001
                self.assertEqual(table.wait(timer), 0 if manual else WAIT_TIMEOUT)
                cpu.tsc = 12002
                self.assertEqual(table.wait(timer), 0)
                if not manual:
                    self.assertEqual(table.wait(timer), WAIT_TIMEOUT)
                self.assertEqual(table.set_timer(timer, -20, 0), 1)
                self.assertEqual((obj.deadline, obj.period_ticks, obj.signaled),
                                 (12004, 0, False))

    def test_periodic_wait_all_latches_signal_without_repeated_idle_wakes(self):
        cpu, scheduler, table = self.make()
        scheduler.create_thread(0x1000)
        timer, event = table.create_timer(), table.create()
        self.assertEqual(table.set_timer(timer, -10000, 2), 1)
        with self.assertRaises(Blocked):
            table.wait_multiple([timer, event], True, INFINITE)
        self.assertEqual(scheduler.next_deadline(), 1000)
        cpu.tsc = 1000
        self.assertTrue(scheduler.wake_sleepers(cpu.tsc))
        self.assertTrue(scheduler.switch())
        self.assertEqual(scheduler.index, 0)
        with self.assertRaises(Blocked):
            table.wait_multiple([timer, event], True, INFINITE)
        self.assertEqual(scheduler.index, 1)
        self.assertTrue(table.get(timer).signaled)
        self.assertEqual(table.get(timer).waiters, {0})
        self.assertIsNone(scheduler.next_deadline())
        # Other work advances the clock. Already-latched ticks do not wake
        # the wait-all again until another object actually changes.
        cpu.tsc = 7001
        self.assertFalse(scheduler.wake_sleepers(cpu.tsc))
        self.assertEqual(table.get(timer).deadline, 9000)
        self.assertTrue(scheduler.threads[0].blocked)
        self.assertEqual(table.set(event), 1)
        self.assertTrue(scheduler.switch())
        self.assertEqual(table.wait_multiple([timer, event], True, INFINITE), 0)
        self.assertFalse(table.get(timer).signaled)
        with self.assertRaises(Blocked):
            table.wait(timer, INFINITE)
        self.assertEqual(scheduler.next_deadline(), 9000)

    def test_auto_period_delivers_one_acquisition_to_two_waiters(self):
        cpu, scheduler, table = self.make()
        scheduler.create_thread(0x1000)
        timer = table.create_timer()
        self.assertEqual(table.set_timer(timer, -10000, 2), 1)
        with self.assertRaises(Blocked):
            table.wait(timer, INFINITE)
        self.assertEqual(scheduler.index, 1)
        with self.assertRaises(Blocked):
            table.wait(timer, INFINITE)
        self.assertEqual(table.get(timer).waiters, {0, 1})
        self.assertEqual(scheduler.next_deadline(), 1000)
        cpu.tsc = 1000
        self.assertTrue(scheduler.wake_sleepers(cpu.tsc))
        self.assertTrue(scheduler.switch())
        self.assertEqual(scheduler.index, 0)
        self.assertEqual(table.wait(timer, INFINITE), 0)
        self.assertTrue(scheduler.switch())
        self.assertEqual(scheduler.index, 1)
        with self.assertRaises(Blocked):
            table.wait(timer, INFINITE)
        self.assertEqual(table.get(timer).waiters, {1})
        self.assertEqual(scheduler.next_deadline(), 3000)
        cpu.tsc = 3000
        self.assertTrue(scheduler.wake_sleepers(cpu.tsc))
        self.assertTrue(scheduler.switch())
        self.assertEqual(scheduler.index, 1)
        self.assertEqual(table.wait(timer, INFINITE), 0)
        self.assertFalse(table.get(timer).signaled)
        self.assertIsNone(scheduler.next_deadline())

    def test_suspended_periodic_waiter_does_not_drive_idle_clock(self):
        cpu, scheduler, table = self.make()
        scheduler.create_thread(0x1000)
        timer = table.create_timer()
        self.assertEqual(table.set_timer(timer, -10000, 1), 1)
        with self.assertRaises(Blocked):
            table.wait(timer, INFINITE)
        self.assertEqual(scheduler.index, 1)
        self.assertEqual(scheduler.next_deadline(), 1000)
        scheduler.threads[0].suspend_count = 1
        self.assertIsNone(scheduler.next_deadline())
        cpu.tsc = 1800
        self.assertTrue(scheduler.wake_sleepers(cpu.tsc))
        self.assertTrue(table.get(timer).signaled)
        self.assertFalse(scheduler.threads[0].runnable)
        scheduler.threads[0].suspend_count = 0
        self.assertTrue(scheduler.switch())
        self.assertEqual(table.wait(timer, INFINITE), 0)

    def test_periodic_cancel_overflow_and_checked_period(self):
        cpu, scheduler, table = self.make()
        timer = table.create_timer()
        self.assertEqual(table.set_timer(timer, -100, 1), 1)
        obj = table.get(timer)
        errors = []
        arm = event_services(table, cpu.memory, set_last_error=errors.append)[
            ("kernel32.dll", "SetWaitableTimer")]
        cpu.memory.write(0x1000, struct.pack("<q", -240))
        self.assertEqual(arm(timer, 0x1000, (1 << 32) + 2, 0, 0, 0), 1)
        self.assertEqual((obj.deadline, obj.period_ticks), (24, 2000))
        for bad in (-1, 1 << 31, 1.0, True):
            self.assertEqual(table.set_timer(timer, -10, bad), 0)
            self.assertEqual((obj.deadline, obj.period_ticks, obj.signaled), (24, 2000, False))
        self.assertEqual(arm(timer, 0x1000, 0xFFFFFFFF, 0, 0, 0), 0)
        self.assertEqual(errors, [87])
        cpu.tsc = 28
        # An expiry that occurred before cancellation remains observable.
        self.assertEqual(table.cancel_timer(timer), 1)
        self.assertEqual((obj.deadline, obj.period_ticks, obj.signaled), (None, 0, True))
        self.assertEqual(table.wait(timer), 0)
        cpu.tsc = 10000
        self.assertEqual(table.wait(timer), WAIT_TIMEOUT)
        cpu.tsc = (1 << 64) - 4
        self.assertEqual(table.set_timer(timer, -10, 1), 1)
        cpu.tsc += 1
        self.assertEqual(table.wait(timer), 0)
        self.assertEqual((obj.deadline, obj.period_ticks), (None, 0))
        self.assertEqual(table.wait(timer), WAIT_TIMEOUT)
        self.assertIsNone(scheduler.next_deadline())


def make_guest(period=0, extended=False):
    arm_name = "SetWaitableTimerEx" if extended else "SetWaitableTimer"
    names = ("CreateWaitableTimerW", arm_name, "WaitForSingleObject",
             "CancelWaitableTimer", "GetLastError")
    iat = {name: 0x20C0+i*8 for i, name in enumerate(names)}
    code = bytearray()

    def emit(hexstr):
        code.extend(bytes.fromhex(hexstr))

    def rel(prefix, target):
        emit(prefix)
        code.extend(struct.pack("<i", target - (0x1000+len(code)+4)))

    def call(name):
        rel("ff 15", iat[name])

    def record(slot):
        rel("89 05", RESULT+slot*4)

    emit("48 83 ec 38 31 c9 31 d2 45 31 c0")
    call("CreateWaitableTimerW")
    emit("48 89 c3")
    record(0)
    # Fifth stack slot is nonzero: unsupported APC context. No timer armed.
    emit("48 89 d9")
    rel("48 8d 15", DUE)
    emit("45 31 c0 45 31 c9 48 c7 44 24 20 01 00 00 00 48 c7 44 24 28 00 00 00 00")
    if extended:
        emit("48 c7 44 24 30 ff ff ff ff")
    call(arm_name)
    record(1)
    call("GetLastError")
    record(2)
    emit("48 89 d9")
    rel("48 8d 15", DUE)
    emit("41 b8")
    code.extend(struct.pack("<I", period))
    emit("45 31 c9 48 c7 44 24 20 00 00 00 00 48 c7 44 24 28 00 00 00 00")
    if extended:
        emit("48 c7 44 24 30 19 00 00 00")
    call(arm_name)
    record(3)
    emit("48 89 d9 ba 01 00 00 00")
    call("WaitForSingleObject")
    record(4)
    emit("48 89 d9 ba ff ff ff ff")
    call("WaitForSingleObject")
    record(5)
    emit("48 89 d9 31 d2")
    call("WaitForSingleObject")
    record(6)
    if period:
        # The second signal must arrive at the next period, not on the
        # immediate zero-time poll. Wait for it with no runnable peer.
        emit("48 89 d9 ba ff ff ff ff")
        call("WaitForSingleObject")
        record(8)
    emit("48 89 d9")
    call("CancelWaitableTimer")
    record(7)
    if period:
        emit("48 89 d9 31 d2")
        call("WaitForSingleObject")
        record(9)
    emit("48 83 c4 38 31 c0 c3")
    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98+112+8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, 0x2100, 0x20C0)
    data[0x500:0x50D] = b"kernel32.dll\0"
    for i, name in enumerate(names):
        rva = 0x2120+0x20*i
        struct.pack_into("<Q", data, 0x480+i*8, rva)
        struct.pack_into("<Q", data, 0x4C0+i*8, rva)
        at = 0x400+rva-0x2000
        record_bytes = bytes(2)+name.encode("ascii")+bytes(1)
        data[at:at+len(record_bytes)] = record_bytes
    return data


class WaitableTimerGuestTests(unittest.TestCase):
    def test_lone_guest_advances_to_timer_deadline_without_busy_wait(self):
        cpu = create_pe_cpu(parse_pe(make_guest()), return_from_entry=True,
                            win32_sync=True, win32_threads=True, win32_clock=True)
        cpu.memory.write(BASE+DUE, struct.pack("<q", -50000))
        steps = cpu.run(max_steps=1000)
        self.assertEqual(struct.unpack("<8I", cpu.memory.read(BASE+RESULT, 32)),
                         (1, 0, 87, 1, WAIT_TIMEOUT, 0, WAIT_TIMEOUT, 1))
        self.assertGreaterEqual(cpu.tsc, 5000)
        self.assertLess(steps, 1000)
        self.assertGreater(cpu.tsc-steps, 4900)

    def test_periodic_guest_waits_twice_then_cancels(self):
        cpu = create_pe_cpu(parse_pe(make_guest(period=2)), return_from_entry=True,
                            win32_sync=True, win32_threads=True, win32_clock=True)
        cpu.memory.write(BASE+DUE, struct.pack("<q", -50000))
        # Defend the test itself against an accidental endless idle loop.
        next_deadline = cpu.scheduler.next_deadline
        checks = []

        def bounded_deadline():
            deadline = next_deadline()
            checks.append(deadline)
            self.assertLessEqual(len(checks), 4)
            return deadline

        cpu.scheduler.next_deadline = bounded_deadline
        steps = cpu.run(max_steps=1000)
        self.assertEqual(struct.unpack("<10I", cpu.memory.read(BASE+RESULT, 40)),
                         (1, 0, 87, 1, WAIT_TIMEOUT, 0, WAIT_TIMEOUT, 1, 0, WAIT_TIMEOUT))
        self.assertEqual(len(checks), 3)  # first timeout, first and second signals
        self.assertEqual(checks[-1] - checks[-2], 2000)
        self.assertGreaterEqual(cpu.tsc, 7000)
        self.assertGreater(cpu.tsc - steps, 6900)
        self.assertIsNone(next_deadline())


if __name__ == "__main__":
    unittest.main()
