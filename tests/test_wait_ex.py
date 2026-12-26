"""Nonalertable waits, including the fifth Win64 stack argument."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image, IMAGE_BASE
from tests.test_sse41_extrema import backends
from xpider_emu.cpu import CPU
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.sync import (Blocked, EventTable, INFINITE, WAIT_ABANDONED_0,
                             WAIT_FAILED, WAIT_TIMEOUT, event_services,
                             sync_service_placeholders)
from xpider_emu.threads import Scheduler, THREAD_HANDLE_BASE, TICKS_PER_MILLISECOND

HIGH = 0x8765432100000000
ARRAY = 0x1000


class WaitExTests(unittest.TestCase):
    def setUp(self):
        self.memory = Memory()
        self.memory.map(ARRAY, 128, "rw")
        self.cpu = CPU(self.memory, rip=ARRAY)
        self.scheduler = Scheduler(self.memory, self.cpu)
        self.table = EventTable(self.scheduler)
        self.errors = [123]
        self.services = event_services(self.table, self.memory,
                                       set_last_error=self.errors.append)

    def single(self, handle, timeout=0, alertable=0):
        return self.services["kernel32.dll", "WaitForSingleObjectEx"](
            handle, timeout, alertable)

    def multiple(self, handles, all_flag=0, timeout=0, alertable=0):
        self.memory.write(ARRAY, struct.pack("<" + "Q"*len(handles), *handles))
        return self.services["kernel32.dll", "WaitForMultipleObjectsEx"](
            HIGH+len(handles), ARRAY, all_flag, timeout, alertable)

    def test_seeded_poll_ledger(self):
        rng = random.Random(0xE770)
        table = self.table
        sems = [table.create_semaphore(n, 5) for n in range(5)]
        events = [table.create(False, False), table.create(True, False)]
        handles = sems + events
        counts = list(range(5)) + [0, 0]
        for _ in range(2048):
            i = rng.randrange(7)
            if i < 5:
                if counts[i] < 5:
                    table.release_semaphore(handles[i], 1)
                    counts[i] += 1
            elif rng.randrange(2):
                table.set(handles[i])
                counts[i] = 1
            else:
                table.reset(handles[i])
                counts[i] = 0
            indices = rng.sample(range(7), rng.randint(1, 7))
            all_flag = rng.randrange(2)
            alert = rng.randrange(5) == 0
            single = len(indices) == 1 and rng.randrange(2)
            ready = [n for n, j in enumerate(indices) if counts[j]]
            if alert:
                want, acquired = WAIT_FAILED, []
            elif all_flag and len(ready) == len(indices):
                want, acquired = 0, indices
            elif not all_flag and ready:
                want, acquired = ready[0], [indices[ready[0]]]
            else:
                want, acquired = WAIT_TIMEOUT, []
            before = len(self.errors)
            if single:
                actual = self.single(handles[indices[0]], HIGH, HIGH+alert)
            else:
                actual = self.multiple([handles[j] for j in indices],
                                       HIGH+all_flag, HIGH, HIGH+alert)
            self.assertEqual(actual, want)
            self.assertEqual(self.errors[before:], [87] if alert else [])
            for j in acquired:
                if j != 6:  # manual-reset event never consumed
                    counts[j] -= 1
            self.assertEqual([table.get(h).count for h in sems] +
                             [int(table.get(h).signaled) for h in events], counts)

    def test_validation_duplicate_identity_and_exact_span(self):
        sem = self.table.create_semaphore(2, 2)
        alias, error = self.table.duplicate(sem)
        self.assertEqual(error, 0)
        call = self.services["kernel32.dll", "WaitForMultipleObjectsEx"]
        for count, pointer, error in ((0, ARRAY, 87), (17, ARRAY, 87),
                                      (1, 0, 87), (2, ARRAY+120, 87)):
            self.assertEqual(call(count, pointer, 0, 0, 0), WAIT_FAILED)
            self.assertEqual(self.errors[-1], error)
        for handles, error in (((sem, sem), 87), ((sem, alias), 87),
                               ((sem, sem+(1 << 32)), 6)):
            self.assertEqual(self.multiple(handles), WAIT_FAILED)
            self.assertEqual(self.errors[-1], error)
        self.assertEqual(self.single(sem+(1 << 32)), WAIT_FAILED)
        self.assertEqual(self.errors[-1], 6)
        self.assertEqual(self.single(sem, INFINITE, 0xffffffff), WAIT_FAILED)
        self.assertEqual(self.errors[-1], 87)
        self.assertEqual(call(2, 0, 0, 0, 1), WAIT_FAILED)
        self.assertEqual(self.errors[-1], 87)
        self.assertEqual(self.table.get(sem).count, 2)
        self.memory.write(ARRAY+120, struct.pack("<Q", alias))
        self.assertEqual(call(1, ARRAY+120, 0, 0, HIGH), 0)
        self.assertEqual(self.table.get(sem).count, 1)

    def test_finite_wait_all_retries_keep_original_deadline(self):
        table = self.table
        event = table.create()
        sem = table.create_semaphore(1, 1)
        self.scheduler.create_thread(ARRAY)
        with self.assertRaises(Blocked):
            self.multiple((event, sem), HIGH+1, 10)
        self.assertEqual(self.scheduler.index, 1)
        deadline = 10*TICKS_PER_MILLISECOND
        self.assertEqual(self.scheduler.threads[0].waiting_until, deadline)
        self.assertEqual(table.get(sem).count, 1)
        # Another thread consumes the event before the original wait retries.
        table.set(event)
        self.assertEqual(table.wait(event), 0)
        self.cpu.tsc = deadline//2
        self.scheduler.switch()
        with self.assertRaises(Blocked):
            self.multiple((event, sem), 1, 10)
        self.assertEqual(self.scheduler.threads[0].waiting_until, deadline)
        self.cpu.tsc = deadline
        self.scheduler.wake_sleepers(self.cpu.tsc)
        self.scheduler.switch()
        self.assertEqual(self.multiple((event, sem), 1, 10), WAIT_TIMEOUT)
        self.assertEqual(table.get(sem).count, 1)
        self.assertFalse(table.get(event).waiters)
        self.assertFalse(table.get(sem).waiters)
        self.assertIsNone(self.scheduler.threads[0].waiting_until)
        self.assertEqual(self.errors, [123])

    def test_alertable_retry_clears_state_without_acquisition(self):
        table = self.table
        event = table.create()
        self.scheduler.create_thread(ARRAY)
        for multi in (False, True):
            wait = (lambda alert: self.multiple((event,), 0, 10, alert)) if multi else (
                lambda alert: self.single(event, 10, alert))
            table.reset(event)
            with self.assertRaises(Blocked):
                wait(0)
            table.set(event)
            self.scheduler.switch()
            self.assertEqual(wait(1), WAIT_FAILED)
            self.assertEqual(self.errors[-1], 87)
            self.assertTrue(table.get(event).signaled)
            self.assertFalse(table.get(event).waiters)
            self.assertIsNone(self.scheduler.threads[0].waiting_until)
            self.assertEqual(wait(0), 0)
            self.assertFalse(table.get(event).signaled)

    def test_abandoned_timer_and_thread_completion(self):
        table = self.table
        timer = table.create_timer()
        table.set_timer(timer, -100)
        table.add_thread(THREAD_HANDLE_BASE)
        mutex = table.create_mutex(True)
        self.assertEqual(self.single(timer), WAIT_TIMEOUT)
        self.cpu.tsc = 10
        self.assertEqual(self.single(timer), 0)
        self.assertEqual(self.single(THREAD_HANDLE_BASE), WAIT_TIMEOUT)
        table.signal_thread(THREAD_HANDLE_BASE)
        self.scheduler.create_thread(ARRAY)
        self.scheduler.switch()
        table.abandon_thread(0)
        self.assertEqual(self.multiple((mutex, THREAD_HANDLE_BASE), 1), WAIT_ABANDONED_0)
        self.assertEqual(table.get(mutex).owner, 1)
        self.assertEqual(self.single(THREAD_HANDLE_BASE), 0)
        self.assertEqual(self.errors, [123])


def guest():
    names = ("CreateEventW", "CreateThread", "WaitForSingleObjectEx",
             "WaitForMultipleObjectsEx", "SetEvent", "SetLastError", "GetLastError")
    iat = {name: 0x20d0+i*8 for i, name in enumerate(names)}
    result, params = 0x3100, 0x3180
    code = bytearray()
    base = 0x1000

    def emit(hexstr):
        code.extend(bytes.fromhex(hexstr))

    def rel(prefix, target):
        emit(prefix)
        code.extend(struct.pack("<i", target-(base+len(code)+4)))

    def call(name):
        rel("ff 15", iat[name])

    def record(i):
        rel("89 05", result+4*i)

    def multi(stack_arg):
        emit("b9 01 00 00 00")
        rel("48 8d 15", params)
        emit("45 31 c0 41 b9 ff ff ff ff")
        emit("48 b8 "+stack_arg.to_bytes(8, "little").hex()+" 48 89 44 24 20")
        call("WaitForMultipleObjectsEx")

    emit("48 83 ec 38 31 c9 31 d2 45 31 c0 45 31 c9")
    call("CreateEventW")
    emit("48 89 c3")
    rel("48 89 05", params)
    emit("b9 7b 00 00 00")
    call("SetLastError")
    # Unsupported alertable multiwait must return immediately; worker
    # has not been created, so accepting this request would deadlock.
    multi(HIGH+1)
    record(0)
    call("GetLastError")
    record(1)
    emit("31 c9 31 d2 49 b8 "+(IMAGE_BASE+0x1180).to_bytes(8, "little").hex())
    rel("4c 8d 0d", params)
    emit("48 c7 44 24 20 00 00 00 00 48 c7 44 24 28 00 00 00 00")
    call("CreateThread")
    emit("48 89 c6 b9 7b 00 00 00")
    call("SetLastError")
    # High DWORD is immaterial. This call blocks until worker sets event.
    multi(HIGH)
    record(2)
    call("GetLastError")
    record(3)
    emit("48 89 f1 ba ff ff ff ff 45 31 c0")
    call("WaitForSingleObjectEx")
    record(4)
    emit("48 89 d9 31 d2 41 b8 01 00 00 00")
    call("WaitForSingleObjectEx")
    record(5)
    call("GetLastError")
    record(6)
    emit("48 89 d9 31 d2 49 b8 "+HIGH.to_bytes(8, "little").hex())
    call("WaitForSingleObjectEx")
    record(7)
    emit("48 83 c4 38 31 c0 c3")
    assert len(code) <= 0x180
    entry = bytes(code)
    code.clear()
    base = 0x1180
    emit("48 83 ec 28 48 8b 09")
    call("SetEvent")
    record(8)
    emit("48 83 c4 28 31 c0 c3")
    data = build_image(code=entry.ljust(0x180, b"\x90")+code,
                       callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98+112+8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, 0x2120, 0x20d0)
    data[0x520:0x52d] = b"kernel32.dll\0"
    for i, name in enumerate(names):
        rva = 0x2140+0x20*i
        struct.pack_into("<Q", data, 0x480+i*8, rva)
        struct.pack_into("<Q", data, 0x4d0+i*8, rva)
        at = 0x400+rva-0x2000
        raw = bytes(2)+name.encode("ascii")+bytes(1)
        data[at:at+len(raw)] = raw
    return data


class WaitExGuestTests(unittest.TestCase):
    def test_guest_stack_bool_and_blocking_all_backends(self):
        image = parse_pe(guest())
        for name in ("WaitForSingleObjectEx", "WaitForMultipleObjectsEx"):
            self.assertIn(("kernel32.dll", name), sync_service_placeholders())
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image, return_from_entry=True, win32_threads=True)
        for backend in backends():
            cpu = create_pe_cpu(image, return_from_entry=True, win32_threads=True,
                                win32_sync=True, backend=backend)
            try:
                cpu.run(1000)
                self.assertEqual(struct.unpack("<9I", cpu.memory.read(IMAGE_BASE+0x3100, 36)),
                                 (WAIT_FAILED, 87, 0, 123, 0, WAIT_FAILED, 87, WAIT_TIMEOUT, 1))
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()


if __name__ == "__main__":
    unittest.main()
