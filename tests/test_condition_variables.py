"""Condition waits release and reacquire opaque critical sections and SRW locks."""

import struct
import unittest

from pe_loader import parse_pe
from tests.test_tls import build_image
from xpider_emu.cpu import CPU
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import PEExecutionError, create_pe_cpu
from xpider_emu.sync import Blocked, EventTable, INFINITE, event_services
from xpider_emu.threads import Scheduler

LOCK = 0x1000
COND = 0x1040
OTHER = 0x1048
BASE = 0x140000000


class ConditionTests(unittest.TestCase):
    def setUp(self):
        self.memory = Memory()
        self.memory.map(0x1000, 0x1000, "rw", b"!" * 0x1000)
        self.memory.map(0x3000, 8, "r")
        self.cpu = CPU(self.memory, rip=0x1000)
        self.scheduler = Scheduler(self.memory, self.cpu)
        self.events = EventTable(self.scheduler)
        self.errors = []
        self.services = event_services(self.events, self.memory, set_last_error=self.errors.append)
        self.call("InitializeCriticalSection", LOCK)
        self.call("InitializeConditionVariable", COND)
        self.obj = self.events.critical_sections.objects[LOCK]

    def call(self, name, *args):
        return self.services["kernel32.dll", name](*args)

    def lock(self):
        self.call("EnterCriticalSection", LOCK)

    def unlock(self):
        self.call("LeaveCriticalSection", LOCK)

    def wait(self, ticks=INFINITE, cond=COND):
        return self.call("SleepConditionVariableCS", cond, LOCK, ticks)

    def test_static_zero_nonsticky_wakes_and_invalid_storage(self):
        self.assertEqual(self.memory.read(COND, 9), bytes(8)+b"!")
        self.memory.write(OTHER, bytes(8))
        for cond in (COND, OTHER):
            self.call("WakeConditionVariable", cond)
            self.call("WakeAllConditionVariable", cond)
            self.lock()
            self.assertEqual(self.wait(1<<32, cond), 0)
            self.assertEqual(self.errors[-1], 1460)
            self.assertEqual((self.obj.owner,self.obj.recursion), (0,1))
            self.unlock()
        for address in (0, COND+1, 0x3000, 0x5000, LOCK, LOCK+32):
            with self.assertRaises(ValueError):
                self.call("InitializeConditionVariable", address)
            with self.assertRaises(ValueError):
                self.call("WakeConditionVariable", address)
        self.lock()
        self.assertEqual(self.wait(100, COND+16), 0)  # nonzero storage
        self.assertEqual(self.errors[-1], 87)
        self.assertEqual((self.obj.owner,self.obj.recursion), (0,1))
        self.lock()  # recursion is invalid for SleepConditionVariableCS
        self.assertEqual(self.wait(100), 0)
        self.assertEqual(self.obj.recursion, 2)
        self.assertEqual(self.errors[-1], 87)
        self.unlock()
        self.unlock()
        self.assertEqual(self.wait(100), 0)  # not the owner
        self.assertEqual(self.errors[-1], 87)

    def test_release_then_wake_then_contended_reacquisition(self):
        self.lock()
        self.scheduler.create_thread(0x1000)
        with self.assertRaises(Blocked):
            self.wait()
        self.assertEqual(self.scheduler.index, 1)
        self.assertIsNone(self.obj.owner)
        with self.assertRaisesRegex(ValueError, "awaited"):
            self.call("DeleteCriticalSection", LOCK)
        with self.assertRaises(ValueError):
            self.call("InitializeConditionVariable", COND)
        self.assertEqual(self.call("InitializeCriticalSectionAndSpinCount", COND), 0)
        self.assertEqual(self.errors, [87])
        with self.assertRaises(ValueError):
            self.call("InitializeSRWLock", COND)
        self.lock()
        self.unlock()
        self.assertTrue(self.scheduler.threads[0].blocked)  # releasing alone is not a wake
        self.lock()
        self.call("WakeConditionVariable", COND)
        self.scheduler.switch()
        self.assertEqual(self.scheduler.index, 0)
        with self.assertRaises(Blocked):
            self.wait()  # signalled but must reacquire, without sleeping again
        self.assertEqual(self.scheduler.index, 1)
        self.assertEqual(self.obj.waiters, {0})
        self.call("WakeAllConditionVariable", COND)
        self.assertTrue(self.scheduler.threads[0].blocked)  # already signalled
        self.unlock()
        self.scheduler.switch()
        self.assertEqual(self.wait(), 1)
        self.assertEqual((self.obj.owner,self.obj.recursion), (0,1))
        self.assertEqual(self.errors, [87])  # success did not overwrite the error
        self.unlock()
        self.call("DeleteCriticalSection", LOCK)
        self.call("InitializeConditionVariable", COND)  # now reusable

    def test_timeout_remains_timeout_while_reacquiring(self):
        self.lock()
        self.scheduler.create_thread(0x1000)
        with self.assertRaises(Blocked):
            self.wait(5)
        self.assertEqual(self.scheduler.next_deadline(), 5000)
        self.lock()
        self.cpu.tsc = 5000
        # A wake at the exact deadline does not steal the timeout.
        self.call("WakeConditionVariable", COND)
        self.scheduler.switch()
        with self.assertRaises(Blocked):
            self.wait(5)
        self.assertEqual(self.scheduler.index, 1)
        self.assertIsNone(self.scheduler.next_deadline())
        self.cpu.tsc = 10000
        self.assertFalse(self.scheduler.wake_sleepers(self.cpu.tsc))
        self.assertTrue(self.scheduler.threads[0].blocked)
        self.unlock()
        self.scheduler.switch()
        self.assertEqual(self.wait(5), 0)
        self.assertEqual((self.obj.owner,self.obj.recursion), (0,1))
        self.assertEqual(self.errors, [1460])
        self.unlock()

    def test_wake_before_deadline_while_suspended(self):
        self.lock()
        self.scheduler.create_thread(0x1000)
        with self.assertRaises(Blocked):
            self.wait(2)
        self.scheduler.threads[0].suspend_count = 1
        self.cpu.tsc = 1999
        self.call("WakeConditionVariable", COND)
        self.assertIsNone(self.scheduler.threads[0].waiting_until)
        self.assertFalse(self.scheduler.threads[0].runnable)
        self.cpu.tsc = 3000
        self.scheduler.threads[0].suspend_count = 0
        self.scheduler.switch()
        self.assertEqual(self.wait(2), 1)
        self.assertEqual(self.errors, [])
        self.unlock()

    def test_wake_one_and_all_do_not_cross_condition_addresses(self):
        self.memory.write(OTHER, bytes(8))
        for _ in range(3):
            self.scheduler.create_thread(0x1000)
        self.scheduler.switch()
        for i, cond in enumerate((COND, COND, OTHER), 1):
            self.assertEqual(self.scheduler.index, i)
            self.lock()
            with self.assertRaises(Blocked):
                self.wait(cond=cond)
        self.assertEqual(self.scheduler.index, 0)
        self.call("WakeConditionVariable", COND)
        self.assertFalse(self.scheduler.threads[1].blocked)
        self.assertTrue(self.scheduler.threads[2].blocked)
        self.assertTrue(self.scheduler.threads[3].blocked)
        self.call("WakeAllConditionVariable", COND)
        self.assertFalse(self.scheduler.threads[2].blocked)
        self.assertTrue(self.scheduler.threads[3].blocked)
        self.call("WakeAllConditionVariable", OTHER)
        for i, cond in enumerate((COND,COND,OTHER), 1):
            self.scheduler.switch()
            self.assertEqual(self.scheduler.index, i)
            self.assertEqual(self.wait(cond=cond),1)
            self.unlock()

    def test_live_srw_alias_rejected_and_idle_address_reusable(self):
        self.call("InitializeSRWLock", OTHER)
        self.call("AcquireSRWLockExclusive", OTHER)
        for name in ("InitializeConditionVariable", "WakeConditionVariable", "WakeAllConditionVariable"):
            with self.assertRaises(ValueError):
                self.call(name, OTHER)
        self.lock()
        self.assertEqual(self.wait(10, OTHER), 0)
        self.assertEqual((self.obj.owner, self.obj.recursion), (0, 1))
        self.assertEqual(self.errors[-1], 87)
        self.unlock()
        self.call("ReleaseSRWLockExclusive", OTHER)
        self.call("InitializeConditionVariable", OTHER)
        self.call("WakeAllConditionVariable", OTHER)

    def test_idle_deadline_and_owner_poison(self):
        self.lock()
        self.scheduler.create_thread(0x1000)
        with self.assertRaises(Blocked):
            self.wait(1)
        self.cpu.tsc = 1000
        self.assertTrue(self.scheduler.wake_sleepers(1000))
        self.scheduler.switch()
        self.assertEqual(self.wait(1),0)
        self.assertEqual(self.errors,[1460])
        self.unlock()
        self.lock()
        with self.assertRaises(Blocked):
            self.wait()
        self.lock()
        self.scheduler.exit_current(12)
        self.assertTrue(self.scheduler.switch())
        self.assertEqual(self.scheduler.index,0)
        with self.assertRaisesRegex(ValueError,"owner terminated"):
            self.wait()


def make_guest(srw_shared=None):
    names = ("InitializeCriticalSection", "InitializeConditionVariable",
             "EnterCriticalSection", "LeaveCriticalSection", "SleepConditionVariableCS",
             "WakeConditionVariable", "CreateThread", "WaitForSingleObject",
             "GetLastError", "SetLastError", "DeleteCriticalSection")
    init, enter, leave, sleep_name = (names[0], names[2], names[3], names[4])
    if srw_shared is not None:
        mode = "Shared" if srw_shared else "Exclusive"
        init, enter, leave, sleep_name = ("InitializeSRWLock", "AcquireSRWLock"+mode,
                                        "ReleaseSRWLock"+mode, "SleepConditionVariableSRW")
        names = (init, names[1], enter, leave, sleep_name, *names[5:-1])
        if srw_shared:
            names += ("AcquireSRWLockExclusive", "ReleaseSRWLockExclusive")
    iat = {name: 0x20F0+i*8 for i,name in enumerate(names)}
    lock, cond, result = 0x3040, 0x3080, 0x3100
    code = bytearray()

    def emit(hexstr):
        code.extend(bytes.fromhex(hexstr))

    def rel(prefix, target):
        emit(prefix)
        code.extend(struct.pack("<i",target-(0x1000+len(code)+4)))

    def call(name):
        rel("ff 15",iat[name])

    def unary(name,address):
        rel("48 8d 0d",address)
        call(name)

    def sleep(ms):
        rel("48 8d 0d",cond)
        rel("48 8d 15",lock)
        emit("41 b8")
        code.extend(struct.pack("<I",ms))
        if srw_shared is not None:
            emit("41 b9")
            code.extend(struct.pack("<I", int(srw_shared)))
        call(sleep_name)

    def save(slot):
        rel("89 05",result+slot*4)

    emit("48 83 ec 38")
    unary(init,lock)
    unary("InitializeConditionVariable",cond)
    emit("b9 63 00 00 00")
    call("SetLastError")
    unary(enter,lock)
    emit("31 c9 31 d2 49 b8")
    code.extend(struct.pack("<Q",BASE+0x1120))
    emit("45 31 c9 48 c7 44 24 20 00 00 00 00 48 c7 44 24 28 00 00 00 00")
    call("CreateThread")
    emit("48 89 c3")
    sleep(INFINITE)
    save(0)
    call("GetLastError")
    save(1)
    rel("8b 05",result+24)
    save(2)
    unary(leave,lock)
    emit("48 89 d9 ba ff ff ff ff")
    call("WaitForSingleObject")
    save(3)
    unary(enter,lock)
    sleep(3)
    save(4)
    call("GetLastError")
    save(5)
    unary(leave,lock)
    if srw_shared is None:
        unary("DeleteCriticalSection",lock)
    emit("48 83 c4 38 31 c0 c3")
    assert len(code) <= 0x120
    code.extend(bytes(0x120-len(code)))
    emit("48 83 ec 28")
    unary("AcquireSRWLockExclusive" if srw_shared else enter,lock)
    emit("b8 2a 00 00 00")
    save(6)
    unary("WakeConditionVariable",cond)
    unary("ReleaseSRWLockExclusive" if srw_shared else leave,lock)
    emit("48 83 c4 28 31 c0 c3")
    assert len(code) <= 0x200
    data = build_image(code=bytes(code),callbacks=(),directory=(0,0))
    struct.pack_into("<II",data,0x98+112+8,0x2040,40)
    struct.pack_into("<IIIII",data,0x440,0x2080,0,0,0x2180,0x20F0)
    data[0x580:0x58D] = b"kernel32.dll\0"
    at=0x21A0
    for i,name in enumerate(names):
        struct.pack_into("<Q",data,0x480+i*8,at)
        struct.pack_into("<Q",data,0x4F0+i*8,at)
        raw=b"\0\0"+name.encode("ascii")+b"\0"
        data[0x400+at-0x2000:0x400+at-0x2000+len(raw)]=raw
        at+=len(raw)
    return data


class GuestConditionTests(unittest.TestCase):
    def test_guest_wake_and_timeout_after_reacquire(self):
        image=parse_pe(make_guest())
        with self.assertRaisesRegex(PEExecutionError,"InitializeCriticalSection"):
            create_pe_cpu(image,return_from_entry=True,win32_threads=True)
        cpu=create_pe_cpu(image,return_from_entry=True,win32_threads=True,win32_sync=True)
        steps=cpu.run(max_steps=1000)
        self.assertLess(steps,200)
        self.assertGreaterEqual(cpu.tsc-steps,2900)
        self.assertEqual(struct.unpack("<7I",cpu.memory.read(BASE+0x3100,28)),
                         (1,99,42,0,0,1460,42))
        self.assertTrue(all(thread.halted for thread in cpu.scheduler.threads))


class SRWConditionTests(unittest.TestCase):
    def setUp(self):
        self.memory = Memory()
        self.memory.map(0x1000, 0x1000, "rw")
        self.cpu = CPU(self.memory, rip=0x1000)
        self.scheduler = Scheduler(self.memory, self.cpu)
        self.events = EventTable(self.scheduler)
        self.errors = []
        self.services = event_services(self.events, self.memory, set_last_error=self.errors.append)

    def call(self, name, *args):
        return self.services["kernel32.dll", name](*args)

    def acquire(self, shared):
        self.call("AcquireSRWLock" + ("Shared" if shared else "Exclusive"), LOCK)

    def release(self, shared):
        self.call("ReleaseSRWLock" + ("Shared" if shared else "Exclusive"), LOCK)

    def sleep(self, shared, timeout=INFINITE, cond=COND):
        return self.call("SleepConditionVariableSRW", cond, LOCK, timeout, shared)

    def test_zero_poll_invalid_modes_and_storage(self):
        for shared in (0, 1):
            self.acquire(shared)
            obj = self.events.srw_locks.objects[LOCK]
            for flags in (1-shared, 2, 0xffffffff):
                self.assertEqual(self.sleep(flags, 2), 0)
                self.assertEqual(self.errors[-1], 87)
                self.assertTrue(obj.owns(0))
            self.assertEqual(self.sleep(shared, 1, cond=LOCK), 0)
            self.assertEqual(self.errors[-1], 87)
            self.call("WakeAllConditionVariable", COND)
            self.assertEqual(self.sleep((1<<32) | shared, 1<<32), 0)
            self.assertEqual(self.errors[-1], 1460)
            self.release(shared)
            self.assertNotIn(LOCK, self.events.srw_locks.objects)
        self.assertEqual(self.sleep(0, 1), 0)
        self.assertEqual(self.errors[-1], 87)

    def test_shared_then_exclusive_contended_reacquisition(self):
        self.acquire(1)
        self.scheduler.create_thread(0x1000)
        with self.assertRaises(Blocked):
            self.sleep(1)
        obj = self.events.srw_locks.objects[LOCK]
        self.assertEqual(obj.condition_waiters, {0})
        self.assertFalse(obj.readers)
        with self.assertRaises(ValueError):
            self.call("InitializeSRWLock", LOCK)
        with self.assertRaises(ValueError):
            self.call("InitializeConditionVariable", LOCK)
        self.acquire(0)
        self.release(0)
        self.assertTrue(self.scheduler.threads[0].blocked)
        self.acquire(0)
        self.call("WakeConditionVariable", COND)
        self.scheduler.switch()
        with self.assertRaises(Blocked):
            self.sleep(1)
        self.assertEqual(obj.waiters, {0})
        self.assertEqual(obj.condition_waiters, {0})
        self.release(0)
        self.scheduler.switch()
        self.assertEqual(self.sleep(1), 1)
        self.assertEqual(obj.readers, {0})
        self.assertFalse(obj.condition_waiters)
        self.release(1)
        self.assertNotIn(LOCK, self.events.srw_locks.objects)

    def test_exclusive_timeout_waits_for_last_reader(self):
        self.acquire(0)
        self.scheduler.create_thread(0x1000)
        self.scheduler.create_thread(0x1000)
        with self.assertRaises(Blocked):
            self.sleep(0, 2)
        self.acquire(1)
        self.scheduler.switch()
        self.acquire(1)
        obj = self.events.srw_locks.objects[LOCK]
        self.cpu.tsc = 2000
        self.call("WakeConditionVariable", COND)
        self.scheduler.switch()
        with self.assertRaises(Blocked):
            self.sleep(0, 2)
        self.assertIsNone(self.scheduler.next_deadline())
        self.release(1)
        self.assertTrue(self.scheduler.threads[0].blocked)
        self.scheduler.switch()
        self.release(1)
        self.scheduler.switch()
        self.assertEqual(self.sleep(0, 2), 0)
        self.assertEqual(self.errors, [1460])
        self.assertEqual(obj.writer, 0)
        self.release(0)

    def test_wake_all_shared_waiters_retain_original_mode(self):
        for i in range(2):
            self.scheduler.create_thread(0x1000)
        for i in range(2):
            self.acquire(1)
            with self.assertRaises(Blocked):
                self.sleep(1)
        self.acquire(0)
        self.call("WakeAllConditionVariable", COND)
        self.release(0)
        self.scheduler.switch()
        self.assertEqual(self.sleep(1), 1)
        self.scheduler.switch()
        self.assertEqual(self.sleep(1), 1)
        obj = self.events.srw_locks.objects[LOCK]
        self.assertEqual(obj.readers, {0, 1})
        self.release(1)
        self.scheduler.switch()
        self.scheduler.switch()
        self.release(1)
        self.assertNotIn(LOCK, self.events.srw_locks.objects)

    def test_poisoned_lock_wakes_condition_sleeper(self):
        self.acquire(0)
        self.scheduler.create_thread(0x1000)
        with self.assertRaises(Blocked):
            self.sleep(0)
        self.acquire(1)
        self.scheduler.exit_current(12)
        self.assertTrue(self.scheduler.switch())
        with self.assertRaisesRegex(ValueError, "owner terminated"):
            self.sleep(0)

    def test_shared_notification_survives_suspension_and_original_deadline(self):
        self.acquire(1)
        self.scheduler.create_thread(0x1000)
        with self.assertRaises(Blocked):
            self.sleep(1, 2)
        self.scheduler.threads[0].suspend_count = 1
        self.cpu.tsc = 1999
        self.call("WakeConditionVariable", COND)
        self.assertIsNone(self.scheduler.threads[0].waiting_until)
        self.acquire(1)
        self.cpu.tsc = 3000
        self.scheduler.threads[0].suspend_count = 0
        self.scheduler.switch()
        self.assertEqual(self.sleep(1, 2), 1)
        self.assertEqual(self.events.srw_locks.objects[LOCK].readers, {0, 1})
        self.assertFalse(self.errors)
        self.release(1)
        self.scheduler.switch()
        self.release(1)

    def test_mixed_wait_modes_share_notification_order(self):
        self.acquire(0)
        self.scheduler.create_thread(0x1000)
        self.scheduler.create_thread(0x1000)
        with self.assertRaises(Blocked):
            self.sleep(0)
        self.acquire(1)
        with self.assertRaises(Blocked):
            self.sleep(1)
        self.call("WakeConditionVariable", COND)
        self.assertFalse(self.scheduler.threads[0].blocked)
        self.assertTrue(self.scheduler.threads[1].blocked)
        self.scheduler.switch()
        self.assertEqual(self.sleep(0), 1)
        self.call("WakeAllConditionVariable", COND)
        self.scheduler.switch()
        with self.assertRaises(Blocked):
            self.sleep(1)
        self.scheduler.switch()
        self.assertEqual(self.scheduler.index, 0)
        self.release(0)
        self.scheduler.switch()
        self.assertEqual(self.sleep(1), 1)
        self.release(1)
        self.assertNotIn(LOCK, self.events.srw_locks.objects)

    def test_guest_shared_and_exclusive(self):
        for mode in (False, True):
            with self.subTest(shared=mode):
                image = parse_pe(make_guest(mode))
                cpu = create_pe_cpu(image, return_from_entry=True, win32_threads=True, win32_sync=True)
                steps = cpu.run(max_steps=1000)
                self.assertLess(steps, 200)
                self.assertGreaterEqual(cpu.tsc-steps, 2900)
                self.assertEqual(struct.unpack("<7I", cpu.memory.read(BASE+0x3100,28)),
                                 (1,99,42,0,0,1460,42))
                self.assertTrue(all(thread.halted for thread in cpu.scheduler.threads))
