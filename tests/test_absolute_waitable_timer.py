"""Fixed virtual UTC timer deadlines and the extended seven-slot ABI."""
import random
import struct
import unittest

from pe_loader import parse_pe
from tests import test_waitable_timer as helpers
from tests.test_waitable_timer import make_guest, BASE, DUE, RESULT
from tests.test_sse41_extrema import backends
from xpider_emu.clock import clock_services
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.sync import Blocked, INFINITE, WAIT_TIMEOUT, event_services
from xpider_emu.threads import FILETIME_EPOCH, FILETIME_PER_TICK, FILETIME_MAX


class AbsoluteWaitableTimers(unittest.TestCase):
    def make(self):
        return helpers.WaitableTimerTests.make(self)

    def test_exact_absolute_boundary_and_equivalent_relative_delay(self):
        rng = random.Random(1601)
        for manual in (False, True):
            cpu, scheduler, table = self.make()
            absolute, relative = table.create_timer(manual), table.create_timer(manual)
            clock = clock_services(cpu, scheduler, cpu.memory)
            now_query = clock["kernel32.dll", "GetSystemTimeAsFileTime"]
            for i in range(512):
                cpu.tsc += rng.randrange(100)
                start = cpu.tsc
                now_query(0x1000)
                now_utc = int.from_bytes(cpu.memory.read(0x1000,8),"little")
                delay = rng.randrange(1,100000)
                deadline = start+(delay+9)//10
                self.assertEqual(now_utc, FILETIME_EPOCH+start*10)
                self.assertEqual(table.set_timer(absolute, now_utc+delay),1)
                self.assertEqual(table.set_timer(relative,-delay),1)
                self.assertEqual(scheduler.next_deadline(),deadline)
                cpu.tsc=deadline-1
                self.assertEqual(table.wait(absolute), WAIT_TIMEOUT)
                self.assertEqual(table.wait(relative), WAIT_TIMEOUT)
                cpu.tsc=deadline
                for handle in (absolute,relative):
                    self.assertEqual(table.wait(handle),0)
                    self.assertEqual(table.wait(handle),0 if manual else WAIT_TIMEOUT)
                self.assertIsNone(scheduler.next_deadline())

    def test_past_and_now_signal_at_arm_and_rearm_period_phase(self):
        for manual in (False,True):
            cpu,scheduler,table=self.make()
            timer=table.create_timer(manual)
            alias,error=table.duplicate(timer)
            self.assertEqual(error,0)
            cpu.tsc=12345
            for due in (0,1,FILETIME_EPOCH-1,FILETIME_EPOCH+123450):
                self.assertEqual(table.set_timer(timer,due,2),1)
                obj=table.get(alias)
                self.assertTrue(obj.signaled)
                self.assertEqual((obj.deadline,obj.period_ticks),(14345,2000))
                self.assertEqual(table.wait(alias),0)
                self.assertEqual(table.wait(timer),0 if manual else WAIT_TIMEOUT)
            cpu.tsc=24678
            self.assertEqual(table.wait(alias),0)
            self.assertEqual(obj.deadline,26345)
            self.assertEqual(table.set_timer(alias,FILETIME_EPOCH+246781,1),1)
            self.assertEqual(obj.deadline,24679)
            self.assertFalse(obj.signaled)
            cpu.tsc=24679
            self.assertEqual(table.wait(timer),0)
            self.assertEqual(obj.deadline,25679)
            self.assertEqual(table.cancel_timer(alias),1)
            self.assertEqual(obj.deadline,None)
            self.assertEqual(table.wait(timer),0 if manual else WAIT_TIMEOUT)
            self.assertEqual(table.close(timer),1)
            self.assertEqual(table.close(alias),1)

    def test_past_due_wakes_waiter_and_wait_all_is_atomic(self):
        cpu,scheduler,table=self.make()
        scheduler.create_thread(0x1000)
        timer,event=table.create_timer(),table.create()
        self.assertEqual(table.set_timer(timer,FILETIME_EPOCH+10000),1)
        with self.assertRaises(Blocked):
            table.wait_multiple([timer,event],True,INFINITE)
        self.assertEqual(scheduler.index,1)
        cpu.tsc=42
        self.assertEqual(table.set_timer(timer,FILETIME_EPOCH+400,1),1)
        self.assertTrue(table.get(timer).signaled)
        self.assertTrue(scheduler.threads[0].runnable)
        self.assertTrue(scheduler.switch())
        self.assertEqual(scheduler.index,0)
        with self.assertRaises(Blocked):
            table.wait_multiple([timer,event],True,INFINITE)
        self.assertEqual(scheduler.index,1)
        self.assertIsNone(scheduler.next_deadline())
        self.assertTrue(table.get(timer).signaled)
        self.assertEqual(table.set(event),1)
        self.assertTrue(scheduler.switch())
        self.assertEqual(table.wait_multiple([timer,event],True,INFINITE),0)
        self.assertFalse(table.get(timer).signaled)

    def test_large_absolute_deadline_saturation_and_invalid_ex_options(self):
        cpu,scheduler,table=self.make()
        h=table.create_timer()
        obj=table.get(h)
        errors=[123]
        api=event_services(table,cpu.memory,set_last_error=errors.append)
        arm=api["kernel32.dll","SetWaitableTimerEx"]
        maxdue=(1<<63)-1
        cpu.memory.write(0x1000,struct.pack("<q",maxdue))
        self.assertEqual(arm(h,0x1000,0xabc00000001,0,0,0,0xffffffffffffffff),1)
        expected=(maxdue-FILETIME_EPOCH+9)//10
        self.assertEqual((obj.deadline,obj.period_ticks,obj.signaled),(expected,1000,False))
        for args in ((h,0,0,0,0,0,0),(h,0x10f9,0,0,0,0,0),
                     (h,0x1000,0x80000000,0,0,0,0),
                     (h,0x1000,0,1,0,0,0),(h,0x1000,0,0,1,0,0),
                     (h,0x1000,0,0,0,1,0)):
            self.assertEqual(arm(*args),0)
            self.assertEqual(errors[-1],87)
            self.assertEqual((obj.deadline,obj.period_ticks,obj.signaled),(expected,1000,False))
        self.assertEqual(arm(0,0x1000,0,0,0,1,0),0)
        self.assertEqual(errors[-1],6)
        cpu.tsc=expected-1
        self.assertEqual(table.wait(h),WAIT_TIMEOUT)
        cpu.tsc=expected
        self.assertEqual(table.wait(h),0)
        self.assertEqual(obj.deadline,expected+1000)
        cpu.tsc=(1<<64)-1
        self.assertEqual(arm(h,0x1000,1,0,0,0,25),1)
        self.assertEqual((obj.deadline,obj.period_ticks,obj.signaled),(None,0,True))
        self.assertEqual(table.wait(h),0)
        self.assertIsNone(scheduler.next_deadline())
        clock=clock_services(cpu,scheduler,cpu.memory)
        clock["kernel32.dll","GetSystemTimeAsFileTime"](0x1000)
        self.assertEqual(int.from_bytes(cpu.memory.read(0x1000,8),"little"),FILETIME_MAX)

    def test_authored_guest_utc_period_and_extended_stack_slots(self):
        for extended in (False,True):
            for backend in backends():
                cpu=create_pe_cpu(parse_pe(make_guest(period=2,extended=extended)),
                                  return_from_entry=True,win32_sync=True,win32_threads=True,
                                  win32_clock=True,backend=backend)
                try:
                    cpu.memory.write(BASE+DUE,struct.pack("<q",FILETIME_EPOCH+50001))
                    real_next=cpu.scheduler.next_deadline
                    deadlines=[]
                    def capture():
                        x=real_next()
                        deadlines.append(x)
                        self.assertLessEqual(len(deadlines),4)
                        return x
                    cpu.scheduler.next_deadline=capture
                    steps=cpu.run(max_steps=1000)
                    self.assertEqual(struct.unpack("<10I",cpu.memory.read(BASE+RESULT,40)),
                                     (1,0,87,1,WAIT_TIMEOUT,0,WAIT_TIMEOUT,1,0,WAIT_TIMEOUT))
                    self.assertEqual(deadlines[-2:],[5001,7001])
                    self.assertGreaterEqual(cpu.tsc,7001)
                    self.assertLess(steps,1000)
                    self.assertIsNone(real_next())
                finally:
                    if cpu.native_runner is not None: cpu.native_runner.close()
