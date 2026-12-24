"""Process-wide timing retains completed threads without charging idle gaps."""
import struct
import unittest

from pe_loader import parse_pe
from tests.test_thread_times import EPOCH, OUT, U64, guest
from tests.test_threads import make_cpu, IMAGE_BASE, THREAD_FN_RVA
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.threads import CURRENT_PROCESS, CURRENT_THREAD, thread_services


def query(api, cpu, handle=CURRENT_PROCESS):
    result = api["kernel32.dll", "GetProcessTimes"](handle, OUT, OUT+8, OUT+16, OUT+24)
    return result, struct.unpack("<4Q", cpu.memory.read(OUT, 32))


class ProcessTimeTests(unittest.TestCase):
    def test_completed_and_closed_worker_still_contributes(self):
        cpu = make_cpu()
        scheduler = cpu.scheduler
        api = thread_services(scheduler)
        self.assertEqual(query(api, cpu), (1, (EPOCH, 0, 0, 0)))
        main = scheduler.threads[0]
        main.execution_ticks = 13
        cpu.tsc = 4000
        worker = api["kernel32.dll", "CreateThread"](0, 0, IMAGE_BASE+THREAD_FN_RVA, 0, 4)
        self.assertEqual(query(api, cpu), (1, (EPOCH, 0, 0, 130)))
        api["kernel32.dll", "ResumeThread"](worker)
        self.assertTrue(scheduler.switch())
        self.assertEqual(scheduler.index, 1)
        scheduler.threads[1].execution_ticks = 7
        cpu.tsc = 7000
        scheduler.exit_current(42)
        self.assertTrue(scheduler.switch())
        self.assertEqual(query(api, cpu), (1, (EPOCH, 0, 0, 200)))
        self.assertEqual(api["kernel32.dll", "CloseHandle"](worker), 1)
        main.execution_ticks += 3
        cpu.tsc = 9000
        self.assertEqual(query(api, cpu), (1, (EPOCH, 0, 0, 230)))
        scheduler.exit_current(0)
        self.assertFalse(scheduler.switch())
        cpu.tsc = 15000
        self.assertEqual(query(api, cpu), (1, (EPOCH, EPOCH+90000, 0, 230)))

    def test_main_exit_does_not_end_running_process(self):
        cpu = make_cpu()
        scheduler = cpu.scheduler
        api = thread_services(scheduler)
        api["kernel32.dll", "CreateThread"](0, 0, IMAGE_BASE+THREAD_FN_RVA)
        scheduler.threads[0].execution_ticks = 5
        cpu.tsc = 20
        scheduler.exit_current(0)
        self.assertTrue(scheduler.switch())
        scheduler.threads[1].execution_ticks = 3
        self.assertEqual(query(api, cpu), (1, (EPOCH, 0, 0, 80)))
        cpu.tsc = 40
        scheduler.exit_current(0)
        self.assertFalse(scheduler.switch())
        self.assertEqual(query(api, cpu), (1, (EPOCH, EPOCH+400, 0, 80)))

    def test_handles_and_output_validation(self):
        cpu = make_cpu()
        api = thread_services(cpu.scheduler)
        callback = api["kernel32.dll", "GetProcessTimes"]
        worker = api["kernel32.dll", "CreateThread"](0, 0, IMAGE_BASE+THREAD_FN_RVA)
        cpu.memory.write(OUT, b"!"*64)
        cpu.memory.map(0x200000, 7, "rw", b"?"*7)
        error = api["kernel32.dll", "GetLastError"]
        for handle in (0, 1, CURRENT_THREAD, worker):
            self.assertEqual(query(api, cpu, handle), (0, struct.unpack("<4Q", b"!"*32)))
            self.assertEqual(error(), 6)
        for i in range(4):
            for bad in (0, IMAGE_BASE, 0x1234, 0x200000):
                pointers = [OUT+j*8 for j in range(4)]
                pointers[i] = bad
                self.assertEqual(callback(CURRENT_PROCESS, *pointers), 0)
                self.assertEqual(error(), 87)
                self.assertEqual(cpu.memory.read(OUT, 64), b"!"*64)
                self.assertEqual(cpu.memory.read(0x200000, 7), b"?"*7)
        self.assertEqual(callback(CURRENT_PROCESS, OUT, OUT+8, OUT+16, OUT+17), 0)
        self.assertEqual(cpu.memory.read(OUT, 64), b"!"*64)
        self.assertEqual(query(api, cpu), (1, (EPOCH, 0, 0, 0)))
        self.assertEqual(error(), 87)
        self.assertEqual(cpu.memory.read(OUT+32, 32), b"!"*32)

    def test_sum_saturates_after_combining_threads(self):
        cpu = make_cpu()
        scheduler = cpu.scheduler
        api = thread_services(scheduler)
        api["kernel32.dll", "CreateThread"](0, 0, IMAGE_BASE+THREAD_FN_RVA)
        for thread in scheduler.threads:
            thread.execution_ticks = U64//20+1
        self.assertEqual(query(api, cpu), (1, (EPOCH, 0, 0, U64)))
        scheduler.threads[0].creation_tick = U64
        cpu.tsc = U64
        scheduler.exit_current(0)
        self.assertTrue(scheduler.switch())
        scheduler.exit_current(0)
        self.assertFalse(scheduler.switch())
        self.assertEqual(query(api, cpu), (1, (U64, U64, 0, U64)))

    def test_guest_observes_total_from_fifth_stack_argument(self):
        for explicit in (False, True):
            with self.subTest(explicit=explicit):
                image = parse_pe(guest(explicit, process=True))
                with self.assertRaises(PEExecutionError):
                    create_pe_cpu(image, return_from_entry=True, win32_clock=True, win32_sync=True)
                cpu = create_pe_cpu(image, return_from_entry=True, win32_threads=True,
                                    win32_sync=True, win32_clock=True)
                steps = cpu.run(max_steps=1000)
                row = struct.unpack("<4Q", cpu.memory.read(OUT+96, 32))
                self.assertEqual(row, (EPOCH, 0, 0, 10*(steps-2)))
                self.assertGreaterEqual(cpu.tsc-steps, 4998)
                self.assertEqual(struct.unpack("<4I", cpu.memory.read(OUT+0xa0, 16)), (1,)*4)
                self.assertEqual(query(thread_services(cpu.scheduler), cpu),
                                 (1, (EPOCH, EPOCH+10*cpu.tsc, 0, 10*steps)))


if __name__ == "__main__":
    unittest.main()
