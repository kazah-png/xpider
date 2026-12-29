"""Synthetic cycle queries expose raw dispatch history independently of FILETIME."""
import random
import struct
import unittest

from tests.test_repeated_device_imports import fixture
from tests.test_sse41_extrema import backends
from tests.test_threads import make_cpu, IMAGE_BASE, THREAD_FN_RVA
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.threads import CURRENT_THREAD, CURRENT_PROCESS, LAST_ERROR_OFFSET, thread_services

OUT = IMAGE_BASE + 0x3100
MAX = (1 << 64) - 1


class CycleTimeTests(unittest.TestCase):
    def setUp(self):
        self.cpu = make_cpu()
        self.scheduler = self.cpu.scheduler
        self.api = thread_services(self.scheduler)

    def call(self, name, *args):
        return self.api["kernel32.dll", name](*args)

    def error(self):
        return int.from_bytes(self.cpu.memory.read(self.cpu.gs_base + LAST_ERROR_OFFSET, 4), "little")

    def query(self, name, handle):
        self.cpu.memory.write(OUT, b"!" * 16)
        result = self.call(name, handle, OUT)
        record = self.cpu.memory.read(OUT, 16)
        self.assertEqual(record[8:], b"!" * 8)
        return result, int.from_bytes(record[:8], "little")

    def test_seeded_dispatch_history_excludes_idle_and_clock_edits(self):
        rng = random.Random(73137)
        handles = [CURRENT_THREAD]
        for _ in range(3):
            handles.append(self.call("CreateThread", 0, 0, IMAGE_BASE+THREAD_FN_RVA, 0, 0))
        expected = [0] * len(handles)
        for _ in range(4096):
            action = rng.randrange(4)
            if action == 0:
                self.assertTrue(self.scheduler.switch())
            elif action == 1:
                self.cpu.tsc = rng.getrandbits(64)
            elif action == 2:
                self.scheduler.advance_idle(self.cpu.tsc + rng.randrange(1, 2000))
            else:
                self.scheduler.account_dispatch()
                expected[self.scheduler.index] += 1
            index = self.scheduler.index
            self.call("SetLastError", 173)
            self.assertEqual(self.query("QueryThreadCycleTime", CURRENT_THREAD), (1, expected[index]))
            for i, handle in enumerate(handles[1:], 1):
                self.assertEqual(self.query("QueryThreadCycleTime", handle), (1, expected[i]))
            self.assertEqual(self.query("QueryProcessCycleTime", CURRENT_PROCESS), (1, sum(expected)))
            self.assertEqual(self.error(), 173)

    def test_suspended_exited_and_closed_worker_lifetimes(self):
        handle = self.call("CreateThread", 0, 0, IMAGE_BASE+THREAD_FN_RVA, 0, 4)
        self.scheduler.account_dispatch()
        self.assertEqual(self.query("QueryThreadCycleTime", handle), (1, 0))
        self.assertEqual(self.call("ResumeThread", handle), 1)
        self.assertTrue(self.scheduler.switch())
        self.assertEqual(self.scheduler.index, 1)
        for _ in range(13):
            self.scheduler.account_dispatch()
        self.assertEqual(self.query("QueryThreadCycleTime", CURRENT_THREAD), (1, 13))
        self.scheduler.exit_current(0)
        self.assertTrue(self.scheduler.switch())
        self.assertEqual(self.query("QueryThreadCycleTime", handle), (1, 13))
        self.assertEqual(self.call("CloseHandle", handle), 1)
        self.assertEqual(self.query("QueryThreadCycleTime", handle)[0], 0)
        self.assertEqual(self.error(), 6)
        self.assertEqual(self.query("QueryProcessCycleTime", CURRENT_PROCESS), (1, 14))
        self.assertEqual(self.query("QueryThreadCycleTime", CURRENT_THREAD), (1, 1))

    def test_cycle_and_filetime_saturate_independently(self):
        handle = self.call("CreateThread", 0, 0, IMAGE_BASE+THREAD_FN_RVA, 0, 4)
        self.scheduler.threads[0].execution_ticks = MAX // 10 + 1
        self.assertEqual(self.call("GetProcessTimes", CURRENT_PROCESS, OUT, OUT+8, OUT+16, OUT+24), 1)
        self.assertEqual(int.from_bytes(self.cpu.memory.read(OUT+24, 8), "little"), MAX)
        self.assertEqual(self.query("QueryProcessCycleTime", CURRENT_PROCESS), (1, MAX//10+1))
        self.scheduler.threads[1].execution_ticks = MAX
        self.assertEqual(self.query("QueryThreadCycleTime", handle), (1, MAX))
        self.assertEqual(self.query("QueryProcessCycleTime", CURRENT_PROCESS), (1, MAX))
        self.scheduler.threads[1].execution_ticks += 1
        self.assertEqual(self.query("QueryThreadCycleTime", handle), (1, MAX))
        self.assertEqual(self.query("QueryThreadCycleTime", CURRENT_THREAD), (1, MAX//10+1))

    def test_invalid_handles_and_exact_output_spans(self):
        mem = self.cpu.memory
        mem.map(0, 8, "rw", b"0"*8)
        mem.map(0x200000, 7, "rw", b"?"*7)
        mem.map(0x200007, 8, "rw", b"X"*8)
        mem.map(MAX-7, 8, "rw", b"N"*8)
        for name, valid, wrong in (("QueryProcessCycleTime", CURRENT_PROCESS, CURRENT_THREAD),
                                   ("QueryThreadCycleTime", CURRENT_THREAD, CURRENT_PROCESS)):
            for bad in (0, 1, None, [], True, float(valid), wrong, -1):
                mem.write(OUT, b"!"*16)
                self.assertEqual(self.call(name, bad, OUT), 0)
                self.assertEqual(self.error(), 6)
                self.assertEqual(mem.read(OUT, 16), b"!"*16)
            for bad in (0, -1, True, None, IMAGE_BASE, 0x200000, MAX-6, MAX+1):
                self.assertEqual(self.call(name, valid, bad), 0)
                self.assertEqual(self.error(), 87)
                self.assertEqual(mem.read(0, 8), b"0"*8)
                self.assertEqual(mem.read(0x200000, 7), b"?"*7)
                self.assertEqual(mem.read(0x200007, 8), b"X"*8)
            self.assertEqual(self.call(name, valid, MAX-7), 1)
            self.assertEqual(mem.read(MAX-7, 8), bytes(8))

    def test_process_sum_and_filetime_coherence(self):
        worker = self.call("CreateThread", 0, 0, IMAGE_BASE+THREAD_FN_RVA, 0, 0)
        for _ in range(37):
            self.scheduler.account_dispatch()
        self.scheduler.switch()
        for _ in range(23):
            self.scheduler.account_dispatch()
        self.scheduler.advance_idle(500)
        self.assertEqual(self.query("QueryThreadCycleTime", worker), (1, 23))
        self.assertEqual(self.query("QueryProcessCycleTime", CURRENT_PROCESS), (1, 60))
        self.assertEqual(self.call("GetThreadTimes", worker, OUT, OUT+8, OUT+16, OUT+24), 1)
        self.assertEqual(struct.unpack("<4Q", self.cpu.memory.read(OUT, 32))[2:], (0, 230))
        self.assertEqual(self.call("GetSystemTimes", OUT, OUT+8, OUT+16), 1)
        self.assertEqual(struct.unpack("<3Q", self.cpu.memory.read(OUT, 24)), (5000, 5000, 600))

    def test_repeated_named_iats_and_sleep_across_cpu_selections(self):
        code = bytearray.fromhex("48 83 ec 28")
        def rel(op, target):
            code.extend(bytes.fromhex(op))
            code.extend(struct.pack("<i", target-(0x1000+len(code)+4)))
        for i in range(2):
            for j, handle in enumerate((CURRENT_THREAD, CURRENT_PROCESS)):
                code.extend(bytes.fromhex("48 b9") + struct.pack("<Q", handle))
                rel("48 8d 15", 0x3100+16*i+8*j)
                rel("ff 15", 0x2200+i*0x40+8*j)
                rel("89 05", 0x3180+8*i+4*j)
            if not i:
                code.extend(bytes.fromhex("b9 03 00 00 00"))
                rel("ff 15", 0x2210)
        code.extend(bytes.fromhex("48 83 c4 28 31 c0 c3"))
        image, _ = fixture("kernel32.dll", ("QueryThreadCycleTime", "QueryProcessCycleTime", "Sleep"), bytes(code))
        with self.assertRaises(PEExecutionError):
            create_pe_cpu(image, win32_clock=True)
        for backend in backends():
            cpu = create_pe_cpu(image, win32_threads=True, win32_clock=True,
                                return_from_entry=True, backend=backend)
            try:
                steps = cpu.run(1000)
                records = struct.unpack("<4Q", cpu.memory.read(OUT, 32))
                self.assertEqual(records[0], 5)
                self.assertEqual(records[1], records[0]+5)
                self.assertGreater(records[2], records[1])
                self.assertEqual(records[3], records[2]+5)
                self.assertEqual(records[3], steps-5)
                self.assertEqual(cpu.scheduler.idle_ticks, 3000)
                self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3180, 16), struct.pack("<4I", 1, 1, 1, 1))
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()
