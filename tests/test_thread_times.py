"""Synthetic FILETIME snapshots keep idle time separate from thread dispatch."""
import struct
import unittest

from pe_loader import parse_pe
from tests.test_threads import make_cpu, make_thread_pe, IMAGE_BASE, THREAD_FN_RVA
from tests.test_tls import build_image
from xpider_emu.pe_runner import create_pe_cpu, PEExecutionError
from xpider_emu.threads import (CURRENT_THREAD, CURRENT_PROCESS, LAST_ERROR_OFFSET,
                                thread_services)

EPOCH = 116444736000000000  # 1970-01-01 UTC expressed in 100 ns units
OUT = IMAGE_BASE+0x3100
U64 = (1 << 64)-1


def times(api, cpu, handle, out=OUT):
    result = api["kernel32.dll", "GetThreadTimes"](handle, out, out+8, out+16, out+24)
    return result, struct.unpack("<4Q", cpu.memory.read(out, 32))


class ThreadTimeTests(unittest.TestCase):
    def test_creation_suspended_worker_and_independent_dispatch_counts(self):
        cpu = make_cpu()
        scheduler = cpu.scheduler
        api = thread_services(scheduler)
        cpu.memory.write(cpu.gs_base+LAST_ERROR_OFFSET, b"\x2a\0\0\0")
        self.assertEqual(times(api, cpu, CURRENT_THREAD), (1, (EPOCH, 0, 0, 0)))
        cpu.tsc = 4000
        worker = api["kernel32.dll", "CreateThread"](0, 0, IMAGE_BASE+THREAD_FN_RVA,
                                                     0, 4)
        self.assertEqual(times(api, cpu, worker), (1, (EPOCH+40000, 0, 0, 0)))
        cpu.tsc = 7000
        self.assertEqual(times(api, cpu, worker), (1, (EPOCH+40000, 0, 0, 0)))
        self.assertEqual(times(api, cpu, CURRENT_THREAD), (1, (EPOCH, 0, 0, 0)))
        self.assertEqual(cpu.memory.read(cpu.gs_base+LAST_ERROR_OFFSET, 4), b"\x2a\0\0\0")
        self.assertEqual(api["kernel32.dll", "ResumeThread"](worker), 1)
        self.assertTrue(scheduler.switch())
        self.assertEqual(scheduler.index, 1)
        scheduler.exit_current(42)
        self.assertTrue(scheduler.switch())
        self.assertEqual(times(api, cpu, worker), (1, (EPOCH+40000, EPOCH+70000, 0, 0)))
        cpu.tsc += 8000
        self.assertEqual(times(api, cpu, worker), (1, (EPOCH+40000, EPOCH+70000, 0, 0)))

    def test_invalid_handles_and_all_spans_are_checked_before_writes(self):
        cpu = make_cpu()
        api = thread_services(cpu.scheduler)
        callback = api["kernel32.dll", "GetThreadTimes"]
        cpu.memory.write(OUT, b"!"*64)
        short = 0x200000
        cpu.memory.map(short, 7, "rw", b"?"*7)
        for handle in (0, 1, CURRENT_PROCESS, 0x10009):
            self.assertEqual(callback(handle, OUT, OUT+8, OUT+16, OUT+24), 0)
            self.assertEqual(cpu.memory.read(cpu.gs_base+LAST_ERROR_OFFSET, 4), struct.pack("<I", 6))
            self.assertEqual(cpu.memory.read(OUT, 64), b"!"*64)
        for index in range(4):
            for bad in (0, IMAGE_BASE, 0x1234, short):
                pointers = [OUT, OUT+8, OUT+16, OUT+24]
                pointers[index] = bad
                self.assertEqual(callback(CURRENT_THREAD, *pointers), 0)
                self.assertEqual(cpu.memory.read(cpu.gs_base+LAST_ERROR_OFFSET, 4), struct.pack("<I", 87))
                self.assertEqual(cpu.memory.read(OUT, 64), b"!"*64)
                self.assertEqual(cpu.memory.read(short, 7), b"?"*7)
        self.assertEqual(callback(CURRENT_THREAD, OUT, OUT+8, OUT+16, OUT+4), 0)
        self.assertEqual(cpu.memory.read(OUT, 64), b"!"*64)
        self.assertEqual(times(api, cpu, CURRENT_THREAD), (1, (EPOCH, 0, 0, 0)))
        self.assertEqual(cpu.memory.read(OUT+32, 32), b"!"*32)
        self.assertEqual(cpu.memory.read(cpu.gs_base+LAST_ERROR_OFFSET, 4), struct.pack("<I", 87))

    def test_quantum_switch_charges_only_the_running_thread(self):
        cpu = create_pe_cpu(parse_pe(make_thread_pe()), return_from_entry=True, win32_threads=True)
        steps = cpu.run(max_steps=10000)
        worker = cpu.scheduler.threads[1]
        main = cpu.scheduler.threads[0]
        self.assertEqual(worker.execution_ticks, 3)  # store, RET, sentinel HLT
        self.assertGreaterEqual(main.execution_ticks, 2000)
        self.assertEqual(main.execution_ticks+worker.execution_ticks, steps)
        self.assertEqual(cpu.tsc, steps)
        self.assertGreaterEqual(worker.exit_tick-worker.creation_tick, 1900)
        api = thread_services(cpu.scheduler)
        handle = next(iter(cpu.scheduler.thread_handles))
        self.assertEqual(times(api, cpu, handle),
                         (1, (EPOCH+10*worker.creation_tick, EPOCH+10*worker.exit_tick, 0, 30)))

    def test_closed_handle_and_saturated_filetime_values(self):
        cpu = make_cpu()
        scheduler = cpu.scheduler
        api = thread_services(scheduler)
        cpu.tsc = U64-5
        worker = api["kernel32.dll", "CreateThread"](0, 0, IMAGE_BASE+THREAD_FN_RVA)
        self.assertTrue(scheduler.switch())
        self.assertEqual(times(api, cpu, CURRENT_THREAD), (1, (U64, 0, 0, 0)))
        scheduler.threads[1].execution_ticks = U64
        scheduler.exit_current(0)
        self.assertTrue(scheduler.switch())
        self.assertEqual(times(api, cpu, worker), (1, (U64, U64, 0, U64)))
        self.assertEqual(api["kernel32.dll", "CloseHandle"](worker), 1)
        self.assertEqual(times(api, cpu, worker)[0], 0)
        self.assertEqual(cpu.memory.read(cpu.gs_base+LAST_ERROR_OFFSET, 4), struct.pack("<I", 6))


def guest(explicit_exit=False, process=False):
    names = ("CreateThread", "GetThreadTimes", "ResumeThread",
             "Sleep", "WaitForSingleObject", "ExitThread")
    if process:
        names += ("GetProcessTimes",)
    iat = {name: 0x20D0+i*8 for i, name in enumerate(names)}
    worker_rva = 0x1180
    code = bytearray()

    def emit(s):
        code.extend(bytes.fromhex(s))

    def rel(s, target):
        emit(s)
        code.extend(struct.pack("<i", target-(0x1000+len(code)+4)))

    def call(name):
        rel("ff 15", iat[name])

    def query(out, current=False):
        emit(("48 c7 c1 ff ff ff ff" if process else "48 c7 c1 fe ff ff ff")
             if current else "48 89 d9")
        rel("48 8d 15", out)
        rel("4c 8d 05", out+8)
        rel("4c 8d 0d", out+16)
        rel("48 8d 05", out+24)
        emit("48 89 44 24 20")
        call("GetProcessTimes" if current and process else "GetThreadTimes")
        rel("89 05", 0x31a0+(out-0x3100)//8)

    emit("48 83 ec 38 31 c9 31 d2 49 b8")
    code.extend(struct.pack("<Q", IMAGE_BASE+worker_rva))
    emit("45 31 c9 48 c7 44 24 20 04 00 00 00 48 c7 44 24 28 00 00 00 00")
    call("CreateThread")
    emit("48 89 c3")
    query(0x3100)
    emit("b9 03 00 00 00")
    call("Sleep")
    query(0x3120)
    emit("48 89 d9")
    call("ResumeThread")
    emit("48 89 d9 ba ff ff ff ff")
    call("WaitForSingleObject")
    query(0x3140)
    query(0x3160, current=True)
    emit("f4")
    assert len(code) < worker_rva-0x1000
    code.extend(bytes(worker_rva-0x1000-len(code)))
    emit("48 83 ec 28 b9 02 00 00 00")
    call("Sleep")
    if explicit_exit:
        emit("b9 2a 00 00 00")
        call("ExitThread")
    else:
        emit("48 83 c4 28 c3")

    data = build_image(code=bytes(code), callbacks=(), directory=(0, 0))
    struct.pack_into("<II", data, 0x98+112+8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, 0x2080, 0, 0, 0x2120, 0x20D0)
    data[0x520:0x52D] = b"kernel32.dll\0"
    for i, name in enumerate(names):
        rva = 0x2140+0x20*i
        struct.pack_into("<Q", data, 0x480+i*8, rva)
        struct.pack_into("<Q", data, 0x4D0+i*8, rva)
        offset = 0x400+rva-0x2000
        record = b"\0\0"+name.encode("ascii")+b"\0"
        data[offset:offset+len(record)] = record
    return data


class ThreadTimeGuestTests(unittest.TestCase):
    def test_guest_observes_creation_exit_and_cpu_time_not_idle_time(self):
        for explicit in (False, True):
            with self.subTest(explicit=explicit):
                image = parse_pe(guest(explicit))
                with self.assertRaises(PEExecutionError):
                    create_pe_cpu(image, return_from_entry=True, win32_clock=True, win32_sync=True)
                cpu = create_pe_cpu(image, return_from_entry=True, win32_threads=True,
                                    win32_sync=True, win32_clock=True)
                steps = cpu.run(max_steps=1000)
                rows = [struct.unpack("<4Q", cpu.memory.read(OUT+i*32, 32)) for i in range(4)]
                self.assertEqual(rows[0], (EPOCH+90, 0, 0, 0))
                self.assertEqual(rows[1], rows[0])
                created, exited, kernel, user = rows[2]
                self.assertEqual(created, rows[0][0])
                self.assertEqual((kernel, user), (0, 80))
                self.assertGreaterEqual(exited-created, 50000)
                self.assertEqual(rows[3][:3], (EPOCH, 0, 0))
                self.assertEqual(sum(t.execution_ticks for t in cpu.scheduler.threads), steps)
                self.assertEqual(rows[3][3], 10*(cpu.scheduler.threads[0].execution_ticks-2))
                self.assertGreaterEqual(cpu.tsc-steps, 4998)
                self.assertEqual(struct.unpack("<4I", cpu.memory.read(OUT+0xa0, 16)), (1,)*4)
                self.assertEqual(rows[2][1], EPOCH+10*cpu.scheduler.threads[1].exit_tick)


if __name__ == "__main__":
    unittest.main()
