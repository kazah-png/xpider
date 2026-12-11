import struct
import tempfile
import unittest
from pathlib import Path

from pe_loader import parse_pe
from tests.test_cli import run_cli
from tests.test_tls import build_image
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.threads import (MAX_THREADS, QUANTUM_STEPS, THREAD_STACK_BASE,
                                THREAD_STACK_SIZE)


IMAGE_BASE = 0x140000000
FLAG_RVA = 0x3100
THREAD_FN_RVA = 0x1100
IAT_RVA = 0x20A0
ILT_RVA = 0x2080
NAME_RVA = 0x20D0
DLL_RVA = 0x20C0

# entry: CreateThread(0, 0, thread_fn, 0); spin until the flag is set; halt.
ENTRY = (
    "48 83 ec 28"                    # sub rsp, 0x28
    "31 c9"                          # xor ecx, ecx
    "31 d2"                          # xor edx, edx
    "49 b8 00 11 00 40 01 00 00 00"  # mov r8, 0x140001100
    "45 31 c9"                       # xor r9d, r9d
    "ff 15 85 10 00 00"              # call [0x20a0]
    "8b 05 df 20 00 00"              # mov eax, [0x3100]
    "85 c0"                          # test eax, eax
    "74 f6"                          # jz back
    "f4")                            # hlt
THREAD_FN = (
    "c7 05 f6 1f 00 00 01 00 00 00"  # mov dword [0x3100], 1
    "c3")                            # ret to the thread exit sentinel


def make_thread_pe():
    """Build a fixture importing kernel32!CreateThread and using it."""
    text = bytearray(bytes([0x90]) * 0x100)
    entry = bytes.fromhex(ENTRY)
    text[0:len(entry)] = entry
    function = bytes.fromhex(THREAD_FN)
    offset = THREAD_FN_RVA - 0x1000
    text[offset:offset + len(function)] = function

    data = build_image(code=bytes(text), callbacks=(), directory=(0, 0))
    # Import directory at RVA 0x2040 with one kernel32!CreateThread entry.
    struct.pack_into("<II", data, 0x98 + 112 + 8, 0x2040, 40)
    struct.pack_into("<IIIII", data, 0x440, ILT_RVA, 0, 0, DLL_RVA, IAT_RVA)
    struct.pack_into("<QQ", data, 0x480, NAME_RVA, 0)     # ILT at 0x2080
    struct.pack_into("<QQ", data, 0x4A0, NAME_RVA, 0)     # IAT at 0x20A0
    data[0x4C0:0x4CD] = b"kernel32.dll\0"
    struct.pack_into("<H", data, 0x4D0, 0)
    data[0x4D2:0x4D2 + 13] = b"CreateThread\0"
    return data


def make_cpu(**kwargs):
    return create_pe_cpu(parse_pe(build_image(callbacks=(), directory=(0, 0))),
                         return_from_entry=True, win32_threads=True, **kwargs)


class SchedulerTests(unittest.TestCase):
    def test_threads_get_their_own_stack_and_parameters(self):
        cpu = make_cpu()
        scheduler = cpu.scheduler
        self.assertIsNotNone(scheduler)
        self.assertEqual(len(scheduler.threads), 1)
        self.assertEqual(scheduler.create_thread(IMAGE_BASE + THREAD_FN_RVA, 7), 2)
        thread = scheduler.threads[1]
        self.assertEqual(thread.rip, IMAGE_BASE + THREAD_FN_RVA)
        self.assertEqual(thread.regs["rcx"], 7)
        self.assertTrue(THREAD_STACK_BASE <= thread.regs["rsp"]
                        < THREAD_STACK_BASE + THREAD_STACK_SIZE)
        self.assertNotEqual(thread.gs_base, scheduler.threads[0].gs_base)
        self.assertFalse(thread.halted)

    def test_thread_limit_and_invalid_start(self):
        scheduler = make_cpu().scheduler
        self.assertEqual(scheduler.create_thread(0), 0)
        for _ in range(MAX_THREADS - 1):
            self.assertNotEqual(scheduler.create_thread(IMAGE_BASE + 0x1100), 0)
        self.assertEqual(scheduler.create_thread(IMAGE_BASE + 0x1100), 0)

    def test_switch_round_robins_and_reports_completion(self):
        cpu = make_cpu()
        scheduler = cpu.scheduler
        scheduler.create_thread(IMAGE_BASE + 0x1100)
        self.assertTrue(scheduler.switch())
        self.assertEqual(scheduler.index, 1)
        cpu.halted = True                       # the second thread executes HLT
        self.assertTrue(scheduler.switch())     # back to the main thread
        self.assertEqual(scheduler.index, 0)
        self.assertFalse(cpu.halted)            # restored from its saved state
        cpu.halted = True                       # the main thread halts too
        self.assertFalse(scheduler.switch())    # everything stopped


class ThreadRunnerTests(unittest.TestCase):
    def test_create_thread_service_runs_guest_code(self):
        cpu = create_pe_cpu(parse_pe(make_thread_pe()), return_from_entry=True,
                            win32_threads=True)
        steps = cpu.run(max_steps=20000)
        self.assertGreater(steps, QUANTUM_STEPS)
        self.assertEqual(int.from_bytes(
            cpu.memory.read(IMAGE_BASE + FLAG_RVA, 4), "little"), 1)
        self.assertEqual([thread.halted for thread in cpu.scheduler.threads],
                         [True, True])

    def test_cli_flag_enables_threads(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "threads.exe"
            path.write_bytes(make_thread_pe())
            enabled = run_cli("run-pe", str(path), "--win32-threads")
            disabled = run_cli("run-pe", str(path))
        self.assertEqual(enabled.returncode, 0, enabled.stderr)
        self.assertNotEqual(disabled.returncode, 0)
        self.assertIn("Error:", disabled.stderr)


if __name__ == "__main__":
    unittest.main()
