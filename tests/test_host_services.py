import unittest

from xpider_emu.cpu import CPUFaulted, StepLimitExceeded
from xpider_emu.host_services import (GuestExit, GuestMemoryService, HostServiceCPU,
                                     HostServiceError, MAX_GUEST_MEMORY_ACCESS,
                                     StackArgumentService)
from xpider_emu.memory import Memory, MemoryFault


def make_cpu(code: bytes) -> HostServiceCPU:
    memory = Memory()
    memory.map(0x1000, len(code), "rx", code)
    memory.map(0x2000, 0x100, "rw")
    cpu = HostServiceCPU(memory, rip=0x1000)
    cpu.regs["rsp"] = 0x2100
    return cpu


class HostServiceTests(unittest.TestCase):
    def test_integer_arguments_and_return_via_indirect_call(self):
        # sub rsp, 32; call rax; add rsp, 32; hlt
        cpu = make_cpu(bytes.fromhex("48 83 ec 20 ff d0 48 83 c4 20 f4"))
        cpu.regs.update(rax=0x3000, rcx=10, rdx=20, r8=5, r9=7, rbx=123)
        seen = []

        def service(a, b, c, d):
            seen.append((a, b, c, d))
            return a + b + c + d

        cpu.register_service(0x3000, service)
        self.assertEqual(cpu.run(), 5)
        self.assertEqual(seen, [(10, 20, 5, 7)])
        self.assertEqual(cpu.regs["rax"], 42)
        self.assertEqual(cpu.regs["rsp"], 0x2100)
        self.assertEqual(cpu.regs["rbx"], 123)

    def test_opt_in_stack_arguments_follow_the_home_area(self):
        cpu = make_cpu(bytes.fromhex("48 83 ec 30 ff d0 48 83 c4 30 f4"))
        cpu.regs.update(rax=0x3000, rcx=1, rdx=2, r8=3, r9=4)
        cpu.memory.write(0x20F0, (0x1234567887654321).to_bytes(8, "little")
                         + (0xFEDCBA9876543210).to_bytes(8, "little"))
        seen = []
        cpu.register_service(0x3000, StackArgumentService(
            lambda *args: seen.append(args) or args[-1], 2))
        cpu.run()
        self.assertEqual(seen, [(1, 2, 3, 4, 0x1234567887654321, 0xFEDCBA9876543210)])
        self.assertEqual(cpu.regs["rax"], 0xFEDCBA9876543210)
        self.assertEqual(cpu.regs["rsp"], 0x2100)

    def test_unmapped_stack_argument_prevents_callback_and_return(self):
        cpu = make_cpu(b"\xf4")
        cpu.rip = 0x3000
        cpu.regs["rsp"] = 0x20D8
        cpu.memory.write(0x20D8, (0x1000).to_bytes(8, "little"))
        seen = []
        cpu.register_service(0x3000, StackArgumentService(
            lambda *args: seen.append(args) or 0, 2))
        before = cpu.regs.copy()
        with self.assertRaises(MemoryFault):
            cpu.step()
        self.assertEqual(seen, [])
        self.assertEqual(cpu.regs, before)
        self.assertEqual(cpu.rip, 0x3000)
        for count in (0, 6, True, 1.5):
            with self.assertRaises(ValueError):
                StackArgumentService(lambda *args: 0, count)

    def test_fifth_stack_slot_must_be_readable_before_callback(self):
        cpu = make_cpu(b"\xf4")
        cpu.rip = 0x3000
        # The first four extra slots fit; only the fifth is unmapped.
        cpu.regs["rsp"] = 0x20b8
        cpu.memory.write(0x20b8, (0x1000).to_bytes(8, "little"))
        seen = []
        cpu.register_service(0x3000, StackArgumentService(
            lambda *args: seen.append(args) or 0, 5))
        before = cpu.regs.copy()
        with self.assertRaises(MemoryFault):
            cpu.step()
        self.assertEqual(seen, [])
        self.assertEqual(cpu.regs, before)
        self.assertEqual(cpu.rip, 0x3000)

    def test_invalid_stack_prevents_callback(self):
        called = []
        cpu = make_cpu(b"\xf4")
        cpu.rip = 0x3000
        cpu.register_service(0x3000, lambda *args: called.append(True) or 0)
        with self.assertRaises(HostServiceError):
            cpu.step()
        self.assertEqual(called, [])

        # Use a fresh CPU: an instruction failure is terminal. This separate
        # case has an aligned return slot but no 32-byte shadow area.
        cpu = make_cpu(b"\xf4")
        cpu.rip = 0x3000
        cpu.regs["rsp"] = 0x20f8
        cpu.register_service(0x3000, lambda *args: called.append(True) or 0)
        with self.assertRaises(MemoryFault):
            cpu.step()
        self.assertEqual(called, [])

    def test_invalid_result_and_callback_exception_stop_without_return(self):
        for callback in (lambda *_: -1, lambda *_: 1 << 64, lambda *_: None):
            cpu = make_cpu(b"\xf4")
            cpu.rip = 0x3000
            cpu.regs["rsp"] = 0x20d8
            cpu.memory.write(0x20d8, (0x1000).to_bytes(8, "little"))
            cpu.register_service(0x3000, callback)
            with self.assertRaises(HostServiceError):
                cpu.step()
            self.assertEqual(cpu.rip, 0x3000)
            self.assertEqual(cpu.regs["rsp"], 0x20d8)

        cpu = make_cpu(b"\xf4")
        cpu.rip = 0x3000
        cpu.regs["rsp"] = 0x20d8
        cpu.memory.write(0x20d8, (0x1000).to_bytes(8, "little"))

        def fail(*args):
            raise RuntimeError("service failed")

        cpu.register_service(0x3000, fail)
        with self.assertRaisesRegex(HostServiceError, "service failed"):
            cpu.step()


    def test_host_service_fault_is_terminal(self):
        cpu = make_cpu(b"\xf4")
        cpu.rip = 0x3000
        cpu.regs["rsp"] = 0x20d8
        cpu.memory.write(0x20d8, (0x1000).to_bytes(8, "little"))
        cpu.register_service(0x3000, lambda *_: -1)
        with self.assertRaises(HostServiceError) as raised:
            cpu.step()
        original = raised.exception
        self.assertTrue(cpu.faulted)
        self.assertIs(cpu.fault, original)
        snapshot = (cpu.rip, cpu.regs.copy(), cpu.flags.copy())
        with self.assertRaises(CPUFaulted) as blocked:
            cpu.run()
        self.assertIs(blocked.exception.__cause__, original)
        self.assertEqual((cpu.rip, cpu.regs, cpu.flags), snapshot)

    def test_registration_is_explicit_and_unique(self):
        cpu = make_cpu(b"\xf4")
        cpu.register_service(0x3000, lambda *_: 0)
        with self.assertRaises(ValueError):
            cpu.register_service(0x3000, lambda *_: 0)
        with self.assertRaises(ValueError):
            cpu.register_service(-1, lambda *_: 0)
        with self.assertRaises(TypeError):
            cpu.register_service(0x3001, None)

    def test_host_service_counts_towards_step_limit(self):
        cpu = make_cpu(bytes.fromhex("48 83 ec 20 ff d0 f4"))
        cpu.regs["rax"] = 0x3000
        cpu.register_service(0x3000, lambda *_: 42)
        with self.assertRaises(StepLimitExceeded):
            cpu.run(max_steps=2)
        self.assertEqual(cpu.rip, 0x3000)
        self.assertEqual(cpu.run(max_steps=2), 2)

    def test_opt_in_guest_memory_copy(self):
        cpu = make_cpu(bytes.fromhex("48 83 ec 20 ff d0 48 83 c4 20 f4"))
        cpu.regs.update(rax=0x3000, rcx=0x2020, rdx=0x2040, r8=4)
        cpu.memory.write(0x2020, b"test")

        def copy(memory, source, destination, length, unused):
            memory.write(destination, memory.read(source, length))
            return length

        cpu.register_service(0x3000, GuestMemoryService(copy))
        cpu.run()
        self.assertEqual(cpu.memory.read(0x2040, 4), b"test")
        self.assertEqual(cpu.regs["rax"], 4)
        self.assertEqual(cpu.regs["rsp"], 0x2100)

    def test_guest_memory_service_respects_permissions_and_limits(self):
        for callback in (
            lambda m, *_: m.write(0x1000, b"x"),
            lambda m, *_: m.read(0x3000, 1),
            lambda m, *_: m.read(0x2000, MAX_GUEST_MEMORY_ACCESS + 1),
            lambda m, *_: m.write(0x2000, bytes(MAX_GUEST_MEMORY_ACCESS + 1)),
        ):
            cpu = make_cpu(bytes.fromhex("48 83 ec 20 ff d0 f4"))
            cpu.regs["rax"] = 0x3000
            cpu.register_service(0x3000, GuestMemoryService(callback))
            with self.subTest(callback=callback), self.assertRaises(HostServiceError):
                cpu.run()
            self.assertEqual(cpu.rip, 0x3000)
            self.assertEqual(cpu.memory.read(0x1000, 1), b"\x48")

        with self.assertRaises(TypeError):
            GuestMemoryService(None)

    def test_guest_memory_service_return_uses_current_stack_value(self):
        cpu = make_cpu(b"\xf4")
        cpu.rip = 0x3000
        cpu.regs["rsp"] = 0x20d8
        cpu.memory.write(0x20d8, (0x1000).to_bytes(8, "little"))

        def redirect(memory, *_):
            memory.write(0x20d8, (0x1234).to_bytes(8, "little"))
            return 42

        cpu.register_service(0x3000, GuestMemoryService(redirect))
        cpu.step()
        self.assertEqual(cpu.rip, 0x1234)
        self.assertEqual(cpu.regs["rsp"], 0x20e0)
        self.assertEqual(cpu.regs["rax"], 42)

    def test_guest_exit_halts_without_return_and_counts_as_a_step(self):
        # The guest would execute HLT after the service only if it returned.
        cpu = make_cpu(bytes.fromhex("48 83 ec 20 ff d0 f4"))
        cpu.regs.update(rax=0x3000, rcx=0xFFFFFFFF)

        def terminate(code, *_):
            raise GuestExit(code)

        cpu.register_service(0x3000, terminate)
        with self.assertRaises(StepLimitExceeded):
            cpu.run(max_steps=2)
        self.assertFalse(cpu.halted)
        self.assertIsNone(cpu.exit_code)
        saved_rsp = cpu.regs["rsp"]
        self.assertEqual(cpu.run(max_steps=1), 1)
        self.assertTrue(cpu.halted)
        self.assertEqual(cpu.exit_code, 0xFFFFFFFF)
        self.assertEqual(cpu.rip, 0x3000)
        self.assertEqual(cpu.regs["rsp"], saved_rsp)
        self.assertEqual(cpu.regs["rax"], 0x3000)

    def test_guest_exit_from_memory_service_and_invalid_codes(self):
        for code in (-1, 1 << 32, True, "0"):
            with self.subTest(code=code), self.assertRaises(ValueError):
                GuestExit(code)

        bad_cpu = make_cpu(bytes.fromhex("48 83 ec 20 ff d0 f4"))
        bad_cpu.regs["rax"] = 0x3000

        def bad_exit(*_):
            raise GuestExit(-1)

        bad_cpu.register_service(0x3000, bad_exit)
        with self.assertRaisesRegex(HostServiceError, "unsigned 32-bit"):
            bad_cpu.run()
        self.assertFalse(bad_cpu.halted)
        self.assertIsNone(bad_cpu.exit_code)

        cpu = make_cpu(bytes.fromhex("48 83 ec 20 ff d0 f4"))
        cpu.regs["rax"] = 0x3000

        def terminate(memory, *_):
            memory.write(0x2000, b"x")
            raise GuestExit(0)

        cpu.register_service(0x3000, GuestMemoryService(terminate))
        self.assertEqual(cpu.run(), 3)
        self.assertTrue(cpu.halted)
        self.assertEqual(cpu.exit_code, 0)
        self.assertEqual(cpu.memory.read(0x2000, 1), b"x")


if __name__ == "__main__":
    unittest.main()
