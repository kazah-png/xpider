import io
import unittest

from examples.import_service_demo import make_example_pe
from pe_loader import parse_pe
from xpider_emu.cpu import CPU, CPUFaulted, UnsupportedInstruction
from xpider_emu.host_services import GuestMemoryService
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import SERVICE_BASE, create_pe_cpu
from xpider_emu.tracing import MAX_TRACE_STEPS, run_with_trace


class TraceTests(unittest.TestCase):
    def test_trace_includes_host_dispatch_and_preserves_execution(self):
        service = GuestMemoryService(lambda memory, address, size, c, d: size)
        image = parse_pe(make_example_pe())
        services = {("example.dll", "WriteHello"): service}
        normal = create_pe_cpu(image, services)
        traced = create_pe_cpu(image, services)
        expected_steps = normal.run(100)
        output = io.StringIO()
        self.assertEqual(run_with_trace(traced, 100, output), expected_steps)
        self.assertEqual(traced.regs, normal.regs)
        self.assertEqual(traced.rip, normal.rip)
        self.assertIn(f"rip={SERVICE_BASE:#x}", output.getvalue())
        self.assertEqual(len(output.getvalue().splitlines()), expected_steps)


    def test_trace_quota_produces_no_output(self):
        image = parse_pe(make_example_pe())
        services = {("example.dll", "WriteHello"): lambda a, b, c, d: 0}
        cpu = create_pe_cpu(image, services)
        output = io.StringIO()
        with self.assertRaisesRegex(ValueError, "trace limit"):
            run_with_trace(cpu, MAX_TRACE_STEPS + 1, output)
        self.assertEqual(output.getvalue(), "")


    def test_preexisting_fault_emits_no_extra_trace(self):
        memory = Memory()
        memory.map(0x1000, 2, "rx", bytes.fromhex("0f ff"))
        cpu = CPU(memory, rip=0x1000)
        with self.assertRaises(UnsupportedInstruction):
            cpu.step()
        output = io.StringIO()
        with self.assertRaises(CPUFaulted):
            run_with_trace(cpu, 1, output)
        self.assertEqual(output.getvalue(), "")

    def test_invalid_step_limit_produces_no_trace(self):
        image = parse_pe(make_example_pe())
        services = {("example.dll", "WriteHello"): lambda a, b, c, d: 0}
        cpu = create_pe_cpu(image, services)
        output = io.StringIO()
        with self.assertRaisesRegex(ValueError, "max_steps"):
            run_with_trace(cpu, 0, output)
        self.assertEqual(output.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
