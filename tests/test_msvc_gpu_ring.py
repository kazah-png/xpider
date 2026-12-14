"""End-to-end check: compiled guest code submits work through the GPU ring.

The fixture is built from source in a temporary directory, so nothing binary is
stored in the repository. It is skipped when the MSVC toolchain is missing.
"""

import unittest

from examples.msvc_gpu_ring_demo import run_demo, toolchain_available


class MsvcGpuRingTests(unittest.TestCase):
    @unittest.skipUnless(toolchain_available(),
                         "requires Windows x64 MSVC compiler and linker")
    def test_compiled_guest_drives_the_command_ring(self):
        steps, result, device = run_demo()
        self.assertGreater(steps, 0)
        self.assertEqual(result, 2)          # the CLEAR and the FENCE
        self.assertEqual(device.fence, 0x2A)
        self.assertEqual(device.pixel(0, 0), 0x0000C0FF)
        self.assertEqual(device.pixel(63, 63), 0x0000C0FF)
        self.assertEqual(len(device.queues), 1)


if __name__ == "__main__":
    unittest.main()
