"""Independent color and alpha equations in the synthetic textured pipeline."""
from fractions import Fraction
import unittest

from pe_loader import parse_pe
from tests.test_gpu import (make_memory, make_gpu_pe, put_indices, put_vertices,
                            write_texels, TEXTURE_OFFSET, TEXTURE_ADDRESS,
                            VERTEX_OFFSET, INDEX_OFFSET)
import tests.test_gpu as gpu_fixtures
from tests.test_gpu_blend import pixel, reference as legacy_reference
from xpider_emu.gpu import (GpuDevice, CMD_CLEAR, CMD_DRAW_TEXTURED_QUAD,
                            CMD_SET_BLEND, CMD_SET_TEXTURE, CMD_END,
                            FILTER_BILINEAR, DEPTH_MAX)
from xpider_emu.pe_runner import create_pe_cpu

CMD_SET_BLEND_EQUATION = 44


def reference(state, src, dst):
    result = []
    for channel, (s, d) in enumerate(zip(src, dst)):
        op, sf, df = state[3:] if channel == 3 else state[:3]
        factors = (Fraction(0), Fraction(1), Fraction(s, 255), 1-Fraction(s, 255),
                   Fraction(d, 255), 1-Fraction(d, 255), Fraction(src[3], 255),
                   1-Fraction(src[3], 255), Fraction(dst[3], 255),
                   1-Fraction(dst[3], 255))
        a, b = s*factors[sf], d*factors[df]
        if op == 3:
            value = min(s, d)
        elif op == 4:
            value = max(s, d)
        else:
            value = (a+b, a-b, b-a)[op]
        result.append(max(0, min(255, int(value + Fraction(1, 2)))))
    return tuple(result)


class BlendEquationTests(unittest.TestCase):
    def make(self):
        memory = make_memory()
        gpu = GpuDevice(memory)
        self.assertTrue(gpu.set_texture(TEXTURE_OFFSET, 1, 1))
        put_vertices(memory, VERTEX_OFFSET, [(1, 0, 3, 0, 0, 256),
                                            (3, 0, 3, 0, 0, 256),
                                            (1, 2, 3, 0, 0, 256)])
        put_indices(memory, INDEX_OFFSET, [0, 1, 2])
        return memory, gpu

    def test_all_operations_and_factor_pairs_in_both_paths(self):
        memory, gpu = self.make()
        gpu.set_alpha_state(7, 0)
        pairs = (((231, 15, 127, 51), (211, 190, 1, 75)),
                 ((0, 128, 255, 0), (1, 2, 255, 200)),
                 ((255, 255, 1, 255), (255, 0, 32, 0)),
                 ((17, 128, 222, 127), (127, 2, 225, 127)))
        for op in range(5):
            for sf in range(10):
                for df in range(10):
                    # Every alpha operation/factor pair also occurs,
                    # deliberately distinct from the RGB equation.
                    state = (op, sf, df, (op+1)%5, df, sf)
                    self.assertTrue(gpu.set_blend_equation(*state))
                    for src, dst in pairs:
                        write_texels(memory, TEXTURE_ADDRESS, 1, 1, [pixel(src)])
                        gpu.fill_rect(0, 0, 2, 1, pixel(dst))
                        gpu.depth[1] = DEPTH_MAX
                        expected = pixel(reference(state, src, dst))
                        self.assertTrue(gpu.draw_textured_quad(0, 0, 1, 1))
                        self.assertTrue(gpu.draw_textured_triangles(VERTEX_OFFSET, INDEX_OFFSET, 3))
                        self.assertEqual((gpu.pixel(0, 0), gpu.pixel(1, 0)),
                                         (expected, expected), (state, src, dst))
                        self.assertEqual(gpu.depth[1], 3)

    def test_invalid_state_does_not_change_equation_and_legacy_resets_it(self):
        memory, gpu = self.make()
        src, dst = (231, 15, 127, 51), (211, 190, 1, 75)
        state = (1, 1, 2, 4, 0, 0)
        self.assertTrue(gpu.set_blend_equation(*state))
        write_texels(memory, TEXTURE_ADDRESS, 1, 1, [pixel(src)])
        for i in range(6):
            for value in (-1, 5 if i%3 == 0 else 10, True, 1.0):
                bad = list(state)
                bad[i] = value
                self.assertFalse(gpu.set_blend_equation(*bad))
                gpu.fill_rect(0, 0, 1, 1, pixel(dst))
                gpu.draw_textured_quad(0, 0, 1, 1)
                self.assertEqual(gpu.pixel(0, 0), pixel(reference(state, src, dst)))
        self.assertFalse(gpu.set_blend(4))
        for mode in range(4):
            self.assertTrue(gpu.set_blend(mode))
            gpu.fill_rect(0, 0, 1, 1, pixel(dst))
            gpu.draw_textured_quad(0, 0, 1, 1)
            self.assertEqual(gpu.pixel(0, 0), pixel(legacy_reference(mode, src, dst)))

    def test_filtered_alpha_depth_stencil_and_color_mask(self):
        memory, gpu = self.make()
        dst = (201, 140, 50, 77)
        gpu.set_texture(TEXTURE_OFFSET, 2, 1)
        gpu.set_filter(FILTER_BILINEAR)
        put_vertices(memory, VERTEX_OFFSET, [(0, 0, 4, 128, 0, 256),
                                            (2, 0, 4, 128, 0, 256),
                                            (0, 2, 4, 128, 0, 256)])
        write_texels(memory, TEXTURE_ADDRESS, 2, 1,
                     [pixel((80, 20, 0, 64)), pixel((40, 100, 160, 192))])
        state = (0, 6, 9, 2, 1, 1)
        gpu.set_blend_equation(*state)
        gpu.clear(pixel(dst))
        gpu.set_color_mask(0b1001)
        gpu.set_stencil_state(1, 7, 9, 255, 255, 0, 0, 2)
        gpu.set_alpha_state(4, 128)  # midpoint equals reference: reject
        gpu.draw_textured_triangles(VERTEX_OFFSET, INDEX_OFFSET, 3)
        self.assertEqual((gpu.pixel(0, 0), gpu.depth[0], gpu.stencil[0]),
                         (pixel(dst), DEPTH_MAX, 0))
        gpu.set_alpha_state(7, 0)
        gpu.draw_textured_triangles(VERTEX_OFFSET, INDEX_OFFSET, 3)
        result = reference(state, (60, 60, 80, 128), dst)
        masked = pixel((result[0], dst[1], dst[2], result[3]))
        self.assertEqual((gpu.pixel(0, 0), gpu.depth[0], gpu.stencil[0]), (masked, 4, 9))
        gpu.draw_textured_triangles(VERTEX_OFFSET, INDEX_OFFSET, 3)
        self.assertEqual(gpu.pixel(0, 0), masked)

    def test_rebind_and_solid_operations_ignore_custom_equation(self):
        memory, gpu = self.make()
        src, dst = (31, 45, 99, 150), (13, 8, 193, 230)
        state = (4, 0, 0, 3, 0, 0)
        self.assertTrue(gpu.set_blend_equation(*state))
        write_texels(memory, TEXTURE_ADDRESS, 1, 1, [pixel(src)])
        gpu.clear(pixel(dst))
        gpu.fill_rect(2, 0, 1, 1, pixel(src))
        self.assertEqual(gpu.pixel(2, 0), pixel(src))
        gpu.set_texture(TEXTURE_OFFSET, 1, 1)
        gpu.draw_textured_quad(0, 0, 1, 1)
        self.assertEqual(gpu.pixel(0, 0), pixel(reference(state, src, dst)))

    def test_split_ring_and_invalid_equation_preserve_state(self):
        helper = gpu_fixtures.GpuRingTests()
        memory, gpu, rings, services = helper.build(16)
        handle = services[("gpu.dll", "CreateRing")](helper.RING, 16)
        ring = rings[0]
        ring.read_pointer = ring.write_pointer = 14
        command = [CMD_SET_BLEND_EQUATION, 0, 1, 1, 4, 0, 0]
        helper.write(memory, ring, 14, command[:3])
        ring.write_pointer = 1
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertEqual((gpu.blend, ring.read_pointer), (0, 14))
        helper.write(memory, ring, 1, [1, 4, 0, 10])
        ring.write_pointer = 5
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 0)
        self.assertEqual((gpu.blend, ring.read_pointer), (0, 14))
        helper.write(memory, ring, 4, [0])
        self.assertEqual(services[("gpu.dll", "RingDoorbell")](handle), 1)
        self.assertEqual(ring.read_pointer, 5)
        self.assertEqual(gpu.blend_equation, tuple(command[1:]))

    def test_guest_draws_all_five_equations(self):
        src, dst = (230, 15, 90, 51), (190, 120, 110, 75)
        states = [(op, 2, 9, (op+2)%5, 6, 1) for op in range(5)]
        for batch in (states[:3], states[3:]):
            commands = [CMD_CLEAR, pixel(dst), CMD_SET_TEXTURE, TEXTURE_OFFSET, 1, 1]
            for i, state in enumerate(batch):
                commands += [CMD_SET_BLEND_EQUATION, *state,
                             CMD_DRAW_TEXTURED_QUAD, i, 0, 1, 1]
            commands += [CMD_END]
            cpu = create_pe_cpu(parse_pe(make_gpu_pe(commands)),
                                return_from_entry=True, gpu=True)
            write_texels(cpu.memory, TEXTURE_ADDRESS, 1, 1, [pixel(src)])
            cpu.run(max_steps=100)
            self.assertEqual(cpu.regs["rax"], 1)
            self.assertEqual(cpu.gpu.present()[:4*len(batch)],
                             b"".join(bytes(reference(state, src, dst)) for state in batch))



if __name__ == "__main__":
    unittest.main()
