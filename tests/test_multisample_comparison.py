"""Check the documentation image against actual synthetic rasterization."""
import unittest
from collections import Counter

from scripts import render_multisample_comparison as demo
from tests.test_gpu_multisample import POSITIONS, coverage
from xpider_emu.image import decode_png


class MultisampleComparisonTests(unittest.TestCase):
    def test_coverage_and_resolve_for_every_pixel(self):
        centre, planes, resolved = demo.render_frames()
        vertices = tuple(v[:2] for v in demo.VERTICES)
        width = demo.FRAMEBUFFER_WIDTH
        partial = Counter()
        for y in range(demo.FRAMEBUFFER_HEIGHT):
            for x in range(width):
                offset = (y * width + x) * 4
                pixel = slice(offset, offset + 4)
                covered = coverage(vertices, (4, 4), x, y, 0)
                self.assertEqual(centre[offset], 240 if covered else 16)
                self.assertEqual(centre[offset + 3], 255)
                count = 0
                for pos, plane in zip(POSITIONS[4], planes):
                    hit = coverage(vertices, pos, x, y, 0)
                    count += hit
                    if hit:
                        self.assertEqual(plane[offset], 240)
                        self.assertEqual(plane[offset + 3], 255)
                    else:
                        self.assertEqual(plane[pixel], demo.BACKGROUND)
                if 0 < count < 4:
                    partial[count] += 1
                self.assertEqual(resolved[offset], 16 + 56 * count)
                self.assertEqual(resolved[pixel],
                                 bytes((sum(channel) + 2) // 4
                                       for channel in zip(*(p[pixel] for p in planes))))
        self.assertEqual(partial, {1: 22, 2: 44, 3: 22})

    def test_committed_png_contains_exact_frames_and_crops(self):
        centre, _, resolved = demo.render_frames()
        data = demo.render_comparison()
        self.assertEqual(data, demo.OUTPUT.read_bytes())
        width, height, image = decode_png(data)
        self.assertEqual((width, height), (408, 408))
        # Check each pixel of the four panels and gutters, not just the
        # centre of each replicated block.
        for y in range(height):
            for x in range(width):
                col, px = divmod(x - 8, 200)
                row, py = divmod(y - 8, 200)
                expected = demo.BORDER
                if col in (0, 1) and row in (0, 1) and px < 192 and py < 192:
                    frame = (centre, resolved)[col]
                    sx, sy = ((px // 3, py // 3) if row == 0
                              else (8 + px // 12, 20 + py // 12))
                    offset = (sy * 64 + sx) * 4
                    expected = frame[offset:offset + 4]
                offset = (y * width + x) * 4
                self.assertEqual(image[offset:offset + 4], expected)
