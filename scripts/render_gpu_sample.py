"""Render the documentation sample frame with the synthetic GPU.

Run from the repository root with ``python scripts/render_gpu_sample.py``.
The device is deterministic, so the script always writes byte-identical PNG
data; ``tests/test_gpu.py`` checks the committed copy against a fresh render.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xpider_emu.gpu import (  # noqa: E402
    BLEND_ALPHA, BLEND_COPY, CULL_BACK, FILTER_BILINEAR, FILTER_NEAREST,
    FRAMEBUFFER_HEIGHT, FRAMEBUFFER_WIDTH, GpuDevice, VRAM_BASE, WRAP_REPEAT,
)
from xpider_emu.image import encode_png  # noqa: E402
from xpider_emu.memory import Memory  # noqa: E402

TEXTURE_OFFSET = 0x4000
TEXTURE_SIZE = 16
VERTEX_OFFSET = 0x6000
INDEX_OFFSET = 0x7000

SAMPLE_PATH = ROOT / "docs" / "gpu-sample.png"


def rgba(red: int, green: int, blue: int, alpha: int = 0xFF) -> int:
    return (alpha << 24) | (blue << 16) | (green << 8) | red


def make_device() -> GpuDevice:
    memory = Memory()
    memory.map(VRAM_BASE, 0x100000, "rw")
    return GpuDevice(memory)


def checkerboard() -> bytes:
    """A 16x16 RGBA checkerboard with a darker border around the texels."""
    texels = []
    for y in range(TEXTURE_SIZE):
        for x in range(TEXTURE_SIZE):
            edge = min(x, y, TEXTURE_SIZE - 1 - x, TEXTURE_SIZE - 1 - y)
            if edge == 0:
                texels.append(rgba(0x30, 0x6A, 0xF0))
            elif (x // 4 + y // 4) % 2:
                texels.append(rgba(0xE8, 0xD9, 0x9C))
            else:
                texels.append(rgba(0x2C, 0x4B, 0x78))
    return b"".join(value.to_bytes(4, "little") for value in texels)


def draw_scene(device: GpuDevice) -> None:
    """Fill the frame with a gradient, tiled texture and a shaded overlay."""
    for y in range(FRAMEBUFFER_HEIGHT):
        red = 0x08 + y // 4
        green = 0x18 + y // 2
        blue = 0x60 - y * 3 // 4
        device.fill_rect(0, y, FRAMEBUFFER_WIDTH, 1, rgba(red, green, blue))

    device.memory.write(VRAM_BASE + TEXTURE_OFFSET, checkerboard())
    device.set_texture(TEXTURE_OFFSET, TEXTURE_SIZE, TEXTURE_SIZE)
    device.set_wrap(WRAP_REPEAT)

    # Left half: nearest sampling of the tiled texture, two texels per side.
    device.set_filter(FILTER_NEAREST)
    device.draw_textured_quad(0, 0, 32, FRAMEBUFFER_HEIGHT)

    # Right half: one triangle whose texture coordinates run past the border
    # under repeat addressing and whose far vertex compresses the texture.
    device.set_filter(FILTER_BILINEAR)
    vertices = [
        (32, FRAMEBUFFER_HEIGHT - 2, 0, 0, 0, 256),
        (FRAMEBUFFER_WIDTH - 1, 20, 0, 3 * TEXTURE_SIZE * 256, 0, 1024),
        (34, 4, 0, 0, 3 * TEXTURE_SIZE * 256, 640),
    ]
    device.memory.write(VRAM_BASE + VERTEX_OFFSET, b"".join(
        b"".join(word.to_bytes(4, "little") for word in vertex)
        for vertex in vertices))
    device.memory.write(VRAM_BASE + INDEX_OFFSET, (0).to_bytes(4, "little")
                        + (1).to_bytes(4, "little") + (2).to_bytes(4, "little"))
    device.draw_textured_triangles(VERTEX_OFFSET, INDEX_OFFSET, 3)

    # A depth-tested solid triangle over the render, then a translucent bar
    # drawn from a single-texel texture with alpha-over blending.
    device.set_cull(CULL_BACK)
    device.draw_triangle_z(4, 56, 1, 58, 56, 1, 31, 20, 1, rgba(0xF8, 0xC0, 0x20))
    bar_offset = TEXTURE_OFFSET + TEXTURE_SIZE * TEXTURE_SIZE * 4
    device.memory.write(VRAM_BASE + bar_offset,
                        rgba(0xF4, 0xF4, 0xF4, 0x60).to_bytes(4, "little"))
    device.set_texture(bar_offset, 1, 1)
    device.set_filter(FILTER_NEAREST)
    device.set_blend(BLEND_ALPHA)
    device.draw_textured_quad(0, 26, FRAMEBUFFER_WIDTH, 6)
    device.set_blend(BLEND_COPY)


def render_frame() -> bytes:
    """Return the PNG bytes of the sample frame."""
    device = make_device()
    draw_scene(device)
    return encode_png(FRAMEBUFFER_WIDTH, FRAMEBUFFER_HEIGHT, device.present())


def main(argv) -> int:
    path = Path(argv[1]) if len(argv) > 1 else SAMPLE_PATH
    data = render_frame()
    path.write_bytes(data)
    print(f"Wrote {path} ({len(data)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
