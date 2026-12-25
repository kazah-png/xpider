"""Render a reproducible centre-sampled versus four-sample texture comparison.

The image consists only of synthetic GPU output, nearest-neighbour enlarged
for inspection. No game assets, hardware capture or host graphics API is used.
"""
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xpider_emu.gpu import (  # noqa: E402
    DEPTH_MAX, FILTER_BILINEAR, FRAMEBUFFER_HEIGHT, FRAMEBUFFER_WIDTH,
    GpuDevice, VRAM_BASE, VRAM_SIZE,
)
from xpider_emu.image import encode_png  # noqa: E402
from xpider_emu.memory import Memory  # noqa: E402

SIZE = FRAMEBUFFER_WIDTH * FRAMEBUFFER_HEIGHT * 4
SAMPLE_OFFSET = 0x10000
DEPTH_OFFSET = 0x20000
TEXTURE_OFFSET = 0x50000
VERTEX_OFFSET = 0x51000
INDEX_OFFSET = 0x52000
BACKGROUND = bytes((16, 25, 48, 255))
VERTICES = (
    (8, 54, 7, 0, 7 * 256, 256),
    (56, 42, 7, 7 * 256, 7 * 256, 512),
    (18, 7, 7, 0, 0, 256),
)
OUTPUT = ROOT / "docs" / "gpu-multisample.png"

# Two equal-sized panels on each row. The lower row repeats exactly the
# same 16x16 area (including the sloping left edge) at a larger pixel scale.
CROP = (8, 20, 16, 16)
FRAME_SCALE = 3
CROP_SCALE = 12
PANEL_SIZE = FRAMEBUFFER_WIDTH * FRAME_SCALE
GAP = 8
IMAGE_SIZE = PANEL_SIZE * 2 + GAP * 3
BORDER = bytes((45, 50, 61, 255))


def require(ok: bool, action: str) -> None:
    if not ok:
        raise RuntimeError(f"Synthetic GPU rejected {action}")


def render_frames() -> tuple[bytes, tuple[bytes, ...], bytes]:
    """Return centre frame, four raw sample planes, and resolved frame."""
    memory = Memory()
    memory.map(VRAM_BASE, VRAM_SIZE, "rw")
    gpu = GpuDevice(memory)
    background = BACKGROUND * (SIZE // 4)
    memory.write(VRAM_BASE, background)
    memory.write(VRAM_BASE + SAMPLE_OFFSET, background * 4)

    # A two-colour checker with constant red allows coverage to be measured
    # independently of interpolated UVs and bilinear filtering.
    texture = bytes(c for y in range(8) for x in range(8)
                    for c in ((240, 190, 65, 255) if (x // 2 + y // 2) % 2
                              else (240, 85, 140, 255)))
    memory.write(VRAM_BASE + TEXTURE_OFFSET, texture)
    memory.write(VRAM_BASE + VERTEX_OFFSET, b"".join(
        struct.pack("<iiIiiI", *vertex) for vertex in VERTICES))
    memory.write(VRAM_BASE + INDEX_OFFSET, struct.pack("<III", 0, 1, 2))
    require(gpu.set_texture(TEXTURE_OFFSET, 8, 8), "texture")
    require(gpu.set_filter(FILTER_BILINEAR), "bilinear filtering")

    require(gpu.draw_textured_triangles(VERTEX_OFFSET, INDEX_OFFSET, 3),
            "centre-sampled triangle")
    centre = gpu.present()
    require(gpu.clear_multisample_depth_stencil(DEPTH_OFFSET, 4, DEPTH_MAX, 0),
            "sample depth clear")
    require(gpu.draw_multisample_textured_triangle(
        SAMPLE_OFFSET, DEPTH_OFFSET, 4, VERTEX_OFFSET, 0),
        "four-sample triangle")
    planes = tuple(memory.read(VRAM_BASE + SAMPLE_OFFSET + i * SIZE, SIZE)
                   for i in range(4))
    require(gpu.resolve_color_rect(
        SAMPLE_OFFSET, 4, 0, 0, 0, 0, FRAMEBUFFER_WIDTH, FRAMEBUFFER_HEIGHT),
        "four-sample resolve")
    return centre, planes, gpu.present()


def comparison_pixels(centre: bytes, resolved: bytes) -> bytes:
    """Place full frames and exact magnified crops in an RGBA comparison."""
    output = bytearray(BORDER * (IMAGE_SIZE ** 2))
    stride = IMAGE_SIZE * 4
    for column, frame in enumerate((centre, resolved)):
        if len(frame) != SIZE:
            raise ValueError("wrong framebuffer size")
        dx = GAP + column * (PANEL_SIZE + GAP)
        for row, (x, y, w, h, scale) in enumerate((
            (0, 0, FRAMEBUFFER_WIDTH, FRAMEBUFFER_HEIGHT, FRAME_SCALE),
            (*CROP, CROP_SCALE),
        )):
            dy = GAP + row * (PANEL_SIZE + GAP)
            for sy in range(h):
                start = ((y + sy) * FRAMEBUFFER_WIDTH + x) * 4
                enlarged = b"".join(frame[i:i + 4] * scale
                                    for i in range(start, start + w * 4, 4))
                for repeat in range(scale):
                    dest = (dy + sy * scale + repeat) * stride + dx * 4
                    output[dest:dest + len(enlarged)] = enlarged
    return bytes(output)


def render_comparison() -> bytes:
    centre, _, resolved = render_frames()
    return encode_png(IMAGE_SIZE, IMAGE_SIZE, comparison_pixels(centre, resolved))


def main(argv) -> int:
    path = Path(argv[1]) if len(argv) > 1 else OUTPUT
    data = render_comparison()
    path.write_bytes(data)
    print(f"Wrote {path} ({len(data)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
