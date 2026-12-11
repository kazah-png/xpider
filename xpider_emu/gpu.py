"""A synthetic 2D GPU device: video memory, command buffers and fences.

This is **not** RDNA2 and it is not a graphics API. It models the shape a real
device has: guest-visible video memory, a command buffer the guest submits, a
command processor that writes pixels, and a fence the guest can poll or wait
on. The command encoding below is this project's own and has nothing to do
with a console GPU.
"""

from .memory import MemoryFault


VRAM_BASE = 0x7FFA00000000
VRAM_SIZE = 0x100000
FRAMEBUFFER_WIDTH = 64
FRAMEBUFFER_HEIGHT = 64
PIXEL_BYTES = 4
FRAMEBUFFER_BYTES = FRAMEBUFFER_WIDTH * FRAMEBUFFER_HEIGHT * PIXEL_BYTES

CMD_NOP = 0
CMD_CLEAR = 1
CMD_FILL_RECT = 2
CMD_FENCE = 3
CMD_SET_VIEWPORT = 4
CMD_DRAW_TRIANGLE = 5
CMD_DRAW_INDEXED = 6
CMD_SET_TEXTURE = 7
CMD_DRAW_TEXTURED_QUAD = 8
CMD_END = 0xFFFFFFFF
MAX_COMMAND_WORDS = 4096
MAX_VERTICES = 4096
MAX_INDICES = 4096
MAX_TEXTURE_SIZE = 256


class GpuDevice:
    """A deterministic command processor over one framebuffer in VRAM."""

    def __init__(self, memory) -> None:
        self.memory = memory
        self.fence = 0
        self.buffers = 0
        self.viewport = (0, 0, FRAMEBUFFER_WIDTH, FRAMEBUFFER_HEIGHT)
        self.texture = None          # (offset from VRAM_BASE, width, height)

    def _write_pixel(self, x: int, y: int, color: int) -> None:
        if not (0 <= x < FRAMEBUFFER_WIDTH and 0 <= y < FRAMEBUFFER_HEIGHT):
            return
        offset = VRAM_BASE + (y * FRAMEBUFFER_WIDTH + x) * PIXEL_BYTES
        self.memory.write(offset, (color & 0xFFFFFFFF).to_bytes(PIXEL_BYTES, "little"))

    def clear(self, color: int) -> None:
        row = (color & 0xFFFFFFFF).to_bytes(PIXEL_BYTES, "little") * FRAMEBUFFER_WIDTH
        for y in range(FRAMEBUFFER_HEIGHT):
            self.memory.write(VRAM_BASE + y * FRAMEBUFFER_WIDTH * PIXEL_BYTES, row)

    def fill_rect(self, x: int, y: int, width: int, height: int, color: int) -> None:
        if width <= 0 or height <= 0:
            return
        clipped = self._clip_rect(x, y, width, height)
        if clipped is None:
            return
        x, y, width, height = clipped
        row = bytearray(FRAMEBUFFER_WIDTH * PIXEL_BYTES)
        pixel = (color & 0xFFFFFFFF).to_bytes(PIXEL_BYTES, "little")
        left = max(0, x)
        right = min(FRAMEBUFFER_WIDTH, x + width)
        for column in range(left, right):
            row[column * PIXEL_BYTES:(column + 1) * PIXEL_BYTES] = pixel
        for line in range(max(0, y), min(FRAMEBUFFER_HEIGHT, y + height)):
            self.memory.write(VRAM_BASE + left * PIXEL_BYTES
                              + line * FRAMEBUFFER_WIDTH * PIXEL_BYTES,
                              bytes(row[left * PIXEL_BYTES:
                                         right * PIXEL_BYTES]))

    def set_viewport(self, x: int, y: int, width: int, height: int) -> None:
        """Clip later draws to a viewport inside the framebuffer."""
        left = max(0, min(FRAMEBUFFER_WIDTH, x))
        top = max(0, min(FRAMEBUFFER_HEIGHT, y))
        right = max(left, min(FRAMEBUFFER_WIDTH, x + max(0, width)))
        bottom = max(top, min(FRAMEBUFFER_HEIGHT, y + max(0, height)))
        self.viewport = (left, top, right - left, bottom - top)

    def _clip_rect(self, x: int, y: int, width: int, height: int):
        vx, vy, vw, vh = self.viewport
        left = max(vx, x)
        top = max(vy, y)
        right = min(vx + vw, x + width)
        bottom = min(vy + vh, y + height)
        if right <= left or bottom <= top:
            return None
        return left, top, right - left, bottom - top

    def draw_triangle(self, x0: int, y0: int, x1: int, y1: int,
                      x2: int, y2: int, color: int) -> None:
        """Rasterise a solid triangle with integer edge functions.

        Pixel centres are sampled at (x + 0.5, y + 0.5) using doubled
        coordinates, so coverage is exact and deterministic. Degenerate
        triangles draw nothing and everything is clipped to the viewport.
        """
        area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if area == 0:
            return
        if area < 0:
            x1, y1, x2, y2 = x2, y2, x1, y1
            area = -area
        vx, vy, vw, vh = self.viewport
        left = max(vx, min(x0, x1, x2))
        right = min(vx + vw - 1, max(x0, x1, x2))
        top = max(vy, min(y0, y1, y2))
        bottom = min(vy + vh - 1, max(y0, y1, y2))
        ax, ay = x0 * 2, y0 * 2
        bx, by = x1 * 2, y1 * 2
        cx, cy = x2 * 2, y2 * 2
        for y in range(top, bottom + 1):
            py = y * 2 + 1
            for x in range(left, right + 1):
                px = x * 2 + 1
                w0 = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
                w1 = (cx - bx) * (py - by) - (cy - by) * (px - bx)
                w2 = (ax - cx) * (py - cy) - (ay - cy) * (px - cx)
                if w0 >= 0 and w1 >= 0 and w2 >= 0:
                    self._write_pixel(x, y, color)

    def set_texture(self, offset: int, width: int, height: int) -> bool:
        """Bind an RGBA8888 texture stored at ``offset`` from ``VRAM_BASE``."""
        if not (0 < width <= MAX_TEXTURE_SIZE and 0 < height <= MAX_TEXTURE_SIZE):
            return False
        size = width * height * PIXEL_BYTES
        if not 0 <= offset <= VRAM_SIZE - size:
            return False
        self.texture = (offset, width, height)
        return True

    def draw_textured_quad(self, x: int, y: int, width: int, height: int) -> bool:
        """Draw the bound texture with nearest-neighbour sampling.

        Texels with a zero alpha leave the destination untouched; anything else
        is copied as-is, so there is no blending. Draws clip to the viewport.
        """
        if self.texture is None or width <= 0 or height <= 0:
            return False
        offset, texture_width, texture_height = self.texture
        clipped = self._clip_rect(x, y, width, height)
        if clipped is None:
            return True
        left, top, clipped_width, clipped_height = clipped
        for dy in range(top, top + clipped_height):
            v = min(texture_height - 1, ((dy - y) * texture_height) // height)
            row = offset + v * texture_width * PIXEL_BYTES
            for dx in range(left, left + clipped_width):
                u = min(texture_width - 1, ((dx - x) * texture_width) // width)
                texel = int.from_bytes(
                    self.memory.read(VRAM_BASE + row + u * PIXEL_BYTES,
                                     PIXEL_BYTES), "little")
                if texel & 0xFF000000 == 0:
                    continue
                self._write_pixel(dx, dy, texel)
        return True

    def draw_indexed(self, vertex_offset: int, index_offset: int,
                     index_count: int, color: int) -> bool:
        """Draw triangles from vertex and index buffers inside video memory.

        Offsets are relative to `VRAM_BASE` so a command word carries them.
        Vertices are two little-endian int32s and indices one uint32. The
        buffers are read once, out-of-range indices or unreadable memory reject
        the whole batch, and every triangle goes through the rasteriser.
        Returns False when the batch is invalid so the caller can drop it.
        """
        if not 0 < index_count <= MAX_INDICES or index_count % 3:
            return False
        if not (0 <= vertex_offset < VRAM_SIZE and 0 <= index_offset < VRAM_SIZE):
            return False
        vertex_address = VRAM_BASE + vertex_offset
        index_address = VRAM_BASE + index_offset
        try:
            raw_indices = self.memory.read(index_address, index_count * 4)
        except MemoryFault:
            return False
        indices = [int.from_bytes(raw_indices[offset:offset + 4], "little")
                   for offset in range(0, len(raw_indices), 4)]
        highest = max(indices)
        if highest >= MAX_VERTICES:
            return False
        try:
            raw_vertices = self.memory.read(vertex_address, (highest + 1) * 8)
        except MemoryFault:
            return False
        vertices = [(int.from_bytes(raw_vertices[offset:offset + 4], "little",
                                    signed=True),
                     int.from_bytes(raw_vertices[offset + 4:offset + 8], "little",
                                    signed=True))
                    for offset in range(0, len(raw_vertices), 8)]
        for position in range(0, index_count, 3):
            first, second, third = indices[position:position + 3]
            self.draw_triangle(*vertices[first], *vertices[second],
                               *vertices[third], color)
        return True

    def pixel(self, x: int, y: int) -> int:
        offset = VRAM_BASE + (y * FRAMEBUFFER_WIDTH + x) * PIXEL_BYTES
        return int.from_bytes(self.memory.read(offset, PIXEL_BYTES), "little")

    def submit(self, address: int, words: int, event_handle: int = 0,
               events=None) -> int:
        """Run a command buffer; return 1 on success and 0 on a bad buffer."""
        if not 0 < words <= MAX_COMMAND_WORDS:
            return 0
        try:
            raw = self.memory.read(address, words * 4)
        except MemoryFault:
            return 0
        commands = [int.from_bytes(raw[index:index + 4], "little")
                    for index in range(0, len(raw), 4)]
        position = 0
        while position < len(commands):
            opcode = commands[position]
            if opcode == CMD_END:
                break
            if opcode == CMD_NOP:
                position += 1
                continue
            if opcode == CMD_CLEAR:
                if position + 1 >= len(commands):
                    return 0
                self.clear(commands[position + 1])
                position += 2
                continue
            if opcode == CMD_FILL_RECT:
                if position + 5 >= len(commands):
                    return 0
                self.fill_rect(*commands[position + 1:position + 6])
                position += 6
                continue
            if opcode == CMD_SET_VIEWPORT:
                if position + 4 >= len(commands):
                    return 0
                self.set_viewport(*commands[position + 1:position + 5])
                position += 5
                continue
            if opcode == CMD_DRAW_TRIANGLE:
                if position + 7 >= len(commands):
                    return 0
                self.draw_triangle(*commands[position + 1:position + 8])
                position += 8
                continue
            if opcode == CMD_DRAW_INDEXED:
                if position + 4 >= len(commands):
                    return 0
                if not self.draw_indexed(*commands[position + 1:position + 5]):
                    return 0
                position += 5
                continue
            if opcode == CMD_SET_TEXTURE:
                if position + 3 >= len(commands):
                    return 0
                if not self.set_texture(*commands[position + 1:position + 4]):
                    return 0
                position += 4
                continue
            if opcode == CMD_DRAW_TEXTURED_QUAD:
                if position + 4 >= len(commands):
                    return 0
                if not self.draw_textured_quad(*commands[position + 1:position + 5]):
                    return 0
                position += 5
                continue
            if opcode == CMD_FENCE:
                if position + 1 >= len(commands):
                    return 0
                self.fence = commands[position + 1]
                position += 2
                continue
            return 0                       # unknown command: drop the buffer
        self.buffers += 1
        if events is not None and event_handle:
            events.set(event_handle)
        return 1


GPU_SYMBOLS = ("SubmitCommands", "GetFenceValue")


def gpu_services(device: GpuDevice, events=None):
    """Return the ``(dll, symbol)`` mapping for the synthetic device API."""
    def submit_commands(buffer=0, words=0, event_handle=0, _unused=0, *_rest):
        return device.submit(buffer, words, event_handle, events)

    def get_fence_value(*_args):
        return device.fence

    return {
        ("gpu.dll", "SubmitCommands"): submit_commands,
        ("gpu.dll", "GetFenceValue"): get_fence_value,
    }


def gpu_service_placeholders():
    """Return placeholder callbacks so preflight can resolve the imports."""
    return {("gpu.dll", name): (lambda *_args: 0) for name in GPU_SYMBOLS}
