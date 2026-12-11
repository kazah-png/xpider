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
CMD_END = 0xFFFFFFFF
MAX_COMMAND_WORDS = 4096


class GpuDevice:
    """A deterministic command processor over one framebuffer in VRAM."""

    def __init__(self, memory) -> None:
        self.memory = memory
        self.fence = 0
        self.buffers = 0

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
