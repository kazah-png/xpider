"""A synthetic 2D GPU device: video memory, command buffers and fences.

This is **not** RDNA2 and it is not a graphics API. It models the shape a real
device has: guest-visible video memory, a command buffer the guest submits, a
command processor that writes pixels, and a fence the guest can poll or wait
on. The command encoding below is this project's own and has nothing to do
with a console GPU.
"""

import operator
import struct

from .memory import MemoryFault
from .gpu_clip import (screen_triangle_list, screen_depth_triangle_list,
                       screen_color_triangle_list, screen_texture_triangle_list,
                       screen_tinted_triangle_list, screen_guarded_triangle_list,
                       screen_guarded_line_list, screen_guarded_texture_line_list,
                       screen_guarded_point)
from .rdna_scalar import MAX_PROGRAM_WORDS, ScalarProgramError, execute_scalar
from .rdna_wave import (MAX_GLOBAL_BYTES, MAX_GRID_GROUPS, MAX_GROUP_WAVES,
                        WAVE_LANES, WaveProgramError,
                        execute_wave32, execute_wave32_mutable, execute_wave32_grid,
                        execute_wave32_grid_mutable, grid_group_count,
                        execute_wave32_workgroups, execute_wave32_workgroups_mutable,
                        workgroup_wave_count)


VRAM_BASE = 0x7FFA00000000
VRAM_SIZE = 0x100000
FRAMEBUFFER_WIDTH = 64
FRAMEBUFFER_HEIGHT = 64
PIXEL_BYTES = 4
FRAMEBUFFER_BYTES = FRAMEBUFFER_WIDTH * FRAMEBUFFER_HEIGHT * PIXEL_BYTES
# Default synthetic sample positions, in eighths of a pixel. Plane order
# matches these tuples; this is not a hardware sample-pattern descriptor.
_SAMPLE_POSITIONS = {
    2: ((2, 2), (6, 6)),
    4: ((2, 2), (6, 2), (2, 6), (6, 6)),
    8: tuple((x, y) for y in (2, 6) for x in (1, 3, 5, 7)),
}

CMD_NOP = 0
CMD_CLEAR = 1
CMD_FILL_RECT = 2
CMD_FENCE = 3
CMD_SET_VIEWPORT = 4
CMD_DRAW_TRIANGLE = 5
CMD_DRAW_INDEXED = 6
CMD_SET_TEXTURE = 7
CMD_DRAW_TEXTURED_QUAD = 8
CMD_SET_BLEND = 9
CMD_SET_FILTER = 10
CMD_DRAW_SHADED_TRIANGLE = 11
CMD_SET_SCISSOR = 12
CMD_SET_CULL = 13
CMD_CLEAR_DEPTH = 14
CMD_DRAW_TRIANGLE_Z = 15
CMD_DRAW_TEXTURED_TRIANGLES = 16
CMD_SET_WRAP = 17
CMD_SET_DEPTH_STATE = 18
CMD_CLEAR_STENCIL = 19
CMD_SET_STENCIL_STATE = 20
CMD_SET_RENDER_TARGET = 21
CMD_SET_COLOR_MASK = 22
CMD_SET_TEXTURE_PITCH = 23
CMD_RUN_SCALAR = 24
CMD_RUN_WAVE32 = 25
CMD_RUN_WAVE32_BUFFER = 26
CMD_RUN_WAVE32_MUTABLE = 27
CMD_SET_DEPTH_STENCIL_ATTACHMENT = 28
CMD_SET_TEXTURE_MIPS = 29
CMD_SET_TEXTURE_LEVEL = 30
CMD_COPY_COLOR_RECT = 31
CMD_READ_DEPTH_STENCIL = 32
CMD_GENERATE_TEXTURE_MIPS = 33
CMD_SET_TEXTURE_LOD = 34
CMD_SET_WRAP_AXES = 35
CMD_SET_TEXTURE_FORMAT = 36
CMD_SET_TEXTURE_FORMAT_MIPS = 37
CMD_SET_TEXTURE_SWIZZLE = 38
CMD_SET_DEPTH_BIAS = 39
CMD_SET_BORDER_COLOR = 40
CMD_SET_ALPHA_STATE = 41
CMD_SET_INDEX_FORMAT = 42
CMD_SET_PRIMITIVE_TOPOLOGY = 43
CMD_SET_BLEND_EQUATION = 44
CMD_SET_DEPTH_TEXTURE_COMPARE = 45
CMD_DRAW_INDEXED_INSTANCED = 46
CMD_DRAW_TEXTURED_INSTANCED = 47
CMD_DRAW_VERTICES = 48
CMD_DRAW_TEXTURED_VERTICES = 49
CMD_DRAW_INDEXED_SHADED = 50
CMD_SET_BASE_VERTEX = 51
CMD_DRAW_TEXTURED_SHADED = 52
CMD_SET_STENCIL_FACE = 53
CMD_SET_LOGIC_OP = 54
CMD_DRAW_SHADED_VERTICES = 55
CMD_DRAW_TEXTURED_SHADED_VERTICES = 56
CMD_DRAW_INDEXED_SHADED_INSTANCED = 57
CMD_DRAW_TEXTURED_SHADED_INSTANCED = 58
CMD_SET_TEXTURE_ARRAY = 59
CMD_SET_TEXTURE_LAYER = 60
CMD_DRAW_TEXTURED_ARRAY_INSTANCED = 61
CMD_DRAW_TEXTURED_ARRAY_SHADED_INSTANCED = 62
CMD_RESOLVE_COLOR_RECT = 63
CMD_DRAW_MULTISAMPLE_TRIANGLE = 64
CMD_CLEAR_MULTISAMPLE_DEPTH_STENCIL = 65
CMD_DRAW_MULTISAMPLE_TRIANGLE_Z = 66
CMD_DRAW_MULTISAMPLE_TEXTURED_TRIANGLE = 67
CMD_DRAW_MULTISAMPLE_TEXTURED_INDEXED = 68
CMD_RESOLVE_DEPTH_STENCIL = 69
CMD_DRAW_MULTISAMPLE_TEXTURED_ARRAY_INSTANCED = 70
CMD_DRAW_MULTISAMPLE_SHADED_INDEXED = 71
CMD_SET_MULTISAMPLE_COVERAGE = 72
CMD_DRAW_MULTISAMPLE_SHADED_INSTANCED = 73
CMD_SET_MULTISAMPLE_POSITIONS = 74
CMD_DRAW_MULTISAMPLE_SHADED_POINTS_LINES = 75
CMD_DRAW_MULTISAMPLE_TEXTURED_POINTS_LINES = 76
CMD_SET_DEPTH_BOUNDS = 77
CMD_SET_BLEND_CONSTANT = 78
CMD_SET_COLOR_TRANSFER = 79
CMD_RESOLVE_COLOR_RECT_SRGB = 80
CMD_SET_DEPTH_RANGE = 81
CMD_GENERATE_TEXTURE_MIPS_SRGB = 82
CMD_SET_FILL_MODE = 83
CMD_DRAW_INDEXED_INDIRECT = 84
CMD_DRAW_MULTISAMPLE_INDEXED_INDIRECT = 85
CMD_RUN_WAVE32_GRID = 86
CMD_RUN_WAVE32_GRID_BUFFER = 87
CMD_RUN_WAVE32_GRID_MUTABLE = 88
CMD_RUN_WAVE32_GRID_INDIRECT = 89
CMD_RUN_WAVE32_GRID_BUFFER_INDIRECT = 90
CMD_RUN_WAVE32_GRID_MUTABLE_INDIRECT = 91
CMD_RUN_WAVE32_WORKGROUPS = 92
CMD_RUN_WAVE32_WORKGROUPS_BUFFER = 93
CMD_RUN_WAVE32_WORKGROUPS_MUTABLE = 94
CMD_RUN_WAVE32_WORKGROUPS_INDIRECT = 95
CMD_RUN_WAVE32_WORKGROUPS_BUFFER_INDIRECT = 96
CMD_RUN_WAVE32_WORKGROUPS_MUTABLE_INDIRECT = 97
CMD_PROJECT_VERTICES = 98
CMD_CLIP_PROJECT_TRIANGLES = 99
CMD_DRAW_VERTICES_INDIRECT = 100
CMD_CLIP_PROJECT_DEPTH_TRIANGLES = 101
CMD_CLIP_PROJECT_COLOR_TRIANGLES = 102
CMD_CLIP_PROJECT_TEXTURE_TRIANGLES = 103
CMD_CLIP_PROJECT_TINTED_TRIANGLES = 104
CMD_CLIP_PROJECT_GUARDED_TRIANGLES = 105
CMD_CLIP_PROJECT_GUARDED_TEXTURE_TRIANGLES = 106
CMD_CLIP_PROJECT_GUARDED_TINTED_TRIANGLES = 107
CMD_DRAW_MULTISAMPLE_VERTICES_INDIRECT = 108
CMD_CLIP_PROJECT_GUARDED_LINES = 109
CMD_CLIP_PROJECT_GUARDED_TEXTURE_LINES = 110
CMD_CLIP_PROJECT_GUARDED_TINTED_LINES = 111
CMD_CLIP_PROJECT_GUARDED_POINTS = 112
CMD_CLIP_PROJECT_GUARDED_TEXTURE_POINTS = 113
CMD_CLIP_PROJECT_GUARDED_TINTED_POINTS = 114
CMD_DRAW_MULTISAMPLE_POINT_LINE_VERTICES_INDIRECT = 115
CMD_DRAW_MULTISAMPLE_POINT_LINE_INDEXED_INDIRECT = 116
CMD_UPLOAD_DEPTH_STENCIL_RECT = 117
CMD_DOWNLOAD_DEPTH_STENCIL_RECT = 118
CMD_EXPAND_COLOR_RECT = 119
CMD_EXPAND_DEPTH_STENCIL_RECT = 120
CMD_END = 0xFFFFFFFF
CULL_NONE = 0
CULL_BACK = 1
CULL_FRONT = 2
FILL_SOLID, FILL_WIREFRAME = range(2)
DEPTH_MAX = 0xFFFFFFFF
DEPTH_LESS = 1
_COMPARISONS = (
    lambda _incoming, _stored: False,
    operator.lt, operator.eq, operator.le, operator.gt, operator.ne, operator.ge,
    lambda _incoming, _stored: True,
)
STENCIL_MAX = 0xFF
RESOLVE_DEPTH_SAMPLE_ZERO, RESOLVE_DEPTH_MIN, RESOLVE_DEPTH_MAX = range(3)
(RESOLVE_STENCIL_SAMPLE_ZERO, RESOLVE_STENCIL_DEPTH_SAMPLE,
 RESOLVE_STENCIL_OR, RESOLVE_STENCIL_AND) = range(4)
_STENCIL_OPERATIONS = (
    lambda old, _ref: old,
    lambda _old, _ref: 0,
    lambda _old, ref: ref,
    lambda old, _ref: min(old + 1, STENCIL_MAX),
    lambda old, _ref: max(old - 1, 0),
    lambda old, _ref: old ^ STENCIL_MAX,
    lambda old, _ref: (old + 1) & STENCIL_MAX,
    lambda old, _ref: (old - 1) & STENCIL_MAX,
)
COLOR_MASK_ALL = 0xF
_PIXEL_MASK = (1 << (8 * PIXEL_BYTES)) - 1
BLEND_COPY = 0
BLEND_ALPHA = 1
BLEND_ADDITIVE = 2
BLEND_PREMULTIPLIED = 3
BLEND_CUSTOM = 4
BLEND_LOGIC = 5
BLEND_ADD, BLEND_SUBTRACT, BLEND_REVERSE_SUBTRACT, BLEND_MIN, BLEND_MAX = range(5)
(BLEND_ZERO, BLEND_ONE, BLEND_SRC_COLOR, BLEND_INV_SRC_COLOR,
 BLEND_DST_COLOR, BLEND_INV_DST_COLOR, BLEND_SRC_ALPHA, BLEND_INV_SRC_ALPHA,
 BLEND_DST_ALPHA, BLEND_INV_DST_ALPHA, BLEND_CONSTANT_COLOR,
 BLEND_INV_CONSTANT_COLOR, BLEND_CONSTANT_ALPHA, BLEND_INV_CONSTANT_ALPHA) = range(14)
TEXTURE_RGBA8 = 0
TEXTURE_BGRA8 = 1
TEXTURE_R8 = 2
TEXTURE_RG8 = 3
TEXTURE_D32S8 = 4  # READ_DEPTH_STENCIL snapshot record
TEXTURE_BC1 = 5
TEXTURE_BC2 = 6
TEXTURE_BC3 = 7
TEXTURE_BC4_UNORM = 8
TEXTURE_BC5_UNORM = 9
TEXTURE_RGBA8_SRGB = 10
TEXTURE_BGRA8_SRGB = 11
TEXTURE_BC1_SRGB = 12
TEXTURE_BC2_SRGB = 13
TEXTURE_BC3_SRGB = 14
TEXTURE_R16_UNORM = 15
TEXTURE_RG16_UNORM = 16
TEXTURE_RGBA16_UNORM = 17
TEXTURE_RGB10A2_UNORM = 18
TEXTURE_B5G6R5_UNORM = 19
TEXTURE_B5G5R5A1_UNORM = 20
TEXTURE_B4G4R4A4_UNORM = 21
TEXTURE_R16_FLOAT = 22
TEXTURE_RG16_FLOAT = 23
TEXTURE_RGBA16_FLOAT = 24
TEXTURE_R32_FLOAT = 25
TEXTURE_RG32_FLOAT = 26
TEXTURE_RGB32_FLOAT = 27
TEXTURE_RGBA32_FLOAT = 28
TEXTURE_BC4_SNORM = 29
TEXTURE_BC5_SNORM = 30
TEXTURE_R8_SNORM = 31
TEXTURE_RG8_SNORM = 32
TEXTURE_RGBA8_SNORM = 33
TEXTURE_R16_SNORM = 34
TEXTURE_RG16_SNORM = 35
TEXTURE_RGBA16_SNORM = 36
TEXTURE_R11G11B10_FLOAT = 37
TEXTURE_R9G9B9E5_SHAREDEXP = 38
TEXTURE_A8_UNORM = 39
TEXTURE_BGRX8 = 40
TEXTURE_BGRX8_SRGB = 41
_SNORM_TEXTURE_WORDS = {
    TEXTURE_R8_SNORM: (1, 1),
    TEXTURE_RG8_SNORM: (1, 2),
    TEXTURE_RGBA8_SNORM: (1, 4),
    TEXTURE_R16_SNORM: (2, 1),
    TEXTURE_RG16_SNORM: (2, 2),
    TEXTURE_RGBA16_SNORM: (2, 4),
}
_FLOAT_TEXTURE_WORDS = {
    TEXTURE_R16_FLOAT: (2, 1),
    TEXTURE_RG16_FLOAT: (2, 2),
    TEXTURE_RGBA16_FLOAT: (2, 4),
    TEXTURE_R32_FLOAT: (4, 1),
    TEXTURE_RG32_FLOAT: (4, 2),
    TEXTURE_RGB32_FLOAT: (4, 3),
    TEXTURE_RGBA32_FLOAT: (4, 4),
}
_SRGB_BASE_FORMATS = {
    TEXTURE_RGBA8_SRGB: TEXTURE_RGBA8,
    TEXTURE_BGRA8_SRGB: TEXTURE_BGRA8,
    TEXTURE_BC1_SRGB: TEXTURE_BC1,
    TEXTURE_BC2_SRGB: TEXTURE_BC2,
    TEXTURE_BC3_SRGB: TEXTURE_BC3,
}
# (square block edge in logical texels, bytes per stored block, alignment).
_TEXTURE_LAYOUTS = ((1, 4, 4), (1, 4, 4), (1, 1, 1), (1, 2, 2), (1, 8, 4), (4, 8, 8),
                    (4, 16, 16), (4, 16, 16), (4, 8, 8), (4, 16, 16))
_TEXTURE_LAYOUTS += tuple(_TEXTURE_LAYOUTS[fmt]
                          for fmt in _SRGB_BASE_FORMATS.values())
# Little-endian word channels, or one packed DWORD.
_TEXTURE_LAYOUTS += ((1, 2, 2), (1, 4, 2), (1, 8, 2), (1, 4, 4))
# Packed blue-low 16-bit words, not block-compressed views.
_TEXTURE_LAYOUTS += ((1, 2, 2),) * 3
# Linear IEEE half/single channels, with natural channel alignment.
_TEXTURE_LAYOUTS += tuple((1, width * count, width)
                          for width, count in _FLOAT_TEXTURE_WORDS.values())
# Signed BC4/BC5 share the encoded block geometry of their unsigned counterparts.
_TEXTURE_LAYOUTS += ((4, 8, 8), (4, 16, 16))
# Match the unsigned byte/word views' encoded sizes and alignment.
_TEXTURE_LAYOUTS += ((1, 1, 1), (1, 2, 2), (1, 4, 4),
                     (1, 2, 2), (1, 4, 2), (1, 8, 2))
# Two unsigned floating-point layouts, each one packed DWORD.
_TEXTURE_LAYOUTS += ((1, 4, 4),) * 2
# Alpha-only byte and opaque BGRX DWORDs (linear and sRGB).
_TEXTURE_LAYOUTS += ((1, 1, 1), (1, 4, 4), (1, 4, 4))
_SRGB_BASE_FORMATS[TEXTURE_BGRX8_SRGB] = TEXTURE_BGRX8


def _srgb_linear_value(encoded: int, maximum: int) -> int:
    """Inverse sRGB transfer, rounded to the nearest linear integer.

    The low branch applies to byte values 0..10 (encoded/255 <= 0.04045).
    For the other bytes the normalized value is ((200*c+2805)/53805)**(12/5).
    Compare its fifth power to each half-integer threshold using integers, so
    neither host libm rounding nor floating-point execution enters the table.
    """
    if encoded <= 10:
        return (encoded * maximum * 100 + 255 * 646) // (255 * 1292)
    numerator = (200 * encoded + 2805) ** 12 * (2 * maximum) ** 5
    denominator = 53805 ** 12
    lo, hi = 0, maximum
    while lo < hi:
        mid = (lo + hi) // 2
        if numerator >= denominator * (2 * mid + 1) ** 5:
            lo = mid + 1
        else:
            hi = mid
    return lo


_SRGB_LINEAR_BYTES = tuple(_srgb_linear_value(c, 255) for c in range(256))
_SRGB_LINEAR_WORDS = tuple(_srgb_linear_value(c, 65535) for c in range(256))


def _linear_srgb_byte(linear: int, maximum: int = 255) -> int:
    """Forward sRGB transfer, rounded to the nearest encoded byte.

    The low branch is a rational scale. Above it,
    compare (linear/maximum)**(5/12) to ((2*m+1)/510 + .055)/1.055
    by raising both positive sides to the twelfth power. The integer
    comparison gives the exact half-byte rounding threshold.
    """
    if linear * 10000000 <= maximum * 31308:
        return (2 * linear * 1292 * 255 + maximum * 100) // (2 * maximum * 100)
    numerator = linear ** 5 * 107610 ** 12
    denominator = maximum ** 5
    lo, hi = 0, 255
    while lo < hi:
        mid = (lo + hi) // 2
        if numerator >= denominator * (200 * (2 * mid + 1) + 5610) ** 12:
            lo = mid + 1
        else:
            hi = mid
    return lo


_LINEAR_SRGB_BYTES = tuple(_linear_srgb_byte(c) for c in range(256))
COLOR_TRANSFER_LINEAR, COLOR_TRANSFER_SRGB = range(2)


def _transfer_rgb(rgba: int, table: tuple[int, ...]) -> int:
    """Apply a byte transfer curve only to RGB, never alpha."""
    return (rgba & 0xFF000000) | sum(
        table[(rgba >> shift) & 255] << shift for shift in (0, 8, 16))


SWIZZLE_R, SWIZZLE_G, SWIZZLE_B, SWIZZLE_A = range(4)
SWIZZLE_ZERO, SWIZZLE_ONE = 4, 5
_SWIZZLE_IDENTITY = (SWIZZLE_R, SWIZZLE_G, SWIZZLE_B, SWIZZLE_A)
FILTER_NEAREST = 0
FILTER_BILINEAR = 1
WRAP_CLAMP = 0
WRAP_REPEAT = 1
WRAP_MIRROR = 2
WRAP_BORDER = 3
MAX_COMMAND_WORDS = 4096
MAX_VERTICES = 4096
MAX_INDICES = 4096
MAX_MULTISAMPLE_INDICES = 256  # explicit sample work has a smaller batch budget
MAX_INSTANCES = 64
INSTANCE_BYTES = 8
LAYERED_INSTANCE_BYTES = 12
TOPOLOGY_TRIANGLES = 0
TOPOLOGY_STRIP = 1
TOPOLOGY_POINTS = 2
TOPOLOGY_LINES = 3
TOPOLOGY_LINE_STRIP = 4
TOPOLOGY_FAN = 5
_CONNECTED_TOPOLOGIES = (TOPOLOGY_STRIP, TOPOLOGY_LINE_STRIP, TOPOLOGY_FAN)
_TRIANGLE_TOPOLOGIES = (TOPOLOGY_TRIANGLES, TOPOLOGY_STRIP, TOPOLOGY_FAN)
_POINT_LINE_TOPOLOGIES = (TOPOLOGY_POINTS, TOPOLOGY_LINES, TOPOLOGY_LINE_STRIP)
MAX_TEXTURE_SIZE = 256
MAX_TEXTURE_LAYERS = 16
TEXTURED_VERTEX_WORDS = 6              # x, y, z, u, v, w
TEXTURED_VERTEX_BYTES = TEXTURED_VERTEX_WORDS * 4
TEXTURED_SHADED_VERTEX_BYTES = TEXTURED_VERTEX_BYTES + 4
MAX_QUEUES = 4
MAX_DEPTH_STENCIL_ATTACHMENTS = 4
DEPTH_STENCIL_RECORD_BYTES = 8
DEPTH_ASPECT, STENCIL_ASPECT = 1, 2
DEPTH_STENCIL_READBACK_BYTES = FRAMEBUFFER_WIDTH * FRAMEBUFFER_HEIGHT * DEPTH_STENCIL_RECORD_BYTES


class GpuDevice:
    """A deterministic command processor with 64x64 colour targets in VRAM."""

    def __init__(self, memory) -> None:
        self.memory = memory
        self.fence = 0
        self.buffers = 0
        self.target_offset = 0
        self.viewport = (0, 0, FRAMEBUFFER_WIDTH, FRAMEBUFFER_HEIGHT)
        self.texture = None          # (offset from VRAM_BASE, width, height, pitch)
        self.texture_levels = ()
        self.texture_layers = ()  # each layer owns an identically shaped mip chain
        self.texture_layer = 0
        self.texture_format = TEXTURE_RGBA8
        self.texture_swizzle = _SWIZZLE_IDENTITY
        self.depth_texture_compare = (0, DEPTH_LESS, 0, 0)  # enable, comparison, ref, border
        self.texture_level = 0
        self.texture_lod_fraction = 0
        self.blend = BLEND_COPY
        self.blend_equation = None
        self.blend_constant = _PIXEL_MASK
        self.color_transfer = COLOR_TRANSFER_LINEAR
        self.logic_op = None
        self.alpha_compare = operator.gt  # legacy nonzero-alpha rule
        self.alpha_reference = 0
        self._color_bits = _PIXEL_MASK
        self._sample_positions = dict(_SAMPLE_POSITIONS)
        self.sample_mask = 0xff
        self.alpha_to_coverage = False
        self.filter = FILTER_NEAREST
        self.wrap_u = self.wrap_v = WRAP_CLAMP
        self.border_color = 0  # decoded RGBA, before swizzle
        # One default queue plus up to MAX_QUEUES - 1 created ones, each with
        # its own fence; submissions run in order within a queue.
        self.queues = [{"fence": 0, "buffers": 0}]
        self.scissor = (0, 0, FRAMEBUFFER_WIDTH, FRAMEBUFFER_HEIGHT)
        self.cull = CULL_NONE
        self.fill_mode = FILL_SOLID
        self.index_width = 4
        self.base_vertex = 0
        self.primitive_topology = TOPOLOGY_TRIANGLES
        self.primitive_restart = False
        self.depth_compare = _COMPARISONS[DEPTH_LESS]
        self.depth_write = True
        self.depth_bounds = None  # optional inclusive stored-depth interval
        self.depth_range = (0, DEPTH_MAX)  # incoming normalized D32 mapping
        self.depth_bias = (0, 0)  # signed depth units, signed factor / 256
        self._depth_stencil_attachments = {}
        self.set_depth_stencil_attachment(0)
        self.stencil_state = None      # front-facing and non-triangle fragments
        self.back_stencil_state = None

    def create_queue(self) -> int:
        """Create an extra command queue; return its 1-based handle or 0."""
        if len(self.queues) >= MAX_QUEUES:
            return 0
        self.queues.append({"fence": 0, "buffers": 0})
        return len(self.queues) - 1

    def queue_fence(self, handle: int = 0) -> int | None:
        if not 0 <= handle < len(self.queues):
            return None
        return self.queues[handle]["fence"]

    @staticmethod
    def _valid_target_offset(offset: int) -> bool:
        return (type(offset) is int and offset % PIXEL_BYTES == 0
                and 0 <= offset <= VRAM_SIZE - FRAMEBUFFER_BYTES
                and (offset == 0 or offset >= FRAMEBUFFER_BYTES))

    def set_render_target(self, offset: int) -> bool:
        """Bind the display at zero or a disjoint, aligned off-screen target."""
        if not self._valid_target_offset(offset):
            return False
        address = VRAM_BASE + offset
        try:
            self.memory.check_write(address, FRAMEBUFFER_BYTES)
            if "r" not in self.memory.permissions_at(address):
                return False
        except MemoryFault:
            return False
        self.target_offset = offset
        return True

    def _pixel_address(self, x: int, y: int) -> int:
        return (VRAM_BASE + self.target_offset
                + (y * FRAMEBUFFER_WIDTH + x) * PIXEL_BYTES)

    def copy_color_rect(self, source: int, sx: int, sy: int, dx: int, dy: int,
                        width: int, height: int) -> bool:
        """Copy exact RGBA bytes between 64x64 targets, independently of draw state."""
        if (not self._valid_target_offset(source)
                or not all(type(value) is int for value in (sx, sy, dx, dy, width, height))
                or width <= 0 or height <= 0
                or not (0 <= sx <= FRAMEBUFFER_WIDTH - width
                        and 0 <= dx <= FRAMEBUFFER_WIDTH - width
                        and 0 <= sy <= FRAMEBUFFER_HEIGHT - height
                        and 0 <= dy <= FRAMEBUFFER_HEIGHT - height)):
            return False
        # Both complete surfaces must be mapped. Snapshot the source before
        # writing anything: same-target moves and aliased offscreen surfaces
        # then have exactly the same semantics as separate surfaces.
        try:
            snapshot = self.memory.read(VRAM_BASE + source, FRAMEBUFFER_BYTES)
            self.memory.check_write(VRAM_BASE + self.target_offset, FRAMEBUFFER_BYTES)
        except MemoryFault:
            return False
        stride = FRAMEBUFFER_WIDTH * PIXEL_BYTES
        row_bytes = width * PIXEL_BYTES
        for line in range(height):
            start = (sy + line) * stride + sx * PIXEL_BYTES
            self.memory.write(self._pixel_address(dx, dy + line),
                              snapshot[start:start + row_bytes])
        return True

    @classmethod
    def _valid_sample_span(cls, offset: int, samples: int) -> bool:
        return (type(samples) is int and samples in _SAMPLE_POSITIONS
                and cls._valid_target_offset(offset)
                and offset <= VRAM_SIZE - samples * FRAMEBUFFER_BYTES)

    def expand_color_rect(self, source: int, destination: int, samples: int,
                          sx: int, sy: int, dx: int, dy: int,
                          width: int, height: int) -> bool:
        """Broadcast exact RGBA8 from one ordinary surface to all samples."""
        if (not self._valid_target_offset(source)
                or not self._valid_sample_span(destination, samples)):
            return False
        return self._expand_sample_rect(source, destination, samples, sx, sy, dx, dy,
                                        width, height, PIXEL_BYTES)

    def expand_depth_stencil_rect(self, source: int, destination: int, samples: int,
                                  sx: int, sy: int, dx: int, dy: int,
                                  width: int, height: int) -> bool:
        """Broadcast complete D32/zero-extended S8 records into sample planes."""
        if (not self._valid_depth_span(source, DEPTH_STENCIL_READBACK_BYTES)
                or not self._valid_sample_depth_span(destination, samples)):
            return False
        return self._expand_sample_rect(source, destination, samples, sx, sy, dx, dy,
                                        width, height, DEPTH_STENCIL_RECORD_BYTES)

    def _expand_sample_rect(self, source, destination, samples, sx, sy, dx, dy,
                            width, height, record_bytes):
        if (not all(type(v) is int for v in (sx, sy, dx, dy, width, height))
                or width <= 0 or height <= 0
                or not (0 <= sx <= FRAMEBUFFER_WIDTH - width
                        and 0 <= dx <= FRAMEBUFFER_WIDTH - width
                        and 0 <= sy <= FRAMEBUFFER_HEIGHT - height
                        and 0 <= dy <= FRAMEBUFFER_HEIGHT - height)):
            return False
        stride = FRAMEBUFFER_WIDTH * record_bytes
        plane_bytes = stride * FRAMEBUFFER_HEIGHT
        row_bytes = width * record_bytes
        # The entire ordinary surface is a snapshot, even for an aliased
        # destination. Validate complete spans before the first row write.
        # Untouched destination pixels are never read or overwritten.
        try:
            snapshot = self.memory.read(VRAM_BASE + source, plane_bytes)
            self.memory.check_write(VRAM_BASE + destination, samples * plane_bytes)
        except MemoryFault:
            return False
        if record_bytes == DEPTH_STENCIL_RECORD_BYTES and any(
                stencil > STENCIL_MAX for _, stencil in struct.iter_unpack("<II", snapshot)):
            return False
        rows = [snapshot[(sy + line)*stride + sx*record_bytes:
                         (sy + line)*stride + sx*record_bytes + row_bytes]
                for line in range(height)]
        for plane in range(samples):
            base = VRAM_BASE + destination + plane*plane_bytes
            for line, row in enumerate(rows):
                self.memory.write(base + (dy+line)*stride + dx*record_bytes, row)
        return True

    def resolve_color_rect(self, source: int, samples: int, sx: int, sy: int,
                           dx: int, dy: int, width: int, height: int) -> bool:
        """Resolve equally weighted RGBA8 sample planes into the bound target."""
        return self._resolve_color_rect(source, samples, sx, sy, dx, dy, width, height, False)

    def resolve_color_rect_srgb(self, source: int, samples: int, sx: int, sy: int,
                                dx: int, dy: int, width: int, height: int) -> bool:
        """Resolve explicitly sRGB-encoded sample planes through linear UNORM16."""
        return self._resolve_color_rect(source, samples, sx, sy, dx, dy, width, height, True)

    def _resolve_color_rect(self, source: int, samples: int, sx: int, sy: int,
                            dx: int, dy: int, width: int, height: int,
                            srgb: bool) -> bool:
        if (not self._valid_sample_span(source, samples)
                or not all(type(v) is int for v in (sx, sy, dx, dy, width, height))
                or width <= 0 or height <= 0
                or not (0 <= sx <= FRAMEBUFFER_WIDTH - width
                        and 0 <= dx <= FRAMEBUFFER_WIDTH - width
                        and 0 <= sy <= FRAMEBUFFER_HEIGHT - height
                        and 0 <= dy <= FRAMEBUFFER_HEIGHT - height)):
            return False
        # The source contains complete, consecutive sample-major surfaces.
        # Read all planes before touching the destination, including when a
        # target overlaps the source. This also checks every encoded byte.
        try:
            snapshot = self.memory.read(VRAM_BASE + source, samples * FRAMEBUFFER_BYTES)
            self.memory.check_write(VRAM_BASE + self.target_offset, FRAMEBUFFER_BYTES)
        except MemoryFault:
            return False
        stride = FRAMEBUFFER_WIDTH * PIXEL_BYTES
        row_bytes = width * PIXEL_BYTES
        planes = tuple(memoryview(snapshot)[i * FRAMEBUFFER_BYTES:(i + 1) * FRAMEBUFFER_BYTES]
                       for i in range(samples))
        for line in range(height):
            start = (sy + line) * stride + sx * PIXEL_BYTES
            rows = (plane[start:start + row_bytes] for plane in planes)
            if srgb:
                resolved = bytes(
                    (sum(channel) + samples // 2) // samples if i % PIXEL_BYTES == 3 else
                    _linear_srgb_byte((sum(_SRGB_LINEAR_WORDS[c] for c in channel)
                                       + samples // 2) // samples, 65535)
                    for i, channel in enumerate(zip(*rows)))
            else:
                resolved = bytes((sum(channel) + samples // 2) // samples
                                 for channel in zip(*rows))
            self.memory.write(self._pixel_address(dx, dy + line), resolved)
        return True

    def set_color_mask(self, channels: int) -> bool:
        """Enable writes to R, G, B and A using bits zero through three."""
        if not 0 <= channels <= COLOR_MASK_ALL:
            return False
        self._color_bits = sum(0xFF << (8 * i) for i in range(PIXEL_BYTES)
                               if channels & (1 << i))
        return True

    def _write_pixel(self, x: int, y: int, color: int) -> None:
        mask = self._color_bits
        if not mask or not (0 <= x < FRAMEBUFFER_WIDTH and 0 <= y < FRAMEBUFFER_HEIGHT):
            return
        if mask != _PIXEL_MASK:
            color = (color & mask) | (self.pixel(x, y) & (_PIXEL_MASK ^ mask))
        offset = self._pixel_address(x, y)
        self.memory.write(offset, (color & _PIXEL_MASK).to_bytes(PIXEL_BYTES, "little"))

    def clear(self, color: int) -> None:
        row = (color & _PIXEL_MASK).to_bytes(PIXEL_BYTES, "little") * FRAMEBUFFER_WIDTH
        for y in range(FRAMEBUFFER_HEIGHT):
            self.memory.write(self._pixel_address(0, y), row)

    def fill_rect(self, x: int, y: int, width: int, height: int, color: int) -> None:
        if not self._color_bits or width <= 0 or height <= 0:
            return
        clipped = self._clip_rect(x, y, width, height)
        if clipped is None:
            return
        x, y, width, height = clipped
        if self._color_bits == _PIXEL_MASK:
            row = (color & _PIXEL_MASK).to_bytes(PIXEL_BYTES, "little") * width
            for line in range(y, y + height):
                self.memory.write(self._pixel_address(x, line), row)
            return
        for line in range(y, y + height):
            for column in range(x, x + width):
                self._write_pixel(column, line, color)

    def set_viewport(self, x: int, y: int, width: int, height: int) -> None:
        """Clip later draws to a viewport inside the framebuffer."""
        left = max(0, min(FRAMEBUFFER_WIDTH, x))
        top = max(0, min(FRAMEBUFFER_HEIGHT, y))
        right = max(left, min(FRAMEBUFFER_WIDTH, x + max(0, width)))
        bottom = max(top, min(FRAMEBUFFER_HEIGHT, y + max(0, height)))
        self.viewport = (left, top, right - left, bottom - top)

    def set_scissor(self, x: int, y: int, width: int, height: int) -> None:
        """Clip later draws to a rectangle intersected with the viewport."""
        left = max(0, min(FRAMEBUFFER_WIDTH, x))
        top = max(0, min(FRAMEBUFFER_HEIGHT, y))
        right = max(left, min(FRAMEBUFFER_WIDTH, x + max(0, width)))
        bottom = max(top, min(FRAMEBUFFER_HEIGHT, y + max(0, height)))
        self.scissor = (left, top, right - left, bottom - top)

    def set_cull(self, mode: int) -> bool:
        """Select back/front face culling or none."""
        if mode not in (CULL_NONE, CULL_BACK, CULL_FRONT):
            return False
        self.cull = mode
        return True

    def set_fill_mode(self, mode: int) -> bool:
        """Choose filled triangles or their synthetic sampled outlines."""
        if type(mode) is not int or mode not in (FILL_SOLID, FILL_WIREFRAME):
            return False
        self.fill_mode = mode
        return True

    def set_alpha_state(self, comparison: int, reference: int) -> bool:
        """Compare the final sampled alpha byte against an unorm8 reference."""
        if (type(comparison) is not int or not 0 <= comparison < len(_COMPARISONS)
                or type(reference) is not int or not 0 <= reference <= 255):
            return False
        self.alpha_compare = _COMPARISONS[comparison]
        self.alpha_reference = reference
        return True

    def set_multisample_coverage(self, mask: int, alpha_to_coverage: int) -> bool:
        """Select explicit sample lanes and optional deterministic alpha coverage."""
        if (type(mask) is not int or not 0 <= mask <= 0xff
                or type(alpha_to_coverage) is not int or alpha_to_coverage not in (0, 1)):
            return False
        self.sample_mask = mask
        self.alpha_to_coverage = bool(alpha_to_coverage)
        return True

    def set_multisample_positions(self, samples: int, table_offset: int) -> bool:
        """Snapshot a bounded ordered sample pattern, or reset that count."""
        if (type(samples) is not int or samples not in _SAMPLE_POSITIONS
                or type(table_offset) is not int):
            return False
        if table_offset == 0xFFFFFFFF:
            self._sample_positions[samples] = _SAMPLE_POSITIONS[samples]
            return True
        size = 2 * samples
        if not 0 <= table_offset <= VRAM_SIZE - size:
            return False
        try:
            raw = self.memory.read(VRAM_BASE + table_offset, size)
        except MemoryFault:
            return False
        positions = tuple(struct.iter_unpack("<BB", raw))
        if (any(x >= 8 or y >= 8 for x, y in positions)
                or len(set(positions)) != samples):
            return False
        self._sample_positions[samples] = positions
        return True

    def _coverage_count(self, source: int, samples: int) -> int:
        # Fixed, non-rotating prefix: nearest integer to alpha * N / 255.
        # Source alpha is observed before blending and the colour write mask.
        if not self.alpha_to_coverage:
            return samples
        return (((source >> 24) & 0xff) * samples + 127) // 255

    def _alpha_passes(self, texel: int) -> bool:
        return self.alpha_compare((texel >> 24) & 0xFF, self.alpha_reference)

    def set_depth_state(self, comparison: int, write: int) -> bool:
        """Select a depth comparison and whether passing draws store depth."""
        if not 0 <= comparison < len(_COMPARISONS) or write not in (0, 1):
            return False
        self.depth_compare = _COMPARISONS[comparison]
        self.depth_write = bool(write)
        return True

    def set_depth_bounds(self, enabled: int, minimum: int, maximum: int) -> bool:
        """Filter depth-bearing fragments by the currently stored D32 value."""
        if (type(enabled) is not int or enabled not in (0, 1)
                or not all(type(v) is int and 0 <= v <= DEPTH_MAX
                           for v in (minimum, maximum))
                or minimum > maximum):
            return False
        self.depth_bounds = (minimum, maximum) if enabled else None
        return True

    def set_depth_range(self, minimum: int, maximum: int) -> bool:
        """Map normalized vertex depth into an inclusive D32 viewport range."""
        if (not all(type(v) is int and 0 <= v <= DEPTH_MAX
                    for v in (minimum, maximum))
                or minimum > maximum):
            return False
        self.depth_range = (minimum, maximum)
        return True

    def set_depth_bias(self, constant: int, slope_factor: int) -> bool:
        """Decode signed DWORD constant and 1/256 slope multiplier."""
        if not all(type(value) is int and 0 <= value <= DEPTH_MAX
                   for value in (constant, slope_factor)):
            return False
        self.depth_bias = tuple(value - (1 << 32) if value & (1 << 31) else value
                                for value in (constant, slope_factor))
        return True

    def _triangle_depth_bias(self, x0, y0, z0, x1, y1, z1, x2, y2, z2) -> int:
        """Compute the signed bias from the screen-space depth plane once."""
        constant, factor = self.depth_bias
        if not factor:
            return constant
        dx1, dy1, dz1 = x1 - x0, y1 - y0, z1 - z0
        dx2, dy2, dz2 = x2 - x0, y2 - y0, z2 - z0
        area = abs(dx1 * dy2 - dy1 * dx2)
        if not area:
            return constant  # The rasterizer will discard the degenerate triangle.
        # The depth gradient is these two numerators divided by the signed
        # area. Their absolute maximum is independent of winding.
        slope = max(abs(dz1 * dy2 - dz2 * dy1), abs(dx1 * dz2 - dx2 * dz1))
        minimum, maximum = self.depth_range
        # The bias uses the gradient of the transformed depth plane,
        # not rounded vertex depths or the unscaled input slope.
        slope *= maximum - minimum
        divisor = area * 256 * DEPTH_MAX
        magnitude = (2 * abs(factor) * slope + divisor) // (2 * divisor)
        return constant + (-magnitude if factor < 0 else magnitude)

    def _fragment_depth(self, total: int, scale: int, bias: int) -> int:
        """Transform the exact interpolant, round once, then add signed bias."""
        minimum, maximum = self.depth_range
        if minimum == 0 and maximum == DEPTH_MAX:
            depth = (total + scale // 2) // scale
        else:
            denominator = scale * DEPTH_MAX
            depth = minimum + (total * (maximum - minimum) + denominator // 2) // denominator
        return min(DEPTH_MAX, max(0, depth + bias))

    def set_depth_stencil_attachment(self, slot: int) -> bool:
        """Bind one bounded persistent depth/stencil pair independently of colour."""
        if type(slot) is not int or not 0 <= slot < MAX_DEPTH_STENCIL_ATTACHMENTS:
            return False
        if slot not in self._depth_stencil_attachments:
            pixels = FRAMEBUFFER_WIDTH * FRAMEBUFFER_HEIGHT
            self._depth_stencil_attachments[slot] = (
                [DEPTH_MAX] * pixels, bytearray(pixels))
        self.depth, self.stencil = self._depth_stencil_attachments[slot]
        self.depth_stencil_attachment = slot
        return True

    def read_depth_stencil(self, offset: int) -> bool:
        """Export the bound pair as row-major little-endian D32/S8 records."""
        size = DEPTH_STENCIL_READBACK_BYTES
        if not self._valid_depth_span(offset, size):
            return False
        # The export must not overwrite the display or the active colour
        # target. A single checked write publishes the complete snapshot;
        # the private planes remain live and independent of the copy.
        output = bytearray(size)
        for index, (depth, stencil) in enumerate(zip(self.depth, self.stencil)):
            struct.pack_into("<II", output, index * DEPTH_STENCIL_RECORD_BYTES,
                             depth, stencil)
        try:
            self.memory.write(VRAM_BASE + offset, bytes(output))
        except MemoryFault:
            return False
        return True

    def _depth_rect_span(self, offset, pitch, x, y, width, height):
        """Check a complete pitched D32/S8 rectangle before any transfer."""
        if (not all(type(v) is int for v in (pitch, x, y, width, height))
                or not 1 <= width <= FRAMEBUFFER_WIDTH
                or not 1 <= height <= FRAMEBUFFER_HEIGHT
                or not 0 <= x <= FRAMEBUFFER_WIDTH - width
                or not 0 <= y <= FRAMEBUFFER_HEIGHT - height):
            return None
        row_bytes = width * DEPTH_STENCIL_RECORD_BYTES
        if not row_bytes <= pitch <= VRAM_SIZE or pitch % 4:
            return None
        extent = (height - 1) * pitch + row_bytes
        if not self._valid_depth_span(offset, extent):
            return None
        return row_bytes, extent

    def upload_depth_stencil_rect(self, offset: int, pitch: int, x: int, y: int,
                                  width: int, height: int, aspects: int) -> bool:
        """Load selected planes of the bound private pair from a VRAM snapshot."""
        span = self._depth_rect_span(offset, pitch, x, y, width, height)
        if span is None or type(aspects) is not int or aspects not in (1, 2, 3):
            return False
        row_bytes, extent = span
        try:
            snapshot = self.memory.read(VRAM_BASE + offset, extent)
        except MemoryFault:
            return False
        # Validate every record, even when only the depth plane is being
        # loaded. A late malformed stencil must not partially edit a slot.
        rows = [tuple(struct.iter_unpack("<II", snapshot[line*pitch:line*pitch+row_bytes]))
                for line in range(height)]
        if any(stencil > STENCIL_MAX for row in rows for _, stencil in row):
            return False
        for line, row in enumerate(rows):
            start = self._depth_index(x, y + line)
            if aspects & DEPTH_ASPECT:
                self.depth[start:start+width] = [depth for depth, _ in row]
            if aspects & STENCIL_ASPECT:
                self.stencil[start:start+width] = bytes(stencil for _, stencil in row)
        return True

    def download_depth_stencil_rect(self, offset: int, pitch: int, x: int, y: int,
                                    width: int, height: int) -> bool:
        """Write exact records from the bound pair; pitch padding is untouched."""
        span = self._depth_rect_span(offset, pitch, x, y, width, height)
        if span is None:
            return False
        row_bytes, extent = span
        try:
            self.memory.check_write(VRAM_BASE + offset, extent)
        except MemoryFault:
            return False
        rows = []
        for line in range(height):
            start = self._depth_index(x, y + line)
            rows.append(b"".join(struct.pack("<II", self.depth[i], self.stencil[i])
                                 for i in range(start, start+width)))
        # Every output byte was checked as part of the complete extent;
        # never touch inter-row padding or a byte past the final record.
        for line, row in enumerate(rows):
            self.memory.write(VRAM_BASE + offset + line * pitch, row)
        return True

    def clear_depth(self, value: int = DEPTH_MAX) -> None:
        self.depth[:] = [value & DEPTH_MAX] * len(self.depth)

    def clear_stencil(self, value: int) -> bool:
        if not 0 <= value <= STENCIL_MAX:
            return False
        self.stencil[:] = bytes((value,)) * len(self.stencil)
        return True

    def set_stencil_state(self, enabled: int, comparison: int, reference: int,
                          read_mask: int, write_mask: int, fail: int,
                          depth_fail: int, passed: int) -> bool:
        """Configure the same stencil state for both triangle windings."""
        return self._set_stencil_state(None, enabled, comparison, reference,
                                       read_mask, write_mask, fail, depth_fail, passed)

    def set_stencil_face(self, face: int, enabled: int, comparison: int, reference: int,
                         read_mask: int, write_mask: int, fail: int,
                         depth_fail: int, passed: int) -> bool:
        """Configure only front (0) or back (1), preserving the other face."""
        if type(face) is not int or face not in (0, 1):
            return False
        return self._set_stencil_state(face, enabled, comparison, reference,
                                       read_mask, write_mask, fail, depth_fail, passed)

    def _set_stencil_state(self, face, enabled, comparison, reference, read_mask,
                           write_mask, fail, depth_fail, passed):
        values = (enabled, comparison, reference, read_mask,
                  write_mask, fail, depth_fail, passed)
        if (not all(type(v) is int for v in values)
                or enabled not in (0, 1)
                or not 0 <= comparison < len(_COMPARISONS)
                or any(not 0 <= v <= STENCIL_MAX
                       for v in (reference, read_mask, write_mask))
                or any(not 0 <= op < len(_STENCIL_OPERATIONS)
                       for op in (fail, depth_fail, passed))):
            return False
        state = (
            _COMPARISONS[comparison], reference, read_mask, write_mask,
            _STENCIL_OPERATIONS[fail], _STENCIL_OPERATIONS[depth_fail],
            _STENCIL_OPERATIONS[passed],
        ) if enabled else None
        if face in (None, 0):
            self.stencil_state = state
        if face in (None, 1):
            self.back_stencil_state = state
        return True

    def _stencil_for_face(self, back_face: bool):
        return self.back_stencil_state if back_face else self.stencil_state

    def _evaluate_fragment(self, stored: int, old: int, depth: int, *, back_face=False):
        """Return depth/stencil acceptance and the new stencil byte."""
        # Unlike the ordinary depth comparison, the bounds gate tests the
        # stored value, not interpolated/biased incoming depth. A rejected
        # fragment must not trigger any stencil operation.
        if self.depth_bounds is not None:
            minimum, maximum = self.depth_bounds
            if not minimum <= stored <= maximum:
                return False, old
        state = self._stencil_for_face(back_face)
        if state is None:
            return self.depth_compare(depth, stored), old
        compare, ref, read_mask, write_mask, fail, depth_fail, passed = state
        if not compare(ref & read_mask, old & read_mask):
            operation, draw = fail, False
        elif not self.depth_compare(depth, stored):
            operation, draw = depth_fail, False
        else:
            operation, draw = passed, True
        if write_mask:
            new = operation(old, ref)
            return draw, (old & ~write_mask) | (new & write_mask)
        return draw, old

    def _fragment_passes(self, index: int, depth: int, *, back_face=False) -> bool:
        old = self.stencil[index]
        draw, new = self._evaluate_fragment(self.depth[index], old, depth,
                                            back_face=back_face)
        if new != old:
            self.stencil[index] = new
        return draw

    def _clip_bounds(self):
        """Intersection of viewport, scissor and framebuffer as l/t/r/b."""
        vx, vy, vw, vh = self.viewport
        sx, sy, sw, sh = self.scissor
        left = max(0, vx, sx)
        top = max(0, vy, sy)
        right = min(FRAMEBUFFER_WIDTH, vx + vw, sx + sw)
        bottom = min(FRAMEBUFFER_HEIGHT, vy + vh, sy + sh)
        return left, top, right, bottom

    def _clip_rect(self, x: int, y: int, width: int, height: int):
        clip_left, clip_top, clip_right, clip_bottom = self._clip_bounds()
        left = max(clip_left, x)
        top = max(clip_top, y)
        right = min(clip_right, x + width)
        bottom = min(clip_bottom, y + height)
        if right <= left or bottom <= top:
            return None
        return left, top, right - left, bottom - top

    def _rasterize(self, x0: int, y0: int, x1: int, y1: int,
                   x2: int, y2: int, shade, *, sample_scale=2, sample=(1, 1)) -> None:
        """Walk coverage; weights sum to sample_scale squared times the supplied normalization."""
        area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if area == 0:
            return
        # A positive area is front facing in this y-down framebuffer.
        if self.cull == CULL_BACK and area < 0:
            return
        if self.cull == CULL_FRONT and area > 0:
            return
        if area < 0:
            x1, y1, x2, y2 = x2, y2, x1, y1
            area = -area
        if self.fill_mode == FILL_WIREFRAME:
            self._rasterize_outline(((x0, y0), (x1, y1), (x2, y2)),
                                    shade, sample_scale, sample)
            return
        clip_left, clip_top, clip_right, clip_bottom = self._clip_bounds()
        left = max(clip_left, min(x0, x1, x2))
        right = min(clip_right - 1, max(x0, x1, x2))
        top = max(clip_top, min(y0, y1, y2))
        bottom = min(clip_bottom - 1, max(y0, y1, y2))
        ax, ay = x0 * sample_scale, y0 * sample_scale
        bx, by = x1 * sample_scale, y1 * sample_scale
        cx, cy = x2 * sample_scale, y2 * sample_scale
        # In positive winding on a y-down screen, upward and horizontal
        # rightward edges include samples exactly on the edge. The opposite
        # directed edge excludes them, so adjacent triangles shade once.
        def edge_minimum(dx, dy):
            return 0 if dy < 0 or (dy == 0 and dx > 0) else 1

        min0 = edge_minimum(bx - ax, by - ay)
        min1 = edge_minimum(cx - bx, cy - by)
        min2 = edge_minimum(ax - cx, ay - cy)
        for y in range(top, bottom + 1):
            py = y * sample_scale + sample[1]
            for x in range(left, right + 1):
                px = x * sample_scale + sample[0]
                w0 = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
                w1 = (cx - bx) * (py - by) - (cy - by) * (px - bx)
                w2 = (ax - cx) * (py - cy) - (ay - cy) * (px - cx)
                if w0 >= min0 and w1 >= min1 and w2 >= min2:
                    shade(x, y, w0, w1, w2, area)

    def _sampled_line_points(self, ax, ay, bx, by, sample_scale, sample):
        """Yield visible inclusive major-axis samples and exact edge weights."""
        left, top, right, bottom = self._clip_bounds()
        horizontal = abs(bx - ax) >= abs(by - ay)
        start, end = (ax, bx) if horizontal else (ay, by)
        minor0, minor1 = (ay, by) if horizontal else (ax, bx)
        low, high = (left, right) if horizontal else (top, bottom)
        other_low, other_high = (top, bottom) if horizontal else (left, right)
        length = abs(end - start) * sample_scale
        if length == 0:
            if left <= ax < right and top <= ay < bottom:
                yield ax, ay, 0, 1
            return
        u, v = sample if horizontal else sample[::-1]
        half = sample_scale // 2
        direction = 1 if end > start else -1
        for pos in range(max(low, min(start, end)), min(high - 1, max(start, end)) + 1):
            t = min(length, max(0, ((pos-start)*sample_scale + u-half) * direction))
            centre = (minor0*sample_scale+half)*(length-t) + (minor1*sample_scale+half)*t
            minor = (centre + (half-v)*length) // (sample_scale*length)
            if other_low <= minor < other_high:
                x, y = (pos, minor) if horizontal else (minor, pos)
                yield x, y, t, length

    def _rasterize_outline(self, vertices, shade, sample_scale, sample):
        """Feed one edge interpolant per sample to the normal triangle shader."""
        # The winding is already positive. Canonicalize the starting
        # vertex so overlapping corner samples do not depend on cyclic
        # vertex order. The first covering edge wins within this triangle.
        start = min(range(3), key=vertices.__getitem__)
        seen = set()
        for edge in range(3):
            i = (start + edge) % 3
            j = (i + 1) % 3
            for x, y, t, length in self._sampled_line_points(
                    *vertices[i], *vertices[j], sample_scale, sample):
                if (x, y) in seen:
                    continue
                seen.add((x, y))
                # w1,w2,w0 weight vertices 0,1,2. Preserve the shader's
                # existing denominator contract, using length in place
                # of the ordinary doubled-area normalization.
                weights = [0, 0, 0]
                weights[(i+1) % 3] = (length-t)*sample_scale**2
                weights[(j+1) % 3] = t*sample_scale**2
                shade(x, y, *weights, length)

    def draw_triangle(self, x0: int, y0: int, x1: int, y1: int,
                      x2: int, y2: int, color: int) -> None:
        """Rasterise a solid triangle with integer edge functions.

        Pixel centres are sampled at (x + 0.5, y + 0.5) using doubled
        coordinates with top-left edge coverage. Degenerate triangles draw
        nothing and everything is clipped to the viewport and scissor.
        """
        self._rasterize(x0, y0, x1, y1, x2, y2,
                        lambda x, y, w0, w1, w2, area: self._write_pixel(x, y, color))

    def draw_multisample_triangle(self, offset: int, samples: int,
                                  x0: int, y0: int, x1: int, y1: int,
                                  x2: int, y2: int, color: int) -> bool:
        """Rasterise a solid triangle independently at each synthetic sample."""
        if (not self._valid_sample_span(offset, samples)
                or not all(type(v) is int and 0 <= v <= DEPTH_MAX
                           for v in (x0, y0, x1, y1, x2, y2, color))):
            return False
        # The command carries signed DWORD coordinates and a raw RGBA word.
        coords = tuple(v - (1 << 32) if v & (1 << 31) else v
                       for v in (x0, y0, x1, y1, x2, y2))
        address = VRAM_BASE + offset
        size = samples * FRAMEBUFFER_BYTES
        try:
            self.memory.read(address, size)
            self.memory.check_write(address, size)
        except MemoryFault:
            return False
        if not self._color_bits:
            return True
        # Keep the ordinary colour target binding unchanged. Each plane
        # uses the shared top-left rule and raw colour mask, but evaluates
        # the edge functions at its own position rather than at the centre.
        previous = self.target_offset
        try:
            for i, sample in enumerate(self._sample_positions[samples]):
                if not self.sample_mask & (1 << i) or i >= self._coverage_count(color, samples):
                    continue
                self.target_offset = offset + i * FRAMEBUFFER_BYTES
                self._rasterize(*coords,
                                lambda x, y, *_weights: self._write_pixel(x, y, color),
                                sample_scale=8, sample=sample)
        finally:
            self.target_offset = previous
        return True

    def _valid_depth_span(self, offset: int, size: int) -> bool:
        return (type(offset) is int and offset % 4 == 0
                and FRAMEBUFFER_BYTES <= offset <= VRAM_SIZE - size
                and not (offset < self.target_offset + FRAMEBUFFER_BYTES
                         and self.target_offset < offset + size))

    def _valid_sample_depth_span(self, offset: int, samples: int) -> bool:
        return (type(samples) is int and samples in _SAMPLE_POSITIONS
                and self._valid_depth_span(offset, samples * DEPTH_STENCIL_READBACK_BYTES))

    def resolve_depth_stencil(self, source: int, samples: int, destination: int,
                              depth_mode: int, stencil_mode: int) -> bool:
        """Resolve explicit sample-major D32/S8 planes to one row-major snapshot."""
        size = DEPTH_STENCIL_READBACK_BYTES
        if (not self._valid_sample_depth_span(source, samples)
                or not self._valid_depth_span(destination, size)
                or type(depth_mode) is not int or depth_mode not in (
                    RESOLVE_DEPTH_SAMPLE_ZERO, RESOLVE_DEPTH_MIN, RESOLVE_DEPTH_MAX)
                or type(stencil_mode) is not int or stencil_mode not in (
                    RESOLVE_STENCIL_SAMPLE_ZERO, RESOLVE_STENCIL_DEPTH_SAMPLE,
                    RESOLVE_STENCIL_OR, RESOLVE_STENCIL_AND)):
            return False
        try:
            snapshot = self.memory.read(VRAM_BASE + source, samples * size)
            self.memory.check_write(VRAM_BASE + destination, size)
        except MemoryFault:
            return False
        # Check every source record, even those excluded by the selection
        # modes. Snapshot all planes before any write, including aliases.
        records = tuple(struct.iter_unpack("<II", snapshot))
        if any(stencil > STENCIL_MAX for _, stencil in records):
            return False
        pixels = FRAMEBUFFER_WIDTH * FRAMEBUFFER_HEIGHT
        resolved = bytearray(size)
        for pixel in range(pixels):
            depth, stencil = records[pixel]
            depth_stencil = stencil
            for plane in range(1, samples):
                candidate, other = records[plane * pixels + pixel]
                # Strict comparison retains the first sample on a tie.
                if ((depth_mode == RESOLVE_DEPTH_MIN and candidate < depth)
                        or (depth_mode == RESOLVE_DEPTH_MAX and candidate > depth)):
                    depth, depth_stencil = candidate, other
                if stencil_mode == RESOLVE_STENCIL_OR:
                    stencil |= other
                elif stencil_mode == RESOLVE_STENCIL_AND:
                    stencil &= other
            if stencil_mode == RESOLVE_STENCIL_DEPTH_SAMPLE:
                stencil = depth_stencil
            struct.pack_into("<II", resolved, pixel * DEPTH_STENCIL_RECORD_BYTES, depth, stencil)
        self.memory.write(VRAM_BASE + destination, bytes(resolved))
        return True

    def clear_multisample_depth_stencil(self, offset: int, samples: int,
                                       depth: int, stencil: int) -> bool:
        """Initialise explicit sample-major D32/S8 records in VRAM."""
        if (not self._valid_sample_depth_span(offset, samples)
                or type(depth) is not int or not 0 <= depth <= DEPTH_MAX
                or type(stencil) is not int or not 0 <= stencil <= STENCIL_MAX):
            return False
        records = samples * FRAMEBUFFER_WIDTH * FRAMEBUFFER_HEIGHT
        try:
            self.memory.write(VRAM_BASE + offset, struct.pack("<II", depth, stencil) * records)
        except MemoryFault:
            return False
        return True

    def draw_multisample_triangle_z(self, offset: int, depth_offset: int, samples: int,
                                    x0: int, y0: int, z0: int, x1: int, y1: int, z1: int,
                                    x2: int, y2: int, z2: int, color: int) -> bool:
        """Test covered samples against explicit guest-backed D32/S8 planes."""
        if not all(type(v) is int and 0 <= v <= DEPTH_MAX
                   for v in (x0, y0, z0, x1, y1, z1, x2, y2, z2, color)):
            return False
        coords = tuple(v - (1 << 32) if v & (1 << 31) else v
                       for v in (x0, y0, x1, y1, x2, y2))
        vertices = ((coords[0], coords[1], z0, color),
                    (coords[2], coords[3], z1, color),
                    (coords[4], coords[5], z2, color))
        return self._draw_multisample_depth_geometry(offset, depth_offset, samples, vertices)

    def _can_draw_multisample_texture(self, offset, depth_offset, samples, shaded, layer=None):
        return (self._valid_sample_span(offset, samples)
                and self._valid_sample_depth_span(depth_offset, samples)
                and type(shaded) is int and shaded in (0, 1)
                and self._can_sample_texture(
                    layer, check_readable=True,
                    target_spans=((offset, samples * FRAMEBUFFER_BYTES),
                                  (depth_offset, samples * DEPTH_STENCIL_READBACK_BYTES))))

    def draw_multisample_textured_triangle(self, offset: int, depth_offset: int, samples: int,
                                           vertex_offset: int, shaded: int) -> bool:
        """Draw three explicit textured or vertex-tinted records per sample."""
        if not self._can_draw_multisample_texture(offset, depth_offset, samples, shaded):
            return False
        stride = TEXTURED_SHADED_VERTEX_BYTES if shaded else TEXTURED_VERTEX_BYTES
        size = 3 * stride
        if (type(vertex_offset) is not int or vertex_offset % 4
                or not 0 <= vertex_offset <= VRAM_SIZE - size):
            return False
        try:
            raw = self.memory.read(VRAM_BASE + vertex_offset, size)
        except MemoryFault:
            return False
        vertices = self._decode_textured_vertices(raw, shaded=bool(shaded))
        if vertices is None:
            return False
        return self._draw_multisample_depth_geometry(offset, depth_offset, samples,
                                                      vertices, textured=True)

    def draw_multisample_textured_indexed(self, offset: int, depth_offset: int, samples: int,
                                          vertex_offset: int, index_offset: int,
                                          index_count: int, shaded: int) -> bool:
        """Draw a bounded indexed triangle list, strip or fan into sample planes."""
        return self._draw_multisample_textured_indexed(
            offset, depth_offset, samples, vertex_offset, index_offset, index_count, shaded,
            (TOPOLOGY_TRIANGLES, TOPOLOGY_STRIP, TOPOLOGY_FAN))

    def draw_multisample_textured_points_lines(self, offset: int, depth_offset: int,
                                               samples: int, vertex_offset: int,
                                               index_offset: int, index_count: int,
                                               shaded: int) -> bool:
        """Draw indexed textured points and lines at explicit sample positions."""
        return self._draw_multisample_textured_indexed(
            offset, depth_offset, samples, vertex_offset, index_offset, index_count, shaded,
            (TOPOLOGY_POINTS, TOPOLOGY_LINES, TOPOLOGY_LINE_STRIP))

    def _draw_multisample_textured_indexed(self, offset, depth_offset, samples,
                                           vertex_offset, index_offset, index_count,
                                           shaded, topologies):
        if (self.primitive_topology not in topologies
                or type(index_count) is not int or not 1 <= index_count <= MAX_MULTISAMPLE_INDICES
                or type(vertex_offset) is not int or vertex_offset % 4
                or not self._can_draw_multisample_texture(offset, depth_offset, samples, shaded)):
            return False
        stride = TEXTURED_SHADED_VERTEX_BYTES if shaded else TEXTURED_VERTEX_BYTES
        geometry = self._indexed_geometry(vertex_offset, index_offset, index_count, stride)
        if geometry is None:
            return False
        raw_vertices, primitives = geometry
        vertices = self._decode_textured_vertices(raw_vertices, shaded=bool(shaded))
        if vertices is None:
            return False
        # Both inputs have been snapshotted, including if they alias a
        # destination. Resolve indices before changing either sample span.
        batch = [(tuple(vertices[index] for index in primitive), None)
                 for primitive in primitives]
        return self._draw_multisample_depth_batch(offset, depth_offset, samples,
                                                   batch, textured=True)

    def draw_multisample_shaded_indexed(self, offset: int, depth_offset: int, samples: int,
                                        vertex_offset: int, index_offset: int,
                                        index_count: int) -> bool:
        """Draw indexed affine RGBA/depth triangles without sampling a texture."""
        if (self.primitive_topology not in (TOPOLOGY_TRIANGLES, TOPOLOGY_STRIP, TOPOLOGY_FAN)
                or type(index_count) is not int or not 1 <= index_count <= MAX_MULTISAMPLE_INDICES
                or type(vertex_offset) is not int or vertex_offset % 4
                or not self._valid_sample_span(offset, samples)
                or not self._valid_sample_depth_span(depth_offset, samples)):
            return False
        geometry = self._indexed_geometry(vertex_offset, index_offset, index_count, 16)
        if geometry is None:
            return False
        raw_vertices, primitives = geometry
        vertices = list(struct.iter_unpack("<iiII", raw_vertices))
        triangles = [(tuple(vertices[i] for i in primitive), None)
                     for primitive in primitives]
        return self._draw_multisample_depth_batch(offset, depth_offset, samples,
                                                   triangles, textured=False, affine=True)

    def draw_multisample_shaded_points_lines(self, offset: int, depth_offset: int,
                                             samples: int, vertex_offset: int,
                                             index_offset: int, index_count: int) -> bool:
        """Draw indexed affine points or lines into explicit sample planes."""
        if (self.primitive_topology not in (TOPOLOGY_POINTS, TOPOLOGY_LINES, TOPOLOGY_LINE_STRIP)
                or type(index_count) is not int or not 1 <= index_count <= MAX_MULTISAMPLE_INDICES
                or type(vertex_offset) is not int or vertex_offset % 4
                or not self._valid_sample_span(offset, samples)
                or not self._valid_sample_depth_span(depth_offset, samples)):
            return False
        geometry = self._indexed_geometry(vertex_offset, index_offset, index_count, 16)
        if geometry is None:
            return False
        raw_vertices, primitives = geometry
        vertices = list(struct.iter_unpack("<iiII", raw_vertices))
        segments = [(tuple(vertices[i] for i in primitive), None)
                    for primitive in primitives]
        return self._draw_multisample_depth_batch(offset, depth_offset, samples,
                                                   segments, textured=False, affine=True)

    def draw_multisample_shaded_instanced(self, offset: int, depth_offset: int,
                                          samples: int, vertex_offset: int,
                                          index_offset: int, index_count: int,
                                          instance_offset: int, instance_count: int,
                                          *, first_vertex=None, _point_line=False) -> bool:
        """Draw translated affine RGBA/depth primitives into sample planes."""
        topologies = (_POINT_LINE_TOPOLOGIES if _point_line
                      else _TRIANGLE_TOPOLOGIES)
        if (self.primitive_topology not in topologies
                or type(instance_count) is not int or not 1 <= instance_count <= MAX_INSTANCES
                or type(index_count) is not int
                or not 1 <= index_count <= MAX_MULTISAMPLE_INDICES // instance_count
                or type(vertex_offset) is not int or vertex_offset % 4
                or not self._valid_sample_span(offset, samples)
                or not self._valid_sample_depth_span(depth_offset, samples)):
            return False
        instances = self._instance_translations(index_count, instance_offset, instance_count)
        if instances is None:
            return False
        geometry = (self._indexed_geometry(vertex_offset, index_offset, index_count, 16)
                    if first_vertex is None else
                    self._vertex_geometry(vertex_offset, first_vertex, index_count, 16))
        if geometry is None:
            return False
        raw_vertices, primitives = geometry
        vertices = list(struct.iter_unpack("<iiII", raw_vertices))
        if not self._valid_translations(vertices, instances):
            return False
        # The input tables may overlap either attachment. Resolve every
        # translation before the staged batch writes either output.
        triangles = [(tuple((vertices[i][0]+dx, vertices[i][1]+dy, *vertices[i][2:])
                            for i in primitive), None)
                     for dx, dy in instances for primitive in primitives]
        return self._draw_multisample_depth_batch(offset, depth_offset, samples,
                                                   triangles, textured=False, affine=True)

    def draw_multisample_textured_array_instanced(self, offset: int, depth_offset: int,
                                                   samples: int, vertex_offset: int,
                                                   index_offset: int, index_count: int,
                                                   instance_offset: int, instance_count: int,
                                                   shaded: int, *, first_vertex=None,
                                                   _point_line=False) -> bool:
        """Draw translated instances with explicit per-instance texture layers."""
        topologies = (_POINT_LINE_TOPOLOGIES if _point_line
                      else _TRIANGLE_TOPOLOGIES)
        if (self.primitive_topology not in topologies
                or type(instance_count) is not int or not 1 <= instance_count <= MAX_INSTANCES
                or type(index_count) is not int
                or not 1 <= index_count <= MAX_MULTISAMPLE_INDICES // instance_count
                or type(vertex_offset) is not int or vertex_offset % 4
                or type(shaded) is not int or shaded not in (0, 1)):
            return False
        instances = self._instance_translations(index_count, instance_offset, instance_count,
                                                layered=True)
        if instances is None:
            return False
        # The current layer may be unused. Validate every selected mip
        # span, even for an instance with no visible fragments.
        if not all(self._can_draw_multisample_texture(offset, depth_offset, samples, shaded, layer)
                   for layer in {item[2] for item in instances}):
            return False
        stride = TEXTURED_SHADED_VERTEX_BYTES if shaded else TEXTURED_VERTEX_BYTES
        geometry = (self._indexed_geometry(vertex_offset, index_offset, index_count, stride)
                    if first_vertex is None else
                    self._vertex_geometry(vertex_offset, first_vertex, index_count, stride))
        if geometry is None:
            return False
        raw_vertices, primitives = geometry
        vertices = self._decode_textured_vertices(raw_vertices, shaded=bool(shaded))
        translations = [(dx, dy) for dx, dy, _ in instances]
        if vertices is None or not self._valid_translations(vertices, translations):
            return False
        # Snapshot all records and check every translation before staging
        # any outputs. Assembly order is instance-major, then primitive-major.
        triangles = []
        for dx, dy, layer in instances:
            for primitive in primitives:
                triangle = tuple((vertices[i][0]+dx, vertices[i][1]+dy, *vertices[i][2:])
                                 for i in primitive)
                triangles.append((triangle, layer))
        return self._draw_multisample_depth_batch(offset, depth_offset, samples,
                                                   triangles, textured=True)

    def _draw_multisample_depth_geometry(self, offset, depth_offset, samples, vertices, *, textured=False):
        return self._draw_multisample_depth_batch(offset, depth_offset, samples,
                                                   ((vertices, None),), textured=textured)

    def _draw_multisample_depth_batch(self, offset, depth_offset, samples, triangles, *,
                                       textured, affine=False):
        if (not self._valid_sample_span(offset, samples)
                or not self._valid_sample_depth_span(depth_offset, samples)):
            return False
        color_size = samples * FRAMEBUFFER_BYTES
        depth_size = samples * DEPTH_STENCIL_READBACK_BYTES
        if offset < depth_offset + depth_size and depth_offset < offset + color_size:
            return False
        color_address, depth_address = VRAM_BASE + offset, VRAM_BASE + depth_offset
        try:
            old_colors = self.memory.read(color_address, color_size)
            old_depths = self.memory.read(depth_address, depth_size)
            self.memory.check_write(color_address, color_size)
            self.memory.check_write(depth_address, depth_size)
        except MemoryFault:
            return False
        # The stencil DWORD must hold only its low byte, even in uncovered
        # samples. Stage both surfaces before touching either.
        if any(stencil > STENCIL_MAX for _, stencil in struct.iter_unpack("<II", old_depths)):
            return False
        colors, records = bytearray(old_colors), bytearray(old_depths)
        for vertices, layer in triangles:
            self._rasterize_multisample_primitive(samples, vertices, colors, records,
                                                   textured=textured, layer=layer, affine=affine)
        # Both complete write spans are already checked and disjoint. The
        # whole batch shares staged destinations, preserving primitive order.
        if records != old_depths:
            self.memory.write(depth_address, bytes(records))
        if colors != old_colors:
            self.memory.write(color_address, bytes(colors))
        return True

    def _rasterize_multisample_primitive(self, samples, vertices, colors, records, *,
                                         textured, layer, affine):
        if len(vertices) < 3:
            self._rasterize_multisample_line(samples, vertices, colors, records,
                                               textured=textured, layer=layer)
            return
        first, second, third = vertices
        ax, ay, z0 = first[:3]
        bx, by, z1 = second[:3]
        cx, cy, z2 = third[:3]
        coords = (ax, ay, bx, by, cx, cy)
        bias = self._triangle_depth_bias(ax, ay, z0, bx, by, z1, cx, cy, z2)
        back_face = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax) < 0
        if back_face:
            second, third = third, second
        depths = (first[2], second[2], third[2])
        if affine:
            vertex_colors = (first[3], second[3], third[3])
        if textured:
            au, av, aw = first[3:6]
            bu, bv, bw = second[3:6]
            cu, cv, cw = third[3:6]
            tint_colors = (first[6], second[6], third[6]) if len(first) == 7 else None
            chain = self.texture_levels if layer is None else self.texture_layers[layer]
            texture = chain[self.texture_level]
            upper = chain[self.texture_level + 1] if self.texture_lod_fraction else None

        def shade(x, y, w0, w1, w2, area):
            scale = 64 * area
            total = depths[2] * w0 + depths[0] * w1 + depths[1] * w2
            depth = self._fragment_depth(total, scale, bias)
            if textured:
                wa, wb, wc = w1 * bw * cw, w2 * aw * cw, w0 * aw * bw
                denominator = wa + wb + wc
                # Vertex decoding requires strictly positive homogeneous w.
                u = (wa * au + wb * bu + wc * cu + denominator // 2) // denominator
                v = (wa * av + wb * bv + wc * cv + denominator // 2) // denominator
                tint = (self._interpolate_color(tint_colors, (wa, wb, wc), denominator)
                        if tint_colors is not None else None)
                source = self._sample_textured_color(u, v, texture, upper, tint)
            elif affine:
                source = self._interpolate_color(vertex_colors, (w1, w2, w0), scale)
            else:
                source = first[3]
            self._stage_sample_fragment(samples, plane, x, y, depth, source,
                                        colors, records, shaded=textured or affine,
                                        back_face=back_face)

        for plane, sample in enumerate(self._sample_positions[samples]):
            if not self.sample_mask & (1 << plane):
                continue
            self._rasterize(*coords, shade, sample_scale=8, sample=sample)

    def _stage_sample_fragment(self, samples, plane, x, y, depth, source,
                               colors, records, *, shaded, back_face=False):
        if shaded and not self._alpha_passes(source):
            return
        if plane >= self._coverage_count(source, samples):
            return
        index = plane * FRAMEBUFFER_WIDTH * FRAMEBUFFER_HEIGHT + self._depth_index(x, y)
        at = index * DEPTH_STENCIL_RECORD_BYTES
        stored, old = struct.unpack_from("<II", records, at)
        passed, stencil = self._evaluate_fragment(stored, old, depth, back_face=back_face)
        struct.pack_into("<II", records, at,
                         depth if passed and self.depth_write else stored, stencil)
        mask = self._color_bits
        if passed and mask:
            at = index * PIXEL_BYTES
            previous = struct.unpack_from("<I", colors, at)[0]
            result = self._blend_values(source, previous) if shaded else source
            struct.pack_into("<I", colors, at, (result & mask) | (previous & ~mask))

    def _rasterize_multisample_line(self, samples, vertices, colors, records, *,
                                    textured, layer):
        """One nearest minor-axis sample per visible inclusive major pixel.

        Integer vertices describe pixel centres. Each plane independently
        shifts its major-axis position and minor-axis sample grid by the
        selected eighth-pixel offsets. Interpolation clamps to the original
        endpoints; clipping never changes the weights. This is a synthetic
        line rule, not a hardware diamond-exit or wide-line rasterizer.
        """
        first, second = vertices[0], vertices[-1]
        ax, ay, az = first[:3]
        bx, by, bz = second[:3]
        if textured:
            au, av, aw = first[3:6]
            bu, bv, bw = second[3:6]
            tint_colors = (first[6], second[6]) if len(first) == 7 else None
            chain = self.texture_levels if layer is None else self.texture_layers[layer]
            texture = chain[self.texture_level]
            upper = chain[self.texture_level + 1] if self.texture_lod_fraction else None
        else:
            vertex_colors = (first[3], second[3])
        def shade(plane, x, y, t, scale):
            depth = self._fragment_depth(az * (scale-t) + bz * t, scale, self.depth_bias[0])
            if textured:
                wa, wb = (scale-t)*bw, t*aw
                denominator = wa + wb
                u = (wa*au + wb*bu + denominator//2)//denominator
                v = (wa*av + wb*bv + denominator//2)//denominator
                tint = (self._interpolate_color(tint_colors, (wa, wb), denominator)
                        if tint_colors is not None else None)
                color = self._sample_textured_color(u, v, texture, upper, tint)
            else:
                color = self._interpolate_color(vertex_colors, (scale-t, t), scale)
            self._stage_sample_fragment(samples, plane, x, y, depth, color,
                                        colors, records, shaded=True)

        for plane, sample in enumerate(self._sample_positions[samples]):
            if not self.sample_mask & (1 << plane):
                continue
            for x, y, t, length in self._sampled_line_points(ax, ay, bx, by, 8, sample):
                shade(plane, x, y, t, length)

    def _depth_index(self, x: int, y: int) -> int:
        return y * FRAMEBUFFER_WIDTH + x

    def draw_triangle_z(self, x0: int, y0: int, z0: int,
                        x1: int, y1: int, z1: int,
                        x2: int, y2: int, z2: int, color: int) -> None:
        """Draw a solid triangle with interpolated depth and the selected test.

        Depth values are unsigned 32-bit and smaller means nearer. Coverage and
        depth come from the same integer edge functions, so the result is exact
        and winding-independent.
        """
        depths = [z0 & DEPTH_MAX, z1 & DEPTH_MAX, z2 & DEPTH_MAX]
        bias = self._triangle_depth_bias(x0, y0, depths[0], x1, y1, depths[1],
                                         x2, y2, depths[2])
        # The rasteriser swaps two vertices to force a positive area, so the
        # depths have to follow that swap or the interpolation is mirrored.
        back_face = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0) < 0
        if back_face:
            depths[1], depths[2] = depths[2], depths[1]

        def shade(x: int, y: int, w0: int, w1: int, w2: int, area: int) -> None:
            scale = 4 * area
            # w0 weights the vertex opposite edge a->b, which is vertex c.
            total = depths[2] * w0 + depths[0] * w1 + depths[1] * w2
            depth = self._fragment_depth(total, scale, bias)
            index = self._depth_index(x, y)
            if not self._fragment_passes(index, depth, back_face=back_face):
                return
            if self.depth_write:
                self.depth[index] = depth
            self._write_pixel(x, y, color)

        self._rasterize(x0, y0, x1, y1, x2, y2, shade)

    @staticmethod
    def _interpolate_color(colors, weights, scale: int) -> int:
        result = 0
        for shift in (0, 8, 16, 24):
            total = sum(((color >> shift) & 0xFF) * weight
                        for color, weight in zip(colors, weights))
            result |= ((total + scale // 2) // scale) << shift
        return result

    def draw_shaded_triangle(self, x0: int, y0: int, color0: int,
                             x1: int, y1: int, color1: int,
                             x2: int, y2: int, color2: int) -> None:
        """Rasterise a triangle with per-vertex colours (Gouraud shading).

        Each channel is interpolated with the integer barycentric weights and
        rounded once, so the result is exact and independent of the order in
        which the vertices are given.
        """
        # The rasteriser swaps two vertices for clockwise input, so the
        # colours have to follow the same swap.
        if (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0) < 0:
            color1, color2 = color2, color1
        colors = (color0 & 0xFFFFFFFF, color1 & 0xFFFFFFFF, color2 & 0xFFFFFFFF)

        def shade(x: int, y: int, w0: int, w1: int, w2: int, area: int) -> None:
            # Edge functions are evaluated in doubled coordinates, so they are
            # four times the barycentric numerators and sum to 4 * area.
            scale = 4 * area
            # w0 belongs to the edge a->b, so it weights the vertex c.
            self._write_pixel(x, y, self._interpolate_color(colors, (w1, w2, w0), scale))

        self._rasterize(x0, y0, x1, y1, x2, y2, shade)

    def set_texture(self, offset: int, width: int, height: int) -> bool:
        """Bind a tightly packed RGBA8888 texture."""
        return self.set_texture_pitch(offset, width, height, width * PIXEL_BYTES)

    def set_texture_pitch(self, offset: int, width: int, height: int, pitch: int) -> bool:
        """Bind a texture with a byte stride between the starts of its rows."""
        if not (0 < width <= MAX_TEXTURE_SIZE and 0 < height <= MAX_TEXTURE_SIZE):
            return False
        row_bytes = width * PIXEL_BYTES
        if pitch % PIXEL_BYTES or not row_bytes <= pitch <= VRAM_SIZE:
            return False
        size = (height - 1) * pitch + row_bytes
        if not 0 <= offset <= VRAM_SIZE - size:
            return False
        chain = ((offset, width, height, pitch),)
        return self._bind_texture_layers((chain,), TEXTURE_RGBA8)

    @staticmethod
    def _texture_storage(format_id: int, width: int, height: int):
        """Return the encoded row bytes, stored rows and required alignment."""
        edge, size, alignment = _TEXTURE_LAYOUTS[format_id]
        return ((width + edge - 1) // edge * size,
                (height + edge - 1) // edge, alignment)

    def set_texture_format(self, offset: int, width: int, height: int,
                           pitch: int, format_id: int) -> bool:
        """Bind a pitched texture with an explicit byte or block layout."""
        if (not all(type(v) is int for v in (offset, width, height, pitch, format_id))
                or not 0 <= format_id < len(_TEXTURE_LAYOUTS)
                or not (0 < width <= MAX_TEXTURE_SIZE and 0 < height <= MAX_TEXTURE_SIZE)):
            return False
        row_bytes, rows, alignment = self._texture_storage(format_id, width, height)
        if offset % alignment or pitch % alignment or not row_bytes <= pitch <= VRAM_SIZE:
            return False
        size = (rows - 1) * pitch + row_bytes
        if not 0 <= offset <= VRAM_SIZE - size:
            return False
        try:
            self.memory.read(VRAM_BASE + offset, size)
        except MemoryFault:
            return False
        chain = ((offset, width, height, pitch),)
        return self._bind_texture_layers((chain,), format_id)

    @classmethod
    def _texture_mip_chain(cls, offset: int, width: int, height: int, levels: int,
                           format_id: int = TEXTURE_RGBA8):
        """Return the packed layout or None, without touching video memory."""
        if not (all(type(value) is int for value in (offset, width, height, levels))
                and 0 <= offset < VRAM_SIZE and offset % _TEXTURE_LAYOUTS[format_id][2] == 0
                and 0 < width <= MAX_TEXTURE_SIZE and 0 < height <= MAX_TEXTURE_SIZE
                and 1 <= levels <= max(width, height).bit_length()):
            return None
        chain = []
        end = offset
        for _ in range(levels):
            pitch, rows, _ = cls._texture_storage(format_id, width, height)
            chain.append((end, width, height, pitch))
            end += pitch * rows
            width, height = max(1, width // 2), max(1, height // 2)
        return tuple(chain) if end <= VRAM_SIZE else None

    def set_texture_mips(self, offset: int, width: int, height: int, levels: int) -> bool:
        """Bind consecutive tightly packed RGBA8888 mip levels, starting at zero."""
        return self.set_texture_format_mips(offset, width, height, levels, TEXTURE_RGBA8)

    def set_texture_format_mips(self, offset: int, width: int, height: int,
                                levels: int, format_id: int) -> bool:
        """Bind consecutive levels in a single explicit byte layout."""
        return self.set_texture_array(offset, width, height, levels, format_id, 1)

    def set_texture_array(self, offset: int, width: int, height: int,
                          levels: int, format_id: int, layers: int) -> bool:
        """Bind layer-major packed chains with one format and shape."""
        if (type(format_id) is not int or not 0 <= format_id < len(_TEXTURE_LAYOUTS)
                or type(layers) is not int or not 1 <= layers <= MAX_TEXTURE_LAYERS):
            return False
        chain = self._texture_mip_chain(offset, width, height, levels, format_id)
        if chain is None:
            return False
        last, w, h, pitch = chain[-1]
        _, rows, _ = self._texture_storage(format_id, w, h)
        stride = last + rows * pitch - offset
        size = stride * layers
        if size > VRAM_SIZE - offset:
            return False
        # All layers, not just the first/selected one, must fit in the
        # readable window before publishing a new binding.
        try:
            self.memory.read(VRAM_BASE + offset, size)
        except MemoryFault:
            return False
        chains = tuple(tuple((base + layer * stride, w, h, pitch)
                             for base, w, h, pitch in chain)
                       for layer in range(layers))
        return self._bind_texture_layers(chains, format_id)

    def _bind_texture_layers(self, chains, format_id: int) -> bool:
        self.texture_layers = chains
        self.texture_layer = 0
        self.texture_levels = chains[0]
        self.texture_format = format_id
        return self.set_texture_level(0)

    def set_texture_layer(self, layer: int) -> bool:
        """Select one layer, retaining the integer and fractional LOD."""
        if type(layer) is not int or not 0 <= layer < len(self.texture_layers):
            return False
        self.texture_layer = layer
        self.texture_levels = self.texture_layers[layer]
        self.texture = self.texture_levels[self.texture_level]
        return True

    @staticmethod
    def _mip_weights(source_size: int, destination_size: int):
        # Express destination intervals in units of 1/destination_size
        # source texels. This includes every source texel, even on odd edges.
        spans = []
        for pos in range(destination_size):
            start, end = pos * source_size, (pos + 1) * source_size
            first = start // destination_size
            last = (end + destination_size - 1) // destination_size
            spans.append(tuple((index,
                                min(end, (index + 1) * destination_size)
                                - max(start, index * destination_size))
                               for index in range(first, last)))
        return spans

    @classmethod
    def _downsample_mip(cls, source: bytes, width: int, height: int,
                        new_width: int, new_height: int, srgb: bool = False) -> bytes:
        """Exact area-filtered RGBA, optionally in UNORM16 linear light."""
        output = bytearray(new_width * new_height * PIXEL_BYTES)
        xs = cls._mip_weights(width, new_width)
        ys = cls._mip_weights(height, new_height)
        divisor = width * height
        for y, rows in enumerate(ys):
            for x, columns in enumerate(xs):
                totals = [0] * PIXEL_BYTES
                for sy, wy in rows:
                    for sx, wx in columns:
                        start = (sy * width + sx) * PIXEL_BYTES
                        weight = wy * wx
                        for channel in range(PIXEL_BYTES):
                            value = source[start + channel]
                            if srgb and channel < 3:
                                value = _SRGB_LINEAR_WORDS[value]
                            totals[channel] += value * weight
                dest = (y * new_width + x) * PIXEL_BYTES
                channels = [(total + divisor // 2) // divisor for total in totals]
                if srgb:
                    channels[:3] = [_linear_srgb_byte(v, 65535) for v in channels[:3]]
                output[dest:dest + PIXEL_BYTES] = bytes(channels)
        return bytes(output)

    def generate_texture_mips(self, offset: int, width: int, height: int,
                              levels: int) -> bool:
        """Generate raw byte-filtered packed lower levels."""
        return self._generate_texture_mips(offset, width, height, levels, False)

    def generate_texture_mips_srgb(self, offset: int, width: int, height: int,
                                   levels: int) -> bool:
        """Generate packed sRGB lower levels with independently linear alpha."""
        return self._generate_texture_mips(offset, width, height, levels, True)

    def _generate_texture_mips(self, offset: int, width: int, height: int,
                               levels: int, srgb: bool) -> bool:
        """Stage lower levels without altering any binding or draw state."""
        chain = self._texture_mip_chain(offset, width, height, levels)
        if chain is None or len(chain) < 2:
            return False
        first_lower = chain[1][0]
        last, _, rows, pitch = chain[-1]
        end = last + rows * pitch
        if (offset < FRAMEBUFFER_BYTES
                or (offset < self.target_offset + FRAMEBUFFER_BYTES
                    and self.target_offset < end)):
            return False
        # Require the entire eventual binding to be readable. Stage every
        # lower level before one checked write; level zero is never rewritten.
        try:
            snapshot = self.memory.read(VRAM_BASE + offset, end - offset)
            self.memory.check_write(VRAM_BASE + first_lower, end - first_lower)
        except MemoryFault:
            return False
        previous = snapshot[:first_lower - offset]
        output = bytearray()
        for _, new_width, new_height, _ in chain[1:]:
            previous = self._downsample_mip(
                previous, width, height, new_width, new_height, srgb)
            output.extend(previous)
            width, height = new_width, new_height
        self.memory.write(VRAM_BASE + first_lower, bytes(output))
        return True

    def set_texture_level(self, level: int) -> bool:
        """Select an existing mip; sampling coordinates use that level's texels."""
        if type(level) is not int or not 0 <= level < len(self.texture_levels):
            return False
        self.texture_level = level
        self.texture_lod_fraction = 0
        self.texture = self.texture_levels[level]
        return True

    def set_texture_lod(self, lod: int) -> bool:
        """Select a mip pair with an explicit 8-bit fractional weight."""
        if (type(lod) is not int or not self.texture_levels
                or not 0 <= lod <= (len(self.texture_levels) - 1) * 256):
            return False
        level, fraction = divmod(lod, 256)
        self.set_texture_level(level)
        self.texture_lod_fraction = fraction
        return True

    def set_blend(self, mode: int) -> bool:
        """Select a fixed blend equation for textured draws."""
        if (type(mode) is not int
                or mode not in (BLEND_COPY, BLEND_ALPHA, BLEND_ADDITIVE,
                                BLEND_PREMULTIPLIED)):
            return False
        self.blend = mode
        self.blend_equation = None
        self.logic_op = None
        return True

    def set_blend_equation(self, rgb_op: int, rgb_source: int, rgb_dest: int,
                           alpha_op: int, alpha_source: int, alpha_dest: int) -> bool:
        """Set independent RGB and alpha operations/factors for textured draws."""
        ops = (rgb_op, alpha_op)
        factors = (rgb_source, rgb_dest, alpha_source, alpha_dest)
        if (not all(type(op) is int and BLEND_ADD <= op <= BLEND_MAX for op in ops)
                or not all(type(f) is int and BLEND_ZERO <= f <= BLEND_INV_CONSTANT_ALPHA
                           for f in factors)):
            return False
        self.blend_equation = (rgb_op, rgb_source, rgb_dest, alpha_op, alpha_source, alpha_dest)
        self.blend = BLEND_CUSTOM
        self.logic_op = None
        return True

    def set_blend_constant(self, rgba: int) -> bool:
        """Store independent RGBA8 factor bytes for subsequent custom draws."""
        if type(rgba) is not int or not 0 <= rgba <= _PIXEL_MASK:
            return False
        self.blend_constant = rgba
        return True

    def set_color_transfer(self, mode: int) -> bool:
        """Select linear byte or sRGB output for the shared fragment path."""
        if (type(mode) is not int or mode not in (COLOR_TRANSFER_LINEAR, COLOR_TRANSFER_SRGB)
                or (mode == COLOR_TRANSFER_SRGB and self.blend == BLEND_LOGIC)):
            return False
        self.color_transfer = mode
        return True

    def set_logic_op(self, table: int) -> bool:
        """Select a 4-bit truth table over source and destination color bits."""
        if (type(table) is not int or not 0 <= table <= 15
                or self.color_transfer == COLOR_TRANSFER_SRGB):
            return False
        self.logic_op = table
        self.blend_equation = None
        self.blend = BLEND_LOGIC
        return True

    def set_texture_swizzle(self, red: int, green: int, blue: int, alpha: int) -> bool:
        """Select decoded RGBA channels or constant 0/1 for each sampled component."""
        selectors = (red, green, blue, alpha)
        if not all(type(value) is int and SWIZZLE_R <= value <= SWIZZLE_ONE
                   for value in selectors):
            return False
        self.texture_swizzle = selectors
        return True

    def set_filter(self, mode: int) -> bool:
        """Select nearest or bilinear texture filtering."""
        if mode not in (FILTER_NEAREST, FILTER_BILINEAR):
            return False
        self.filter = mode
        return True

    def set_wrap(self, mode: int) -> bool:
        """Legacy command: clamp or repeat on both axes."""
        if mode not in (WRAP_CLAMP, WRAP_REPEAT):
            return False
        return self.set_wrap_axes(mode, mode)

    def set_wrap_axes(self, u_mode: int, v_mode: int) -> bool:
        """Select independent clamp, repeat, mirror or border addressing."""
        modes = (WRAP_CLAMP, WRAP_REPEAT, WRAP_MIRROR, WRAP_BORDER)
        if (type(u_mode) is not int or type(v_mode) is not int
                or u_mode not in modes or v_mode not in modes):
            return False
        self.wrap_u, self.wrap_v = u_mode, v_mode
        return True

    def set_border_color(self, rgba: int) -> bool:
        """Specify the decoded RGBA colour used by out-of-range taps."""
        if type(rgba) is not int or not 0 <= rgba <= _PIXEL_MASK:
            return False
        self.border_color = rgba
        return True

    def set_depth_texture_compare(self, enabled: int, comparison: int,
                                  reference: int, border_depth: int) -> bool:
        """Configure comparison of the reference to each raw D32 tap."""
        if (not all(type(v) is int for v in (enabled, comparison, reference, border_depth))
                or enabled not in (0, 1) or not 0 <= comparison < len(_COMPARISONS)
                or not 0 <= reference <= DEPTH_MAX or not 0 <= border_depth <= DEPTH_MAX):
            return False
        self.depth_texture_compare = (enabled, comparison, reference, border_depth)
        return True

    def _depth_texel(self, depth: int) -> int:
        enabled, comparison, reference, _border = self.depth_texture_compare
        if enabled:
            intensity = 255 if _COMPARISONS[comparison](reference, depth) else 0
        else:
            intensity = (depth * 255 + DEPTH_MAX // 2) // DEPTH_MAX
        # Depth visualization and comparison are grayscale, with opaque
        # alpha; the usual component swizzle may map coverage to alpha.
        return 0xFF000000 | intensity * 0x010101

    @staticmethod
    def _wrap(value: int, size: int, mode: int) -> int | None:
        """Resolve one texel index, including negative mirrored periods."""
        if mode == WRAP_BORDER:
            return value if 0 <= value < size else None
        if mode == WRAP_REPEAT:
            return value % size
        if mode == WRAP_MIRROR:
            period = value % (2 * size)
            return period if period < size else 2 * size - 1 - period
        return 0 if value < 0 else (size - 1 if value >= size else value)

    @staticmethod
    def _bc_color_texel(data: bytes, x: int, y: int, *, force_four: bool = False) -> int:
        """Decode a little-endian RGB565 color block (BC2/3 always use four colors)."""
        c0, c1, selectors = struct.unpack("<HHI", data)

        def rgb565(value):
            r, g, b = value >> 11, (value >> 5) & 63, value & 31
            return ((r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2), 255)

        a, b = rgb565(c0), rgb565(c1)
        index = (selectors >> (2 * (4 * y + x))) & 3
        if index < 2:
            color = (a, b)[index]
        elif force_four or c0 > c1:
            wa = 4 - index
            # Four-color mode: floor interpolation after endpoint expansion.
            color = tuple((wa * left + (3 - wa) * right) // 3
                          for left, right in zip(a, b))
        elif index == 2:
            color = tuple((left + right) // 2 for left, right in zip(a, b))
        else:
            color = (0, 0, 0, 0)
        return int.from_bytes(bytes(color), "little")

    @staticmethod
    def _bc_unorm_channel(data: bytes, pixel: int) -> int:
        """Decode one eight-byte BC3 alpha or BC4/BC5 UNORM component."""
        a0, a1 = data[:2]
        index = (int.from_bytes(data[2:8], "little") >> (3 * pixel)) & 7
        if index < 2:
            return (a0, a1)[index]
        if a0 > a1:
            # The eight-entry palette rounds to the nearest byte.
            w = 8 - index
            return (w * a0 + (7 - w) * a1 + 3) // 7
        if index < 6:
            w = 6 - index
            return (w * a0 + (5 - w) * a1 + 2) // 5
        return (0, 255)[index - 6]

    @staticmethod
    def _bc_snorm_channel(data: bytes, pixel: int) -> int:
        """Decode signed BC endpoints, then project once into linear RGBA8."""
        raw0, raw1 = struct.unpack_from("<bb", data)
        # Compare stored signed values (including the implementation-defined
        # -127/-128 ordering), but map both -128 and -127 to normalized -1.
        a, b = max(-127, raw0), max(-127, raw1)
        index = (int.from_bytes(data[2:8], "little") >> (3 * pixel)) & 7
        if index < 2:
            numerator, denominator = (a, b)[index], 127
        elif raw0 > raw1:
            w = 8 - index
            numerator, denominator = w * a + (7 - w) * b, 7 * 127
        elif index < 6:
            w = 6 - index
            numerator, denominator = w * a + (5 - w) * b, 5 * 127
        else:
            return (0, 255)[index - 6]
        # The byte-domain sampler cannot retain a negative component;
        # clamp after rational interpolation, not before.
        return (max(0, numerator) * 255 + denominator // 2) // denominator

    @classmethod
    def _bc_alpha_texel(cls, data: bytes, x: int, y: int, format_id: int) -> int:
        """Decode straight-alpha BC2/BC3; independent alpha and RGB palettes."""
        pixel = 4 * y + x
        if format_id == TEXTURE_BC2:
            alpha = ((int.from_bytes(data[:8], "little") >> (4 * pixel)) & 15) * 17
        else:
            alpha = cls._bc_unorm_channel(data[:8], pixel)
        rgb = cls._bc_color_texel(data[8:], x, y, force_four=True) & 0xFFFFFF
        return rgb | (alpha << 24)

    @staticmethod
    def _wide_unorm_texel(data: bytes, format_id: int) -> int:
        """Project word channels and packed linear UNORMs to the byte sampler."""
        if format_id == TEXTURE_RGB10A2_UNORM:
            word = int.from_bytes(data, "little")
            # R is the least-significant field; alpha occupies bits 30:31.
            fields = ((word & 1023, 1023), ((word >> 10) & 1023, 1023),
                      ((word >> 20) & 1023, 1023), (word >> 30, 3))
        elif format_id == TEXTURE_B5G6R5_UNORM:
            word = int.from_bytes(data, "little")
            fields = ((word >> 11, 31), ((word >> 5) & 63, 63), (word & 31, 31))
        elif format_id == TEXTURE_B5G5R5A1_UNORM:
            word = int.from_bytes(data, "little")
            fields = (((word >> 10) & 31, 31), ((word >> 5) & 31, 31),
                      (word & 31, 31), (word >> 15, 1))
        elif format_id == TEXTURE_B4G4R4A4_UNORM:
            word = int.from_bytes(data, "little")
            fields = (((word >> 8) & 15, 15), ((word >> 4) & 15, 15),
                      (word & 15, 15), (word >> 12, 15))
        else:
            fields = tuple((value, 65535) for value, in struct.iter_unpack("<H", data))
        # Integer nearest rounding per component, before swizzle and the
        # existing byte-domain filter. Missing RGB are zero, alpha opaque.
        channels = [0, 0, 0, 255]
        for i, (value, maximum) in enumerate(fields):
            channels[i] = (value * 255 + maximum // 2) // maximum
        return int.from_bytes(bytes(channels), "little")

    @staticmethod
    def _float_texel(data: bytes, format_id: int) -> int:
        """Project little-endian IEEE channels into the synthetic RGBA8 domain."""
        width, count = _FLOAT_TEXTURE_WORDS[format_id]
        fraction_bits, exponent_bits, bias = (10, 5, 15) if width == 2 else (23, 8, 127)
        exponent_max = (1 << exponent_bits) - 1
        fraction_mask = (1 << fraction_bits) - 1
        channels = [0, 0, 0, 255]
        for i in range(count):
            word = int.from_bytes(data[i*width:(i+1)*width], "little")
            fraction = word & fraction_mask
            exponent = (word >> fraction_bits) & exponent_max
            if (word >> (width*8-1)) or (exponent == exponent_max and fraction):
                value = 0  # Negative values/zeros and all NaNs map to zero.
            elif exponent >= bias:
                value = 255  # +1, greater finite values and +infinity.
            else:
                significand = fraction | ((1 << fraction_bits) if exponent else 0)
                denominator = 1 << (fraction_bits + bias - max(1, exponent))
                # Exact nearest-byte rounding, ties toward the higher byte.
                value = (255 * significand + denominator // 2) // denominator
            channels[i] = value
        return int.from_bytes(bytes(channels), "little")

    @staticmethod
    def _packed_float_texel(data: bytes, format_id: int) -> int:
        """Decode packed unsigned floats into the existing linear byte domain."""
        word = int.from_bytes(data, "little")

        def project(significand, power):
            # An exact nonnegative significand * 2**power, rounded
            # once to a byte with ties upward and clamped at unity.
            if power >= 0:
                return 255 if significand else 0
            divisor = 1 << -power
            return min(255, (255 * significand + divisor // 2) // divisor)

        if format_id == TEXTURE_R9G9B9E5_SHAREDEXP:
            # All exponent values are finite and there is no implicit bit.
            power = (word >> 27) - 24
            channels = [project((word >> offset) & 511, power)
                        for offset in (0, 9, 18)]
        else:
            channels = []
            for offset, fraction_bits in ((0, 6), (11, 6), (22, 5)):
                exponent = (word >> (offset + fraction_bits)) & 31
                fraction = (word >> offset) & ((1 << fraction_bits) - 1)
                if exponent == 31:
                    value = 0 if fraction else 255  # NaN / positive infinity
                else:
                    significand = fraction + ((1 << fraction_bits) if exponent else 0)
                    value = project(significand, max(1, exponent) - 15 - fraction_bits)
                channels.append(value)
        return int.from_bytes(bytes((*channels, 255)), "little")

    @staticmethod
    def _snorm_texel(data: bytes, format_id: int) -> int:
        """Decode signed channels, then project into linear RGBA8 taps."""
        width, count = _SNORM_TEXTURE_WORDS[format_id]
        maximum = (1 << (width*8-1)) - 1
        channels = [0, 0, 0, 255]
        for i in range(count):
            value = int.from_bytes(data[i*width:(i+1)*width], "little", signed=True)
            # Both negative endpoints denote -1. All nonpositive
            # values project to zero in this unsigned sampler.
            channels[i] = (max(0, value)*255 + maximum//2)//maximum
        return int.from_bytes(bytes(channels), "little")

    def _texel(self, offset: int, pitch: int, u: int | None, v: int | None) -> int:
        if u is None or v is None:
            rgba = (self._depth_texel(self.depth_texture_compare[3])
                    if self.texture_format == TEXTURE_D32S8 else self.border_color)
            return self._swizzle(rgba)
        edge, bpp, _ = _TEXTURE_LAYOUTS[self.texture_format]
        address = VRAM_BASE + offset + (v // edge) * pitch + (u // edge) * bpp
        data = self.memory.read(address, bpp)
        format_id = _SRGB_BASE_FORMATS.get(self.texture_format, self.texture_format)
        if format_id == TEXTURE_BC1:
            rgba = self._bc_color_texel(data, u % edge, v % edge)
        elif format_id in (TEXTURE_BC2, TEXTURE_BC3):
            rgba = self._bc_alpha_texel(data, u % edge, v % edge, format_id)
        elif format_id in (TEXTURE_BC4_UNORM, TEXTURE_BC5_UNORM):
            pixel = 4 * (v % edge) + u % edge
            r = self._bc_unorm_channel(data[:8], pixel)
            g = (self._bc_unorm_channel(data[8:], pixel)
                 if format_id == TEXTURE_BC5_UNORM else 0)
            rgba = 0xFF000000 | r | (g << 8)
        elif format_id in (TEXTURE_BC4_SNORM, TEXTURE_BC5_SNORM):
            pixel = 4 * (v % edge) + u % edge
            r = self._bc_snorm_channel(data[:8], pixel)
            g = (self._bc_snorm_channel(data[8:], pixel)
                 if format_id == TEXTURE_BC5_SNORM else 0)
            rgba = 0xFF000000 | r | (g << 8)
        elif format_id in (TEXTURE_BGRA8, TEXTURE_BGRX8):
            b, g, r, a = data
            if format_id == TEXTURE_BGRX8:
                a = 255  # The X byte is storage padding, not alpha.
            rgba = r | (g << 8) | (b << 16) | (a << 24)
        elif format_id == TEXTURE_A8_UNORM:
            rgba = data[0] << 24  # Missing RGB components are zero.
        elif format_id in (TEXTURE_R8, TEXTURE_RG8):
            rgba = 0xFF000000 | int.from_bytes(data, "little")
        elif format_id in (TEXTURE_R16_UNORM, TEXTURE_RG16_UNORM,
                           TEXTURE_RGBA16_UNORM, TEXTURE_RGB10A2_UNORM,
                           TEXTURE_B5G6R5_UNORM, TEXTURE_B5G5R5A1_UNORM,
                           TEXTURE_B4G4R4A4_UNORM):
            rgba = self._wide_unorm_texel(data, format_id)
        elif format_id in _FLOAT_TEXTURE_WORDS:
            rgba = self._float_texel(data, format_id)
        elif format_id in (TEXTURE_R11G11B10_FLOAT, TEXTURE_R9G9B9E5_SHAREDEXP):
            rgba = self._packed_float_texel(data, format_id)
        elif format_id in _SNORM_TEXTURE_WORDS:
            rgba = self._snorm_texel(data, format_id)
        elif format_id == TEXTURE_D32S8:
            # The full eight-byte record was read, but its stencil DWORD
            # is not sampled. Compare before bilinear or mip filtering.
            rgba = self._depth_texel(int.from_bytes(data[:4], "little"))
        else:
            rgba = int.from_bytes(data, "little")
        if format_id != self.texture_format:
            # Convert only the decoded colour components. Alpha and the
            # synthetic linear border colour never enter the transfer curve.
            rgba = _transfer_rgb(rgba, _SRGB_LINEAR_BYTES)
        # Always read the encoded texel, even if all four selectors are
        # constants. The selection applies to decoded components, not to
        # storage byte order, and it precedes filtering and alpha discard.
        return self._swizzle(rgba)

    def _swizzle(self, rgba: int) -> int:
        if self.texture_swizzle == _SWIZZLE_IDENTITY:
            return rgba
        channels = tuple((rgba >> (8 * i)) & 0xFF for i in range(4)) + (0, 255)
        return sum(channels[selector] << (8 * i)
                   for i, selector in enumerate(self.texture_swizzle))

    @staticmethod
    def _sample_axis(position: int, destination: int, texture: int):
        """Map a destination pixel centre to texel indices and a fraction.

        Coordinates stay in 1/256 texel units so bilinear weights remain
        integer and deterministic; addressing outside the texture is resolved
        by the wrap mode when the texel is fetched.
        """
        coordinate = ((2 * position + 1) * texture * 256) // (2 * destination) - 128
        base = coordinate >> 8
        return base, base + 1, coordinate & 0xFF

    def _custom_blend(self, source: int, destination: int) -> int:
        src_alpha, dst_alpha = (source >> 24) & 255, (destination >> 24) & 255
        constant_alpha = self.blend_constant >> 24
        result = 0
        for shift in range(0, 32, 8):
            src, dst = (source >> shift) & 255, (destination >> shift) & 255
            op, sf, df = self.blend_equation[3:] if shift == 24 else self.blend_equation[:3]
            if op == BLEND_MIN:
                value = min(src, dst)
            elif op == BLEND_MAX:
                value = max(src, dst)
            else:
                constant = (self.blend_constant >> shift) & 255
                factors = (0, 255, src, 255-src, dst, 255-dst,
                           src_alpha, 255-src_alpha, dst_alpha, 255-dst_alpha,
                           constant, 255-constant, constant_alpha, 255-constant_alpha)
                a, b = src * factors[sf], dst * factors[df]
                total = (a + b if op == BLEND_ADD else
                         a - b if op == BLEND_SUBTRACT else b - a)
                # One nearest rounding after combining the signed terms.
                # Negative results saturate to zero, not an unsigned wrap.
                value = min(255, max(0, (total + 127) // 255))
            result |= value << shift
        return result

    def _blend_fragment(self, x: int, y: int, source: int) -> int:
        """Combine a filtered sample that passed the alpha test with the target."""
        if self.blend == BLEND_COPY:
            return self._blend_values(source, 0)
        return self._blend_values(source, self.pixel(x, y))

    def _blend_values(self, source: int, destination: int) -> int:
        """Merge a linear RGBA fragment into its own destination word."""
        if self.color_transfer == COLOR_TRANSFER_SRGB:
            # The existing synthetic blend arithmetic is linear RGBA8,
            # including its single rounding/clamp. Only RGB of the
            # stored destination is decoded; the result is encoded.
            if self.blend == BLEND_COPY:
                return _transfer_rgb(source, _LINEAR_SRGB_BYTES)
            destination = _transfer_rgb(destination, _SRGB_LINEAR_BYTES)
            linear = self._blend_linear_values(source, destination)
            return _transfer_rgb(linear, _LINEAR_SRGB_BYTES)
        return self._blend_linear_values(source, destination)

    def _blend_linear_values(self, source: int, destination: int) -> int:
        """Existing linear byte blend equations or raw logic table."""
        if self.blend == BLEND_COPY:
            return source
        if self.blend == BLEND_LOGIC:
            # One table bit for each (source, destination) input pair.
            # Mask complements to the finite RGBA8 word rather than letting
            # Python's unbounded sign extension enter the pixel.
            terms = (~source & ~destination, ~source & destination,
                     source & ~destination, source & destination)
            result = 0
            for index, term in enumerate(terms):
                if self.logic_op & (1 << index):
                    result |= term
            return result & _PIXEL_MASK
        if self.blend == BLEND_CUSTOM:
            return self._custom_blend(source, destination)
        alpha = (source >> 24) & 0xFF
        dest_alpha = destination >> 24
        if self.blend == BLEND_ALPHA:
            out_alpha = 255                 # legacy straight-alpha mode
        elif self.blend == BLEND_ADDITIVE:
            out_alpha = min(255, alpha + dest_alpha)
        else:
            out_alpha = alpha + (dest_alpha * (255 - alpha) + 127) // 255
        result = out_alpha << 24
        for shift in (0, 8, 16):
            src = (source >> shift) & 0xFF
            dst = (destination >> shift) & 0xFF
            if self.blend == BLEND_ALPHA:
                value = (src * alpha + dst * (255 - alpha) + 127) // 255
            elif self.blend == BLEND_ADDITIVE:
                value = dst + (src * alpha + 127) // 255
            else:
                value = src + (dst * (255 - alpha) + 127) // 255
            result |= min(255, value) << shift
        return result

    def _sample_texture(self, offset: int, width: int, height: int, pitch: int,
                        u0: int, u1: int, fu: int,
                        v0: int, v1: int, fv: int) -> int:
        if self.filter == FILTER_NEAREST:
            u = self._wrap((u0 * 256 + fu + 128) >> 8, width, self.wrap_u)
            v = self._wrap((v0 * 256 + fv + 128) >> 8, height, self.wrap_v)
            return self._texel(offset, pitch, u, v)
        u0, u1 = self._wrap(u0, width, self.wrap_u), self._wrap(u1, width, self.wrap_u)
        v0, v1 = self._wrap(v0, height, self.wrap_v), self._wrap(v1, height, self.wrap_v)
        top_left = self._texel(offset, pitch, u0, v0)
        top_right = self._texel(offset, pitch, u1, v0)
        bottom_left = self._texel(offset, pitch, u0, v1)
        bottom_right = self._texel(offset, pitch, u1, v1)
        weights = ((256 - fu) * (256 - fv), fu * (256 - fv),
                   (256 - fu) * fv, fu * fv)
        samples = (top_left, top_right, bottom_left, bottom_right)
        result = 0
        for index in range(PIXEL_BYTES):
            shift = index * 8
            channel = sum(weight * ((sample >> shift) & 0xFF)
                          for weight, sample in zip(weights, samples)) >> 16
            result |= channel << shift
        return result

    def _mix_mip_samples(self, lower: int, upper: int) -> int:
        """Blend the two filtered RGBA samples, rounding halves up."""
        fraction = self.texture_lod_fraction
        result = 0
        for shift in range(0, 8 * PIXEL_BYTES, 8):
            a, b = (lower >> shift) & 0xFF, (upper >> shift) & 0xFF
            result |= ((a * (256 - fraction) + b * fraction + 128) >> 8) << shift
        return result

    def _can_sample_texture(self, layer=None, *, check_readable=False, target_spans=None) -> bool:
        if (self.texture is None or
                (self.depth_texture_compare[0] and self.texture_format != TEXTURE_D32S8)):
            return False
        if layer is None:
            chain = self.texture_levels
        elif 0 <= layer < len(self.texture_layers):
            chain = self.texture_layers[layer]
        else:
            return False
        levels = (chain[self.texture_level],)
        if self.texture_lod_fraction:
            levels += (chain[self.texture_level + 1],)
        if target_spans is None:
            target_spans = ((self.target_offset, FRAMEBUFFER_BYTES),)
        for offset, width, height, pitch in levels:
            row_bytes, rows, _ = self._texture_storage(self.texture_format, width, height)
            end = offset + (rows - 1) * pitch + row_bytes
            if any(end > start and start + size > offset for start, size in target_spans):
                return False
            if check_readable:
                try:
                    self.memory.read(VRAM_BASE + offset, end - offset)
                except MemoryFault:
                    return False
        return True

    def draw_textured_quad(self, x: int, y: int, width: int, height: int) -> bool:
        """Draw the bound texture with the current filter and blend mode.

        The default alpha test discards samples with zero alpha. Copy mode
        overwrites the destination; the remaining modes combine source
        and destination channels with integer rounding. Draws clip to the
        viewport.
        """
        if not self._can_sample_texture() or width <= 0 or height <= 0:
            return False
        offset, texture_width, texture_height, pitch = self.texture
        upper = (self.texture_levels[self.texture_level + 1]
                 if self.texture_lod_fraction else None)
        clipped = self._clip_rect(x, y, width, height)
        if clipped is None:
            return True
        left, top, clipped_width, clipped_height = clipped
        for dy in range(top, top + clipped_height):
            v0, v1, fv = self._sample_axis(dy - y, height, texture_height)
            if upper is not None:
                upper_v = self._sample_axis(dy - y, height, upper[2])
            for dx in range(left, left + clipped_width):
                u0, u1, fu = self._sample_axis(dx - x, width, texture_width)
                texel = self._sample_texture(offset, texture_width, texture_height, pitch,
                                             u0, u1, fu, v0, v1, fv)
                if upper is not None:
                    upper_u = self._sample_axis(dx - x, width, upper[1])
                    texel = self._mix_mip_samples(
                        texel, self._sample_texture(*upper, *upper_u, *upper_v))
                if not self._alpha_passes(texel):
                    continue
                self._write_pixel(dx, dy, self._blend_fragment(dx, dy, texel))
        return True

    def set_index_format(self, width: int) -> bool:
        """Choose the byte width of little-endian unsigned vertex indices."""
        if type(width) is not int or width not in (2, 4):
            return False
        self.index_width = width
        return True

    def set_base_vertex(self, word: int) -> bool:
        """Decode a signed DWORD offset applied to non-restart indices."""
        if type(word) is not int or not 0 <= word <= 0xFFFFFFFF:
            return False
        self.base_vertex = word - (1 << 32) if word & (1 << 31) else word
        return True

    def set_primitive_topology(self, mode: int, restart: int) -> bool:
        """Choose list or connected topologies; cuts are only for connected streams."""
        if (type(mode) is not int or mode not in (TOPOLOGY_TRIANGLES, TOPOLOGY_STRIP,
                                                 TOPOLOGY_POINTS, TOPOLOGY_LINES,
                                                 TOPOLOGY_LINE_STRIP, TOPOLOGY_FAN)
                or type(restart) is not int or restart not in (0, 1)
                or (mode not in _CONNECTED_TOPOLOGIES and restart)):
            return False
        self.primitive_topology = mode
        self.primitive_restart = bool(restart)
        return True

    def project_vertices(self, source: int, dest: int, count: int, stride: int,
                         x_word: int, y_word: int, width: int, height: int) -> bool:
        """Convert authored fixed-point X/Y to the existing screen-space records.

        The caller supplies an explicit integer viewport, independent of
        raster clipping state. Textured records already carry unsigned
        positive W in 1/256 units; the other layouts imply W = 256.
        X/Y use the same fixed-point units. All other fields, including
        pre-normalized D32 and W, remain bit-for-bit unchanged.
        """
        if (not all(type(v) is int for v in
                    (source, dest, count, stride, x_word, y_word, width, height))
                or stride not in (8, 16, TEXTURED_VERTEX_BYTES, TEXTURED_SHADED_VERTEX_BYTES)
                or not 1 <= count <= MAX_VERTICES
                or not all(0 <= v <= DEPTH_MAX for v in (x_word, y_word))
                or not all(1 <= v <= 0x7FFFFFFF for v in (width, height))):
            return False
        x = x_word - (1 << 32) if x_word & (1 << 31) else x_word
        y = y_word - (1 << 32) if y_word & (1 << 31) else y_word
        if x + width > 0x7FFFFFFF or y + height > 0x7FFFFFFF:
            return False
        size = count * stride
        if not all(offset % 4 == 0 and FRAMEBUFFER_BYTES <= offset <= VRAM_SIZE - size
                   for offset in (source, dest)):
            return False
        try:
            # Snapshot before calculation, including overlapping buffers.
            records = bytearray(self.memory.read(VRAM_BASE + source, size))
            self.memory.check_write(VRAM_BASE + dest, size)
            for at in range(0, size, stride):
                px, py = struct.unpack_from("<ii", records, at)
                w = struct.unpack_from("<I", records, at + 20)[0] if stride >= 24 else 256
                if not w:
                    return False
                # One exact rational division per axis. Round half toward
                # +infinity, including positions outside the viewport.
                sx = x + ((w + px) * width + w) // (2 * w)
                sy = y + ((w - py) * height + w) // (2 * w)
                if not all(-0x80000000 <= v <= 0x7FFFFFFF for v in (sx, sy)):
                    return False
                struct.pack_into("<ii", records, at, sx, sy)
            self.memory.write(VRAM_BASE + dest, records)
        except MemoryFault:
            return False
        return True

    def clip_project_triangles(self, source: int, dest: int, count: int, capacity: int,
                               count_offset: int, x_word: int, y_word: int,
                               width: int, height: int) -> bool:
        """Clip a bounded authored XY/W solid triangle list before projection.

        Source records are packed signed X/Y and unsigned positive W (12 bytes).
        Destination records are the existing 8-byte integer screen XY layout;
        a separate DWORD receives the emitted vertex count. All inputs are
        snapshotted and all writes checked before publishing either stream.
        """
        return self._clip_project_primitives(source, dest, count, capacity, count_offset,
                                            x_word, y_word, width, height, color=None)

    def clip_project_depth_triangles(self, source: int, dest: int, count: int, capacity: int,
                                     count_offset: int, x_word: int, y_word: int,
                                     width: int, height: int, color: int) -> bool:
        """Clip signed XYZ/positive-W records and emit XY/D32/constant RGBA."""
        if type(color) is not int or not 0 <= color <= DEPTH_MAX:
            return False
        return self._clip_project_primitives(source, dest, count, capacity, count_offset,
                                            x_word, y_word, width, height, color=color)

    def clip_project_color_triangles(self, source: int, dest: int, count: int, capacity: int,
                                     count_offset: int, x_word: int, y_word: int,
                                     width: int, height: int) -> bool:
        """Clip XYZ/positive-W/RGBA and emit XY/D32/screen-affine RGBA."""
        return self._clip_project_primitives(source, dest, count, capacity, count_offset,
                                            x_word, y_word, width, height, color=None,
                                            varying=True)

    def clip_project_texture_triangles(self, source: int, dest: int, count: int, capacity: int,
                                       count_offset: int, x_word: int, y_word: int,
                                       width: int, height: int) -> bool:
        """Clip XYZ/positive-W/UV to integer XY/D32/UV and relative W."""
        return self._clip_project_primitives(source, dest, count, capacity, count_offset,
                                            x_word, y_word, width, height, color=None,
                                            texture=True)

    def clip_project_tinted_triangles(self, source: int, dest: int, count: int, capacity: int,
                                      count_offset: int, x_word: int, y_word: int,
                                      width: int, height: int) -> bool:
        """Clip XYZ/W/UV/RGBA and emit perspective-textured tinted records."""
        return self._clip_project_primitives(source, dest, count, capacity, count_offset,
                                            x_word, y_word, width, height, color=None,
                                            texture=True, tint=True)

    def clip_project_guarded_triangles(self, source: int, dest: int, count: int, capacity: int,
                                       count_offset: int, x_word: int, y_word: int,
                                       width: int, height: int, minimum_w: int,
                                       color: int) -> bool:
        """Clip signed XYZ/W through a positive guard, then the six planes."""
        if (type(minimum_w) is not int or not 1 <= minimum_w <= 0x7FFFFFFF
                or type(color) is not int or not 0 <= color <= DEPTH_MAX):
            return False
        return self._clip_project_primitives(source, dest, count, capacity, count_offset,
                                            x_word, y_word, width, height, color=color,
                                            minimum_w=minimum_w)

    def clip_project_guarded_texture_triangles(self, source: int, dest: int, count: int,
                                               capacity: int, count_offset: int, x_word: int,
                                               y_word: int, width: int, height: int,
                                               minimum_w: int) -> bool:
        """Clip signed XYZ/W/UV through the guard before perspective projection."""
        if type(minimum_w) is not int or not 1 <= minimum_w <= 0x7FFFFFFF:
            return False
        return self._clip_project_primitives(source, dest, count, capacity, count_offset,
                                            x_word, y_word, width, height, color=None,
                                            texture=True, minimum_w=minimum_w)

    def clip_project_guarded_tinted_triangles(self, source: int, dest: int, count: int,
                                              capacity: int, count_offset: int, x_word: int,
                                              y_word: int, width: int, height: int,
                                              minimum_w: int) -> bool:
        """Clip signed XYZ/W/UV and RGBA through the guard before projection."""
        if type(minimum_w) is not int or not 1 <= minimum_w <= 0x7FFFFFFF:
            return False
        return self._clip_project_primitives(source, dest, count, capacity, count_offset,
                                            x_word, y_word, width, height, color=None,
                                            texture=True, tint=True, minimum_w=minimum_w)

    def clip_project_guarded_lines(self, source: int, dest: int, count: int, capacity: int,
                                   count_offset: int, x_word: int, y_word: int,
                                   width: int, height: int, minimum_w: int,
                                   color: int) -> bool:
        """Clip ordered signed XYZ/W pairs and emit flat XY/D32/RGBA pairs."""
        if (type(minimum_w) is not int or not 1 <= minimum_w <= 0x7FFFFFFF
                or type(color) is not int or not 0 <= color <= DEPTH_MAX):
            return False
        return self._clip_project_primitives(source, dest, count, capacity, count_offset,
                                            x_word, y_word, width, height, color=color,
                                            minimum_w=minimum_w, lines=True)

    def clip_project_guarded_texture_lines(self, source: int, dest: int, count: int,
                                          capacity: int, count_offset: int, x_word: int,
                                          y_word: int, width: int, height: int,
                                          minimum_w: int) -> bool:
        """Clip signed XYZ/W/UV pairs and preserve exact relative W."""
        if type(minimum_w) is not int or not 1 <= minimum_w <= 0x7FFFFFFF:
            return False
        return self._clip_project_primitives(source, dest, count, capacity, count_offset,
                                            x_word, y_word, width, height, color=None,
                                            texture=True, minimum_w=minimum_w, lines=True)

    def clip_project_guarded_tinted_lines(self, source: int, dest: int, count: int,
                                         capacity: int, count_offset: int, x_word: int,
                                         y_word: int, width: int, height: int,
                                         minimum_w: int) -> bool:
        """Clip signed XYZ/W/UV and perspective RGBA pairs."""
        if type(minimum_w) is not int or not 1 <= minimum_w <= 0x7FFFFFFF:
            return False
        return self._clip_project_primitives(source, dest, count, capacity, count_offset,
                                            x_word, y_word, width, height, color=None,
                                            texture=True, tint=True, minimum_w=minimum_w,
                                            lines=True)

    def clip_project_guarded_points(self, source: int, dest: int, count: int, capacity: int,
                                    count_offset: int, x_word: int, y_word: int,
                                    width: int, height: int, minimum_w: int,
                                    color: int) -> bool:
        """Filter signed homogeneous points and emit flat XY/D32/RGBA."""
        if (type(minimum_w) is not int or not 1 <= minimum_w <= 0x7FFFFFFF
                or type(color) is not int or not 0 <= color <= DEPTH_MAX):
            return False
        return self._clip_project_primitives(source, dest, count, capacity, count_offset,
                                            x_word, y_word, width, height, color=color,
                                            minimum_w=minimum_w, point_list=True)

    def clip_project_guarded_texture_points(self, source: int, dest: int, count: int,
                                           capacity: int, count_offset: int, x_word: int,
                                           y_word: int, width: int, height: int,
                                           minimum_w: int) -> bool:
        """Filter textured homogeneous points, preserving UV and original W."""
        if type(minimum_w) is not int or not 1 <= minimum_w <= 0x7FFFFFFF:
            return False
        return self._clip_project_primitives(source, dest, count, capacity, count_offset,
                                            x_word, y_word, width, height, color=None,
                                            texture=True, minimum_w=minimum_w, point_list=True)

    def clip_project_guarded_tinted_points(self, source: int, dest: int, count: int,
                                          capacity: int, count_offset: int, x_word: int,
                                          y_word: int, width: int, height: int,
                                          minimum_w: int) -> bool:
        """Filter textured homogeneous points, retaining optional RGBA tint."""
        if type(minimum_w) is not int or not 1 <= minimum_w <= 0x7FFFFFFF:
            return False
        return self._clip_project_primitives(source, dest, count, capacity, count_offset,
                                            x_word, y_word, width, height, color=None,
                                            texture=True, tint=True, minimum_w=minimum_w,
                                            point_list=True)

    def _clip_project_primitives(self, source, dest, count, capacity, count_offset,
                                x_word, y_word, width, height, *, color, varying=False,
                                texture=False, tint=False, minimum_w=None, lines=False, point_list=False):
        group = 1 if point_list else 2 if lines else 3
        if (not all(type(v) is int for v in
                    (source, dest, count, capacity, count_offset, x_word, y_word, width, height))
                or not all(group <= n <= MAX_VERTICES and n % group == 0 for n in (count, capacity))
                or not all(0 <= v <= DEPTH_MAX for v in (x_word, y_word))
                or not all(1 <= v <= 0x7FFFFFFF for v in (width, height))):
            return False
        x = x_word - (1 << 32) if x_word & (1 << 31) else x_word
        y = y_word - (1 << 32) if y_word & (1 << 31) else y_word
        if x + width > 0x7FFFFFFF or y + height > 0x7FFFFFFF:
            return False
        with_depth = color is not None or varying or texture
        if minimum_w is not None:
            input_layout = "<iiiiiiI" if tint else "<iiiiii" if texture else "<iiii"
        else:
            input_layout = ("<iiiIiiI" if tint else "<iiiIii" if texture else
                            "<iiiII" if varying else "<iiiI" if with_depth else "<iiI")
        output_stride = 28 if tint else 24 if texture else 16 if with_depth else 8
        source_size = count * struct.calcsize(input_layout)
        dest_size = capacity * output_stride
        if not all(offset % 4 == 0 and FRAMEBUFFER_BYTES <= offset <= VRAM_SIZE - size
                   for offset, size in ((source, source_size), (dest, dest_size), (count_offset, 4))):
            return False
        if dest < count_offset + 4 and count_offset < dest + dest_size:
            return False
        try:
            raw = self.memory.read(VRAM_BASE + source, source_size)
            self.memory.check_write(VRAM_BASE + dest, dest_size)
            self.memory.check_write(VRAM_BASE + count_offset, 4)
            vertices = tuple(struct.iter_unpack(input_layout, raw))
            if minimum_w is None and any(p[3 if with_depth else 2] == 0 for p in vertices):
                return False
            output = bytearray()
            project = (screen_tinted_triangle_list if tint else
                       screen_texture_triangle_list if texture else
                       screen_color_triangle_list if varying else
                       screen_depth_triangle_list if with_depth else screen_triangle_list)
            for at in range(0, count, group):
                if point_list:
                    points = screen_guarded_point(vertices[at], x, y, width, height,
                                                  minimum_w, texture=texture, tint=tint)
                elif lines:
                    if texture:
                        points = screen_guarded_texture_line_list(
                            vertices[at:at+2], x, y, width, height, minimum_w, tint=tint)
                    else:
                        points = screen_guarded_line_list(vertices[at:at+2], x, y, width,
                                                          height, minimum_w)
                elif minimum_w is not None:
                    if texture:
                        points = project(vertices[at:at+3], x, y, width, height,
                                         minimum_w=minimum_w)
                    else:
                        points = screen_guarded_triangle_list(vertices[at:at+3], x, y, width,
                                                              height, minimum_w)
                else:
                    points = project(vertices[at:at+3], x, y, width, height)
                if points is None or len(output) + len(points) * output_stride > dest_size:
                    return False
                for point in points:
                    if tint:
                        output.extend(struct.pack("<iiIiiII", *point))
                    elif texture:
                        output.extend(struct.pack("<iiIiiI", *point))
                    elif varying:
                        output.extend(struct.pack("<iiII", *point))
                    elif with_depth:
                        output.extend(struct.pack("<iiII", *point, color))
                    else:
                        output.extend(struct.pack("<ii", *point))
            if output:
                self.memory.write(VRAM_BASE + dest, output)
            self.memory.write(VRAM_BASE + count_offset, struct.pack("<I", len(output) // output_stride))
        except MemoryFault:
            return False
        return True

    def _indexed_geometry(self, vertex_offset: int, index_offset: int,
                          index_count: int, stride: int):
        """Snapshot and validate the entire batch before returning primitives."""
        if (not all(type(v) is int for v in (vertex_offset, index_offset, index_count))
                or not 1 <= index_count <= MAX_INDICES
                or (self.primitive_topology == TOPOLOGY_TRIANGLES and index_count % 3)
                or (self.primitive_topology == TOPOLOGY_LINES and index_count % 2)
                or not 0 <= vertex_offset < VRAM_SIZE
                or not 0 <= index_offset <= VRAM_SIZE - index_count * self.index_width):
            return None
        width = self.index_width
        try:
            raw = self.memory.read(VRAM_BASE + index_offset, index_count * width)
        except MemoryFault:
            return None
        indices = [int.from_bytes(raw[at:at + width], "little")
                   for at in range(0, len(raw), width)]
        cut = (1 << (width * 8)) - 1 if self.primitive_restart else None
        # Recognize the raw restart marker before rebasing. Compute the
        # effective index in unbounded arithmetic; never wrap to a DWORD.
        highest = -1
        for position, index in enumerate(indices):
            if index == cut:
                continue
            effective = index + self.base_vertex
            if not 0 <= effective < MAX_VERTICES:
                return None
            indices[position] = effective
            highest = max(highest, effective)
        size = (highest + 1) * stride
        if vertex_offset + size > VRAM_SIZE:
            return None
        try:
            vertices = self.memory.read(VRAM_BASE + vertex_offset, size) if size else b""
        except MemoryFault:
            return None

        return vertices, self._assemble_primitives(indices, cut)

    def _vertex_geometry(self, vertex_offset: int, first: int, count: int, stride: int):
        """Snapshot only the selected consecutive vertex records, without indices."""
        if (not all(type(v) is int for v in (vertex_offset, first, count))
                or not 1 <= count <= MAX_VERTICES
                or not 0 <= first <= MAX_VERTICES - count
                or (self.primitive_topology == TOPOLOGY_TRIANGLES and count % 3)
                or (self.primitive_topology == TOPOLOGY_LINES and count % 2)
                or not 0 <= vertex_offset <= VRAM_SIZE - (first + count) * stride):
            return None
        try:
            vertices = self.memory.read(VRAM_BASE + vertex_offset + first * stride,
                                        count * stride)
        except MemoryFault:
            return None
        # The selected range starts a fresh primitive sequence. Restart cuts
        # apply only to index streams, not to consecutive vertex numbers.
        return vertices, self._assemble_primitives(range(count), None)

    def _assemble_primitives(self, indices, cut):
        topology = self.primitive_topology
        if topology not in _CONNECTED_TOPOLOGIES:
            arity = {TOPOLOGY_TRIANGLES: 3, TOPOLOGY_POINTS: 1, TOPOLOGY_LINES: 2}[topology]
            primitives = [tuple(indices[at:at + arity])
                          for at in range(0, len(indices), arity)]
        else:
            primitives = []
            count = 0
            first = second = 0
            for index in indices:
                if index == cut:
                    count = 0
                    continue
                if topology == TOPOLOGY_LINE_STRIP:
                    if count:
                        primitives.append((second, index))
                elif count >= 2:
                    if topology == TOPOLOGY_FAN:
                        primitives.append((first, second, index))
                    else:
                        # Alternating strip vertices preserve face
                        # orientation; even a degenerate advances parity.
                        primitives.append((second, first, index) if count & 1
                                          else (first, second, index))
                # Fans retain their anchor until a cut. Other connected
                # topologies keep the two most recent vertices.
                if topology != TOPOLOGY_FAN:
                    first = second
                elif count == 0:
                    first = index
                second = index
                count += 1
        return primitives

    def _instance_translations(self, index_count: int, instance_offset: int,
                               instance_count: int, *, layered=False):
        """Read a complete bounded instance table before any draw."""
        record_size = LAYERED_INSTANCE_BYTES if layered else INSTANCE_BYTES
        if (not all(type(v) is int for v in (index_count, instance_offset, instance_count))
                or not 1 <= instance_count <= MAX_INSTANCES
                or not 1 <= index_count <= MAX_INDICES // instance_count
                or not 0 <= instance_offset <= VRAM_SIZE - instance_count * record_size):
            return None
        try:
            raw = self.memory.read(VRAM_BASE + instance_offset, instance_count * record_size)
        except MemoryFault:
            return None
        return list(struct.iter_unpack("<iiI" if layered else "<ii", raw))

    @staticmethod
    def _valid_translations(vertices, translations) -> bool:
        # Validate the entire loaded vertex prefix against every translation
        # before rasterization. Extremes suffice for a uniform translation.
        if not vertices:
            return True
        min_x = min(v[0] for v in vertices)
        max_x = max(v[0] for v in vertices)
        min_y = min(v[1] for v in vertices)
        max_y = max(v[1] for v in vertices)
        return all(-0x80000000 <= min_x + dx <= max_x + dx <= 0x7FFFFFFF
                   and -0x80000000 <= min_y + dy <= max_y + dy <= 0x7FFFFFFF
                   for dx, dy in translations)

    @staticmethod
    def _translated_vertices(vertices, dx: int, dy: int):
        return [(v[0] + dx, v[1] + dy, *v[2:]) for v in vertices]

    def _rasterize_line(self, x0: int, y0: int, x1: int, y1: int, shade) -> None:
        """Walk only visible major-axis samples of an inclusive integer line.

        Each integer major-axis coordinate chooses the nearest minor-axis
        coordinate (ties toward positive infinity). Weights refer to the
        original segment, not a shortened segment after clipping.
        """
        left, top, right, bottom = self._clip_bounds()
        horizontal = abs(x1 - x0) >= abs(y1 - y0)
        start, end = (x0, x1) if horizontal else (y0, y1)
        minor0, minor1 = (y0, y1) if horizontal else (x0, x1)
        low, high = (left, right) if horizontal else (top, bottom)
        other_low, other_high = (top, bottom) if horizontal else (left, right)
        length = abs(end - start)
        # A coincident pair emits its first vertex, once.
        if length == 0:
            if left <= x0 < right and top <= y0 < bottom:
                shade(x0, y0, 0, 1)
            return
        # The iteration is bounded by the framebuffer's major dimension
        # even at opposite signed-DWORD endpoints.
        for pos in range(max(low, min(start, end)), min(high - 1, max(start, end)) + 1):
            t = abs(pos - start)
            minor = (minor0 * (length - t) + minor1 * t + length // 2) // length
            if other_low <= minor < other_high:
                x, y = (pos, minor) if horizontal else (minor, pos)
                shade(x, y, t, length)

    def draw_indexed(self, vertex_offset: int, index_offset: int,
                     index_count: int, color: int) -> bool:
        """Draw indexed solid primitives with the current geometry state."""
        geometry = self._indexed_geometry(vertex_offset, index_offset, index_count, 8)
        if geometry is None:
            return False
        raw_vertices, primitives = geometry
        vertices = list(struct.iter_unpack("<ii", raw_vertices))
        self._draw_solid_geometry(vertices, primitives, color)
        return True

    def draw_vertices(self, vertex_offset: int, first: int, count: int, color: int) -> bool:
        """Draw consecutive solid vertex records in the current topology."""
        geometry = self._vertex_geometry(vertex_offset, first, count, 8)
        if geometry is None:
            return False
        raw_vertices, primitives = geometry
        vertices = list(struct.iter_unpack("<ii", raw_vertices))
        self._draw_solid_geometry(vertices, primitives, color)
        return True

    def draw_indexed_instanced(self, vertex_offset: int, index_offset: int,
                               index_count: int, instance_offset: int,
                               instance_count: int, color: int) -> bool:
        """Repeat a checked solid batch using signed screen-space translations."""
        translations = self._instance_translations(index_count, instance_offset, instance_count)
        if translations is None:
            return False
        geometry = self._indexed_geometry(vertex_offset, index_offset, index_count, 8)
        if geometry is None:
            return False
        raw_vertices, primitives = geometry
        vertices = list(struct.iter_unpack("<ii", raw_vertices))
        if not self._valid_translations(vertices, translations):
            return False
        for dx, dy in translations:
            self._draw_solid_geometry(self._translated_vertices(vertices, dx, dy),
                                      primitives, color)
        return True

    def _draw_indexed_indirect(self, vertex_offset, index_offset, instance_offset,
                               argument_offset, draw, *, layered, budget):
        """Snapshot a five-DWORD record and execute one bounded direct batch."""
        if (not all(type(v) is int and 0 <= v < VRAM_SIZE
                    for v in (vertex_offset, index_offset, instance_offset))
                or type(argument_offset) is not int or argument_offset % 4
                or not 0 <= argument_offset <= VRAM_SIZE - 20):
            return False
        try:
            raw = self.memory.read(VRAM_BASE + argument_offset, 20)
        except MemoryFault:
            return False
        indices, instances, first_index, base, first_instance = struct.unpack("<IIIiI", raw)
        if (indices > budget or instances > MAX_INSTANCES or indices * instances > budget):
            return False
        if not indices or not instances:
            return True  # no geometry, instance data or attachment access
        record_size = LAYERED_INSTANCE_BYTES if layered else INSTANCE_BYTES
        index_offset += first_index * self.index_width
        instance_offset += first_instance * record_size
        # The existing direct path checks complete selected spans,
        # geometry, translations, texture feedback and attachment state.
        # This record overrides the base vertex only for this batch.
        previous = self.base_vertex
        try:
            self.base_vertex = base
            return draw(vertex_offset, index_offset, indices, instance_offset, instances)
        finally:
            self.base_vertex = previous

    def draw_indexed_indirect(self, vertex_offset: int, index_offset: int,
                              instance_offset: int, argument_offset: int,
                              mode: int, color: int) -> bool:
        """Fetch draw arguments from VRAM for any ordinary indexed instance layout."""
        if (type(mode) is not int or not 0 <= mode <= 5
                or type(color) is not int or not 0 <= color <= DEPTH_MAX):
            return False
        draws = (lambda *args: self.draw_indexed_instanced(*args, color),
                 self.draw_indexed_shaded_instanced, self.draw_textured_instanced,
                 self.draw_textured_shaded_instanced, self.draw_textured_array_instanced,
                 self.draw_textured_array_shaded_instanced)
        return self._draw_indexed_indirect(vertex_offset, index_offset, instance_offset,
                                           argument_offset, draws[mode],
                                           layered=mode >= 4, budget=MAX_INDICES)

    def _vertex_indirect_arguments(self, vertex_offset, instance_offset,
                                   argument_offset, budget):
        """Read a complete four-DWORD record before any geometry access."""
        if (not all(type(v) is int and 0 <= v < VRAM_SIZE
                    for v in (vertex_offset, instance_offset))
                or type(argument_offset) is not int or argument_offset % 4
                or not 0 <= argument_offset <= VRAM_SIZE - 16):
            return None
        try:
            raw = self.memory.read(VRAM_BASE + argument_offset, 16)
        except MemoryFault:
            return None
        count, instances, first, first_instance = struct.unpack("<4I", raw)
        if count > min(MAX_VERTICES, budget) or instances > MAX_INSTANCES or count * instances > budget:
            return None
        return count, instances, first, first_instance

    def draw_vertices_indirect(self, vertex_offset: int, instance_offset: int,
                               argument_offset: int, mode: int, color: int) -> bool:
        """Draw one memory-sourced nonindexed, translated instance batch.

        The four-DWORD argument record is independent of index size, base
        vertex and primitive restart. Only the chosen consecutive vertex and
        instance records are consumed, and a zero count suppresses the draw.
        """
        if (type(mode) is not int or not 0 <= mode <= 5
                or type(color) is not int or not 0 <= color <= DEPTH_MAX):
            return False
        args = self._vertex_indirect_arguments(vertex_offset, instance_offset,
                                               argument_offset, MAX_INDICES)
        if args is None:
            return False
        count, instances, first, first_instance = args
        if not count or not instances:
            return True
        record_size = LAYERED_INSTANCE_BYTES if mode >= 4 else INSTANCE_BYTES
        instance_offset += first_instance * record_size
        if mode >= 2:
            return self._draw_textured_instances(vertex_offset, 0, count, instance_offset,
                                                 instances, shaded=mode in (3, 5),
                                                 layered=mode >= 4, first_vertex=first)
        translations = self._instance_translations(count, instance_offset, instances)
        if translations is None:
            return False
        stride = 8 if mode == 0 else 16
        geometry = self._vertex_geometry(vertex_offset, first, count, stride)
        if geometry is None:
            return False
        raw_vertices, primitives = geometry
        vertices = list(struct.iter_unpack("<ii" if mode == 0 else "<iiII", raw_vertices))
        if not self._valid_translations(vertices, translations):
            return False
        for dx, dy in translations:
            selected = self._translated_vertices(vertices, dx, dy)
            if mode == 0:
                self._draw_solid_geometry(selected, primitives, color)
            else:
                self._draw_color_geometry(selected, primitives)
        return True

    def draw_multisample_indexed_indirect(self, offset: int, depth_offset: int, samples: int,
                                          vertex_offset: int, index_offset: int,
                                          instance_offset: int, argument_offset: int,
                                          mode: int) -> bool:
        """Fetch one indirect indexed triangle batch into explicit sample planes."""
        return self._draw_multisample_indexed_indirect(
            offset, depth_offset, samples, vertex_offset, index_offset,
            instance_offset, argument_offset, mode, point_line=False)

    def draw_multisample_point_line_indexed_indirect(self, offset: int, depth_offset: int,
                                                      samples: int, vertex_offset: int,
                                                      index_offset: int, instance_offset: int,
                                                      argument_offset: int, mode: int) -> bool:
        """Fetch one indirect indexed point/line batch into explicit sample planes."""
        return self._draw_multisample_indexed_indirect(
            offset, depth_offset, samples, vertex_offset, index_offset,
            instance_offset, argument_offset, mode, point_line=True)

    def _valid_sample_indirect(self, offset, depth_offset, samples, vertex_offset,
                               mode, *, point_line):
        topologies = _POINT_LINE_TOPOLOGIES if point_line else _TRIANGLE_TOPOLOGIES
        return (type(mode) is int and mode in (1, 4, 5)
                and self.primitive_topology in topologies
                and type(vertex_offset) is int and vertex_offset % 4 == 0
                and self._valid_sample_span(offset, samples)
                and self._valid_sample_depth_span(depth_offset, samples)
                and not (offset < depth_offset + samples * DEPTH_STENCIL_READBACK_BYTES
                         and depth_offset < offset + samples * FRAMEBUFFER_BYTES))

    def _draw_multisample_indexed_indirect(self, offset, depth_offset, samples,
                                           vertex_offset, index_offset, instance_offset,
                                           argument_offset, mode, *, point_line):
        if not self._valid_sample_indirect(offset, depth_offset, samples, vertex_offset,
                                           mode, point_line=point_line):
            return False

        def draw(*args):
            if mode == 1:
                return self.draw_multisample_shaded_instanced(
                    offset, depth_offset, samples, *args, _point_line=point_line)
            return self.draw_multisample_textured_array_instanced(
                offset, depth_offset, samples, *args, int(mode == 5), _point_line=point_line)

        return self._draw_indexed_indirect(vertex_offset, index_offset, instance_offset,
                                           argument_offset, draw, layered=mode >= 4,
                                           budget=MAX_MULTISAMPLE_INDICES)

    def draw_multisample_vertices_indirect(self, offset: int, depth_offset: int,
                                            samples: int, vertex_offset: int,
                                            instance_offset: int, argument_offset: int,
                                            mode: int) -> bool:
        """Draw consecutive indirect triangles into explicit sample planes."""
        return self._draw_multisample_vertices_indirect(
            offset, depth_offset, samples, vertex_offset, instance_offset,
            argument_offset, mode, point_line=False)

    def draw_multisample_point_line_vertices_indirect(self, offset: int, depth_offset: int,
                                                       samples: int, vertex_offset: int,
                                                       instance_offset: int, argument_offset: int,
                                                       mode: int) -> bool:
        """Draw consecutive indirect points or lines into explicit sample planes."""
        return self._draw_multisample_vertices_indirect(
            offset, depth_offset, samples, vertex_offset, instance_offset,
            argument_offset, mode, point_line=True)

    def _draw_multisample_vertices_indirect(self, offset, depth_offset, samples,
                                            vertex_offset, instance_offset, argument_offset,
                                            mode, *, point_line):
        if not self._valid_sample_indirect(offset, depth_offset, samples, vertex_offset,
                                           mode, point_line=point_line):
            return False
        args = self._vertex_indirect_arguments(vertex_offset, instance_offset,
                                               argument_offset, MAX_MULTISAMPLE_INDICES)
        if args is None:
            return False
        count, instances, first, first_instance = args
        if not count or not instances:
            return True
        record_size = LAYERED_INSTANCE_BYTES if mode >= 4 else INSTANCE_BYTES
        instance_offset += first_instance * record_size
        if mode == 1:
            return self.draw_multisample_shaded_instanced(
                offset, depth_offset, samples, vertex_offset, 0, count, instance_offset,
                instances, first_vertex=first, _point_line=point_line)
        return self.draw_multisample_textured_array_instanced(
            offset, depth_offset, samples, vertex_offset, 0, count, instance_offset,
            instances, int(mode == 5), first_vertex=first, _point_line=point_line)

    def _draw_solid_geometry(self, vertices, primitives, color: int) -> None:
        for primitive in primitives:
            if len(primitive) == 3:
                first, second, third = primitive
                self.draw_triangle(*vertices[first], *vertices[second],
                                   *vertices[third], color)
            else:
                first = vertices[primitive[0]]
                second = vertices[primitive[-1]]
                self._rasterize_line(*first, *second,
                                     lambda x, y, t, length: self._write_pixel(x, y, color))

    def draw_indexed_shaded(self, vertex_offset: int, index_offset: int,
                            index_count: int) -> bool:
        """Draw indexed affine RGBA/depth primitives without a texture."""
        geometry = self._indexed_geometry(vertex_offset, index_offset, index_count, 16)
        if geometry is None:
            return False
        raw_vertices, primitives = geometry
        vertices = list(struct.iter_unpack("<iiII", raw_vertices))
        self._draw_color_geometry(vertices, primitives)
        return True

    def draw_shaded_vertices(self, vertex_offset: int, first: int, count: int) -> bool:
        """Draw consecutive affine RGBA/depth primitives."""
        geometry = self._vertex_geometry(vertex_offset, first, count, 16)
        if geometry is None:
            return False
        raw_vertices, primitives = geometry
        vertices = list(struct.iter_unpack("<iiII", raw_vertices))
        self._draw_color_geometry(vertices, primitives)
        return True

    def draw_indexed_shaded_instanced(self, vertex_offset: int, index_offset: int,
                                      index_count: int, instance_offset: int,
                                      instance_count: int) -> bool:
        """Repeat indexed RGBA/depth primitives with checked translations."""
        translations = self._instance_translations(index_count, instance_offset, instance_count)
        if translations is None:
            return False
        geometry = self._indexed_geometry(vertex_offset, index_offset, index_count, 16)
        if geometry is None:
            return False
        raw_vertices, primitives = geometry
        vertices = list(struct.iter_unpack("<iiII", raw_vertices))
        if not self._valid_translations(vertices, translations):
            return False
        for dx, dy in translations:
            self._draw_color_geometry(self._translated_vertices(vertices, dx, dy), primitives)
        return True

    def _draw_color_geometry(self, vertices, primitives) -> None:
        for primitive in primitives:
            if len(primitive) == 3:
                self._draw_color_triangle([vertices[i] for i in primitive])
            else:
                self._draw_color_line(vertices[primitive[0]], vertices[primitive[-1]])

    def _draw_color_triangle(self, vertices) -> None:
        (ax, ay, az, ac), (bx, by, bz, bc), (cx, cy, cz, cc) = vertices
        bias = self._triangle_depth_bias(ax, ay, az, bx, by, bz, cx, cy, cz)
        back_face = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax) < 0
        if back_face:
            bz, cz = cz, bz
            bc, cc = cc, bc
        colors = (ac, bc, cc)

        def shade(x, y, w0, w1, w2, area):
            scale = 4 * area
            depth = self._fragment_depth(az*w1 + bz*w2 + cz*w0, scale, bias)
            color = self._interpolate_color(colors, (w1, w2, w0), scale)
            self._shade_color_fragment(x, y, depth, color, back_face=back_face)

        self._rasterize(ax, ay, bx, by, cx, cy, shade)

    def _draw_color_line(self, first, second) -> None:
        ax, ay, az, ac = first
        bx, by, bz, bc = second

        def shade(x, y, t, length):
            start = length - t
            depth = self._fragment_depth(az*start + bz*t, length, self.depth_bias[0])
            color = self._interpolate_color((ac, bc), (start, t), length)
            self._shade_color_fragment(x, y, depth, color)

        self._rasterize_line(ax, ay, bx, by, shade)

    def _shade_color_fragment(self, x, y, depth, color, *, depth_checked=False, back_face=False):
        """Apply alpha, depth/stencil, blending and the colour write mask."""
        if not self._alpha_passes(color):
            return
        index = self._depth_index(x, y)
        if not depth_checked and not self._fragment_passes(index, depth, back_face=back_face):
            return
        result = self._blend_fragment(x, y, color)
        if self.depth_write:
            self.depth[index] = depth
        self._write_pixel(x, y, result)

    def _shade_textured_fragment(self, x: int, y: int, depth: int,
                                 u: int, v: int, texture, upper, tint=None, *, back_face=False) -> None:
        """Apply the shared texture, depth/stencil, blend and colour state."""
        index = self._depth_index(x, y)
        stencil_enabled = self._stencil_for_face(back_face) is not None
        if not stencil_enabled and not self._fragment_passes(index, depth, back_face=back_face):
            return
        texel = self._sample_textured_color(u, v, texture, upper, tint)
        self._shade_color_fragment(x, y, depth, texel,
                                   depth_checked=not stencil_enabled, back_face=back_face)

    def _sample_textured_color(self, u, v, texture, upper, tint=None):
        """Decode and filter the selected texture, then apply optional tint."""
        offset, width, height, pitch = texture
        u0, v0 = u >> 8, v >> 8
        texel = self._sample_texture(offset, width, height, pitch,
                                     u0, u0 + 1, u & 0xFF,
                                     v0, v0 + 1, v & 0xFF)
        if upper is not None:
            # The guest speaks in the lower level's texel-centre units.
            # Preserve normalized position, including negative repeat
            # coordinates, when rescaling to an odd-sized upper level.
            uu = ((u + 128) * upper[1]) // width - 128
            vv = ((v + 128) * upper[2]) // height - 128
            iu, iv = uu >> 8, vv >> 8
            texel = self._mix_mip_samples(texel, self._sample_texture(
                *upper, iu, iu + 1, uu & 0xFF, iv, iv + 1, vv & 0xFF))
        if tint is not None:
            # Swizzled, filtered texel times the interpolated UNORM8
            # colour, including alpha, with one rounding per channel.
            texel = sum(((((texel >> shift) & 255) * ((tint >> shift) & 255) + 127)
                         // 255) << shift for shift in (0, 8, 16, 24))
        return texel

    def _draw_textured_line(self, first, second) -> None:
        """Draw an indexed point or line using original segment weights."""
        ax, ay, az, au, av, aw = first[:6]
        bx, by, bz, bu, bv, bw = second[:6]
        colors = (first[6], second[6]) if len(first) == 7 else None
        texture = self.texture
        upper = (self.texture_levels[self.texture_level + 1]
                 if self.texture_lod_fraction else None)

        def shade(x, y, t, length):
            start = length - t
            # Slope-scaled bias is defined only for triangle depth planes.
            depth = self._fragment_depth(az * start + bz * t, length, self.depth_bias[0])
            wa, wb = start * bw, t * aw
            denominator = wa + wb
            u = (wa * au + wb * bu + denominator // 2) // denominator
            v = (wa * av + wb * bv + denominator // 2) // denominator
            tint = (self._interpolate_color(colors, (wa, wb), denominator)
                    if colors is not None else None)
            self._shade_textured_fragment(x, y, depth, u, v, texture, upper, tint)

        self._rasterize_line(ax, ay, bx, by, shade)

    def _draw_textured_triangle(self, vertices) -> None:
        """Draw one perspective-correct textured triangle.

        A vertex is ``(x, y, z, u, v, w)`` with ``u`` and ``v`` in 1/256 texel
        units and ``w`` in 1/256 units. Coverage comes from the usual integer
        edge functions; ``u/w``, ``v/w`` and ``1/w`` are interpolated linearly
        and divided per pixel, so the texture stays correct under perspective.
        An optional seventh RGBA8 word uses the same perspective weights.
        Depth is interpolated linearly and tested as in the solid triangle.
        """
        texture = self.texture
        upper = (self.texture_levels[self.texture_level + 1]
                 if self.texture_lod_fraction else None)
        (ax, ay, az, au, av, aw) = vertices[0][:6]
        (bx, by, bz, bu, bv, bw) = vertices[1][:6]
        (cx, cy, cz, cu, cv, cw) = vertices[2][:6]
        colors = tuple(vertex[6] for vertex in vertices) if len(vertices[0]) == 7 else None
        bias = self._triangle_depth_bias(ax, ay, az, bx, by, bz, cx, cy, cz)
        # The rasteriser keeps the edge maths positive by swapping the second
        # and third vertices *after* its culling test, so only the attributes
        # follow that swap here and the coordinates reach it untouched.
        back_face = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax) < 0
        if back_face:
            (bz, bu, bv, bw), (cz, cu, cv, cw) = ((cz, cu, cv, cw),
                                                  (bz, bu, bv, bw))
            if colors is not None:
                colors = (colors[0], colors[2], colors[1])

        def shade(x: int, y: int, w0: int, w1: int, w2: int, area: int) -> None:
            scale = 4 * area
            depth = self._fragment_depth(w0 * cz + w1 * az + w2 * bz, scale, bias)
            # w1 weights the first vertex, w2 the second and w0 the third, so
            # every term is scaled by the other two homogeneous weights.
            wa, wb, wc = w1 * cw * bw, w2 * aw * cw, w0 * aw * bw
            denominator = wa + wb + wc
            if denominator <= 0:
                return
            u = (wa * au + wb * bu + wc * cu + denominator // 2) // denominator
            v = (wa * av + wb * bv + wc * cv + denominator // 2) // denominator
            tint = (self._interpolate_color(colors, (wa, wb, wc), denominator)
                    if colors is not None else None)
            self._shade_textured_fragment(x, y, depth, u, v, texture, upper, tint,
                                          back_face=back_face)

        self._rasterize(ax, ay, bx, by, cx, cy, shade)

    def draw_textured_triangles(self, vertex_offset: int, index_offset: int,
                                index_count: int) -> bool:
        """Draw indexed textured primitives with the current geometry state.

        Vertices are six little-endian 32-bit words (x, y, z, u, v, w);
        nonpositive w and invalid geometry reject the whole batch.
        """
        if not self._can_sample_texture():
            return False
        geometry = self._indexed_geometry(vertex_offset, index_offset, index_count,
                                          TEXTURED_VERTEX_BYTES)
        if geometry is None:
            return False
        raw_vertices, primitives = geometry
        vertices = self._decode_textured_vertices(raw_vertices)
        if vertices is None:
            return False
        self._draw_textured_geometry(vertices, primitives)
        return True

    def draw_textured_shaded(self, vertex_offset: int, index_offset: int,
                             index_count: int) -> bool:
        """Draw indexed textured primitives with an additional RGBA8 attribute."""
        if not self._can_sample_texture():
            return False
        geometry = self._indexed_geometry(vertex_offset, index_offset, index_count,
                                          TEXTURED_SHADED_VERTEX_BYTES)
        if geometry is None:
            return False
        raw_vertices, primitives = geometry
        vertices = self._decode_textured_vertices(raw_vertices, shaded=True)
        if vertices is None:
            return False
        self._draw_textured_geometry(vertices, primitives)
        return True

    def draw_textured_vertices(self, vertex_offset: int, first: int, count: int) -> bool:
        """Draw consecutive textured vertex records in the current topology."""
        return self._draw_textured_range(vertex_offset, first, count, shaded=False)

    def draw_textured_shaded_vertices(self, vertex_offset: int, first: int, count: int) -> bool:
        """Draw consecutive perspective-textured, RGBA-modulated primitives."""
        return self._draw_textured_range(vertex_offset, first, count, shaded=True)

    def _draw_textured_range(self, vertex_offset, first, count, *, shaded):
        if not self._can_sample_texture():
            return False
        stride = TEXTURED_SHADED_VERTEX_BYTES if shaded else TEXTURED_VERTEX_BYTES
        geometry = self._vertex_geometry(vertex_offset, first, count, stride)
        if geometry is None:
            return False
        raw_vertices, primitives = geometry
        vertices = self._decode_textured_vertices(raw_vertices, shaded=shaded)
        if vertices is None:
            return False
        self._draw_textured_geometry(vertices, primitives)
        return True

    def draw_textured_instanced(self, vertex_offset: int, index_offset: int,
                                index_count: int, instance_offset: int,
                                instance_count: int) -> bool:
        """Repeat a checked textured batch with unchanged texture/depth attributes."""
        return self._draw_textured_instances(vertex_offset, index_offset, index_count,
                                             instance_offset, instance_count, shaded=False)

    def draw_textured_shaded_instanced(self, vertex_offset: int, index_offset: int,
                                       index_count: int, instance_offset: int,
                                       instance_count: int) -> bool:
        """Repeat indexed modulated textures with unchanged depth, UV, w and RGBA."""
        return self._draw_textured_instances(vertex_offset, index_offset, index_count,
                                             instance_offset, instance_count, shaded=True)

    def draw_textured_array_instanced(self, vertex_offset: int, index_offset: int,
                                      index_count: int, instance_offset: int,
                                      instance_count: int) -> bool:
        """Repeat indexed geometry with one explicit texture layer per instance."""
        return self._draw_textured_instances(vertex_offset, index_offset, index_count,
                                             instance_offset, instance_count,
                                             shaded=False, layered=True)

    def draw_textured_array_shaded_instanced(self, vertex_offset: int, index_offset: int,
                                             index_count: int, instance_offset: int,
                                             instance_count: int) -> bool:
        """Repeat modulated textured geometry with per-instance layer selection."""
        return self._draw_textured_instances(vertex_offset, index_offset, index_count,
                                             instance_offset, instance_count,
                                             shaded=True, layered=True)

    def _draw_textured_instances(self, vertex_offset, index_offset, index_count,
                                 instance_offset, instance_count, *, shaded, layered=False,
                                 first_vertex=None):
        if not layered and not self._can_sample_texture(check_readable=first_vertex is not None):
            return False
        instances = self._instance_translations(index_count, instance_offset, instance_count,
                                                layered=layered)
        if instances is None:
            return False
        if layered:
            # Validate every used layer and its sampled mip spans before
            # rasterizing, even for an instance that will be clipped.
            if not all(self._can_sample_texture(layer, check_readable=True)
                       for layer in {item[2] for item in instances}):
                return False
            translations = [(dx, dy) for dx, dy, _ in instances]
        else:
            translations = instances
        stride = TEXTURED_SHADED_VERTEX_BYTES if shaded else TEXTURED_VERTEX_BYTES
        geometry = (self._indexed_geometry(vertex_offset, index_offset, index_count, stride)
                    if first_vertex is None else
                    self._vertex_geometry(vertex_offset, first_vertex, index_count, stride))
        if geometry is None:
            return False
        raw_vertices, primitives = geometry
        vertices = self._decode_textured_vertices(raw_vertices, shaded=shaded)
        if vertices is None or not self._valid_translations(vertices, translations):
            return False
        if layered:
            original = self.texture_layer
            try:
                for dx, dy, layer in instances:
                    self.set_texture_layer(layer)
                    self._draw_textured_geometry(self._translated_vertices(vertices, dx, dy), primitives)
            finally:
                self.set_texture_layer(original)
        else:
            for dx, dy in translations:
                self._draw_textured_geometry(self._translated_vertices(vertices, dx, dy), primitives)
        return True

    @staticmethod
    def _decode_textured_vertices(raw_vertices, *, shaded=False):
        vertices = []
        stride = TEXTURED_SHADED_VERTEX_BYTES if shaded else TEXTURED_VERTEX_BYTES
        for at in range(0, len(raw_vertices), stride):
            words = [int.from_bytes(raw_vertices[at + index * 4:at + index * 4 + 4],
                                    "little", signed=index in (0, 1, 3, 4))
                     for index in range(stride // 4)]
            if words[5] <= 0:
                return None
            vertices.append(tuple(words))
        return vertices

    def _draw_textured_geometry(self, vertices, primitives) -> None:
        for primitive in primitives:
            if len(primitive) == 3:
                self._draw_textured_triangle([vertices[index] for index in primitive])
            else:
                self._draw_textured_line(vertices[primitive[0]], vertices[primitive[-1]])

    def _run_program(self, code_offset: int, word_count: int, output_offset: int,
                     output_words: int, execute) -> bool:
        size = word_count * 4
        output_size = output_words * 4
        if (not 1 <= word_count <= MAX_PROGRAM_WORDS
                or code_offset % 4 or not 0 <= code_offset <= VRAM_SIZE - size
                or output_offset % 4 or not 0 <= output_offset <= VRAM_SIZE - output_size
                or (code_offset < output_offset + output_size
                    and output_offset < code_offset + size)):
            return False
        try:
            code = self.memory.read(VRAM_BASE + code_offset, size)
            result = execute(code)
            self.memory.write(VRAM_BASE + output_offset, struct.pack(f"<{output_words}I", *result))
        except (MemoryFault, ScalarProgramError, WaveProgramError):
            return False
        return True

    def run_scalar(self, code_offset: int, word_count: int, output_offset: int) -> bool:
        """Run an isolated scalar program, writing s0 only on completion."""
        return self._run_program(code_offset, word_count, output_offset, 1,
                                 lambda code: (execute_scalar(code),))

    def run_wave32(self, code_offset: int, word_count: int, output_offset: int) -> bool:
        """Run 32 lanes, publishing the final v0 as adjacent little-endian words."""
        return self._run_program(code_offset, word_count, output_offset, WAVE_LANES,
                                 execute_wave32)

    def run_wave32_buffer(self, code_offset: int, word_count: int,
                          output_offset: int, data_offset: int, data_size: int) -> bool:
        """Dispatch a wave with one disjoint, read-only snapshot of VRAM."""
        if (not 4 <= data_size <= MAX_GLOBAL_BYTES
                or data_offset % 4 or data_size % 4
                or not 0 <= data_offset <= VRAM_SIZE - data_size
                or (data_offset < code_offset + word_count * 4
                    and code_offset < data_offset + data_size)
                or (data_offset < output_offset + WAVE_LANES * 4
                    and output_offset < data_offset + data_size)):
            return False
        try:
            data = self.memory.read(VRAM_BASE + data_offset, data_size)
        except MemoryFault:
            return False
        return self._run_program(code_offset, word_count, output_offset, WAVE_LANES,
                                 lambda code: execute_wave32(code, global_data=data))

    def _run_wave32_grid(self, code_offset, word_count, output_offset,
                          x, y, z, *, data_window=None, waves_per_group=None):
        if not all(type(v) is int for v in (code_offset, word_count, output_offset)):
            return False
        try:
            waves = (grid_group_count(x, y, z) if waves_per_group is None else
                     workgroup_wave_count(x, y, z, waves_per_group))
        except WaveProgramError:
            return False
        output_words = waves * WAVE_LANES
        # Do not read the data window until the complete packet and output
        # span are known to be valid. The shared program path rechecks them.
        size = word_count * 4
        output_size = output_words * 4
        if (not 1 <= word_count <= MAX_PROGRAM_WORDS
                or code_offset % 4 or not 0 <= code_offset <= VRAM_SIZE - size
                or output_offset % 4 or not 0 <= output_offset <= VRAM_SIZE - output_size
                or (code_offset < output_offset + output_size
                    and output_offset < code_offset + size)):
            return False
        data = None
        if data_window is not None:
            data_offset, data_size = data_window
            if (not all(type(v) is int for v in data_window)
                    or not 4 <= data_size <= MAX_GLOBAL_BYTES
                    or data_offset % 4 or data_size % 4
                    or not 0 <= data_offset <= VRAM_SIZE - data_size
                    or (data_offset < code_offset + size and code_offset < data_offset + data_size)
                    or (data_offset < output_offset + output_size
                        and output_offset < data_offset + data_size)):
                return False
            try:
                data = self.memory.read(VRAM_BASE + data_offset, data_size)
            except MemoryFault:
                return False
        # The complete result is staged by execute_wave32_grid. A late
        # group fault or budget failure publishes no earlier group.
        def execute(code):
            if waves_per_group is None:
                return execute_wave32_grid(code, x, y, z, global_data=data)
            return execute_wave32_workgroups(code, x, y, z, waves_per_group,
                                             global_data=data)
        return self._run_program(code_offset, word_count, output_offset, output_words,
                                 execute)

    def run_wave32_grid(self, code_offset: int, word_count: int, output_offset: int,
                         x: int, y: int, z: int) -> bool:
        return self._run_wave32_grid(code_offset, word_count, output_offset, x, y, z)

    def run_wave32_grid_buffer(self, code_offset: int, word_count: int, output_offset: int,
                                x: int, y: int, z: int, data_offset: int, data_size: int) -> bool:
        return self._run_wave32_grid(code_offset, word_count, output_offset, x, y, z,
                                     data_window=(data_offset, data_size))

    def run_wave32_workgroups(self, code_offset: int, word_count: int, output_offset: int,
                               x: int, y: int, z: int, waves_per_group: int) -> bool:
        if type(waves_per_group) is not int:
            return False
        return self._run_wave32_grid(code_offset, word_count, output_offset, x, y, z,
                                     waves_per_group=waves_per_group)

    def run_wave32_workgroups_buffer(self, code_offset: int, word_count: int, output_offset: int,
                                      x: int, y: int, z: int, waves_per_group: int,
                                      data_offset: int, data_size: int) -> bool:
        if type(waves_per_group) is not int:
            return False
        return self._run_wave32_grid(code_offset, word_count, output_offset, x, y, z,
                                     waves_per_group=waves_per_group,
                                     data_window=(data_offset, data_size))

    def run_wave32_workgroups_mutable(self, code_offset: int, word_count: int,
                                       x: int, y: int, z: int, waves_per_group: int,
                                       data_offset: int, data_size: int) -> bool:
        try:
            workgroup_wave_count(x, y, z, waves_per_group)
        except WaveProgramError:
            return False
        return self._run_mutable_window(
            code_offset, word_count, data_offset, data_size,
            lambda code, *, global_data: execute_wave32_workgroups_mutable(
                code, x, y, z, waves_per_group, global_data=global_data))

    def _run_grid_indirect(self, code_offset, word_count, argument_offset, *,
                           output_offset=None, data_window=None, mutable=False,
                           waves_per_group=None):
        # Validate fixed packet fields even for an empty dispatch. The
        # argument record is the only memory accessed on that no-op path.
        if (not all(type(v) is int for v in (code_offset, word_count, argument_offset))
                or not 1 <= word_count <= MAX_PROGRAM_WORDS
                or code_offset % 4 or not 0 <= code_offset <= VRAM_SIZE - word_count * 4
                or argument_offset % 4 or not 0 <= argument_offset <= VRAM_SIZE - 12):
            return False
        if (waves_per_group is not None
                and (type(waves_per_group) is not int
                     or not 1 <= waves_per_group <= MAX_GROUP_WAVES)):
            return False
        if not mutable and (type(output_offset) is not int or output_offset % 4
                            or not 0 <= output_offset <= VRAM_SIZE - 4):
            return False
        if data_window is not None:
            data_offset, data_size = data_window
            if (not all(type(v) is int for v in data_window)
                    or not 4 <= data_size <= MAX_GLOBAL_BYTES
                    or data_offset % 4 or data_size % 4
                    or not 0 <= data_offset <= VRAM_SIZE - data_size):
                return False
        try:
            # Snapshot before executing: the output or mutable window
            # may intentionally contain this very record.
            dims = struct.unpack("<III", self.memory.read(VRAM_BASE + argument_offset, 12))
        except MemoryFault:
            return False
        if any(v > MAX_GRID_GROUPS for v in dims):
            return False
        if 0 in dims:
            return True
        if mutable:
            if waves_per_group is not None:
                return self.run_wave32_workgroups_mutable(code_offset, word_count,
                                                         *dims, waves_per_group, *data_window)
            return self.run_wave32_grid_mutable(code_offset, word_count, *dims, *data_window)
        return self._run_wave32_grid(code_offset, word_count, output_offset, *dims,
                                     data_window=data_window, waves_per_group=waves_per_group)

    def run_wave32_grid_indirect(self, code_offset: int, word_count: int,
                                 output_offset: int, argument_offset: int) -> bool:
        return self._run_grid_indirect(code_offset, word_count, argument_offset,
                                      output_offset=output_offset)

    def run_wave32_grid_buffer_indirect(self, code_offset: int, word_count: int,
                                        output_offset: int, argument_offset: int,
                                        data_offset: int, data_size: int) -> bool:
        return self._run_grid_indirect(code_offset, word_count, argument_offset,
                                      output_offset=output_offset,
                                      data_window=(data_offset, data_size))

    def run_wave32_grid_mutable_indirect(self, code_offset: int, word_count: int,
                                         argument_offset: int, data_offset: int, data_size: int) -> bool:
        return self._run_grid_indirect(code_offset, word_count, argument_offset,
                                      data_window=(data_offset, data_size), mutable=True)

    def run_wave32_workgroups_indirect(self, code_offset: int, word_count: int,
                                       output_offset: int, argument_offset: int,
                                       waves_per_group: int) -> bool:
        if type(waves_per_group) is not int:
            return False
        return self._run_grid_indirect(code_offset, word_count, argument_offset,
                                      output_offset=output_offset, waves_per_group=waves_per_group)

    def run_wave32_workgroups_buffer_indirect(self, code_offset: int, word_count: int,
                                              output_offset: int, argument_offset: int,
                                              waves_per_group: int,
                                              data_offset: int, data_size: int) -> bool:
        if type(waves_per_group) is not int:
            return False
        return self._run_grid_indirect(code_offset, word_count, argument_offset,
                                      output_offset=output_offset, waves_per_group=waves_per_group,
                                      data_window=(data_offset, data_size))

    def run_wave32_workgroups_mutable_indirect(self, code_offset: int, word_count: int,
                                               argument_offset: int, waves_per_group: int,
                                               data_offset: int, data_size: int) -> bool:
        if type(waves_per_group) is not int:
            return False
        return self._run_grid_indirect(code_offset, word_count, argument_offset, mutable=True,
                                      waves_per_group=waves_per_group,
                                      data_window=(data_offset, data_size))

    def run_wave32_mutable(self, code_offset: int, word_count: int,
                           data_offset: int, data_size: int) -> bool:
        """Publish only a completed mutable VRAM window, not the final v0."""
        return self._run_mutable_window(code_offset, word_count, data_offset, data_size,
                                         execute_wave32_mutable)

    def run_wave32_grid_mutable(self, code_offset: int, word_count: int,
                                x: int, y: int, z: int, data_offset: int, data_size: int) -> bool:
        """Publish one shared window only after all isolated groups complete."""
        try:
            grid_group_count(x, y, z)
        except WaveProgramError:
            return False
        return self._run_mutable_window(
            code_offset, word_count, data_offset, data_size,
            lambda code, *, global_data: execute_wave32_grid_mutable(
                code, x, y, z, global_data=global_data))

    def _run_mutable_window(self, code_offset, word_count, data_offset, data_size, execute):
        if not all(type(v) is int for v in (code_offset, word_count, data_offset, data_size)):
            return False
        code_size = word_count * 4
        if (not 1 <= word_count <= MAX_PROGRAM_WORDS
                or code_offset % 4 or not 0 <= code_offset <= VRAM_SIZE - code_size
                or not 4 <= data_size <= MAX_GLOBAL_BYTES
                or data_offset % 4 or data_size % 4
                or not 0 <= data_offset <= VRAM_SIZE - data_size
                or (data_offset < code_offset + code_size
                    and code_offset < data_offset + data_size)):
            return False
        try:
            code = self.memory.read(VRAM_BASE + code_offset, code_size)
            data = self.memory.read(VRAM_BASE + data_offset, data_size)
            self.memory.check_write(VRAM_BASE + data_offset, data_size)
            result = execute(code, global_data=data)
            self.memory.write(VRAM_BASE + data_offset, result)
        except (MemoryFault, WaveProgramError):
            return False
        return True

    def pixel(self, x: int, y: int) -> int:
        offset = self._pixel_address(x, y)
        return int.from_bytes(self.memory.read(offset, PIXEL_BYTES), "little")

    def present(self) -> bytes:
        """Return top-down RGBA rows from the display target, regardless of binding."""
        return bytes(self.memory.read(VRAM_BASE, FRAMEBUFFER_BYTES))

    # How many words each command occupies, counting the opcode, the method
    # that runs it and whether its return value is a success flag. The ring
    # buffer uses the same table, so the two submission paths cannot drift.
    COMMAND_TABLE = {
        CMD_NOP: (1, None, False),
        CMD_CLEAR: (2, "clear", False),
        CMD_FILL_RECT: (6, "fill_rect", False),
        CMD_SET_VIEWPORT: (5, "set_viewport", False),
        CMD_DRAW_TRIANGLE: (8, "draw_triangle", False),
        CMD_DRAW_INDEXED: (5, "draw_indexed", True),
        CMD_PROJECT_VERTICES: (9, "project_vertices", True),
        CMD_CLIP_PROJECT_TRIANGLES: (10, "clip_project_triangles", True),
        CMD_CLIP_PROJECT_DEPTH_TRIANGLES: (11, "clip_project_depth_triangles", True),
        CMD_CLIP_PROJECT_COLOR_TRIANGLES: (10, "clip_project_color_triangles", True),
        CMD_CLIP_PROJECT_TEXTURE_TRIANGLES: (10, "clip_project_texture_triangles", True),
        CMD_CLIP_PROJECT_TINTED_TRIANGLES: (10, "clip_project_tinted_triangles", True),
        CMD_CLIP_PROJECT_GUARDED_TRIANGLES: (12, "clip_project_guarded_triangles", True),
        CMD_CLIP_PROJECT_GUARDED_TEXTURE_TRIANGLES: (11, "clip_project_guarded_texture_triangles", True),
        CMD_CLIP_PROJECT_GUARDED_TINTED_TRIANGLES: (11, "clip_project_guarded_tinted_triangles", True),
        CMD_CLIP_PROJECT_GUARDED_LINES: (12, "clip_project_guarded_lines", True),
        CMD_CLIP_PROJECT_GUARDED_TEXTURE_LINES: (11, "clip_project_guarded_texture_lines", True),
        CMD_CLIP_PROJECT_GUARDED_TINTED_LINES: (11, "clip_project_guarded_tinted_lines", True),
        CMD_CLIP_PROJECT_GUARDED_POINTS: (12, "clip_project_guarded_points", True),
        CMD_CLIP_PROJECT_GUARDED_TEXTURE_POINTS: (11, "clip_project_guarded_texture_points", True),
        CMD_CLIP_PROJECT_GUARDED_TINTED_POINTS: (11, "clip_project_guarded_tinted_points", True),
        CMD_SET_TEXTURE: (4, "set_texture", True),
        CMD_DRAW_TEXTURED_QUAD: (5, "draw_textured_quad", True),
        CMD_SET_BLEND: (2, "set_blend", True),
        CMD_SET_FILTER: (2, "set_filter", True),
        CMD_DRAW_SHADED_TRIANGLE: (10, "draw_shaded_triangle", False),
        CMD_SET_SCISSOR: (5, "set_scissor", False),
        CMD_SET_CULL: (2, "set_cull", True),
        CMD_SET_FILL_MODE: (2, "set_fill_mode", True),
        CMD_CLEAR_DEPTH: (2, "clear_depth", False),
        CMD_DRAW_TRIANGLE_Z: (11, "draw_triangle_z", False),
        CMD_DRAW_TEXTURED_TRIANGLES: (4, "draw_textured_triangles", True),
        CMD_SET_WRAP: (2, "set_wrap", True),
        CMD_SET_DEPTH_STATE: (3, "set_depth_state", True),
        CMD_CLEAR_STENCIL: (2, "clear_stencil", True),
        CMD_SET_STENCIL_STATE: (9, "set_stencil_state", True),
        CMD_SET_RENDER_TARGET: (2, "set_render_target", True),
        CMD_SET_COLOR_MASK: (2, "set_color_mask", True),
        CMD_SET_TEXTURE_PITCH: (5, "set_texture_pitch", True),
        CMD_RUN_SCALAR: (4, "run_scalar", True),
        CMD_RUN_WAVE32: (4, "run_wave32", True),
        CMD_RUN_WAVE32_GRID: (7, "run_wave32_grid", True),
        CMD_RUN_WAVE32_GRID_BUFFER: (9, "run_wave32_grid_buffer", True),
        CMD_RUN_WAVE32_GRID_MUTABLE: (8, "run_wave32_grid_mutable", True),
        CMD_RUN_WAVE32_GRID_INDIRECT: (5, "run_wave32_grid_indirect", True),
        CMD_RUN_WAVE32_GRID_BUFFER_INDIRECT: (7, "run_wave32_grid_buffer_indirect", True),
        CMD_RUN_WAVE32_GRID_MUTABLE_INDIRECT: (6, "run_wave32_grid_mutable_indirect", True),
        CMD_RUN_WAVE32_WORKGROUPS: (8, "run_wave32_workgroups", True),
        CMD_RUN_WAVE32_WORKGROUPS_BUFFER: (10, "run_wave32_workgroups_buffer", True),
        CMD_RUN_WAVE32_WORKGROUPS_MUTABLE: (9, "run_wave32_workgroups_mutable", True),
        CMD_RUN_WAVE32_WORKGROUPS_INDIRECT: (6, "run_wave32_workgroups_indirect", True),
        CMD_RUN_WAVE32_WORKGROUPS_BUFFER_INDIRECT: (8, "run_wave32_workgroups_buffer_indirect", True),
        CMD_RUN_WAVE32_WORKGROUPS_MUTABLE_INDIRECT: (7, "run_wave32_workgroups_mutable_indirect", True),
        CMD_RUN_WAVE32_BUFFER: (6, "run_wave32_buffer", True),
        CMD_RUN_WAVE32_MUTABLE: (5, "run_wave32_mutable", True),
        CMD_SET_DEPTH_STENCIL_ATTACHMENT: (2, "set_depth_stencil_attachment", True),
        CMD_SET_TEXTURE_MIPS: (5, "set_texture_mips", True),
        CMD_SET_TEXTURE_LEVEL: (2, "set_texture_level", True),
        CMD_COPY_COLOR_RECT: (8, "copy_color_rect", True),
        CMD_RESOLVE_COLOR_RECT: (9, "resolve_color_rect", True),
        CMD_DRAW_MULTISAMPLE_TRIANGLE: (10, "draw_multisample_triangle", True),
        CMD_CLEAR_MULTISAMPLE_DEPTH_STENCIL: (5, "clear_multisample_depth_stencil", True),
        CMD_DRAW_MULTISAMPLE_TRIANGLE_Z: (14, "draw_multisample_triangle_z", True),
        CMD_DRAW_MULTISAMPLE_TEXTURED_TRIANGLE: (6, "draw_multisample_textured_triangle", True),
        CMD_DRAW_MULTISAMPLE_TEXTURED_INDEXED: (8, "draw_multisample_textured_indexed", True),
        CMD_RESOLVE_DEPTH_STENCIL: (6, "resolve_depth_stencil", True),
        CMD_DRAW_MULTISAMPLE_TEXTURED_ARRAY_INSTANCED: (10, "draw_multisample_textured_array_instanced", True),
        CMD_DRAW_MULTISAMPLE_SHADED_INDEXED: (7, "draw_multisample_shaded_indexed", True),
        CMD_SET_MULTISAMPLE_COVERAGE: (3, "set_multisample_coverage", True),
        CMD_DRAW_MULTISAMPLE_SHADED_INSTANCED: (9, "draw_multisample_shaded_instanced", True),
        CMD_SET_MULTISAMPLE_POSITIONS: (3, "set_multisample_positions", True),
        CMD_DRAW_MULTISAMPLE_SHADED_POINTS_LINES: (7, "draw_multisample_shaded_points_lines", True),
        CMD_DRAW_MULTISAMPLE_TEXTURED_POINTS_LINES: (8, "draw_multisample_textured_points_lines", True),
        CMD_READ_DEPTH_STENCIL: (2, "read_depth_stencil", True),
        CMD_UPLOAD_DEPTH_STENCIL_RECT: (8, "upload_depth_stencil_rect", True),
        CMD_DOWNLOAD_DEPTH_STENCIL_RECT: (7, "download_depth_stencil_rect", True),
        CMD_EXPAND_COLOR_RECT: (10, "expand_color_rect", True),
        CMD_EXPAND_DEPTH_STENCIL_RECT: (10, "expand_depth_stencil_rect", True),
        CMD_GENERATE_TEXTURE_MIPS: (5, "generate_texture_mips", True),
        CMD_GENERATE_TEXTURE_MIPS_SRGB: (5, "generate_texture_mips_srgb", True),
        CMD_SET_TEXTURE_LOD: (2, "set_texture_lod", True),
        CMD_SET_WRAP_AXES: (3, "set_wrap_axes", True),
        CMD_SET_TEXTURE_FORMAT: (6, "set_texture_format", True),
        CMD_SET_TEXTURE_FORMAT_MIPS: (6, "set_texture_format_mips", True),
        CMD_SET_TEXTURE_SWIZZLE: (5, "set_texture_swizzle", True),
        CMD_SET_DEPTH_BIAS: (3, "set_depth_bias", True),
        CMD_SET_DEPTH_BOUNDS: (4, "set_depth_bounds", True),
        CMD_SET_DEPTH_RANGE: (3, "set_depth_range", True),
        CMD_SET_BLEND_CONSTANT: (2, "set_blend_constant", True),
        CMD_SET_COLOR_TRANSFER: (2, "set_color_transfer", True),
        CMD_RESOLVE_COLOR_RECT_SRGB: (9, "resolve_color_rect_srgb", True),
        CMD_SET_BORDER_COLOR: (2, "set_border_color", True),
        CMD_SET_ALPHA_STATE: (3, "set_alpha_state", True),
        CMD_SET_INDEX_FORMAT: (2, "set_index_format", True),
        CMD_SET_PRIMITIVE_TOPOLOGY: (3, "set_primitive_topology", True),
        CMD_SET_BLEND_EQUATION: (7, "set_blend_equation", True),
        CMD_SET_DEPTH_TEXTURE_COMPARE: (5, "set_depth_texture_compare", True),
        CMD_DRAW_INDEXED_INSTANCED: (7, "draw_indexed_instanced", True),
        CMD_DRAW_INDEXED_INDIRECT: (7, "draw_indexed_indirect", True),
        CMD_DRAW_VERTICES_INDIRECT: (6, "draw_vertices_indirect", True),
        CMD_DRAW_MULTISAMPLE_INDEXED_INDIRECT: (9, "draw_multisample_indexed_indirect", True),
        CMD_DRAW_MULTISAMPLE_VERTICES_INDIRECT: (8, "draw_multisample_vertices_indirect", True),
        CMD_DRAW_MULTISAMPLE_POINT_LINE_VERTICES_INDIRECT: (
            8, "draw_multisample_point_line_vertices_indirect", True),
        CMD_DRAW_MULTISAMPLE_POINT_LINE_INDEXED_INDIRECT: (
            9, "draw_multisample_point_line_indexed_indirect", True),
        CMD_DRAW_TEXTURED_INSTANCED: (6, "draw_textured_instanced", True),
        CMD_DRAW_VERTICES: (5, "draw_vertices", True),
        CMD_DRAW_TEXTURED_VERTICES: (4, "draw_textured_vertices", True),
        CMD_DRAW_INDEXED_SHADED: (4, "draw_indexed_shaded", True),
        CMD_SET_BASE_VERTEX: (2, "set_base_vertex", True),
        CMD_DRAW_TEXTURED_SHADED: (4, "draw_textured_shaded", True),
        CMD_SET_STENCIL_FACE: (10, "set_stencil_face", True),
        CMD_SET_LOGIC_OP: (2, "set_logic_op", True),
        CMD_DRAW_SHADED_VERTICES: (4, "draw_shaded_vertices", True),
        CMD_DRAW_TEXTURED_SHADED_VERTICES: (4, "draw_textured_shaded_vertices", True),
        CMD_DRAW_INDEXED_SHADED_INSTANCED: (6, "draw_indexed_shaded_instanced", True),
        CMD_DRAW_TEXTURED_SHADED_INSTANCED: (6, "draw_textured_shaded_instanced", True),
        CMD_SET_TEXTURE_ARRAY: (7, "set_texture_array", True),
        CMD_SET_TEXTURE_LAYER: (2, "set_texture_layer", True),
        CMD_DRAW_TEXTURED_ARRAY_INSTANCED: (6, "draw_textured_array_instanced", True),
        CMD_DRAW_TEXTURED_ARRAY_SHADED_INSTANCED: (6, "draw_textured_array_shaded_instanced", True),
        CMD_FENCE: (2, None, False),
    }

    def _execute(self, commands, position: int, queue: int):
        """Run the command at ``position`` and return the next one.

        None means the command was truncated, unknown, or rejected, which both
        submission paths treat as a failed buffer.
        """
        opcode = commands[position]
        entry = self.COMMAND_TABLE.get(opcode)
        if entry is None:
            return None
        length, method, status = entry
        if position + length > len(commands):
            return None
        arguments = commands[position + 1:position + length]
        if opcode == CMD_FENCE:
            self.fence = arguments[0]
            self.queues[queue]["fence"] = self.fence
            return position + length
        if method is not None:
            result = getattr(self, method)(*arguments)
            if status and not result:
                return None
        return position + length

    def submit(self, address: int, words: int, event_handle: int = 0,
               events=None, queue: int = 0) -> int:
        """Run a command buffer on a queue; return 1 on success, 0 otherwise."""
        if not 0 <= queue < len(self.queues):
            return 0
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
            if commands[position] == CMD_END:
                break
            next_position = self._execute(commands, position, queue)
            if next_position is None:
                return 0
            position = next_position
        self.buffers += 1
        self.queues[queue]["buffers"] += 1
        if events is not None and event_handle:
            events.set(event_handle)
        return 1


MAX_RING_WORDS = 4096
MAX_RINGS = 4


class CommandRing:
    """A ring buffer of command words with a doorbell and two pointers.

    The guest appends command words at the write pointer and rings the
    doorbell; the device consumes whole commands up to the write pointer and
    advances the read pointer. A command that straddles the end of the ring is
    assembled word by word, so a producer may write it in two steps, and a
    command whose words are not all present yet waits for the next doorbell.
    """

    def __init__(self, device: "GpuDevice", address: int, words: int,
                 queue: int = 0) -> None:
        if not 0 < words <= MAX_RING_WORDS:
            raise ValueError("ring size is out of range")
        if not 0 <= queue < len(device.queues):
            raise ValueError("unknown queue")
        self.device = device
        self.address = address
        self.words = words
        self.queue = queue
        self.write_pointer = 0
        self.read_pointer = 0
        self.doorbells = 0
        self.commands = 0

    def _word(self, index: int) -> int:
        raw = self.device.memory.read(self.address + (index % self.words) * 4, 4)
        return int.from_bytes(raw, "little")

    def pending(self) -> int:
        """Words written but not consumed yet."""
        return (self.write_pointer - self.read_pointer) % self.words

    def doorbell(self) -> int:
        """Consume whole commands up to the write pointer; return the count."""
        self.doorbells += 1
        executed = 0
        while self.pending():
            opcode = self._word(self.read_pointer)
            entry = self.device.COMMAND_TABLE.get(opcode)
            if entry is None or opcode == CMD_END:
                break
            length = entry[0]
            if length > self.pending():
                break                       # wait for the rest of the command
            words = [self._word(self.read_pointer + index)
                     for index in range(length)]
            if self.device._execute(words, 0, self.queue) is None:
                break
            self.read_pointer = (self.read_pointer + length) % self.words
            executed += 1
        if executed:
            self.commands += executed
            self.device.buffers += 1
            self.device.queues[self.queue]["buffers"] += 1
        return executed


def ring_services(device: "GpuDevice", rings: list):
    """Return the ``(dll, symbol)`` mapping for the ring submission API."""
    def create_ring(address=0, words=0, *_rest):
        if len(rings) >= MAX_RINGS:
            return 0
        try:
            rings.append(CommandRing(device, address, words))
        except (ValueError, MemoryFault):
            return 0
        return len(rings)

    def set_write_pointer(handle=0, value=0, *_rest):
        if not 1 <= handle <= len(rings):
            return 0
        ring = rings[handle - 1]
        ring.write_pointer = value % ring.words
        return 1

    def get_write_pointer(handle=0, *_rest):
        if not 1 <= handle <= len(rings):
            return 0
        return rings[handle - 1].write_pointer

    def get_read_pointer(handle=0, *_rest):
        if not 1 <= handle <= len(rings):
            return 0
        return rings[handle - 1].read_pointer

    def ring_doorbell(handle=0, *_rest):
        if not 1 <= handle <= len(rings):
            return 0
        return rings[handle - 1].doorbell()

    return {
        ("gpu.dll", "CreateRing"): create_ring,
        ("gpu.dll", "SetWritePointer"): set_write_pointer,
        ("gpu.dll", "GetWritePointer"): get_write_pointer,
        ("gpu.dll", "GetReadPointer"): get_read_pointer,
        ("gpu.dll", "RingDoorbell"): ring_doorbell,
    }

GPU_SYMBOLS = ("SubmitCommands", "GetFenceValue", "CreateQueue",
               "SubmitCommandsToQueue", "GetQueueFence", "CreateRing",
               "SetWritePointer", "GetWritePointer", "GetReadPointer",
               "RingDoorbell")


def gpu_services(device: GpuDevice, events=None):
    """Return the ``(dll, symbol)`` mapping for the synthetic device API."""
    def submit_commands(buffer=0, words=0, event_handle=0, _unused=0, *_rest):
        return device.submit(buffer, words, event_handle, events)

    def create_queue(*_args):
        return device.create_queue()

    def submit_commands_to_queue(queue=0, buffer=0, words=0, event_handle=0, *_rest):
        return device.submit(buffer, words, event_handle, events, queue)

    def get_queue_fence(queue=0, *_args):
        fence = device.queue_fence(queue)
        return 0xFFFFFFFF if fence is None else fence

    def get_fence_value(*_args):
        return device.fence

    return {
        ("gpu.dll", "SubmitCommands"): submit_commands,
        ("gpu.dll", "GetFenceValue"): get_fence_value,
        ("gpu.dll", "CreateQueue"): create_queue,
        ("gpu.dll", "SubmitCommandsToQueue"): submit_commands_to_queue,
        ("gpu.dll", "GetQueueFence"): get_queue_fence,
    }


def gpu_service_placeholders():
    """Return placeholder callbacks so preflight can resolve the imports."""
    return {("gpu.dll", name): (lambda *_args: 0) for name in GPU_SYMBOLS}
