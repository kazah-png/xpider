"""A deterministic synthetic audio endpoint: voices, mixing and capture.

This is **not** a sound card, XAudio2 or WASAPI. It models the parts a device
needs: guest PCM buffers, voices with volume, a mixer that saturates, a render
position driven by the guest clock instead of the host, and a capture buffer
that can be written out as a WAV file for inspection.

Playback time comes from a caller-supplied ``now`` callback returning
microseconds (the runtime passes the guest instruction counter), so the same
program always renders the same samples.
"""

from collections import deque
from itertools import islice
import math
import struct
from typing import NamedTuple

from .memory import MemoryFault

SAMPLE_RATE = 48000
MIN_SOURCE_RATE = 8000
MAX_SOURCE_RATE = 96000
CHANNELS = 2
BYTES_PER_FRAME = CHANNELS * 2
SURROUND_51 = 6
SURROUND_71 = 8
SURROUND_CENTER_GAIN = 46341  # nearest Q16 to 1/sqrt(2)
SURROUND_PAIR_GAIN = 32768    # each back/side channel of a 7.1 pair
SAMPLE_MIN = -0x8000
SAMPLE_MAX = 0x7FFF
MAX_VOICES = 8
MIX_BUS_COUNT = 4
MAX_PENDING_BUFFERS = 4
MAX_BUFFER_FRAMES = SAMPLE_RATE          # fixed cap, one second at 48 kHz
MAX_CAPTURE_FRAMES = 2 * SAMPLE_RATE     # the capture keeps the latest 2 s
VOLUME_UNITY = 0x10000
OUTPUT_MATRIX_LAYOUT = struct.Struct("<4i")
OUTPUT_MATRIX_IDENTITY = (VOLUME_UNITY, 0, 0, VOLUME_UNITY)
MAX_VOLUME_RAMP_FRAMES = 10 * SAMPLE_RATE
MAX_RATE_RAMP_FRAMES = 10 * SAMPLE_RATE
MAX_START_DELAY_FRAMES = 10 * SAMPLE_RATE
MICROSECONDS_PER_SECOND = 1_000_000
RESAMPLE_HOLD = 0
RESAMPLE_LINEAR = 1
RESAMPLE_BOX = 2
VOICE_ACTIVE, VOICE_PAUSED, VOICE_LOOPING, VOICE_DELAYED = (1, 2, 4, 8)
VOICE_STATE_LAYOUT = struct.Struct("<8I2Q")
VOICE_STATE_BYTES = VOICE_STATE_LAYOUT.size
VOICE_GATE_RECORD = struct.Struct("<4I")  # handle, paused, delay, reserved
VOICE_SEEK_RECORD = struct.Struct("<4I")  # handle, position, phase, reserved
VOICE_GROUP_HEADER = struct.Struct("<QII")  # frame, live handle mask, reserved
VOICE_GROUP_STATE_BYTES = VOICE_GROUP_HEADER.size + MAX_VOICES * VOICE_STATE_BYTES
# Output boundary, flags, pending count, fractional source numerator,
# denominator, whole remaining source frames, remaining output frames.
VOICE_HORIZON_LAYOUT = struct.Struct("<Q4I2Q")
HORIZON_SOURCE_UNBOUNDED, HORIZON_OUTPUT_UNBOUNDED = 16, 32
COUNTER_MAX = (1 << 64) - 1
LOOP_INFINITE = 0xFFFFFFFF
MAX_COMPLETIONS = 256
COMPLETION_LAYOUT = struct.Struct("<4Q")
COMPLETION_STATS_LAYOUT = struct.Struct("<IIQ")
CAPTURE_RANGE_LAYOUT = struct.Struct("<QQ")
BUS_CAPTURE_FRAME = struct.Struct("<ii")  # unclipped post-bus stereo samples
QUEUE_HEADER_LAYOUT = struct.Struct("<4I")
QUEUE_BUFFER_LAYOUT = struct.Struct("<QII")
VOICE_QUEUE_BYTES = QUEUE_HEADER_LAYOUT.size + (1 + MAX_PENDING_BUFFERS) * QUEUE_BUFFER_LAYOUT.size
LOOP_ADMISSION_LAYOUT = struct.Struct("<Q4I")  # tag, start, end, repeats, reserved
# Tag, original format (4 DWORDs), play start/end, relative loop
# start/end/repeats and reserved zero.
REGION_ADMISSION_LAYOUT = struct.Struct("<Q10I")
LOOP_PLAN_HEADER = struct.Struct("<II")
LOOP_PLAN_RECORD = struct.Struct("<Q4I")
VOICE_LOOP_PLAN_BYTES = LOOP_PLAN_HEADER.size + (1 + MAX_PENDING_BUFFERS) * LOOP_PLAN_RECORD.size
QUEUED_PLAYBACK_EDIT = struct.Struct("<8I")  # index, region, loop plan, two reserved
PLAY_REGION_HEADER = struct.Struct("<II")
PLAY_REGION_RECORD = struct.Struct("<Q4I")
VOICE_PLAY_REGION_BYTES = PLAY_REGION_HEADER.size + (1 + MAX_PENDING_BUFFERS) * PLAY_REGION_RECORD.size
SOURCE_HEADER_LAYOUT = struct.Struct("<II")
SOURCE_BUFFER_LAYOUT = struct.Struct("<Q6I")
VOICE_SOURCE_BYTES = SOURCE_HEADER_LAYOUT.size + (1 + MAX_PENDING_BUFFERS) * SOURCE_BUFFER_LAYOUT.size
SOURCE_U8, SOURCE_SIGNED, SOURCE_FLOAT = 1, 2, 3
SOURCE_INTERLEAVED, SOURCE_PLANAR = 1, 2
# QWORD output boundary followed by current/target/remaining for each
# envelope. Matrix coefficients are signed; the other values are unsigned.
VOICE_AUTOMATION_LAYOUT = struct.Struct("<Q8I8iI3I")
VOICE_AUTOMATION_PROFILE = struct.Struct("<5I4i3I")  # four targets/durations
DEVICE_AUTOMATION_LAYOUT = struct.Struct("<Q4I")
DEVICE_MATRIX_AUTOMATION_LAYOUT = struct.Struct("<Q3I8iI")  # gain and signed matrix
VOICE_AUX_SEND_LAYOUT = struct.Struct("<4I")  # Q16 gains, zero at primary bus
VOICE_AUX_SEND_STATE_LAYOUT = struct.Struct("<Q6I")  # frame, primary, reserved, gains
VOICE_ROUTING_PROFILE_LAYOUT = struct.Struct("<10I")  # primary, reserved, four targets and durations
VOICE_AUX_SEND_RAMP_LAYOUT = struct.Struct("<8I")  # four targets, four durations
VOICE_AUX_SEND_AUTOMATION_LAYOUT = struct.Struct("<Q14I")  # frame, primary, reserved, currents/targets/remaining
VOICE_ROUTING_GROUP_RECORD = struct.Struct("<11I")  # handle, single-voice routing profile
VOICE_ROUTING_GROUP_SLOT = struct.Struct("<14I")  # primary, reserved, currents/targets/remaining
VOICE_ROUTING_GROUP_BYTES = VOICE_GROUP_HEADER.size + MAX_VOICES * VOICE_ROUTING_GROUP_SLOT.size
MIX_BUS_STATE_LAYOUT = struct.Struct("<Q4I")  # frame, next/target/remaining gain, live voices
MIX_BUS_AUTOMATION_LAYOUT = struct.Struct("<Q3I8i2I")  # gain, signed matrix, live voices
MIX_BUS_PROFILE_RECORD = struct.Struct("<II4iI")  # gain target/duration, matrix target/duration
MIX_BUS_PROFILE_BYTES = MIX_BUS_COUNT * MIX_BUS_PROFILE_RECORD.size
MIX_BUS_PROFILE_STATE_LAYOUT = struct.Struct("<Q" + "3I8i2I" * MIX_BUS_COUNT)


class VoiceState(NamedTuple):
    """Fixed synthetic snapshot; source position has denominator SAMPLE_RATE."""

    flags: int
    pending: int
    buffer_frames: int
    position: int
    phase: int
    source_rate: int
    delay: int
    resampling: int
    consumed_frames: int
    completed_buffers: int


class VoicePlaybackHorizon(NamedTuple):
    """Remaining distance under the currently admitted buffers and controls."""

    frame: int
    flags: int
    pending: int
    source_fraction: int
    denominator: int
    source_frames: int
    output_frames: int


class VoiceQueueState(NamedTuple):
    """Metadata only for the active buffer, its loop, and the pending FIFO."""

    current: tuple[int, int] | None   # tag, source frames
    pending: tuple[tuple[int, int], ...]
    loop: tuple[int, int, int] | None  # inclusive start, exclusive end, future wraps


class SourceFormat(NamedTuple):
    channels: int
    sample_bytes: int
    encoding: int
    layout: int


class SourceBufferInfo(NamedTuple):
    tag: int
    frames: int
    format: SourceFormat


class VoiceSourceFormats(NamedTuple):
    current: SourceBufferInfo | None
    pending: tuple[SourceBufferInfo, ...]


class PlayRegionInfo(NamedTuple):
    tag: int
    original_frames: int
    first: int
    last: int


class VoicePlayRegions(NamedTuple):
    current: PlayRegionInfo | None
    pending: tuple[PlayRegionInfo, ...]


class LoopBufferInfo(NamedTuple):
    tag: int
    frames: int
    loop: tuple[int, int, int] | None


class VoiceLoopPlan(NamedTuple):
    current: LoopBufferInfo | None
    pending: tuple[LoopBufferInfo, ...]


class AutomationRamp(NamedTuple):
    """Values for the next output frame, target and remaining output frames."""

    current: tuple[int, ...]
    target: tuple[int, ...]
    remaining: int

    def words(self) -> tuple[int, ...]:
        return (*self.current, *self.target, self.remaining)


class VoiceAutomationState(NamedTuple):
    frame: int
    master: AutomationRamp
    channels: AutomationRamp
    matrix: AutomationRamp
    rate: AutomationRamp


class DeviceAutomationState(NamedTuple):
    frame: int
    gain: AutomationRamp


class DeviceMatrixAutomationState(NamedTuple):
    frame: int
    gain: AutomationRamp
    matrix: AutomationRamp


class VoiceAuxSendState(NamedTuple):
    frame: int
    primary: int
    gains: tuple[int, int, int, int]


class VoiceAuxSendAutomationState(NamedTuple):
    frame: int
    primary: int
    current: tuple[int, ...]
    target: tuple[int, ...]
    remaining: tuple[int, ...]


class MixBusState(NamedTuple):
    frame: int
    gain: AutomationRamp
    voices: int


class MixBusAutomationState(NamedTuple):
    frame: int
    gain: AutomationRamp
    matrix: AutomationRamp
    voices: int


def _retarget_envelope(current, target, frames):
    # Keep the original reached endpoints, so partitioning elapsed
    # time never feeds rounding error back into the interpolation.
    if frames == 0 or current == target:
        return target, None
    return current, (current, target, frames, 0)


def _automation_ramp(current, ramp) -> AutomationRamp:
    """Describe the live envelope; an inactive envelope targets its value."""
    target, remaining = (current, 0) if ramp is None else (ramp[1], ramp[2]-ramp[3])
    if type(current) is int:
        current, target = (current,), (target,)
    return AutomationRamp(current, target, remaining)


class AudioVoice:
    """One synthetic voice: PCM data, master/channel gains and a read position."""

    __slots__ = ("handle", "pcm", "frames", "loop", "volume", "channel_volumes", "position",
                 "active", "paused", "pending", "source_rate", "source_rate_ramp", "phase",
                 "resampling_mode", "loop_start", "loop_end", "loop_remaining", "volume_ramp",
                 "channel_volume_ramp", "output_matrix", "output_matrix_ramp", "start_delay",
                 "consumed_frames", "completed_buffers",
                 "tag", "source_format", "play_region", "completions", "completion_dropped", "mix_bus", "aux_sends", "aux_send_ramps")

    def __init__(self, handle: int) -> None:
        self.handle = handle
        self.mix_bus = 0
        self.aux_sends = (0,) * MIX_BUS_COUNT
        self.aux_send_ramps = (None,) * MIX_BUS_COUNT
        self.pcm = b""
        self.frames = 0
        self.loop = False
        self.loop_start = self.loop_end = 0
        self.loop_remaining = 0
        self.volume = VOLUME_UNITY
        self.volume_ramp = None
        self.channel_volume_ramp = None
        self.start_delay = 0
        self.channel_volumes = (VOLUME_UNITY, VOLUME_UNITY)
        self.output_matrix = OUTPUT_MATRIX_IDENTITY
        self.output_matrix_ramp = None
        self.position = 0
        self.active = False
        self.paused = False
        self.pending = deque()
        self.source_rate = SAMPLE_RATE
        self.source_rate_ramp = None
        self.phase = 0
        self.resampling_mode = RESAMPLE_HOLD
        self.consumed_frames = self.completed_buffers = 0
        self.tag = 0
        self.source_format = None
        self.play_region = None
        self.completions = deque(maxlen=MAX_COMPLETIONS)
        self.completion_dropped = 0

    def start(self, pcm: bytes, frames: int, loop: bool = False, *, tag: int = 0,
              source_format: SourceFormat, play_region: PlayRegionInfo, loop_region=None) -> None:
        self.pcm, self.frames, self.loop = pcm, frames, loop
        self.tag = tag
        self.source_format = source_format
        self.play_region = play_region
        self.loop_start, self.loop_end = 0, frames
        self.loop_remaining = None if loop else 0
        if loop_region is not None:
            self.loop_start, self.loop_end, self.loop_remaining = loop_region
            self.loop = True
        self.position = 0
        self.phase = 0
        self.active = True

    @property
    def played(self) -> int:
        """Whole cursor of the current or most recently finished/stopped buffer."""
        return min(self.position, self.frames)


def _interpolate(a: int, b: int, phase: int) -> int:
    """Linear interpolation at a rational position, rounding ties away from zero."""
    weighted = a * (SAMPLE_RATE - phase) + b * phase
    if weighted >= 0:
        return (weighted + SAMPLE_RATE // 2) // SAMPLE_RATE
    return -((-weighted + SAMPLE_RATE // 2) // SAMPLE_RATE)


def _downmix_surround(pcm: bytes, frames: int, channels: int) -> bytes:
    # Channel order is FL, FR, FC, LFE, BL, BR[, SL, SR]. The
    # synthetic stereo admission projection omits LFE, and sums
    # all selected channels before one signed rounding/saturation.
    output = bytearray(frames * BYTES_PER_FRAME)
    for i, samples in enumerate(struct.iter_unpack("<6h" if channels == SURROUND_51 else "<8h", pcm)):
        fl, fr, fc, _, bl, br = samples[:6]
        center = fc * SURROUND_CENTER_GAIN
        if channels == SURROUND_51:
            left = bl * SURROUND_CENTER_GAIN
            right = br * SURROUND_CENTER_GAIN
        else:
            sl, sr = samples[6:]
            left = (bl + sl) * SURROUND_PAIR_GAIN
            right = (br + sr) * SURROUND_PAIR_GAIN
        result = []
        for value in (fl * VOLUME_UNITY + center + left,
                      fr * VOLUME_UNITY + center + right):
            rounded = (abs(value) + VOLUME_UNITY//2) // VOLUME_UNITY
            result.append(_saturate(-rounded if value < 0 else rounded))
        struct.pack_into("<hh", output, i * BYTES_PER_FRAME, *result)
    return bytes(output)


def _interleave_planes(planes, frames: int, sample_bytes: int = 2) -> bytes | None:
    """Snapshot exact-width channel planes in source-frame order."""
    if (type(frames) is not int or not 0 < frames <= MAX_BUFFER_FRAMES
            or type(sample_bytes) is not int or sample_bytes not in (1, 2, 3, 4, 8)
            or not isinstance(planes, tuple)
            or len(planes) not in (CHANNELS, SURROUND_51, SURROUND_71)
            or any(not isinstance(plane, (bytes, bytearray)) or len(plane) != frames * sample_bytes
                   for plane in planes)):
        return None
    stride = len(planes) * sample_bytes
    interleaved = bytearray(frames * stride)
    for channel, plane in enumerate(planes):
        for byte in range(sample_bytes):
            interleaved[channel*sample_bytes+byte::stride] = plane[byte::sample_bytes]
    return bytes(interleaved)


def _stereo_pcm(pcm: bytes, frames: int, channels: int,
                sample_bytes: int = 2, *, float32: bool = False,
                float64: bool = False) -> bytes | None:
    """Snapshot integer PCM or finite little-endian binary32/64 as stereo s16."""
    if type(sample_bytes) is not int or sample_bytes not in (1, 2, 3, 4, 8):
        return None
    if (type(float32) is not bool or type(float64) is not bool
            or (float32 and sample_bytes != 4) or (float64 != (sample_bytes == 8))):
        return None
    if type(channels) is not int or channels not in (1, CHANNELS, SURROUND_51, SURROUND_71):
        return None
    if type(frames) is not int or not 0 < frames <= MAX_BUFFER_FRAMES:
        return None
    if len(pcm) != frames * channels * sample_bytes:
        return None
    pcm = bytes(pcm)
    if float32 or float64:
        # Reject nonfinite samples before clipping. Clamping beyond the
        # normalized range before scaling avoids overflow for finite f64.
        # Inside that range multiplication by 2**15 is exact, including
        # subnormals. Quantize once, nearest-even, to the existing s16 path.
        expanded = bytearray(frames * channels * 2)
        for i, (sample,) in enumerate(struct.iter_unpack("<d" if float64 else "<f", pcm)):
            if not math.isfinite(sample):
                return None
            value = _saturate(round(max(-1.0, min(1.0, sample)) * 32768))
            struct.pack_into("<h", expanded, i * 2, value)
        pcm = bytes(expanded)
    elif sample_bytes == 1:
        # Offset binary: 0 is -32768, 128 is zero, 255 is +32512.
        # Place the converted signed byte in the high byte of each word.
        expanded = bytearray(len(pcm) * 2)
        expanded[1::2] = bytes(sample ^ 0x80 for sample in pcm)
        pcm = bytes(expanded)
    elif sample_bytes > 2:
        # Retain exactly the top signed 16 bits of each little-endian
        # word (arithmetic floor), independent of the discarded low bits.
        expanded = bytearray(frames * channels * 2)
        expanded[0::2] = pcm[sample_bytes-2::sample_bytes]
        expanded[1::2] = pcm[sample_bytes-1::sample_bytes]
        pcm = bytes(expanded)
    # All source encodings enter the same existing s16 projection. Even
    # excluded LFE and samples outside a selected play region were checked.
    if channels in (SURROUND_51, SURROUND_71):
        return _downmix_surround(pcm, frames, channels)
    if channels == CHANNELS:
        return pcm
    # Duplicate each *sample*, not each byte, without changing its sign.
    return b"".join(pcm[offset:offset + 2] * 2
                    for offset in range(0, len(pcm), 2))


def _project_loop(position: int, start: int, end: int, repeats) -> tuple[int, int]:
    if repeats == 0 or position < end:
        return position, 0
    length = end - start
    wraps = 1 + (position - end) // length
    if repeats is not None:
        wraps = min(wraps, repeats)
    return position - wraps * length, wraps


def _loop_position(position: int, voice: AudioVoice) -> tuple[int, int]:
    # The cursor always starts below loop_end while wrapping is enabled.
    # Limit the number of wraps, not the source position after the last.
    if not voice.loop:
        return position, 0
    return _project_loop(position, voice.loop_start, voice.loop_end, voice.loop_remaining)


def _remaining_source_frames(voice: AudioVoice) -> int | None:
    """Whole-frame boundaries remaining in the current buffer, before phase."""
    remaining = voice.frames - voice.position
    if voice.loop:
        if voice.loop_remaining is None:
            return None
        remaining += voice.loop_remaining * (voice.loop_end - voice.loop_start)
    return remaining


def _source_frame(voice: AudioVoice, delta: int = 0) -> tuple[int, int]:
    """Look ahead by a bounded number of frames without consuming the queue."""
    position = voice.position + delta
    pcm, frames = voice.pcm, voice.frames
    if voice.loop:
        position, _ = _loop_position(position, voice)
    if position >= frames:
        # Only the selected lookahead crosses a buffer; a one-frame buffer
        # can be followed by another one-frame buffer.
        for following, length, _tag, _format, region, _play in voice.pending:
            position -= frames
            pcm, frames = following, length
            if region is not None:
                position, _ = _project_loop(position, *region)
            if position < frames:
                break
        position = min(position, frames - 1)  # Hold the last one-shot endpoint.
    return struct.unpack_from("<hh", pcm, position * BYTES_PER_FRAME)


def _box_frame(voice: AudioVoice) -> tuple[int, int]:
    """Average held source samples over one output interval, without advancing."""
    remaining = voice.source_rate
    phase = voice.phase
    totals = [0, 0]
    delta = 0
    # Cursor units have denominator SAMPLE_RATE. With source_rate <= 96000
    # the interval intersects at most three source frames (even off-grid).
    while remaining:
        weight = min(SAMPLE_RATE - phase, remaining)
        left, right = _source_frame(voice, delta)
        totals[0] += left * weight
        totals[1] += right * weight
        remaining -= weight
        delta += 1
        phase = 0
    divisor = voice.source_rate
    return tuple((1 if value >= 0 else -1) *
                 ((abs(value) * 2 + divisor) // (2 * divisor))
                 for value in totals)


def _voice_frame(voice: AudioVoice) -> tuple[int, int]:
    """Read the selected source frame, looking ahead without consuming it."""
    if voice.resampling_mode == RESAMPLE_BOX and voice.source_rate > SAMPLE_RATE:
        return _box_frame(voice)
    left, right = _source_frame(voice)
    if voice.resampling_mode == RESAMPLE_HOLD or not voice.phase:
        return left, right
    following = _source_frame(voice, 1)
    return (_interpolate(left, following[0], voice.phase),
            _interpolate(right, following[1], voice.phase))


def _scale(sample: int, volume: int, channel_volume: int = VOLUME_UNITY) -> int:
    """Compose the two fixed-point gains and round the sample only once."""
    scaled = sample * volume * channel_volume
    unity = VOLUME_UNITY * VOLUME_UNITY
    if scaled >= 0:
        return (scaled + unity // 2) // unity
    return -((-scaled + unity // 2) // unity)


def _route_frame(left: int, right: int, matrix, volume: int, channels) -> tuple[int, int]:
    """Route stereo input, applying all gains before one per-output rounding."""
    if matrix == OUTPUT_MATRIX_IDENTITY:
        return _scale(left, volume, channels[0]), _scale(right, volume, channels[1])
    ll, lr, rl, rr = matrix
    unity = VOLUME_UNITY ** 3
    result = []
    for value, gain in ((left * ll + right * lr, channels[0]),
                        (left * rl + right * rr, channels[1])):
        scaled = value * volume * gain
        rounded = (abs(scaled) + unity // 2) // unity
        result.append(-rounded if scaled < 0 else rounded)
    return tuple(result)


def _saturate(value: int) -> int:
    return SAMPLE_MIN if value < SAMPLE_MIN else (
        SAMPLE_MAX if value > SAMPLE_MAX else value)


def _floor_sum(count: int, modulus: int, slope: int, offset: int) -> int:
    """Sum floor((slope*i+offset)/modulus) for i in [0,count).

    Normalize negative coefficients, then transpose the remaining
    lattice rectangle using Euclidean division. Work is logarithmic
    in the denominator rather than linear in elapsed output frames.
    """
    q, slope = divmod(slope, modulus)
    r, offset = divmod(offset, modulus)
    total = q * count * (count - 1) // 2 + r * count
    while True:
        q, slope = divmod(slope, modulus)
        r, offset = divmod(offset, modulus)
        total += q * count * (count - 1) // 2 + r * count
        top = slope * count + offset
        if top < modulus:
            return total
        count, offset = divmod(top, modulus)
        slope, modulus = modulus, slope


def _rate_units(rate: int, ramp, skipped: int, count: int) -> int:
    """Exact cursor increment over a subinterval of an output-rate ramp."""
    if ramp is None:
        return rate * count
    if skipped == 0 and count == 1:
        return rate  # The current boundary is already quantized.
    start, target, duration, elapsed = ramp
    elapsed += skipped
    active = min(count, max(0, duration - elapsed))
    delta = target - start
    return (start * active + _floor_sum(active, duration, delta,
                                       delta * elapsed + duration // 2)
            + target * (count - active))


class AudioDevice:
    """A mixer over guest PCM buffers with a deterministic clock."""

    def __init__(self, now=None) -> None:
        self.now = now if now is not None else (lambda: 0)
        self.voices = {}
        self.rendered = 0
        self.capture = bytearray()
        self.bus_captures = [None] * MIX_BUS_COUNT
        self.device_volume = VOLUME_UNITY
        self.device_volume_ramp = None
        self.device_matrix = OUTPUT_MATRIX_IDENTITY
        self.device_matrix_ramp = None
        self.mix_bus_volumes = [VOLUME_UNITY] * MIX_BUS_COUNT
        self.mix_bus_ramps = [None] * MIX_BUS_COUNT
        self.mix_bus_matrices = [OUTPUT_MATRIX_IDENTITY] * MIX_BUS_COUNT
        self.mix_bus_matrix_ramps = [None] * MIX_BUS_COUNT

    def _take_handle(self) -> int:
        for handle in range(1, MAX_VOICES + 1):
            if handle not in self.voices:
                return handle
        return 0

    def create_voice(self) -> int:
        """Create a voice and return its handle, or 0 when all are in use."""
        handle = self._take_handle()
        if not handle:
            return 0
        self.voices[handle] = AudioVoice(handle)
        return handle

    def release_voice(self, handle: int) -> bool:
        self.sync()
        return self.voices.pop(handle, None) is not None

    @staticmethod
    def _valid_mix_bus(bus: int) -> bool:
        return type(bus) is int and 0 <= bus < MIX_BUS_COUNT

    def set_voice_bus(self, handle: int, bus: int) -> bool:
        """Route exclusively to one bus from the next output boundary."""
        voice = self._completion_voice(handle)
        if voice is None or not self._valid_mix_bus(bus):
            return False
        self.sync()
        voice.mix_bus = bus
        voice.aux_sends = (0,) * MIX_BUS_COUNT
        voice.aux_send_ramps = (None,) * MIX_BUS_COUNT
        return True

    def voice_bus(self, handle: int) -> int | None:
        voice = self._completion_voice(handle)
        if voice is None:
            return None
        self.sync()
        return voice.mix_bus

    def set_voice_aux_sends(self, handle: int, gains) -> bool:
        """Fan out the same routed sample; primary stays at unity."""
        return self.set_voice_aux_send_ramps(handle, gains, (0,) * MIX_BUS_COUNT)

    def set_voice_aux_send_ramps(self, handle: int, targets, durations) -> bool:
        """Atomically replace all independent auxiliary output-clock envelopes."""
        voice = self._completion_voice(handle)
        if voice is None:
            return False
        return self.set_voice_routing_profile(handle, voice.mix_bus, targets, durations)

    def set_voice_routing_profile(self, handle: int, primary: int, targets, durations) -> bool:
        """Switch the unity route and all auxiliary envelopes at one boundary.

        A demoted primary starts its new ramp at unity; a promoted
        auxiliary becomes unity immediately. Other routes start from
        their reached gain, never from their previous target.
        """
        voice = self._completion_voice(handle)
        profile = self._checked_routing_profile(primary, targets, durations)
        if voice is None or profile is None:
            return False
        self.sync()
        self._install_routing_profile(voice, *profile)
        return True

    @classmethod
    def _checked_routing_profile(cls, primary, targets, durations):
        if (not cls._valid_mix_bus(primary)
                or not isinstance(targets, (tuple, list))
                or not isinstance(durations, (tuple, list))
                or len(targets) != MIX_BUS_COUNT or len(durations) != MIX_BUS_COUNT):
            return None
        targets, durations = tuple(targets), tuple(durations)
        if (any(type(gain) is not int or not 0 <= gain <= VOLUME_UNITY for gain in targets)
                or any(type(n) is not int or not 0 <= n <= MAX_VOLUME_RAMP_FRAMES
                       for n in durations)
                or targets[primary] or durations[primary]):
            return None
        return primary, targets, durations

    @staticmethod
    def _install_routing_profile(voice, primary, targets, durations):
        previous = voice.mix_bus
        currents, ramps = [], []
        for bus, (current, target, duration) in enumerate(zip(voice.aux_sends, targets, durations)):
            if bus == primary:
                currents.append(0)
                ramps.append(None)
                continue
            if bus == previous:
                current = VOLUME_UNITY
            if duration and current != target:
                currents.append(current)
                ramps.append((current, target, duration, 0))
            else:
                currents.append(target)
                ramps.append(None)
        voice.mix_bus = primary
        voice.aux_sends = tuple(currents)
        voice.aux_send_ramps = tuple(ramps)

    def set_voice_routing_group(self, records) -> bool:
        """Switch routes for distinct live voices at one output boundary."""
        if not isinstance(records, (tuple, list)) or not 1 <= len(records) <= MAX_VOICES:
            return False
        plans, seen = [], set()
        for record in records:
            if (not isinstance(record, (tuple, list)) or len(record) != 11
                    or any(type(value) is not int for value in record)):
                return False
            handle, primary, reserved, *values = record
            voice = self._completion_voice(handle)
            profile = self._checked_routing_profile(primary, values[:4], values[4:])
            if voice is None or handle in seen or reserved or profile is None:
                return False
            plans.append((voice, profile))
            seen.add(handle)
        self.sync()
        for voice, profile in plans:
            self._install_routing_profile(voice, *profile)
        return True

    def voice_aux_send_state(self, handle: int) -> VoiceAuxSendState | None:
        voice = self._completion_voice(handle)
        if voice is None:
            return None
        self.sync()
        return VoiceAuxSendState(self.rendered, voice.mix_bus, voice.aux_sends)

    def voice_aux_send_automation_state(self, handle: int) -> VoiceAuxSendAutomationState | None:
        voice = self._completion_voice(handle)
        if voice is None:
            return None
        self.sync()
        return self._voice_routing_snapshot(voice)

    def _voice_routing_snapshot(self, voice):
        ramps = tuple(_automation_ramp(gain, ramp)
                      for gain, ramp in zip(voice.aux_sends, voice.aux_send_ramps))
        return VoiceAuxSendAutomationState(
            self.rendered, voice.mix_bus, voice.aux_sends,
            tuple(ramp.target[0] for ramp in ramps),
            tuple(ramp.remaining for ramp in ramps))

    def voice_routing_group_state(self):
        """One reached frame and all eight handle-indexed optional routes."""
        self.sync()
        return self.rendered, tuple(self._voice_routing_snapshot(self.voices[handle])
                                   if handle in self.voices else None
                                   for handle in range(1, MAX_VOICES + 1))

    def set_mix_bus_volume(self, bus: int, target: int) -> bool:
        return self.set_mix_bus_volume_ramp(bus, target, 0)

    def set_mix_bus_volume_ramp(self, bus: int, target: int, frames: int) -> bool:
        """Set a bus envelope over the independent output clock."""
        if (not self._valid_mix_bus(bus) or type(target) is not int
                or not 0 <= target <= COUNTER_MAX or type(frames) is not int
                or not 0 <= frames <= MAX_VOLUME_RAMP_FRAMES):
            return False
        self.sync()
        target = min(VOLUME_UNITY, target & 0xFFFFFFFF)
        self._set_bus_gain_at_boundary(bus, target, frames)
        return True

    def _set_bus_gain_at_boundary(self, bus, target, frames):
        current = self.mix_bus_volumes[bus]
        if frames == 0 or current == target:
            self.mix_bus_volumes[bus] = target
            self.mix_bus_ramps[bus] = None
        else:
            self.mix_bus_ramps[bus] = (current, target, frames, 0)

    def mix_bus_state(self, bus: int) -> MixBusState | None:
        """Synchronous gain/assignment snapshot including idle voices."""
        if not self._valid_mix_bus(bus):
            return None
        self.sync()
        return MixBusState(self.rendered, _automation_ramp(
            self.mix_bus_volumes[bus], self.mix_bus_ramps[bus]),
            sum(voice.mix_bus == bus or voice.aux_sends[bus] != 0
                for voice in self.voices.values()))

    def set_mix_bus_matrix(self, bus: int, coefficients) -> bool:
        return self.set_mix_bus_matrix_ramp(bus, coefficients, 0)

    def set_mix_bus_matrix_ramp(self, bus: int, coefficients, frames: int) -> bool:
        """Route the summed bus through a signed stereo matrix envelope."""
        if (not self._valid_mix_bus(bus) or not isinstance(coefficients, (tuple, list))
                or len(coefficients) != 4 or type(frames) is not int
                or not 0 <= frames <= MAX_VOLUME_RAMP_FRAMES):
            return False
        matrix = tuple(coefficients)
        if any(type(x) is not int or not -VOLUME_UNITY <= x <= VOLUME_UNITY
               for x in matrix):
            return False
        self.sync()
        self._set_bus_matrix_at_boundary(bus, matrix, frames)
        return True

    def _set_bus_matrix_at_boundary(self, bus, matrix, frames):
        current = self.mix_bus_matrices[bus]
        if frames == 0 or current == matrix:
            self.mix_bus_matrices[bus] = matrix
            self.mix_bus_matrix_ramps[bus] = None
        else:
            self.mix_bus_matrix_ramps[bus] = (current, matrix, frames, 0)

    def set_mix_bus_automation_profile(self, records) -> bool:
        """Replace all four gain/matrix pairs at one reached output boundary."""
        if not isinstance(records, (tuple, list)) or len(records) != MIX_BUS_COUNT:
            return False
        plans = []
        for record in records:
            if not isinstance(record, (tuple, list)) or len(record) != 7:
                return False
            gain, duration, *coefficients, matrix_duration = record
            if (type(gain) is not int or not 0 <= gain <= VOLUME_UNITY
                    or any(type(n) is not int or not 0 <= n <= MAX_VOLUME_RAMP_FRAMES
                           for n in (duration, matrix_duration))
                    or any(type(x) is not int or not -VOLUME_UNITY <= x <= VOLUME_UNITY
                           for x in coefficients)):
                return False
            plans.append((gain, duration, tuple(coefficients), matrix_duration))
        # All values are frozen and checked before any ordinary elapsed
        # playback; no per-bus setter can observe an intermediate profile.
        self.sync()
        for bus, (gain, duration, matrix, matrix_duration) in enumerate(plans):
            self._set_bus_gain_at_boundary(bus, gain, duration)
            self._set_bus_matrix_at_boundary(bus, matrix, matrix_duration)
        return True

    def mix_bus_automation_profile_state(self) -> tuple[MixBusAutomationState, ...]:
        """Snapshot all buses at the same reached output boundary."""
        self.sync()
        return tuple(self._mix_bus_snapshot(bus) for bus in range(MIX_BUS_COUNT))

    def _mix_bus_snapshot(self, bus):
        return MixBusAutomationState(self.rendered, _automation_ramp(
            self.mix_bus_volumes[bus], self.mix_bus_ramps[bus]), _automation_ramp(
            self.mix_bus_matrices[bus], self.mix_bus_matrix_ramps[bus]),
            sum(voice.mix_bus == bus or voice.aux_sends[bus] != 0
                for voice in self.voices.values()))

    def mix_bus_automation_state(self, bus: int) -> MixBusAutomationState | None:
        """One coherent boundary for both independent bus envelopes."""
        if not self._valid_mix_bus(bus):
            return None
        self.sync()
        return self._mix_bus_snapshot(bus)

    def set_mix_bus_capture_enabled(self, bus: int, enabled: int) -> bool:
        """Start or stop retaining an independent post-bus sample history."""
        if (not self._valid_mix_bus(bus) or type(enabled) is not int
                or enabled not in (0, 1)):
            return False
        self.sync()
        if enabled and self.bus_captures[bus] is None:
            self.bus_captures[bus] = bytearray()
        elif not enabled:
            self.bus_captures[bus] = None
        return True

    def mix_bus_capture_range(self, bus: int) -> tuple[int, int] | None:
        if not self._valid_mix_bus(bus) or self.bus_captures[bus] is None:
            return None
        self.sync()
        capture = self.bus_captures[bus]
        return self.rendered - len(capture) // BUS_CAPTURE_FRAME.size, self.rendered

    def read_mix_bus_capture(self, bus: int, first: int, frames: int) -> bytes | None:
        if (type(first) is not int or type(frames) is not int
                or not 1 <= frames <= MAX_CAPTURE_FRAMES
                or not 0 <= first <= COUNTER_MAX - frames):
            return None
        interval = self.mix_bus_capture_range(bus)
        if interval is None:
            return None
        begin, end = interval
        if first < begin or first + frames > end:
            return None
        offset = (first - begin) * BUS_CAPTURE_FRAME.size
        return bytes(self.bus_captures[bus][offset:offset + frames * BUS_CAPTURE_FRAME.size])

    def set_device_volume(self, volume: int) -> bool:
        """Set the independent post-sum, pre-saturation output gain."""
        return self.set_device_volume_ramp(volume, 0)

    def set_device_volume_ramp(self, target: int, frames: int) -> bool:
        """Ramp the device gain on the output clock, without changing voices."""
        if (type(target) is not int or type(frames) is not int
                or not 0 <= frames <= MAX_VOLUME_RAMP_FRAMES):
            return False
        self.sync()
        target = min(VOLUME_UNITY, target & 0xFFFFFFFF)
        if frames == 0 or self.device_volume == target:
            self.device_volume = target
            self.device_volume_ramp = None
        else:
            self.device_volume_ramp = (self.device_volume, target, frames, 0)
        return True

    def get_device_volume(self) -> int:
        """Observe the gain for the next output frame."""
        self.sync()
        return self.device_volume

    def device_automation_state(self) -> DeviceAutomationState:
        """Observe the device gain and its boundary without altering the ramp."""
        self.sync()
        return DeviceAutomationState(self.rendered, _automation_ramp(
            self.device_volume, self.device_volume_ramp))

    def set_device_matrix(self, coefficients) -> bool:
        return self.set_device_matrix_ramp(coefficients, 0)

    def set_device_matrix_ramp(self, coefficients, frames: int) -> bool:
        """Set or ramp the post-bus-sum signed stereo matrix on the output clock."""
        if (not isinstance(coefficients, (tuple, list)) or len(coefficients) != 4
                or type(frames) is not int or not 0 <= frames <= MAX_VOLUME_RAMP_FRAMES):
            return False
        matrix = tuple(coefficients)
        if any(type(x) is not int or not -VOLUME_UNITY <= x <= VOLUME_UNITY
               for x in matrix):
            return False
        self.sync()
        if frames == 0 or self.device_matrix == matrix:
            self.device_matrix = matrix
            self.device_matrix_ramp = None
        else:
            self.device_matrix_ramp = (self.device_matrix, matrix, frames, 0)
        return True

    def device_matrix_automation_state(self) -> DeviceMatrixAutomationState:
        """Coherent output boundary for the independent device envelopes."""
        self.sync()
        return DeviceMatrixAutomationState(self.rendered, _automation_ramp(
            self.device_volume, self.device_volume_ramp), _automation_ramp(
            self.device_matrix, self.device_matrix_ramp))

    def set_volume(self, handle: int, volume: int) -> bool:
        """Set a voice volume in 1/65536 units, clamped to ``0..1``."""
        self.sync()
        voice = self.voices.get(handle)
        if voice is None:
            return False
        voice.volume = max(0, min(VOLUME_UNITY, int(volume) & 0xFFFFFFFF))
        voice.volume_ramp = None
        return True

    def set_volume_ramp(self, handle: int, target: int, frames: int) -> bool:
        """Ramp the master gain over output frames, even while paused or idle."""
        voice = self.voices.get(handle)
        if (voice is None or type(target) is not int or type(frames) is not int
                or not 0 <= frames <= MAX_VOLUME_RAMP_FRAMES):
            return False
        self.sync()
        target = min(VOLUME_UNITY, target & 0xFFFFFFFF)
        voice.volume, voice.volume_ramp = _retarget_envelope(
            voice.volume, target, frames)
        return True

    def set_channel_volumes(self, handle: int, left: int, right: int) -> bool:
        """Set independent output gains without changing the voice master volume."""
        voice = self.voices.get(handle)
        if voice is None or type(left) is not int or type(right) is not int:
            return False
        self.sync()
        voice.channel_volumes = (min(VOLUME_UNITY, left & 0xFFFFFFFF),
                                 min(VOLUME_UNITY, right & 0xFFFFFFFF))
        voice.channel_volume_ramp = None
        return True

    def set_channel_volume_ramp(self, handle: int, left: int, right: int,
                                frames: int) -> bool:
        """Ramp both output gains independently of the master envelope."""
        voice = self.voices.get(handle)
        if (voice is None or type(left) is not int or type(right) is not int
                or type(frames) is not int or not 0 <= frames <= MAX_VOLUME_RAMP_FRAMES):
            return False
        self.sync()
        targets = (min(VOLUME_UNITY, left & 0xFFFFFFFF),
                   min(VOLUME_UNITY, right & 0xFFFFFFFF))
        voice.channel_volumes, voice.channel_volume_ramp = _retarget_envelope(
            voice.channel_volumes, targets, frames)
        return True

    def set_output_matrix(self, handle: int, coefficients) -> bool:
        """Set a signed Q16.16 stereo matrix and cancel its pending envelope."""
        return self.set_output_matrix_ramp(handle, coefficients, 0)

    def set_output_matrix_ramp(self, handle: int, coefficients, frames: int) -> bool:
        """Ramp LL, LR, RL, RR over output frames, independently of other gains."""
        voice = self.voices.get(handle) if type(handle) is int else None
        if (voice is None or not isinstance(coefficients, (tuple, list)) or len(coefficients) != 4
                or type(frames) is not int or not 0 <= frames <= MAX_VOLUME_RAMP_FRAMES):
            return False
        matrix = tuple(coefficients)
        if any(type(x) is not int or not -VOLUME_UNITY <= x <= VOLUME_UNITY
               for x in matrix):
            return False
        self.sync()
        voice.output_matrix, voice.output_matrix_ramp = _retarget_envelope(
            voice.output_matrix, matrix, frames)
        return True

    def get_output_matrix(self, handle: int) -> tuple[int, int, int, int] | None:
        voice = self.voices.get(handle) if type(handle) is int else None
        if voice is None:
            return None
        self.sync()
        return voice.output_matrix

    def set_sample_rate(self, handle: int, rate: int) -> bool:
        """Change the source rate and cancel automation, retaining the cursor."""
        return self.set_sample_rate_ramp(handle, rate, 0)

    def set_sample_rate_ramp(self, handle: int, target: int, frames: int) -> bool:
        """Reach an integer source rate over output-clock frames."""
        voice = self.voices.get(handle) if type(handle) is int else None
        if (voice is None or type(target) is not int
                or not MIN_SOURCE_RATE <= target <= MAX_SOURCE_RATE
                or type(frames) is not int or not 0 <= frames <= MAX_RATE_RAMP_FRAMES):
            return False
        self.sync()
        voice.source_rate, voice.source_rate_ramp = _retarget_envelope(
            voice.source_rate, target, frames)
        return True

    def set_voice_automation_profile(self, handle: int, record) -> bool:
        """Retarget all four independent voice envelopes at one boundary."""
        voice = self._completion_voice(handle)
        if (voice is None or not isinstance(record, (tuple, list))
                or len(record) != 12):
            return False
        record = tuple(record)
        if any(type(value) is not int for value in record):
            return False
        master, master_frames, left, right, channel_frames = record[:5]
        matrix = record[5:9]
        matrix_frames, rate, rate_frames = record[9:]
        if (any(not 0 <= gain <= VOLUME_UNITY for gain in (master, left, right))
                or any(not -VOLUME_UNITY <= value <= VOLUME_UNITY for value in matrix)
                or any(not 0 <= frames <= MAX_VOLUME_RAMP_FRAMES for frames in
                       (master_frames, channel_frames, matrix_frames))
                or not MIN_SOURCE_RATE <= rate <= MAX_SOURCE_RATE
                or not 0 <= rate_frames <= MAX_RATE_RAMP_FRAMES):
            return False
        self.sync()
        voice.volume, voice.volume_ramp = _retarget_envelope(
            voice.volume, master, master_frames)
        voice.channel_volumes, voice.channel_volume_ramp = _retarget_envelope(
            voice.channel_volumes, (left, right), channel_frames)
        voice.output_matrix, voice.output_matrix_ramp = _retarget_envelope(
            voice.output_matrix, matrix, matrix_frames)
        voice.source_rate, voice.source_rate_ramp = _retarget_envelope(
            voice.source_rate, rate, rate_frames)
        return True

    def set_resampling_mode(self, handle: int, mode: int) -> bool:
        """Switch between hold, linear and area-filtered downsampling."""
        voice = self.voices.get(handle)
        if voice is None or not isinstance(mode, int) or isinstance(mode, bool):
            return False
        if mode not in (RESAMPLE_HOLD, RESAMPLE_LINEAR, RESAMPLE_BOX):
            return False
        self.sync()
        voice.resampling_mode = mode
        return True

    def set_loop_region(self, handle: int, start: int, end: int) -> bool:
        """Select a half-open source-frame region in the current looping buffer."""
        voice = self.voices.get(handle)
        if (voice is None or not voice.active or not voice.loop
                or type(start) is not int or type(end) is not int
                or not 0 <= start < end <= voice.frames):
            return False
        self.sync()
        # A finite loop can have used its final wrap during synchronization.
        if not voice.active or not voice.loop or end > voice.frames:
            return False
        voice.loop_start, voice.loop_end = start, end
        # The intro may still play once. A cursor already beyond the new
        # endpoint instead starts the selected loop at its exact first frame.
        if voice.position >= end:
            voice.position, voice.phase = start, 0
        return True

    def set_loop_count(self, handle: int, repeats: int) -> bool:
        """Limit future wraps of an active looping buffer, then play its tail."""
        voice = self.voices.get(handle) if type(handle) is int else None
        if (voice is None or type(repeats) is not int
                or not 0 <= repeats < LOOP_INFINITE):
            return False
        self.sync()
        if not voice.active or not voice.loop:
            return False
        voice.loop_remaining = repeats
        voice.loop = repeats != 0
        return True

    def loop_count(self, handle: int) -> int | None:
        """Observe future wraps, with a sentinel for an unbounded loop."""
        voice = self.voices.get(handle) if type(handle) is int else None
        if voice is None:
            return None
        self.sync()
        return LOOP_INFINITE if voice.loop_remaining is None else voice.loop_remaining

    def set_start_delay(self, handle: int, frames: int) -> bool:
        """Gate source playback for a bounded number of output frames.

        The delay elapses on the mixer clock, independently of pause, buffer
        submission and gain automation. Zero opens the gate immediately.
        """
        voice = self.voices.get(handle)
        if (voice is None or type(frames) is not int
                or not 0 <= frames <= MAX_START_DELAY_FRAMES):
            return False
        self.sync()
        voice.start_delay = frames
        return True

    def set_paused(self, handle: int, paused: bool) -> bool:
        """Pause or resume one voice at the current guest time."""
        voice = self.voices.get(handle)
        if voice is None:
            return False
        self.sync()
        voice.paused = bool(paused)
        return True

    def set_voice_playback_gates(self, records) -> bool:
        """Publish pause and delay for distinct live voices at one output boundary."""
        if not isinstance(records, (tuple, list)) or not 1 <= len(records) <= MAX_VOICES:
            return False
        plans, seen = [], set()
        for record in records:
            if (not isinstance(record, (tuple, list)) or len(record) != 4
                    or any(type(value) is not int for value in record)):
                return False
            handle, paused, delay, reserved = record
            voice = self._completion_voice(handle)
            if (voice is None or handle in seen or paused not in (0, 1)
                    or not 0 <= delay <= MAX_START_DELAY_FRAMES or reserved != 0):
                return False
            seen.add(handle)
            plans.append((voice, bool(paused), delay))
        self.sync()
        for voice, paused, delay in plans:
            voice.paused, voice.start_delay = paused, delay
        return True

    def _admit(self, handle, pcm, frames, *, channels, sample_bytes, tag,
               float32=False, float64=False, planar=False, append=False, loop=False,
               loop_region=None, play_region=None):
        """Normalize before syncing, carrying one immutable original format."""
        voice = self._completion_voice(handle)
        if voice is None or type(tag) is not int or not 0 <= tag <= COUNTER_MAX:
            return False
        if type(frames) is not int or not 1 <= frames <= MAX_BUFFER_FRAMES:
            return False
        if play_region is None:
            first, last = 0, frames
        elif (type(play_region) is tuple and len(play_region) == 2
              and all(type(v) is int for v in play_region)
              and 0 <= play_region[0] < play_region[1] <= frames):
            first, last = play_region
        else:
            return False
        selected = last - first
        if loop_region is not None:
            if (loop
                    or type(loop_region) is not tuple or len(loop_region) != 3
                    or any(type(v) is not int for v in loop_region)):
                return False
            start, end, repeats = loop_region
            if not (0 <= start < end <= selected and 1 <= repeats < LOOP_INFINITE):
                return False
        stereo = _stereo_pcm(pcm, frames, channels, sample_bytes, float32=float32, float64=float64)
        if stereo is None:
            return False
        # Validate/normalize the entire supplied extent even when only
        # part will play. Store a new bounded source interval with its own
        # zero-based cursor; the old buffer/queue ABI is unchanged.
        if first != 0 or last != frames:
            stereo = stereo[first*BYTES_PER_FRAME:last*BYTES_PER_FRAME]
        play_info = PlayRegionInfo(tag, frames, first, last)
        frames = selected
        encoding = SOURCE_FLOAT if float32 or float64 else SOURCE_U8 if sample_bytes == 1 else SOURCE_SIGNED
        source_format = SourceFormat(channels, sample_bytes, encoding,
                                     SOURCE_PLANAR if planar else SOURCE_INTERLEAVED)
        self.sync()
        if append:
            if ((voice.loop and voice.loop_remaining is None)
                    or len(voice.pending) >= MAX_PENDING_BUFFERS):
                return False
            if voice.active:
                voice.pending.append((stereo, frames, tag, source_format, loop_region, play_info))
                return True
        else:
            voice.pending.clear()
        voice.start(stereo, frames, bool(loop), tag=tag, source_format=source_format,
                    loop_region=loop_region, play_region=play_info)
        return True

    def submit(self, handle: int, pcm: bytes, frames: int, loop: bool = False,
               *, channels: int = CHANNELS, sample_bytes: int = 2, tag: int = 0,
               float32: bool = False, float64: bool = False,
               loop_region: tuple[int, int, int] | None = None,
               play_region: tuple[int, int] | None = None) -> bool:
        """Replace current/pending PCM with an optional region and loop plan."""
        return self._admit(handle, pcm, frames, channels=channels, sample_bytes=sample_bytes,
                           tag=tag, float32=float32, float64=float64, loop=loop,
                           loop_region=loop_region, play_region=play_region)

    def queue(self, handle: int, pcm: bytes, frames: int,
              *, channels: int = CHANNELS, sample_bytes: int = 2, tag: int = 0,
              float32: bool = False, float64: bool = False,
              loop_region: tuple[int, int, int] | None = None,
              play_region: tuple[int, int] | None = None) -> bool:
        """Append normalized PCM with optional immutable region and finite loop."""
        return self._admit(handle, pcm, frames, channels=channels, sample_bytes=sample_bytes,
                           tag=tag, float32=float32, float64=float64, append=True,
                           loop_region=loop_region, play_region=play_region)

    def submit_planar(self, handle: int, planes: tuple[bytes, ...], frames: int,
                      loop: bool = False, *, tag: int = 0, sample_bytes: int = 2,
                      float32: bool = False, float64: bool = False,
                      loop_region: tuple[int, int, int] | None = None,
                      play_region: tuple[int, int] | None = None) -> bool:
        """Submit independently stored stereo or six/eight-channel PCM planes."""
        if self._completion_voice(handle) is None or type(tag) is not int or not 0 <= tag <= COUNTER_MAX:
            return False
        pcm = _interleave_planes(planes, frames, sample_bytes)
        return pcm is not None and self._admit(
            handle, pcm, frames, channels=len(planes), sample_bytes=sample_bytes, tag=tag,
            float32=float32, float64=float64, planar=True, loop=loop,
            loop_region=loop_region, play_region=play_region)

    def queue_planar(self, handle: int, planes: tuple[bytes, ...], frames: int,
                     *, tag: int = 0, sample_bytes: int = 2,
                     float32: bool = False, float64: bool = False,
                     loop_region: tuple[int, int, int] | None = None,
                     play_region: tuple[int, int] | None = None) -> bool:
        """Queue planar PCM through the existing normalized-stereo FIFO."""
        if self._completion_voice(handle) is None or type(tag) is not int or not 0 <= tag <= COUNTER_MAX:
            return False
        pcm = _interleave_planes(planes, frames, sample_bytes)
        return pcm is not None and self._admit(
            handle, pcm, frames, channels=len(planes), sample_bytes=sample_bytes, tag=tag,
            float32=float32, float64=float64, planar=True, append=True,
            loop_region=loop_region, play_region=play_region)

    def flush_queue(self, handle: int) -> int | None:
        """Discard only buffers still pending after the current clock boundary."""
        voice = self.voices.get(handle) if type(handle) is int else None
        if voice is None:
            return None
        self.sync()
        removed = len(voice.pending)
        voice.pending.clear()
        return removed

    def cancel_queued_range(self, handle: int, first: int, count: int) -> int | None:
        """Remove exactly a pending FIFO interval at the synchronized boundary."""
        voice = self._completion_voice(handle)
        if (voice is None or type(first) is not int or type(count) is not int
                or not 0 <= first < MAX_PENDING_BUFFERS
                or not 1 <= count <= MAX_PENDING_BUFFERS - first):
            return None
        self.sync()
        stop = first + count
        if stop > len(voice.pending):
            return None
        # The pending tuple includes the full normalized PCM and all
        # metadata; retain surviving entries unchanged and in FIFO order.
        retained = tuple(voice.pending)
        voice.pending.clear()
        voice.pending.extend(retained[:first] + retained[stop:])
        return count

    def cancel_queued_tag(self, handle: int, tag: int) -> int | None:
        """Remove every still-pending record with this exact QWORD tag."""
        voice = self._completion_voice(handle)
        if voice is None or type(tag) is not int or not 0 <= tag <= COUNTER_MAX:
            return None
        self.sync()
        retained = tuple(item for item in voice.pending if item[2] != tag)
        removed = len(voice.pending) - len(retained)
        voice.pending.clear()
        voice.pending.extend(retained)
        return removed

    def move_queued_range(self, handle: int, first: int, count: int,
                          destination: int) -> bool:
        """Move a pending interval to an index in the remaining FIFO."""
        voice = self._completion_voice(handle)
        if (voice is None or any(type(v) is not int for v in (first, count, destination))
                or not 0 <= first < MAX_PENDING_BUFFERS
                or not 1 <= count <= MAX_PENDING_BUFFERS - first
                or not 0 <= destination <= MAX_PENDING_BUFFERS - count):
            return False
        self.sync()
        stop = first + count
        if stop > len(voice.pending) or destination > len(voice.pending) - count:
            return False
        if destination == first:
            return True
        # The complete records move as units, including normalized PCM,
        # original geometry, tags and finite loops. Current playback is
        # never part of this permutation, even after synchronization.
        pending = tuple(voice.pending)
        moved = pending[first:stop]
        remaining = pending[:first] + pending[stop:]
        voice.pending.clear()
        voice.pending.extend(remaining[:destination] + moved + remaining[destination:])
        return True

    def trim_queued_region(self, handle: int, index: int, first: int, last: int) -> bool:
        """Narrow a still-pending record in its original source coordinates."""
        voice = self._completion_voice(handle)
        if (voice is None or any(type(v) is not int for v in (index, first, last))
                or not 0 <= index < MAX_PENDING_BUFFERS
                or not 0 <= first < last <= MAX_BUFFER_FRAMES):
            return False
        self.sync()
        if index >= len(voice.pending):
            return False
        pcm, frames, tag, source_format, plan, play = voice.pending[index]
        if not play.first <= first < last <= play.last:
            return False
        start, stop = first - play.first, last - play.first
        if plan is not None:
            loop_start, loop_end, repeats = plan
            if not start <= loop_start < loop_end <= stop:
                return False
            plan = (loop_start - start, loop_end - start, repeats)
        if start == 0 and stop == frames:
            return True
        voice.pending[index] = (
            pcm[start * BYTES_PER_FRAME:stop * BYTES_PER_FRAME],
            last - first, tag, source_format, plan,
            PlayRegionInfo(tag, play.original_frames, first, last))
        return True

    def set_queued_loop_plan(self, handle: int, index: int,
                             plan: tuple[int, int, int] | None) -> bool:
        """Replace only the selected still-pending buffer's finite loop."""
        voice = self._completion_voice(handle)
        if voice is None or type(index) is not int or not 0 <= index < MAX_PENDING_BUFFERS:
            return False
        if plan is not None:
            if type(plan) is not tuple or len(plan) != 3 or any(type(v) is not int for v in plan):
                return False
            start, end, repeats = plan
            if not (0 <= start < end <= MAX_BUFFER_FRAMES and 1 <= repeats < LOOP_INFINITE):
                return False
        self.sync()
        if index >= len(voice.pending):
            return False
        pcm, frames, tag, source_format, _, play = voice.pending[index]
        # The loop is relative to the retained play interval, not the
        # original supplied extent. Never modify a promoted current buffer.
        if plan is not None and plan[1] > frames:
            return False
        voice.pending[index] = (pcm, frames, tag, source_format, plan, play)
        return True

    def set_queued_playback_plan(self, handle: int, edits: tuple) -> bool:
        """Atomically narrow and replace loop plans of distinct pending records."""
        voice = self._completion_voice(handle)
        if voice is None or type(edits) is not tuple or not 1 <= len(edits) <= MAX_PENDING_BUFFERS:
            return False
        indices = set()
        for edit in edits:
            if type(edit) is not tuple or len(edit) != 6 or any(type(v) is not int for v in edit):
                return False
            index, first, last, start, end, repeats = edit
            if (not 0 <= index < MAX_PENDING_BUFFERS or index in indices
                    or not 0 <= first < last <= MAX_BUFFER_FRAMES):
                return False
            if repeats == 0:
                if start or end:
                    return False
            elif not (0 <= start < end <= last - first and 1 <= repeats < LOOP_INFINITE):
                return False
            indices.add(index)
        self.sync()
        # Validate all target identities and retained source intervals before
        # performing any edit. Pending indices are resolved after promotion.
        pending = list(voice.pending)
        for index, first, last, start, end, repeats in edits:
            if index >= len(pending):
                return False
            pcm, frames, tag, source_format, old_plan, play = pending[index]
            if not play.first <= first < last <= play.last:
                return False
            plan = (start, end, repeats) if repeats else None
            if first == play.first and last == play.last and plan == old_plan:
                continue
            lo, hi = first - play.first, last - play.first
            pending[index] = (pcm[lo * BYTES_PER_FRAME:hi * BYTES_PER_FRAME],
                              last - first, tag, source_format, plan,
                              PlayRegionInfo(tag, play.original_frames, first, last))
        voice.pending.clear()
        voice.pending.extend(pending)
        return True

    def stop_voice(self, handle: int) -> bool:
        """Cancel current and pending PCM, retaining controls and history."""
        voice = self.voices.get(handle) if type(handle) is int else None
        if voice is None:
            return False
        self.sync()
        voice.pending.clear()
        voice.active = False
        voice.loop = False
        voice.loop_remaining = 0
        voice.loop_start, voice.loop_end = 0, voice.frames
        # The last length and rational cursor remain observable, but the
        # stopped sample data and uncompleted tag are no longer retained.
        voice.pcm = b""
        voice.tag = 0
        voice.source_format = None
        voice.play_region = None
        return True

    def seek_voice(self, handle: int, position: int, phase: int = 0) -> bool:
        """Reposition the active buffer without pretending PCM was consumed.

        The requested rational cursor belongs to the buffer current *after*
        synchronization. Its endpoint is excluded, even for one-shots.
        A loop's intro may be revisited but its unused suffix cannot be.
        """
        return self.seek_voice_group(((handle, position, phase, 0),))

    def seek_voice_group(self, records) -> bool:
        """Reposition distinct live voices together, or change no direct cursor.

        Validate the static records first. Synchronization may finish or
        promote buffers, so all dynamic bounds must be checked afterwards
        before applying even the first requested cursor.
        """
        if not isinstance(records, (tuple, list)) or not 1 <= len(records) <= MAX_VOICES:
            return False
        plans, seen = [], set()
        for record in records:
            if (not isinstance(record, (tuple, list)) or len(record) != 4
                    or any(type(value) is not int for value in record)):
                return False
            handle, position, phase, reserved = record
            voice = self._completion_voice(handle)
            if (voice is None or handle in seen or reserved != 0
                    or not 0 <= position < MAX_BUFFER_FRAMES
                    or not 0 <= phase < SAMPLE_RATE):
                return False
            seen.add(handle)
            plans.append((voice, position, phase))
        self.sync()
        if any(not voice.active or position >= (voice.loop_end if voice.loop else voice.frames)
               for voice, position, _ in plans):
            return False
        for voice, position, phase in plans:
            voice.position, voice.phase = position, phase
        return True

    @staticmethod
    def _ramp_gain(start: int, target: int, duration: int, elapsed: int) -> int:
        return (start * (duration - elapsed) + target * elapsed + duration // 2) // duration

    @staticmethod
    def _ramp_matrix_coefficient(start: int, target: int, duration: int, elapsed: int) -> int:
        # Coefficients can be negative, unlike the unsigned gain envelopes.
        # Round the signed interpolated value to nearest, ties away from zero.
        weighted = start * (duration - elapsed) + target * elapsed
        magnitude = (abs(weighted) + duration // 2) // duration
        return -magnitude if weighted < 0 else magnitude

    def _advance(self, voice: AudioVoice, output_frames: int) -> None:
        # Gain automation uses the output clock, independently of the source
        # cursor. Bulk jumps (including skipped capture frames) use the same
        # calculation as a sequence of individual output frames.
        if voice.volume_ramp is not None:
            start, target, duration, elapsed = voice.volume_ramp
            elapsed += output_frames
            if elapsed >= duration:
                voice.volume = target
                voice.volume_ramp = None
            else:
                voice.volume = self._ramp_gain(start, target, duration, elapsed)
                voice.volume_ramp = (start, target, duration, elapsed)
        if voice.channel_volume_ramp is not None:
            starts, targets, duration, elapsed = voice.channel_volume_ramp
            elapsed += output_frames
            if elapsed >= duration:
                voice.channel_volumes = targets
                voice.channel_volume_ramp = None
            else:
                voice.channel_volumes = tuple(
                    self._ramp_gain(start, target, duration, elapsed)
                    for start, target in zip(starts, targets))
                voice.channel_volume_ramp = (starts, targets, duration, elapsed)
        if voice.output_matrix_ramp is not None:
            starts, targets, duration, elapsed = voice.output_matrix_ramp
            elapsed += output_frames
            if elapsed >= duration:
                voice.output_matrix = targets
                voice.output_matrix_ramp = None
            else:
                voice.output_matrix = tuple(
                    self._ramp_matrix_coefficient(start, target, duration, elapsed)
                    for start, target in zip(starts, targets))
                voice.output_matrix_ramp = (starts, targets, duration, elapsed)
        if any(voice.aux_send_ramps):
            currents, ramps = [], []
            for current, ramp in zip(voice.aux_sends, voice.aux_send_ramps):
                if ramp is not None:
                    start, target, duration, elapsed = ramp
                    elapsed += output_frames
                    if elapsed >= duration:
                        current, ramp = target, None
                    else:
                        current = self._ramp_gain(start, target, duration, elapsed)
                        ramp = (start, target, duration, elapsed)
                currents.append(current)
                ramps.append(ramp)
            voice.aux_sends, voice.aux_send_ramps = tuple(currents), tuple(ramps)
        # Rate automation advances on the same output clock even when
        # idle, delayed or paused. Retain the old envelope for cursor
        # integration: a rendered frame uses its rate before advancing.
        rate, ramp = voice.source_rate, voice.source_rate_ramp
        if ramp is not None:
            start, target, duration, elapsed = ramp
            elapsed += output_frames
            if elapsed >= duration:
                voice.source_rate = target
                voice.source_rate_ramp = None
            else:
                voice.source_rate = self._ramp_gain(start, target, duration, elapsed)
                voice.source_rate_ramp = (start, target, duration, elapsed)
        # Only the portion of a bulk advance after the gate opens can
        # consume PCM. The gate itself elapses even while paused or idle.
        delayed = min(voice.start_delay, output_frames)
        voice.start_delay -= delayed
        output_frames -= delayed
        if not output_frames or not voice.active or voice.paused:
            return
        # A rational source cursor with denominator SAMPLE_RATE makes
        # repeated one-frame advances and a bulk clock jump identical.
        initial_phase = voice.phase
        frames, phase = divmod(initial_phase + _rate_units(rate, ramp, delayed, output_frames),
                               SAMPLE_RATE)
        # Each iteration either consumes the remaining source advance
        # inside one buffer or retires one buffer. Finite loops are counted
        # arithmetically, including those promoted from the pending FIFO.
        crossed = 0
        while True:
            remaining = _remaining_source_frames(voice)
            if remaining is None or frames < remaining:
                position, wraps = _loop_position(voice.position + frames, voice)
                if voice.loop_remaining is not None:
                    voice.loop_remaining -= wraps
                    voice.loop = voice.loop_remaining != 0
                voice.consumed_frames = min(COUNTER_MAX, voice.consumed_frames + frames)
                voice.phase = phase
                voice.position = position
                return
            voice.loop_remaining = 0
            voice.loop = False
            frames -= remaining
            crossed += remaining
            voice.consumed_frames = min(COUNTER_MAX, voice.consumed_frames + remaining)
            voice.completed_buffers = min(COUNTER_MAX, voice.completed_buffers + 1)
            # Locate the earliest output-frame boundary that consumed this
            # many whole source frames, even inside a bulk capture skip.
            required = crossed * SAMPLE_RATE - initial_phase
            if ramp is None:
                elapsed = (required + rate - 1) // rate
            else:
                # The integrated rounded rates are strictly increasing
                # (every supported rate is positive). Locate the first
                # boundary reaching the required source units without
                # walking the skipped output frames.
                left, right = 1, output_frames
                while left < right:
                    middle = (left + right) // 2
                    if _rate_units(rate, ramp, delayed, middle) >= required:
                        right = middle
                    else:
                        left = middle + 1
                elapsed = left
            boundary = min(COUNTER_MAX, self.rendered + delayed + elapsed)
            if len(voice.completions) == MAX_COMPLETIONS:
                voice.completion_dropped = min(COUNTER_MAX, voice.completion_dropped + 1)
            voice.completions.append((voice.completed_buffers, voice.tag, boundary,
                                      voice.consumed_frames))
            if not voice.pending:
                voice.position = voice.frames
                voice.active = False
                voice.source_format = None
                voice.play_region = None
                voice.phase = 0
                return
            pcm, length, tag, source_format, region, play = voice.pending.popleft()
            voice.start(pcm, length, tag=tag, source_format=source_format, loop_region=region, play_region=play)

    def _advance_device_volume(self, frames: int) -> None:
        if self.device_volume_ramp is None:
            return
        start, target, duration, elapsed = self.device_volume_ramp
        elapsed += frames
        if elapsed >= duration:
            self.device_volume = target
            self.device_volume_ramp = None
        else:
            self.device_volume = self._ramp_gain(start, target, duration, elapsed)
            self.device_volume_ramp = (start, target, duration, elapsed)

    def _advance_device_matrix(self, frames: int) -> None:
        if self.device_matrix_ramp is None:
            return
        starts, targets, duration, elapsed = self.device_matrix_ramp
        elapsed += frames
        if elapsed >= duration:
            self.device_matrix = targets
            self.device_matrix_ramp = None
        else:
            self.device_matrix = tuple(
                self._ramp_matrix_coefficient(start, target, duration, elapsed)
                for start, target in zip(starts, targets))
            self.device_matrix_ramp = (starts, targets, duration, elapsed)

    def _advance_mix_buses(self, frames: int) -> None:
        for bus, ramp in enumerate(self.mix_bus_ramps):
            if ramp is None:
                continue
            start, target, duration, elapsed = ramp
            elapsed += frames
            if elapsed >= duration:
                self.mix_bus_volumes[bus] = target
                self.mix_bus_ramps[bus] = None
            else:
                self.mix_bus_volumes[bus] = self._ramp_gain(start, target, duration, elapsed)
                self.mix_bus_ramps[bus] = (start, target, duration, elapsed)

        for bus, ramp in enumerate(self.mix_bus_matrix_ramps):
            if ramp is None:
                continue
            starts, targets, duration, elapsed = ramp
            elapsed += frames
            if elapsed >= duration:
                self.mix_bus_matrices[bus] = targets
                self.mix_bus_matrix_ramps[bus] = None
            else:
                self.mix_bus_matrices[bus] = tuple(
                    self._ramp_matrix_coefficient(start, target, duration, elapsed)
                    for start, target in zip(starts, targets))
                self.mix_bus_matrix_ramps[bus] = (starts, targets, duration, elapsed)

    def _mix_frame(self) -> None:
        bus_left = [0] * MIX_BUS_COUNT
        bus_right = [0] * MIX_BUS_COUNT
        for voice in self.voices.values():
            if voice.active and not voice.paused and not voice.start_delay and voice.frames:
                sample_left, sample_right = _voice_frame(voice)
                routed_left, routed_right = _route_frame(
                    sample_left, sample_right, voice.output_matrix, voice.volume, voice.channel_volumes)
                bus_left[voice.mix_bus] += routed_left
                bus_right[voice.mix_bus] += routed_right
                # One source evaluation and one advancement, with independent
                # send rounding before each destination's unclipped sum.
                for bus, gain in enumerate(voice.aux_sends):
                    if gain:
                        bus_left[bus] += _scale(routed_left, gain)
                        bus_right[bus] += _scale(routed_right, gain)
            self._advance(voice, 1)
        # Sum the routed voices within each bus, apply its matrix and
        # gain before one rounding per output, then sum unclipped buses.
        # Identity matrices preserve the existing mix-bus arithmetic.
        left = right = 0
        for bus, gain in enumerate(self.mix_bus_volumes):
            l, r = bus_left[bus], bus_right[bus]
            matrix = self.mix_bus_matrices[bus]
            if matrix != OUTPUT_MATRIX_IDENTITY:
                l, r = _route_frame(l, r, matrix, gain, (VOLUME_UNITY, VOLUME_UNITY))
            elif gain != VOLUME_UNITY:
                l, r = _scale(l, gain), _scale(r, gain)
            capture = self.bus_captures[bus]
            if capture is not None:
                # The bounded voice count and matrices keep each bus sample
                # well within signed 32 bits; do not clip before the device sum.
                capture += BUS_CAPTURE_FRAME.pack(l, r)
                overflow = len(capture) - MAX_CAPTURE_FRAMES * BUS_CAPTURE_FRAME.size
                if overflow > 0:
                    del capture[:overflow]
            left += l
            right += r
        self._advance_mix_buses(1)
        # Route the complete unclipped mix, composing signed coefficients
        # and device gain before one rounding. Identity preserves prior arithmetic.
        if self.device_matrix != OUTPUT_MATRIX_IDENTITY:
            left, right = _route_frame(left, right, self.device_matrix, self.device_volume,
                                       (VOLUME_UNITY, VOLUME_UNITY))
        elif self.device_volume != VOLUME_UNITY:
            left = _scale(left, self.device_volume)
            right = _scale(right, self.device_volume)
        self._advance_device_volume(1)
        self._advance_device_matrix(1)
        self.capture += (_saturate(left).to_bytes(2, "little", signed=True)
                         + _saturate(right).to_bytes(2, "little", signed=True))
        overflow = len(self.capture) - MAX_CAPTURE_FRAMES * BYTES_PER_FRAME
        if overflow > 0:
            del self.capture[:overflow]
        self.rendered += 1

    def _due(self) -> int:
        target = int(self.now()) * SAMPLE_RATE // MICROSECONDS_PER_SECOND
        return max(0, target - self.rendered)

    def sync(self) -> int:
        """Render every frame the guest clock says should have played."""
        due = self._due()
        if not due:
            return 0
        # Frames older than the capture window are only counted: a long jump in
        # guest time must not cost one Python iteration per skipped frame.
        skipped = max(0, due - MAX_CAPTURE_FRAMES)
        if skipped:
            for voice in self.voices.values():
                self._advance(voice, skipped)
            self._advance_device_volume(skipped)
            self._advance_device_matrix(skipped)
            self._advance_mix_buses(skipped)
            self.rendered += skipped
            due -= skipped
        for _ in range(due):
            self._mix_frame()
        return skipped + due

    def position(self, handle: int) -> int:
        """Whole source cursor, or ``-1`` for an unknown handle."""
        self.sync()
        voice = self.voices.get(handle)
        return -1 if voice is None else voice.played

    def state(self, handle: int) -> VoiceState | None:
        """Synchronize once and observe the cursor, queue and lifetime totals."""
        voice = self.voices.get(handle) if type(handle) is int else None
        if voice is None:
            return None
        self.sync()
        return self._voice_state_snapshot(voice)

    @staticmethod
    def _voice_state_snapshot(voice):
        flags = ((VOICE_ACTIVE if voice.active else 0)
                 | (VOICE_PAUSED if voice.paused else 0)
                 | (VOICE_LOOPING if voice.loop else 0)
                 | (VOICE_DELAYED if voice.start_delay else 0))
        return VoiceState(flags, len(voice.pending), voice.frames, voice.played,
                          voice.phase, voice.source_rate, voice.start_delay,
                          voice.resampling_mode, voice.consumed_frames,
                          voice.completed_buffers)

    def voice_group_state(self) -> tuple[int, tuple[VoiceState | None, ...]]:
        """One reached frame and all eight handle-indexed optional state records."""
        self.sync()
        return self.rendered, tuple(self._voice_state_snapshot(self.voices[handle])
                                    if handle in self.voices else None
                                    for handle in range(1, MAX_VOICES + 1))

    def queue_state(self, handle: int) -> VoiceQueueState | None:
        """Synchronize once, then observe active and pending buffer metadata."""
        voice = self.voices.get(handle) if type(handle) is int else None
        if voice is None:
            return None
        self.sync()
        current = (voice.tag, voice.frames) if voice.active else None
        loop = ((voice.loop_start, voice.loop_end,
                 LOOP_INFINITE if voice.loop_remaining is None else voice.loop_remaining)
                if voice.active and voice.loop else None)
        return VoiceQueueState(current,
                               tuple((tag, frames) for _, frames, tag, _format, _region, _play in voice.pending), loop)

    def voice_source_formats(self, handle: int) -> VoiceSourceFormats | None:
        """Describe admitted formats of live buffers, not normalized mixer storage."""
        voice = self._completion_voice(handle)
        if voice is None:
            return None
        self.sync()
        current = (SourceBufferInfo(voice.tag, voice.frames, voice.source_format)
                   if voice.active else None)
        pending = tuple(SourceBufferInfo(tag, frames, source_format)
                        for _, frames, tag, source_format, _region, _play in voice.pending)
        return VoiceSourceFormats(current, pending)

    def voice_play_regions(self, handle: int) -> VoicePlayRegions | None:
        """Observe the original extent and selected interval of each live buffer."""
        voice = self._completion_voice(handle)
        if voice is None:
            return None
        self.sync()
        return VoicePlayRegions(voice.play_region if voice.active else None,
                                tuple(play for _, _, _, _, _, play in voice.pending))

    def voice_loop_plan(self, handle: int) -> VoiceLoopPlan | None:
        """Observe each live loop plan without consuming completion records."""
        voice = self._completion_voice(handle)
        if voice is None:
            return None
        self.sync()
        loop = ((voice.loop_start, voice.loop_end,
                 LOOP_INFINITE if voice.loop_remaining is None else voice.loop_remaining)
                if voice.active and voice.loop else None)
        current = LoopBufferInfo(voice.tag, voice.frames, loop) if voice.active else None
        pending = tuple(LoopBufferInfo(tag, frames, region)
                        for _, frames, tag, _, region, _play in voice.pending)
        return VoiceLoopPlan(current, pending)

    def voice_playback_horizon(self, handle: int) -> VoicePlaybackHorizon | None:
        """Observe the drain boundary if the captured playback controls persist.

        Source distance is rational in source frames even across queued
        loops. The output distance includes the current start gate and
        the rest of the output-clock rate ramp, but not a future edit.
        No timeline or buffer is advanced beyond the synchronized instant.
        """
        voice = self._completion_voice(handle)
        if voice is None:
            return None
        self.sync()
        flags = ((VOICE_ACTIVE if voice.active else 0)
                 | (VOICE_PAUSED if voice.paused else 0)
                 | (VOICE_LOOPING if voice.loop else 0)
                 | (VOICE_DELAYED if voice.start_delay else 0))
        frame = self.rendered
        pending = len(voice.pending)
        if not voice.active:
            return VoicePlaybackHorizon(frame, flags, pending, 0, SAMPLE_RATE, 0, 0)
        remaining = _remaining_source_frames(voice)
        if remaining is None:
            return VoicePlaybackHorizon(
                frame, flags | HORIZON_SOURCE_UNBOUNDED | HORIZON_OUTPUT_UNBOUNDED,
                pending, 0, SAMPLE_RATE, COUNTER_MAX, COUNTER_MAX)
        for _, length, _tag, _format, plan, _play in voice.pending:
            remaining += length
            if plan is not None:
                start, end, repeats = plan
                remaining += (end - start) * repeats
        units = remaining * SAMPLE_RATE - voice.phase
        whole, fraction = divmod(units, SAMPLE_RATE)
        if voice.paused:
            return VoicePlaybackHorizon(
                frame, flags | HORIZON_OUTPUT_UNBOUNDED, pending,
                fraction, SAMPLE_RATE, whole, COUNTER_MAX)
        # Every admitted rate is at least MIN_SOURCE_RATE, so this is a
        # finite inclusive bound even for a maximum-length repeated queue.
        # Locate the earliest positive output interval that consumes the
        # remaining rational distance, with the ramp advanced during delay.
        delay = voice.start_delay
        rate, ramp = voice.source_rate, voice.source_rate_ramp
        if ramp is None:
            elapsed = (units + rate - 1) // rate
        else:
            left, right = 1, (units + MIN_SOURCE_RATE - 1) // MIN_SOURCE_RATE
            while left < right:
                middle = (left + right) // 2
                if _rate_units(rate, ramp, delay, middle) >= units:
                    right = middle
                else:
                    left = middle + 1
            elapsed = left
        return VoicePlaybackHorizon(frame, flags, pending, fraction, SAMPLE_RATE, whole,
                                    delay + elapsed)

    def voice_automation_state(self, handle: int) -> VoiceAutomationState | None:
        """Take one coherent snapshot of the four independent voice ramps."""
        voice = self._completion_voice(handle)
        if voice is None:
            return None
        self.sync()
        return VoiceAutomationState(
            self.rendered,
            _automation_ramp(voice.volume, voice.volume_ramp),
            _automation_ramp(voice.channel_volumes, voice.channel_volume_ramp),
            _automation_ramp(voice.output_matrix, voice.output_matrix_ramp),
            _automation_ramp(voice.source_rate, voice.source_rate_ramp))

    def _completion_voice(self, handle: int):
        return self.voices.get(handle) if type(handle) is int else None

    def completions(self, handle: int):
        """Observe unread completion records without consuming them."""
        voice = self._completion_voice(handle)
        if voice is None:
            return None
        self.sync()
        return tuple(voice.completions)

    def completion_stats(self, handle: int) -> tuple[int, int] | None:
        """Return unread count and cumulative overflow loss."""
        voice = self._completion_voice(handle)
        if voice is None:
            return None
        self.sync()
        return len(voice.completions), voice.completion_dropped

    def read_completions(self, handle: int, capacity: int, consumer, *, consume=True) -> int:
        """Deliver a bounded FIFO prefix; optionally consume after publication."""
        voice = self._completion_voice(handle)
        if voice is None or type(capacity) is not int or not 1 <= capacity <= MAX_COMPLETIONS:
            return 0
        self.sync()
        records = tuple(islice(voice.completions, capacity))
        if not records:
            return 0
        consumer(records)
        if consume:
            for _ in records:
                voice.completions.popleft()
        return len(records)

    def acknowledge_completions(self, handle: int, records: tuple) -> bool:
        """Remove exactly a matching unread prefix at the synchronized boundary."""
        voice = self._completion_voice(handle)
        if (voice is None or type(records) is not tuple
                or not 1 <= len(records) <= MAX_COMPLETIONS
                or any(type(row) is not tuple or len(row) != 4
                       or any(type(v) is not int or not 0 <= v <= COUNTER_MAX for v in row)
                       for row in records)):
            return False
        self.sync()
        if tuple(islice(voice.completions, len(records))) != records:
            return False
        for _ in records:
            voice.completions.popleft()
        return True

    def read_completion(self, handle: int, consumer) -> bool:
        """Deliver the oldest record, consuming it only after the sink returns."""
        return bool(self.read_completions(handle, 1, lambda records: consumer(records[0])))

    def frames_rendered(self) -> int:
        self.sync()
        return self.rendered

    def capture_range(self) -> tuple[int, int]:
        """Synchronize and describe the half-open absolute retained frame range."""
        self.sync()
        return self.rendered - len(self.capture) // BYTES_PER_FRAME, self.rendered

    def read_capture(self, first: int, frames: int) -> bytes | None:
        """Snapshot a complete retained frame interval, without consuming it."""
        if (type(first) is not int or type(frames) is not int
                or not 1 <= frames <= MAX_CAPTURE_FRAMES
                or not 0 <= first <= COUNTER_MAX - frames):
            return None
        begin, end = self.capture_range()
        if first < begin or first + frames > end:
            return None
        offset = (first - begin) * BYTES_PER_FRAME
        return bytes(self.capture[offset:offset + frames * BYTES_PER_FRAME])

    def capture_pcm(self) -> bytes:
        """Return the captured frames as interleaved little-endian s16."""
        return bytes(self.capture)


# Format suffixes match the untagged imports. The empty suffix is stereo s16.
_SURROUND_WIDE_FORMATS = tuple(
    (prefix + suffix, channels, width, floating)
    for prefix, channels in (("Surround51", SURROUND_51), ("Surround71", SURROUND_71))
    for suffix, width, floating in (("U8", 1, False), ("S24", 3, False),
                                    ("S32", 4, False), ("F32", 4, True),
                                    ("F64", 8, True)))
_TAGGED_FORMATS = (("", CHANNELS, 2, False), ("Mono", 1, 2, False),
                   ("U8", CHANNELS, 1, False), ("MonoU8", 1, 1, False),
                   ("S24", CHANNELS, 3, False), ("MonoS24", 1, 3, False),
                   ("S32", CHANNELS, 4, False), ("MonoS32", 1, 4, False),
                   ("F32", CHANNELS, 4, True), ("MonoF32", 1, 4, True),
                   ("F64", CHANNELS, 8, True), ("MonoF64", 1, 8, True),
                   ("Surround51", SURROUND_51, 2, False),
                   ("Surround71", SURROUND_71, 2, False)) + _SURROUND_WIDE_FORMATS

_PLANAR_FORMATS = (("Planar", CHANNELS, 2, False),
                   ("PlanarSurround51", SURROUND_51, 2, False),
                   ("PlanarSurround71", SURROUND_71, 2, False),
                   ("PlanarU8", CHANNELS, 1, False), ("PlanarS24", CHANNELS, 3, False),
                   ("PlanarS32", CHANNELS, 4, False), ("PlanarF32", CHANNELS, 4, True),
                   ("PlanarF64", CHANNELS, 8, True)) + tuple(
                       ("Planar" + suffix, channels, width, floating)
                       for suffix, channels, width, floating in _SURROUND_WIDE_FORMATS)


# Reuse the published GetVoiceSourceFormats fields as admission selectors.
_REGION_FORMATS = frozenset(
    SourceFormat(ch, width, SOURCE_FLOAT if floating else SOURCE_U8 if width == 1 else SOURCE_SIGNED,
                 layout)
    for formats, layout in ((_TAGGED_FORMATS, SOURCE_INTERLEAVED), (_PLANAR_FORMATS, SOURCE_PLANAR))
    for _, ch, width, floating in formats)


AUDIO_SYMBOLS = ("CreateVoice", "ReleaseVoice", "SubmitBuffer",
                 "QueueBuffer", "SubmitMonoBuffer", "QueueMonoBuffer",
                 "GetVoiceLoopPlan", "SetVoiceQueuedLoopPlan", "SetVoiceQueuedPlaybackPlan", "MoveVoiceQueuedRange", "TrimVoiceQueuedRegion", "GetVoicePlayRegions", "SubmitPCMRegion", "QueuePCMRegion",
                 "SubmitU8Buffer", "QueueU8Buffer", "SubmitMonoU8Buffer", "QueueMonoU8Buffer",
                 "SubmitS24Buffer", "QueueS24Buffer", "SubmitMonoS24Buffer", "QueueMonoS24Buffer",
                 "SubmitS32Buffer", "QueueS32Buffer", "SubmitMonoS32Buffer", "QueueMonoS32Buffer",
                 "SubmitF32Buffer", "QueueF32Buffer", "SubmitMonoF32Buffer", "QueueMonoF32Buffer",
                 "SubmitF64Buffer", "QueueF64Buffer", "SubmitMonoF64Buffer", "QueueMonoF64Buffer",
                 "SubmitSurround51Buffer", "QueueSurround51Buffer",
                 "SubmitSurround71Buffer", "QueueSurround71Buffer",
                 "SetDeviceVolume", "SetDeviceVolumeRamp", "GetDeviceVolume", "GetDeviceAutomationState",
                 "SetDeviceMatrix", "SetDeviceMatrixRamp", "GetDeviceMatrixAutomationState",
                 "SetVoiceBus", "GetVoiceBus", "SetVoiceAuxSends", "GetVoiceAuxSendState", "SetVoiceAuxSendRamps", "GetVoiceAuxSendAutomationState", "SetVoiceRoutingProfile", "SetVoiceRoutingGroup", "GetVoiceRoutingGroupState", "SetMixBusVolume", "SetMixBusVolumeRamp", "GetMixBusState",
                 "SetMixBusMatrix", "SetMixBusMatrixRamp", "GetMixBusAutomationState",
                 "SetMixBusAutomationProfile", "GetMixBusAutomationProfileState",
                 "GetDeviceCaptureRange", "ReadDeviceCapture",
                 "SetMixBusCaptureEnabled", "GetMixBusCaptureRange", "ReadMixBusCapture",
                 "SetVoiceVolume", "SetVoiceVolumeRamp", "SetVoiceChannelVolumes",
                 "SetVoiceChannelVolumeRamp", "SetVoiceOutputMatrix", "GetVoiceOutputMatrix",
                 "SetVoiceOutputMatrixRamp", "SetVoiceAutomationProfile",
                 "SetVoicePaused", "SetVoiceSampleRate", "SetVoiceSampleRateRamp",
                 "SetVoiceResamplingMode", "SetVoiceLoopRegion", "SetVoiceStartDelay", "VoicePosition",
                 "SetVoicePlaybackGates", "GetVoiceGroupState",
                 "FramesRendered", "GetVoiceState", "GetVoiceQueueState", "GetVoiceSourceFormats", "GetVoiceAutomationState", "GetVoicePlaybackHorizon",
                 "ReadVoiceCompletion", "ReadVoiceCompletions", "PeekVoiceCompletions", "AcknowledgeVoiceCompletions", "GetVoiceCompletionStats", "FlushVoiceQueue", "CancelVoiceQueuedRange", "CancelVoiceQueuedTag", "StopVoice",
                 "SetVoicePosition", "SetVoicePositionGroup", "SetVoiceLoopCount", "VoiceLoopCount") + tuple(
                     f"{action}{suffix}Buffer"
                     for suffix, *_format in _SURROUND_WIDE_FORMATS for action in ("Submit", "Queue")) + tuple(
                     f"{action}{suffix}TaggedBuffer"
                     for suffix, *_format in _TAGGED_FORMATS for action in ("Submit", "Queue")) + tuple(
                     f"{action}{suffix}{tagged}Buffer"
                     for suffix, *_format in _PLANAR_FORMATS
                     for action in ("Submit", "Queue") for tagged in ("", "Tagged")) + tuple(
                     f"{action}{suffix}LoopedBuffer"
                     for suffix, *_format in (*_TAGGED_FORMATS, *_PLANAR_FORMATS)
                     for action in ("Submit", "Queue"))


def audio_services(device: AudioDevice, memory):
    """Return the ``(dll, symbol)`` mapping for the synthetic audio API."""
    def create_voice(*_args):
        return device.create_voice()

    def release_voice(handle=0, *_rest):
        return 1 if device.release_voice(handle) else 0

    def read_pcm(address, frames, channels=CHANNELS, sample_bytes=2):
        if memory is None or type(frames) is not int or not 0 < frames <= MAX_BUFFER_FRAMES:
            return None
        try:
            return memory.read(address, frames * channels * sample_bytes)
        except MemoryFault:
            return None

    def submit_buffer(handle=0, address=0, frames=0, loop=0, *_rest):
        pcm = read_pcm(address, frames)
        return int(pcm is not None and device.submit(handle, pcm, frames, bool(loop & 1)))

    def queue_buffer(handle=0, address=0, frames=0, *_rest):
        pcm = read_pcm(address, frames)
        return int(pcm is not None and device.queue(handle, pcm, frames))

    def read_planes(table, frames, channels, sample_bytes=2):
        try:
            addresses = struct.unpack("<" + "Q"*channels,
                                      memory.read(table, 8*channels))
            if any(address == 0 for address in addresses):
                return None
            # Copy every full plane, including an omitted LFE, before
            # admission advances the clock. Aliased planes are legal.
            return tuple(memory.read(address, sample_bytes*frames) for address in addresses)
        except MemoryFault:
            return None

    def looped_pcm(submit, channels, sample_bytes=2, floating=False, planar=False):
        def service(handle=0, address=0, frames=0, descriptor=0, *_rest):
            if (memory is None or device._completion_voice(handle) is None
                    or type(address) is not int or not 0 < address <= COUNTER_MAX
                    or type(descriptor) is not int or not 0 < descriptor <= COUNTER_MAX
                    or type(frames) is not int or not 1 <= frames <= MAX_BUFFER_FRAMES):
                return 0
            try:
                tag, start, end, repeats, reserved = LOOP_ADMISSION_LAYOUT.unpack(
                    memory.read(descriptor, LOOP_ADMISSION_LAYOUT.size))
            except MemoryFault:
                return 0
            if reserved or not 0 <= start < end <= frames or not 1 <= repeats < LOOP_INFINITE:
                return 0
            plan = (start, end, repeats)
            if planar:
                planes = read_planes(address, frames, channels, sample_bytes)
                action = device.submit_planar if submit else device.queue_planar
                return int(planes is not None and action(
                    handle, planes, frames, sample_bytes=sample_bytes,
                    float32=floating and sample_bytes == 4,
                    float64=floating and sample_bytes == 8,
                    tag=tag, loop_region=plan))
            pcm = read_pcm(address, frames, channels, sample_bytes)
            action = device.submit if submit else device.queue
            return int(pcm is not None and action(
                handle, pcm, frames, channels=channels, sample_bytes=sample_bytes,
                float32=floating and sample_bytes == 4,
                float64=floating and sample_bytes == 8, tag=tag, loop_region=plan))
        return service

    def region_pcm(submit):
        def service(handle=0, address=0, frames=0, descriptor=0, *_rest):
            if (memory is None or device._completion_voice(handle) is None
                    or type(address) is not int or not 0 < address <= COUNTER_MAX
                    or type(descriptor) is not int or not 0 < descriptor <= COUNTER_MAX
                    or type(frames) is not int or not 1 <= frames <= MAX_BUFFER_FRAMES):
                return 0
            try:
                tag, channels, width, encoding, layout, first, last, start, end, repeats, reserved = (
                    REGION_ADMISSION_LAYOUT.unpack(memory.read(descriptor, REGION_ADMISSION_LAYOUT.size)))
            except MemoryFault:
                return 0
            if (reserved or SourceFormat(channels, width, encoding, layout) not in _REGION_FORMATS
                    or not 0 <= first < last <= frames):
                return 0
            if repeats:
                if not 0 <= start < end <= last-first or repeats == LOOP_INFINITE:
                    return 0
                plan = (start, end, repeats)
            else:
                if start or end:
                    return 0
                plan = None
            if layout == SOURCE_PLANAR:
                planes = read_planes(address, frames, channels, width)
                action = device.submit_planar if submit else device.queue_planar
                return int(planes is not None and action(
                    handle, planes, frames, sample_bytes=width,
                    float32=encoding == SOURCE_FLOAT and width == 4,
                    float64=encoding == SOURCE_FLOAT and width == 8,
                    tag=tag, loop_region=plan, play_region=(first, last)))
            pcm = read_pcm(address, frames, channels, width)
            action = device.submit if submit else device.queue
            return int(pcm is not None and action(
                handle, pcm, frames, channels=channels, sample_bytes=width,
                float32=encoding == SOURCE_FLOAT and width == 4,
                float64=encoding == SOURCE_FLOAT and width == 8,
                tag=tag, loop_region=plan, play_region=(first, last)))
        return service

    def tagged_pcm(action, channels, sample_bytes, floating):
        def service(handle=0, address=0, frames=0, tag=0, *_rest):
            if type(tag) is not int or not 0 <= tag <= COUNTER_MAX:
                return 0
            pcm = read_pcm(address, frames, channels, sample_bytes)
            return int(pcm is not None and action(
                handle, pcm, frames, channels=channels, sample_bytes=sample_bytes,
                float32=floating and sample_bytes == 4,
                float64=floating and sample_bytes == 8, tag=tag))
        return service

    def planar_pcm(submit, channels, sample_bytes, floating, tagged):
        def service(handle=0, table=0, frames=0, argument=0, *_rest):
            if (memory is None or device._completion_voice(handle) is None
                    or type(table) is not int or not 0 < table <= COUNTER_MAX
                    or type(frames) is not int or not 0 < frames <= MAX_BUFFER_FRAMES
                    or ((tagged or submit)
                        and (type(argument) is not int or not 0 <= argument <= COUNTER_MAX))):
                return 0
            planes = read_planes(table, frames, channels, sample_bytes)
            if planes is None:
                return 0
            tag = argument if tagged else 0
            kwargs = dict(tag=tag, sample_bytes=sample_bytes,
                          float32=floating and sample_bytes == 4,
                          float64=floating and sample_bytes == 8)
            if submit:
                return int(device.submit_planar(handle, planes, frames,
                                               not tagged and bool(argument & 1), **kwargs))
            return int(device.queue_planar(handle, planes, frames, **kwargs))
        return service

    def submit_mono_buffer(handle=0, address=0, frames=0, loop=0, *_rest):
        pcm = read_pcm(address, frames, 1)
        return int(pcm is not None and
                   device.submit(handle, pcm, frames, bool(loop & 1), channels=1))

    def queue_mono_buffer(handle=0, address=0, frames=0, *_rest):
        pcm = read_pcm(address, frames, 1)
        return int(pcm is not None and device.queue(handle, pcm, frames, channels=1))

    def submit_pcm(channels, sample_bytes, *, float32=False, float64=False):
        def service(handle=0, address=0, frames=0, loop=0, *_rest):
            pcm = read_pcm(address, frames, channels, sample_bytes)
            return int(pcm is not None and device.submit(
                handle, pcm, frames, bool(loop & 1), channels=channels,
                sample_bytes=sample_bytes, float32=float32, float64=float64))
        return service

    def queue_pcm(channels, sample_bytes, *, float32=False, float64=False):
        def service(handle=0, address=0, frames=0, *_rest):
            pcm = read_pcm(address, frames, channels, sample_bytes)
            return int(pcm is not None and device.queue(
                handle, pcm, frames, channels=channels, sample_bytes=sample_bytes, float32=float32, float64=float64))
        return service

    def set_device_volume(volume=0, *_rest):
        return int(device.set_device_volume(volume))

    def set_device_volume_ramp(target=0, frames=0, *_rest):
        return int(device.set_device_volume_ramp(target, frames & 0xFFFFFFFF))

    def get_device_volume(*_rest):
        return device.get_device_volume()

    def automation_span(pointer, size, layout):
        if (memory is None or type(pointer) is not int or pointer <= 0
                or type(size) is not int or not 0 <= size <= COUNTER_MAX
                or (size & 0xFFFFFFFF) != layout.size):
            return False
        try:
            memory.check_write(pointer, layout.size)
        except MemoryFault:
            return False
        return True

    def bus_dword(value):
        return value & 0xFFFFFFFF if type(value) is int and 0 <= value <= COUNTER_MAX else None

    def set_voice_bus(handle=0, bus=0, *_rest):
        return int(device.set_voice_bus(handle, bus_dword(bus)))

    def get_voice_bus(handle=0, *_rest):
        bus = device.voice_bus(handle)
        return COUNTER_MAX if bus is None else bus

    def set_voice_aux_sends(handle=0, pointer=0, size=0, *_rest):
        size = bus_dword(size)
        if (device._completion_voice(handle) is None or memory is None
                or type(pointer) is not int or pointer <= 0
                or size != VOICE_AUX_SEND_LAYOUT.size):
            return 0
        try:
            gains = VOICE_AUX_SEND_LAYOUT.unpack(memory.read(pointer, size))
        except MemoryFault:
            return 0
        return int(device.set_voice_aux_sends(handle, gains))

    def get_voice_aux_send_state(handle=0, pointer=0, size=0, *_rest):
        if (device._completion_voice(handle) is None
                or not automation_span(pointer, size, VOICE_AUX_SEND_STATE_LAYOUT)):
            return 0
        state = device.voice_aux_send_state(handle)
        if state.frame > COUNTER_MAX:
            return 0
        memory.write(pointer, VOICE_AUX_SEND_STATE_LAYOUT.pack(
            state.frame, state.primary, 0, *state.gains))
        return 1

    def set_voice_aux_send_ramps(handle=0, pointer=0, size=0, *_rest):
        size = bus_dword(size)
        if (device._completion_voice(handle) is None or memory is None
                or type(pointer) is not int or pointer <= 0
                or size != VOICE_AUX_SEND_RAMP_LAYOUT.size):
            return 0
        try:
            values = VOICE_AUX_SEND_RAMP_LAYOUT.unpack(memory.read(pointer, size))
        except MemoryFault:
            return 0
        return int(device.set_voice_aux_send_ramps(handle, values[:4], values[4:]))

    def set_voice_routing_profile(handle=0, pointer=0, size=0, *_rest):
        size = bus_dword(size)
        if (device._completion_voice(handle) is None or memory is None
                or type(pointer) is not int or pointer <= 0
                or size != VOICE_ROUTING_PROFILE_LAYOUT.size):
            return 0
        try:
            primary, reserved, *values = VOICE_ROUTING_PROFILE_LAYOUT.unpack(
                memory.read(pointer, size))
        except MemoryFault:
            return 0
        if reserved:
            return 0
        return int(device.set_voice_routing_profile(handle, primary, values[:4], values[4:]))

    def set_voice_routing_group(pointer=0, count=0, *_rest):
        count = bus_dword(count)
        if (memory is None or type(pointer) is not int or pointer <= 0
                or count is None or not 1 <= count <= MAX_VOICES):
            return 0
        try:
            records = tuple(VOICE_ROUTING_GROUP_RECORD.iter_unpack(
                memory.read(pointer, count * VOICE_ROUTING_GROUP_RECORD.size)))
        except MemoryFault:
            return 0
        return int(device.set_voice_routing_group(records))

    def get_voice_routing_group_state(pointer=0, size=0, *_rest):
        if (memory is None or type(pointer) is not int or pointer <= 0
                or bus_dword(size) != VOICE_ROUTING_GROUP_BYTES):
            return 0
        try:
            memory.check_write(pointer, VOICE_ROUTING_GROUP_BYTES)
        except MemoryFault:
            return 0
        frame, states = device.voice_routing_group_state()
        if frame > COUNTER_MAX:
            return 0
        live = sum(1 << i for i, state in enumerate(states) if state is not None)
        raw = VOICE_GROUP_HEADER.pack(frame, live, 0) + b"".join(
            VOICE_ROUTING_GROUP_SLOT.pack(state.primary, 0, *state.current,
                                          *state.target, *state.remaining)
            if state is not None else bytes(VOICE_ROUTING_GROUP_SLOT.size)
            for state in states)
        memory.write(pointer, raw)
        return 1

    def get_voice_aux_send_automation_state(handle=0, pointer=0, size=0, *_rest):
        if (device._completion_voice(handle) is None
                or not automation_span(pointer, size, VOICE_AUX_SEND_AUTOMATION_LAYOUT)):
            return 0
        state = device.voice_aux_send_automation_state(handle)
        if state.frame > COUNTER_MAX:
            return 0
        memory.write(pointer, VOICE_AUX_SEND_AUTOMATION_LAYOUT.pack(
            state.frame, state.primary, 0, *state.current, *state.target, *state.remaining))
        return 1

    def set_mix_bus_volume(bus=0, target=0, *_rest):
        return int(device.set_mix_bus_volume(bus_dword(bus), bus_dword(target)))

    def set_mix_bus_volume_ramp(bus=0, target=0, frames=0, *_rest):
        return int(device.set_mix_bus_volume_ramp(
            bus_dword(bus), bus_dword(target), bus_dword(frames)))

    def get_mix_bus_state(bus=0, pointer=0, size=0, *_rest):
        bus = bus_dword(bus)
        if not device._valid_mix_bus(bus) or not automation_span(pointer, size, MIX_BUS_STATE_LAYOUT):
            return 0
        state = device.mix_bus_state(bus)
        if state.frame > COUNTER_MAX:
            return 0
        memory.write(pointer, MIX_BUS_STATE_LAYOUT.pack(
            state.frame, *state.gain.words(), state.voices))
        return 1

    def set_mix_bus_matrix_ramp(bus=0, pointer=0, size=0, frames=0, *_rest):
        bus, size, frames = bus_dword(bus), bus_dword(size), bus_dword(frames)
        if (not device._valid_mix_bus(bus) or memory is None
                or type(pointer) is not int or pointer <= 0
                or size != OUTPUT_MATRIX_LAYOUT.size or frames is None
                or frames > MAX_VOLUME_RAMP_FRAMES):
            return 0
        try:
            coefficients = OUTPUT_MATRIX_LAYOUT.unpack(memory.read(pointer, size))
        except MemoryFault:
            return 0
        return int(device.set_mix_bus_matrix_ramp(bus, coefficients, frames))

    def set_mix_bus_matrix(bus=0, pointer=0, size=0, *_rest):
        return set_mix_bus_matrix_ramp(bus, pointer, size, 0)

    def get_mix_bus_automation_state(bus=0, pointer=0, size=0, *_rest):
        bus = bus_dword(bus)
        if (not device._valid_mix_bus(bus)
                or not automation_span(pointer, size, MIX_BUS_AUTOMATION_LAYOUT)):
            return 0
        state = device.mix_bus_automation_state(bus)
        if state.frame > COUNTER_MAX:
            return 0
        memory.write(pointer, MIX_BUS_AUTOMATION_LAYOUT.pack(
            state.frame, *state.gain.words(), *state.matrix.words(), state.voices))
        return 1

    def set_mix_bus_automation_profile(pointer=0, size=0, *_rest):
        size = bus_dword(size)
        if (memory is None or type(pointer) is not int or pointer <= 0
                or size != MIX_BUS_PROFILE_BYTES):
            return 0
        try:
            records = tuple(MIX_BUS_PROFILE_RECORD.iter_unpack(memory.read(pointer, size)))
        except MemoryFault:
            return 0
        return int(device.set_mix_bus_automation_profile(records))

    def get_mix_bus_automation_profile_state(pointer=0, size=0, *_rest):
        if not automation_span(pointer, size, MIX_BUS_PROFILE_STATE_LAYOUT):
            return 0
        states = device.mix_bus_automation_profile_state()
        frame = states[0].frame
        if frame > COUNTER_MAX:
            return 0
        values = tuple(value for state in states for value in
                       (*state.gain.words(), *state.matrix.words(), state.voices))
        memory.write(pointer, MIX_BUS_PROFILE_STATE_LAYOUT.pack(frame, *values))
        return 1

    def set_device_matrix_ramp(pointer=0, size=0, frames=0, *_rest):
        size, frames = bus_dword(size), bus_dword(frames)
        if (memory is None or type(pointer) is not int or pointer <= 0
                or size != OUTPUT_MATRIX_LAYOUT.size or frames is None
                or frames > MAX_VOLUME_RAMP_FRAMES):
            return 0
        try:
            coefficients = OUTPUT_MATRIX_LAYOUT.unpack(memory.read(pointer, size))
        except MemoryFault:
            return 0
        return int(device.set_device_matrix_ramp(coefficients, frames))

    def set_device_matrix(pointer=0, size=0, *_rest):
        return set_device_matrix_ramp(pointer, size, 0)

    def get_device_matrix_automation_state(pointer=0, size=0, *_rest):
        if not automation_span(pointer, size, DEVICE_MATRIX_AUTOMATION_LAYOUT):
            return 0
        state = device.device_matrix_automation_state()
        if state.frame > COUNTER_MAX:
            return 0
        memory.write(pointer, DEVICE_MATRIX_AUTOMATION_LAYOUT.pack(
            state.frame, *state.gain.words(), *state.matrix.words()))
        return 1

    def get_device_automation_state(pointer=0, size=0, *_rest):
        if not automation_span(pointer, size, DEVICE_AUTOMATION_LAYOUT):
            return 0
        state = device.device_automation_state()
        if state.frame > COUNTER_MAX:
            return 0
        memory.write(pointer, DEVICE_AUTOMATION_LAYOUT.pack(
            state.frame, *state.gain.words(), 0))
        return 1

    def get_voice_automation_state(handle=0, pointer=0, size=0, *_rest):
        if (device._completion_voice(handle) is None
                or not automation_span(pointer, size, VOICE_AUTOMATION_LAYOUT)):
            return 0
        state = device.voice_automation_state(handle)
        if state.frame > COUNTER_MAX:
            return 0
        memory.write(pointer, VOICE_AUTOMATION_LAYOUT.pack(
            state.frame, *state.master.words(), *state.channels.words(),
            *state.matrix.words(), *state.rate.words()))
        return 1

    def get_device_capture_range(pointer=0, size=0, *_rest):
        if (memory is None or type(pointer) is not int or pointer <= 0
                or type(size) is not int or not 0 <= size <= COUNTER_MAX
                or (size & 0xFFFFFFFF) != CAPTURE_RANGE_LAYOUT.size):
            return 0
        try:
            memory.check_write(pointer, CAPTURE_RANGE_LAYOUT.size)
            begin, end = device.capture_range()
            if end > COUNTER_MAX:
                return 0
            memory.write(pointer, CAPTURE_RANGE_LAYOUT.pack(begin, end))
        except MemoryFault:
            return 0
        return 1

    def read_device_capture(first=0, frames=0, pointer=0, *_rest):
        if (memory is None or type(pointer) is not int or pointer <= 0
                or type(first) is not int or type(frames) is not int
                or not 0 <= frames <= COUNTER_MAX):
            return 0
        frames &= 0xFFFFFFFF
        if not 1 <= frames <= MAX_CAPTURE_FRAMES or not 0 <= first <= COUNTER_MAX - frames:
            return 0
        try:
            memory.check_write(pointer, frames * BYTES_PER_FRAME)
            data = device.read_capture(first, frames)
            if data is None:
                return 0
            memory.write(pointer, data)
        except MemoryFault:
            return 0
        return 1

    def set_mix_bus_capture_enabled(bus=0, enabled=0, *_rest):
        return int(device.set_mix_bus_capture_enabled(bus_dword(bus), bus_dword(enabled)))

    def get_mix_bus_capture_range(bus=0, pointer=0, size=0, *_rest):
        bus = bus_dword(bus)
        if not device._valid_mix_bus(bus) or not automation_span(pointer, size, CAPTURE_RANGE_LAYOUT):
            return 0
        interval = device.mix_bus_capture_range(bus)
        if interval is None or interval[1] > COUNTER_MAX:
            return 0
        memory.write(pointer, CAPTURE_RANGE_LAYOUT.pack(*interval))
        return 1

    def read_mix_bus_capture(bus=0, first=0, frames=0, pointer=0, *_rest):
        bus, frames = bus_dword(bus), bus_dword(frames)
        if (not device._valid_mix_bus(bus) or device.bus_captures[bus] is None
                or memory is None or type(pointer) is not int or pointer <= 0
                or type(first) is not int or frames is None
                or not 1 <= frames <= MAX_CAPTURE_FRAMES
                or not 0 <= first <= COUNTER_MAX - frames):
            return 0
        try:
            memory.check_write(pointer, frames * BUS_CAPTURE_FRAME.size)
            data = device.read_mix_bus_capture(bus, first, frames)
            if data is None:
                return 0
            memory.write(pointer, data)
        except MemoryFault:
            return 0
        return 1

    def set_voice_volume(handle=0, volume=0, *_rest):
        return 1 if device.set_volume(handle, volume) else 0

    def set_voice_volume_ramp(handle=0, target=0, frames=0, *_rest):
        return int(device.set_volume_ramp(handle, target, frames & 0xFFFFFFFF))

    def set_voice_channel_volumes(handle=0, left=0, right=0, *_rest):
        return int(device.set_channel_volumes(handle, left, right))

    def set_voice_channel_volume_ramp(handle=0, left=0, right=0, frames=0, *_rest):
        return int(device.set_channel_volume_ramp(handle, left, right, frames & 0xFFFFFFFF))

    def matrix_span(handle, pointer, size):
        return (device._completion_voice(handle) is not None and memory is not None
                and type(pointer) is int and pointer > 0
                and type(size) is int and 0 <= size <= COUNTER_MAX
                and (size & 0xFFFFFFFF) == OUTPUT_MATRIX_LAYOUT.size)

    def set_voice_output_matrix(handle=0, pointer=0, size=0, *_rest):
        if not matrix_span(handle, pointer, size):
            return 0
        try:
            coefficients = OUTPUT_MATRIX_LAYOUT.unpack(memory.read(pointer, OUTPUT_MATRIX_LAYOUT.size))
        except MemoryFault:
            return 0
        return int(device.set_output_matrix(handle, coefficients))

    def set_voice_output_matrix_ramp(handle=0, pointer=0, size=0, frames=0, *_rest):
        if (not matrix_span(handle, pointer, size) or type(frames) is not int
                or not 0 <= frames <= COUNTER_MAX
                or (frames & 0xFFFFFFFF) > MAX_VOLUME_RAMP_FRAMES):
            return 0
        try:
            coefficients = OUTPUT_MATRIX_LAYOUT.unpack(memory.read(pointer, OUTPUT_MATRIX_LAYOUT.size))
        except MemoryFault:
            return 0
        return int(device.set_output_matrix_ramp(handle, coefficients, frames & 0xFFFFFFFF))

    def get_voice_output_matrix(handle=0, pointer=0, size=0, *_rest):
        if not matrix_span(handle, pointer, size):
            return 0
        try:
            memory.check_write(pointer, OUTPUT_MATRIX_LAYOUT.size)
            matrix = device.get_output_matrix(handle)
            memory.write(pointer, OUTPUT_MATRIX_LAYOUT.pack(*matrix))
            return 1
        except MemoryFault:
            return 0

    def set_voice_automation_profile(handle=0, pointer=0, size=0, *_rest):
        if (device._completion_voice(handle) is None or memory is None
                or type(pointer) is not int or pointer <= 0
                or bus_dword(size) != VOICE_AUTOMATION_PROFILE.size):
            return 0
        try:
            record = VOICE_AUTOMATION_PROFILE.unpack(
                memory.read(pointer, VOICE_AUTOMATION_PROFILE.size))
        except MemoryFault:
            return 0
        return int(device.set_voice_automation_profile(handle, record))

    def set_voice_paused(handle=0, paused=0, *_rest):
        return 1 if device.set_paused(handle, bool(paused & 0xFFFFFFFF)) else 0

    def set_voice_sample_rate(handle=0, rate=0, *_rest):
        return int(device.set_sample_rate(handle, rate))

    def set_voice_sample_rate_ramp(handle=0, target=0, frames=0, *_rest):
        if type(frames) is not int or not 0 <= frames <= COUNTER_MAX:
            return 0
        return int(device.set_sample_rate_ramp(handle, target, frames & 0xFFFFFFFF))

    def set_voice_resampling_mode(handle=0, mode=0, *_rest):
        return int(device.set_resampling_mode(handle, mode))

    def set_voice_loop_region(handle=0, start=0, end=0, *_rest):
        return int(device.set_loop_region(handle, start, end))

    def set_voice_start_delay(handle=0, frames=0, *_rest):
        return int(device.set_start_delay(handle, frames & 0xFFFFFFFF))

    def set_voice_playback_gates(pointer=0, count=0, *_rest):
        count = bus_dword(count)
        if (memory is None or type(pointer) is not int or pointer <= 0
                or count is None or not 1 <= count <= MAX_VOICES):
            return 0
        try:
            records = tuple(VOICE_GATE_RECORD.iter_unpack(
                memory.read(pointer, count * VOICE_GATE_RECORD.size)))
        except MemoryFault:
            return 0
        return int(device.set_voice_playback_gates(records))

    def get_voice_group_state(pointer=0, size=0, *_rest):
        if (memory is None or type(pointer) is not int or pointer <= 0
                or bus_dword(size) != VOICE_GROUP_STATE_BYTES):
            return 0
        try:
            memory.check_write(pointer, VOICE_GROUP_STATE_BYTES)
        except MemoryFault:
            return 0
        frame, states = device.voice_group_state()
        if frame > COUNTER_MAX:
            return 0
        live = sum(1 << i for i, state in enumerate(states) if state is not None)
        raw = VOICE_GROUP_HEADER.pack(frame, live, 0) + b"".join(
            VOICE_STATE_LAYOUT.pack(*state) if state is not None else bytes(VOICE_STATE_BYTES)
            for state in states)
        memory.write(pointer, raw)
        return 1

    def voice_position(handle=0, *_rest):
        return device.position(handle) & 0xFFFFFFFF

    def get_voice_state(handle=0, pointer=0, size=0, *_rest):
        # Check all output bytes and the handle before rendering elapsed
        # time. Invalid queries neither synchronize nor write partial state.
        if (memory is None or not pointer or (size & 0xFFFFFFFF) != VOICE_STATE_BYTES
                or handle not in device.voices):
            return 0
        try:
            memory.check_write(pointer, VOICE_STATE_BYTES)
        except MemoryFault:
            return 0
        state = device.state(handle)
        if state is None:
            return 0
        memory.write(pointer, VOICE_STATE_LAYOUT.pack(*state))
        return 1

    def get_voice_queue_state(handle=0, pointer=0, size=0, *_rest):
        if (memory is None or device._completion_voice(handle) is None
                or type(pointer) is not int or pointer <= 0
                or type(size) is not int or not 0 <= size <= COUNTER_MAX
                or (size & 0xFFFFFFFF) != VOICE_QUEUE_BYTES):
            return 0
        try:
            memory.check_write(pointer, VOICE_QUEUE_BYTES)
        except MemoryFault:
            return 0
        state = device.queue_state(handle)
        start, end, repeats = state.loop or (0, 0, 0)
        data = bytearray(QUEUE_HEADER_LAYOUT.pack(
            int(state.current is not None), len(state.pending), start, end))
        data.extend(QUEUE_BUFFER_LAYOUT.pack(*(state.current or (0, 0)), repeats))
        for tag, frames in state.pending:
            data.extend(QUEUE_BUFFER_LAYOUT.pack(tag, frames, 0))
        data.extend(bytes((MAX_PENDING_BUFFERS - len(state.pending)) * QUEUE_BUFFER_LAYOUT.size))
        memory.write(pointer, data)
        return 1

    def get_voice_playback_horizon(handle=0, pointer=0, size=0, *_rest):
        if (memory is None or device._completion_voice(handle) is None
                or type(pointer) is not int or not 0 < pointer <= (1 << 64)-VOICE_HORIZON_LAYOUT.size
                or type(size) is not int or size != VOICE_HORIZON_LAYOUT.size):
            return 0
        try:
            memory.check_write(pointer, VOICE_HORIZON_LAYOUT.size)
        except MemoryFault:
            return 0
        state = device.voice_playback_horizon(handle)
        if state.frame > COUNTER_MAX:
            return 0
        memory.write(pointer, VOICE_HORIZON_LAYOUT.pack(*state))
        return 1

    def get_voice_source_formats(handle=0, pointer=0, size=0, *_rest):
        if (memory is None or device._completion_voice(handle) is None
                or type(pointer) is not int or pointer <= 0
                or type(size) is not int or not 0 <= size <= COUNTER_MAX
                or (size & 0xFFFFFFFF) != VOICE_SOURCE_BYTES):
            return 0
        try:
            memory.check_write(pointer, VOICE_SOURCE_BYTES)
        except MemoryFault:
            return 0
        state = device.voice_source_formats(handle)
        data = bytearray(SOURCE_HEADER_LAYOUT.pack(
            int(state.current is not None), len(state.pending)))
        for item in (state.current, *state.pending):
            data.extend(bytes(SOURCE_BUFFER_LAYOUT.size) if item is None else
                        SOURCE_BUFFER_LAYOUT.pack(item.tag, item.frames, *item.format, 0))
        data.extend(bytes((MAX_PENDING_BUFFERS - len(state.pending)) * SOURCE_BUFFER_LAYOUT.size))
        memory.write(pointer, data)
        return 1

    def get_voice_play_regions(handle=0, pointer=0, size=0, *_rest):
        if (memory is None or device._completion_voice(handle) is None
                or type(pointer) is not int or pointer <= 0
                or type(size) is not int or not 0 <= size <= COUNTER_MAX
                or size != VOICE_PLAY_REGION_BYTES):
            return 0
        try:
            memory.check_write(pointer, VOICE_PLAY_REGION_BYTES)
        except MemoryFault:
            return 0
        state = device.voice_play_regions(handle)
        data = bytearray(PLAY_REGION_HEADER.pack(int(state.current is not None), len(state.pending)))
        for item in (state.current, *state.pending):
            data.extend(bytes(PLAY_REGION_RECORD.size) if item is None else
                        PLAY_REGION_RECORD.pack(*item, 0))
        data.extend(bytes((MAX_PENDING_BUFFERS - len(state.pending)) * PLAY_REGION_RECORD.size))
        memory.write(pointer, data)
        return 1

    def set_voice_queued_loop_plan(handle=0, index=0, pointer=0, *_rest):
        if (memory is None or device._completion_voice(handle) is None
                or type(index) is not int or not 0 <= index < MAX_PENDING_BUFFERS
                or type(pointer) is not int or not 0 < pointer <= COUNTER_MAX):
            return 0
        try:
            start, end, repeats, reserved = struct.unpack("<4I", memory.read(pointer, 16))
        except MemoryFault:
            return 0
        if reserved or (repeats == 0 and (start or end)):
            return 0
        return int(device.set_queued_loop_plan(
            handle, index, (start, end, repeats) if repeats else None))

    def set_voice_queued_playback_plan(handle=0, pointer=0, count=0, *_rest):
        if (memory is None or device._completion_voice(handle) is None
                or type(count) is not int or not 1 <= count <= MAX_PENDING_BUFFERS
                or type(pointer) is not int or not 0 < pointer <= COUNTER_MAX):
            return 0
        try:
            raw = memory.read(pointer, count * QUEUED_PLAYBACK_EDIT.size)
        except MemoryFault:
            return 0
        edits = []
        for record in QUEUED_PLAYBACK_EDIT.iter_unpack(raw):
            if record[-2:] != (0, 0):
                return 0
            edits.append(record[:6])
        return int(device.set_queued_playback_plan(handle, tuple(edits)))

    def get_voice_loop_plan(handle=0, pointer=0, size=0, *_rest):
        if (memory is None or device._completion_voice(handle) is None
                or type(pointer) is not int or pointer <= 0
                or type(size) is not int or not 0 <= size <= COUNTER_MAX
                or (size & 0xFFFFFFFF) != VOICE_LOOP_PLAN_BYTES):
            return 0
        try:
            memory.check_write(pointer, VOICE_LOOP_PLAN_BYTES)
        except MemoryFault:
            return 0
        state = device.voice_loop_plan(handle)
        data = bytearray(LOOP_PLAN_HEADER.pack(int(state.current is not None), len(state.pending)))
        for item in (state.current, *state.pending):
            data.extend(bytes(LOOP_PLAN_RECORD.size) if item is None else
                        LOOP_PLAN_RECORD.pack(item.tag, item.frames, *(item.loop or (0, 0, 0))))
        data.extend(bytes((MAX_PENDING_BUFFERS - len(state.pending)) * LOOP_PLAN_RECORD.size))
        memory.write(pointer, data)
        return 1

    def read_voice_completion(handle=0, pointer=0, *_rest):
        if device._completion_voice(handle) is None or not pointer or memory is None:
            return 0
        try:
            memory.check_write(pointer, COMPLETION_LAYOUT.size)
            return int(device.read_completion(
                handle, lambda record: memory.write(pointer, COMPLETION_LAYOUT.pack(*record))))
        except MemoryFault:
            return 0

    def read_voice_completions(handle=0, pointer=0, capacity=0, *_rest, consume=True):
        if (device._completion_voice(handle) is None or not pointer or memory is None
                or type(capacity) is not int or not 1 <= capacity <= MAX_COMPLETIONS):
            return 0
        try:
            memory.check_write(pointer, capacity * COMPLETION_LAYOUT.size)
            return device.read_completions(handle, capacity, lambda records: memory.write(
                pointer, b"".join(COMPLETION_LAYOUT.pack(*record) for record in records)),
                consume=consume)
        except MemoryFault:
            return 0

    def peek_voice_completions(handle=0, pointer=0, capacity=0, *_rest):
        return read_voice_completions(handle, pointer, capacity, consume=False)

    def acknowledge_voice_completions(handle=0, pointer=0, count=0, *_rest):
        if (device._completion_voice(handle) is None or not pointer or memory is None
                or type(count) is not int or not 1 <= count <= MAX_COMPLETIONS):
            return 0
        try:
            raw = memory.read(pointer, count * COMPLETION_LAYOUT.size)
        except MemoryFault:
            return 0
        return int(device.acknowledge_completions(handle, tuple(COMPLETION_LAYOUT.iter_unpack(raw))))

    def get_voice_completion_stats(handle=0, pointer=0, *_rest):
        if device._completion_voice(handle) is None or not pointer or memory is None:
            return 0
        try:
            memory.check_write(pointer, COMPLETION_STATS_LAYOUT.size)
            pending, dropped = device.completion_stats(handle)
            memory.write(pointer, COMPLETION_STATS_LAYOUT.pack(pending, 0, dropped))
        except MemoryFault:
            return 0
        return 1

    def flush_voice_queue(handle=0, *_rest):
        removed = device.flush_queue(handle)
        return 0xFFFFFFFF if removed is None else removed

    def cancel_voice_queued_range(handle=0, first=0, count=0, *_rest):
        removed = device.cancel_queued_range(handle, first, count)
        return 0xFFFFFFFF if removed is None else removed

    def cancel_voice_queued_tag(handle=0, tag=0, *_rest):
        removed = device.cancel_queued_tag(handle, tag)
        return 0xFFFFFFFF if removed is None else removed

    def trim_voice_queued_region(handle=0, index=0, first=0, last=0, *_rest):
        return int(device.trim_queued_region(handle, index, first, last))

    def move_voice_queued_range(handle=0, first=0, count=0, destination=0, *_rest):
        return int(device.move_queued_range(handle, first, count, destination))

    def stop_voice(handle=0, *_rest):
        return int(device.stop_voice(handle))

    def set_voice_position(handle=0, position=0, phase=0, *_rest):
        return int(device.seek_voice(handle, position, phase))

    def set_voice_position_group(pointer=0, count=0, *_rest):
        count = bus_dword(count)
        if (memory is None or type(pointer) is not int or pointer <= 0
                or count is None or not 1 <= count <= MAX_VOICES):
            return 0
        try:
            records = tuple(VOICE_SEEK_RECORD.iter_unpack(
                memory.read(pointer, count * VOICE_SEEK_RECORD.size)))
        except MemoryFault:
            return 0
        return int(device.seek_voice_group(records))

    def set_voice_loop_count(handle=0, repeats=0, *_rest):
        return int(device.set_loop_count(handle, repeats))

    def voice_loop_count(handle=0, *_rest):
        count = device.loop_count(handle)
        return COUNTER_MAX if count is None else count

    def frames_rendered(*_args):
        return device.frames_rendered() & 0xFFFFFFFF

    return {
        ("audio.dll", "CreateVoice"): create_voice,
        ("audio.dll", "ReleaseVoice"): release_voice,
        ("audio.dll", "SubmitBuffer"): submit_buffer,
        ("audio.dll", "QueueBuffer"): queue_buffer,
        ("audio.dll", "GetVoiceLoopPlan"): get_voice_loop_plan,
        ("audio.dll", "SetVoiceQueuedLoopPlan"): set_voice_queued_loop_plan,
        ("audio.dll", "SetVoiceQueuedPlaybackPlan"): set_voice_queued_playback_plan,
        ("audio.dll", "MoveVoiceQueuedRange"): move_voice_queued_range,
        ("audio.dll", "TrimVoiceQueuedRegion"): trim_voice_queued_region,
        ("audio.dll", "GetVoicePlayRegions"): get_voice_play_regions,
        ("audio.dll", "SubmitPCMRegion"): region_pcm(True),
        ("audio.dll", "QueuePCMRegion"): region_pcm(False),
        ("audio.dll", "FlushVoiceQueue"): flush_voice_queue,
        ("audio.dll", "CancelVoiceQueuedRange"): cancel_voice_queued_range,
        ("audio.dll", "CancelVoiceQueuedTag"): cancel_voice_queued_tag,
        ("audio.dll", "StopVoice"): stop_voice,
        ("audio.dll", "SetVoicePosition"): set_voice_position,
        ("audio.dll", "SetVoicePositionGroup"): set_voice_position_group,
        ("audio.dll", "SetVoiceLoopCount"): set_voice_loop_count,
        ("audio.dll", "VoiceLoopCount"): voice_loop_count,
        ("audio.dll", "ReadVoiceCompletion"): read_voice_completion,
        ("audio.dll", "ReadVoiceCompletions"): read_voice_completions,
        ("audio.dll", "PeekVoiceCompletions"): peek_voice_completions,
        ("audio.dll", "AcknowledgeVoiceCompletions"): acknowledge_voice_completions,
        ("audio.dll", "GetVoiceCompletionStats"): get_voice_completion_stats,
        ("audio.dll", "SubmitMonoBuffer"): submit_mono_buffer,
        ("audio.dll", "QueueMonoBuffer"): queue_mono_buffer,
        ("audio.dll", "SubmitU8Buffer"): submit_pcm(CHANNELS, 1),
        ("audio.dll", "QueueU8Buffer"): queue_pcm(CHANNELS, 1),
        ("audio.dll", "SubmitMonoU8Buffer"): submit_pcm(1, 1),
        ("audio.dll", "QueueMonoU8Buffer"): queue_pcm(1, 1),
        ("audio.dll", "SubmitS24Buffer"): submit_pcm(CHANNELS, 3),
        ("audio.dll", "QueueS24Buffer"): queue_pcm(CHANNELS, 3),
        ("audio.dll", "SubmitMonoS24Buffer"): submit_pcm(1, 3),
        ("audio.dll", "QueueMonoS24Buffer"): queue_pcm(1, 3),
        ("audio.dll", "SubmitS32Buffer"): submit_pcm(CHANNELS, 4),
        ("audio.dll", "QueueS32Buffer"): queue_pcm(CHANNELS, 4),
        ("audio.dll", "SubmitMonoS32Buffer"): submit_pcm(1, 4),
        ("audio.dll", "QueueMonoS32Buffer"): queue_pcm(1, 4),
        ("audio.dll", "SubmitF32Buffer"): submit_pcm(CHANNELS, 4, float32=True),
        ("audio.dll", "QueueF32Buffer"): queue_pcm(CHANNELS, 4, float32=True),
        ("audio.dll", "SubmitMonoF32Buffer"): submit_pcm(1, 4, float32=True),
        ("audio.dll", "QueueMonoF32Buffer"): queue_pcm(1, 4, float32=True),
        ("audio.dll", "SubmitF64Buffer"): submit_pcm(CHANNELS, 8, float64=True),
        ("audio.dll", "QueueF64Buffer"): queue_pcm(CHANNELS, 8, float64=True),
        ("audio.dll", "SubmitMonoF64Buffer"): submit_pcm(1, 8, float64=True),
        ("audio.dll", "QueueMonoF64Buffer"): queue_pcm(1, 8, float64=True),
        ("audio.dll", "SubmitSurround51Buffer"): submit_pcm(SURROUND_51, 2),
        ("audio.dll", "QueueSurround51Buffer"): queue_pcm(SURROUND_51, 2),
        ("audio.dll", "SubmitSurround71Buffer"): submit_pcm(SURROUND_71, 2),
        ("audio.dll", "QueueSurround71Buffer"): queue_pcm(SURROUND_71, 2),
        **{("audio.dll", f"{name}{suffix}Buffer"): action(
                channels, width, float32=floating and width == 4,
                float64=floating and width == 8)
           for suffix, channels, width, floating in _SURROUND_WIDE_FORMATS
           for name, action in (("Submit", submit_pcm), ("Queue", queue_pcm))},
        ("audio.dll", "SetVoiceBus"): set_voice_bus,
        ("audio.dll", "GetVoiceBus"): get_voice_bus,
        ("audio.dll", "SetVoiceAuxSends"): set_voice_aux_sends,
        ("audio.dll", "GetVoiceAuxSendState"): get_voice_aux_send_state,
        ("audio.dll", "SetVoiceAuxSendRamps"): set_voice_aux_send_ramps,
        ("audio.dll", "SetVoiceRoutingProfile"): set_voice_routing_profile,
        ("audio.dll", "SetVoiceRoutingGroup"): set_voice_routing_group,
        ("audio.dll", "GetVoiceRoutingGroupState"): get_voice_routing_group_state,
        ("audio.dll", "GetVoiceAuxSendAutomationState"): get_voice_aux_send_automation_state,
        ("audio.dll", "SetMixBusVolume"): set_mix_bus_volume,
        ("audio.dll", "SetMixBusVolumeRamp"): set_mix_bus_volume_ramp,
        ("audio.dll", "GetMixBusState"): get_mix_bus_state,
        ("audio.dll", "SetMixBusMatrix"): set_mix_bus_matrix,
        ("audio.dll", "SetMixBusMatrixRamp"): set_mix_bus_matrix_ramp,
        ("audio.dll", "GetMixBusAutomationState"): get_mix_bus_automation_state,
        ("audio.dll", "SetMixBusAutomationProfile"): set_mix_bus_automation_profile,
        ("audio.dll", "GetMixBusAutomationProfileState"): get_mix_bus_automation_profile_state,
        ("audio.dll", "SetDeviceVolume"): set_device_volume,
        ("audio.dll", "SetDeviceVolumeRamp"): set_device_volume_ramp,
        ("audio.dll", "GetDeviceVolume"): get_device_volume,
        ("audio.dll", "GetDeviceAutomationState"): get_device_automation_state,
        ("audio.dll", "SetDeviceMatrix"): set_device_matrix,
        ("audio.dll", "SetDeviceMatrixRamp"): set_device_matrix_ramp,
        ("audio.dll", "GetDeviceMatrixAutomationState"): get_device_matrix_automation_state,
        ("audio.dll", "GetDeviceCaptureRange"): get_device_capture_range,
        ("audio.dll", "ReadDeviceCapture"): read_device_capture,
        ("audio.dll", "SetMixBusCaptureEnabled"): set_mix_bus_capture_enabled,
        ("audio.dll", "GetMixBusCaptureRange"): get_mix_bus_capture_range,
        ("audio.dll", "ReadMixBusCapture"): read_mix_bus_capture,
        ("audio.dll", "SetVoiceVolume"): set_voice_volume,
        ("audio.dll", "SetVoiceVolumeRamp"): set_voice_volume_ramp,
        ("audio.dll", "SetVoiceAutomationProfile"): set_voice_automation_profile,
        ("audio.dll", "SetVoiceChannelVolumes"): set_voice_channel_volumes,
        ("audio.dll", "SetVoiceChannelVolumeRamp"): set_voice_channel_volume_ramp,
        ("audio.dll", "SetVoiceOutputMatrix"): set_voice_output_matrix,
        ("audio.dll", "SetVoiceOutputMatrixRamp"): set_voice_output_matrix_ramp,
        ("audio.dll", "GetVoiceOutputMatrix"): get_voice_output_matrix,
        ("audio.dll", "SetVoicePaused"): set_voice_paused,
        ("audio.dll", "SetVoiceSampleRate"): set_voice_sample_rate,
        ("audio.dll", "SetVoiceSampleRateRamp"): set_voice_sample_rate_ramp,
        ("audio.dll", "SetVoiceResamplingMode"): set_voice_resampling_mode,
        ("audio.dll", "SetVoiceLoopRegion"): set_voice_loop_region,
        ("audio.dll", "SetVoiceStartDelay"): set_voice_start_delay,
        ("audio.dll", "SetVoicePlaybackGates"): set_voice_playback_gates,
        ("audio.dll", "GetVoiceGroupState"): get_voice_group_state,
        ("audio.dll", "VoicePosition"): voice_position,
        ("audio.dll", "FramesRendered"): frames_rendered,
        ("audio.dll", "GetVoiceState"): get_voice_state,
        ("audio.dll", "GetVoiceQueueState"): get_voice_queue_state,
        ("audio.dll", "GetVoiceSourceFormats"): get_voice_source_formats,
        ("audio.dll", "GetVoicePlaybackHorizon"): get_voice_playback_horizon,
        ("audio.dll", "GetVoiceAutomationState"): get_voice_automation_state,
        **{("audio.dll", f"{name}{suffix}{tagged}Buffer"):
           planar_pcm(name == "Submit", channels, sample_bytes, floating, bool(tagged))
           for suffix, channels, sample_bytes, floating in _PLANAR_FORMATS
           for name in ("Submit", "Queue") for tagged in ("", "Tagged")},
        **{("audio.dll", f"{name}{suffix}LoopedBuffer"):
           looped_pcm(name == "Submit", channels, sample_bytes, floating)
           for suffix, channels, sample_bytes, floating in _TAGGED_FORMATS
           for name in ("Submit", "Queue")},
        **{("audio.dll", f"{name}{suffix}LoopedBuffer"):
           looped_pcm(name == "Submit", channels, sample_bytes, floating, planar=True)
           for suffix, channels, sample_bytes, floating in _PLANAR_FORMATS
           for name in ("Submit", "Queue")},
        **{("audio.dll", f"{name}{suffix}TaggedBuffer"):
           tagged_pcm(action, channels, sample_bytes, floating)
           for suffix, channels, sample_bytes, floating in _TAGGED_FORMATS
           for name, action in (("Submit", device.submit), ("Queue", device.queue))},
    }


def audio_service_placeholders():
    """Return placeholder callbacks so preflight can resolve the imports."""
    return {("audio.dll", name): (lambda *_args: 0) for name in AUDIO_SYMBOLS}
