"""A deterministic synthetic controller device with a scripted timeline.

This is not a gamepad driver or a host input hook. Its bounded XInput
read-only projection uses the same deterministic virtual state. It models a small part of what a console gives a game: a fixed number of
controllers, a button bitmask, analogue triggers and two thumbsticks, plus a
timeline of changes that is applied as guest time advances. Virtual motor
outputs and a bounded transition capture likewise stay inside the guest model.

Because the timeline is keyed on the same microsecond counter the rest of the
runtime uses (one instruction per microsecond), a program that polls the device
always observes the same states in the same order.
"""

import struct
from math import isqrt
from collections import deque
from dataclasses import dataclass
from itertools import islice
from functools import partial

from .memory import MemoryFault


MAX_CONTROLLERS = 4
STATE_BYTES = 16
PACKET_BYTES = 24 + STATE_BYTES
PACKET_EVENT_STATS_BYTES = 16
MAX_PACKET_EVENTS = 256
VIBRATION_BYTES = 4
VIBRATION_EVENT_BYTES = 16
VIBRATION_EVENT_STATS_BYTES = 16
VIBRATION_MAX = 0xFFFF
MAX_VIBRATION_DURATION_TICKS = 10_000_000
# Observation tick, deadline (if timed), requested/effective motor WORDs,
# flags (timed and XInput enabled), reserved DWORD.
VIBRATION_SCHEDULE_LAYOUT = struct.Struct("<QQ4H2I")
VIBRATION_TIMED, VIBRATION_ENABLED = 1, 2
MAX_VIBRATION_SEGMENTS = 32
VIBRATION_SEGMENT_LAYOUT = struct.Struct("<IHH")
# Tick, next boundary, final boundary, current index, count,
# requested/effective motor WORDs, active/enabled flags, reserved.
VIBRATION_SEQUENCE_LAYOUT = struct.Struct("<3Q2I4H2I")
VIBRATION_SEQUENCE_ACTIVE = 1
# Four fixed slot records: duration (zero is indefinite), motor WORDs.
VIBRATION_BANK_BYTES = MAX_CONTROLLERS * VIBRATION_SEGMENT_LAYOUT.size
# Shared tick, connected mask and enabled flag; each slot has next/final
# deadlines, sequence ordinal/count, requested/effective WORDs, flags/reserved.
VIBRATION_BANK_HEADER = struct.Struct("<QII")
VIBRATION_BANK_SLOT = struct.Struct("<2Q2I4H2I")
VIBRATION_BANK_STATE_BYTES = VIBRATION_BANK_HEADER.size + MAX_CONTROLLERS * VIBRATION_BANK_SLOT.size
VIBRATION_BANK_SEQUENCE = 4
MAX_VIBRATION_EVENTS = 256
BUTTON_EVENT_BYTES = 16
BUTTON_EVENT_STATS_BYTES = 16
MAX_BUTTON_EVENTS = 256
_MAX_U64 = (1 << 64) - 1
BUTTON_BITS = {
    "dpad_up": 0x0001,
    "dpad_down": 0x0002,
    "dpad_left": 0x0004,
    "dpad_right": 0x0008,
    "start": 0x0010,
    "back": 0x0020,
    "left_thumb": 0x0040,
    "right_thumb": 0x0080,
    "left_shoulder": 0x0100,
    "right_shoulder": 0x0200,
    "a": 0x1000,
    "b": 0x2000,
    "x": 0x4000,
    "y": 0x8000,
}
XINPUT_BUTTON_MASK = sum(BUTTON_BITS.values())
# The optional filtered view maps the standard digital bits in increasing
# bit order. Other raw button bits remain opaque and pass through unchanged.
_BUTTON_MAP_SOURCES = tuple(sorted(BUTTON_BITS.values()))
_BUTTON_MAP_OUTPUTS = frozenset((0, *_BUTTON_MAP_SOURCES))
BUTTON_MAP_BYTES = 2 * len(_BUTTON_MAP_SOURCES)
ANALOG_MAP_LAYOUT = struct.Struct("<2B4b")
_DEFAULT_ANALOG_MAP = (1, 2, 1, 2, 3, 4)
XINPUT_STATE_BYTES = 16
DEVICE_SNAPSHOT_HEADER = struct.Struct("<QII")  # observation tick, connected mask, XInput enabled
DEVICE_SLOT_BYTES = 2 * PACKET_BYTES + XINPUT_STATE_BYTES
DEVICE_SNAPSHOT_BYTES = DEVICE_SNAPSHOT_HEADER.size + MAX_CONTROLLERS * DEVICE_SLOT_BYTES
XINPUT_FLAG_GAMEPAD = 1
# One virtual gamepad type, no optional hardware features, full raw control
# and virtual motor resolution. These are capability bit masks, not readings.
XINPUT_CAPABILITIES = struct.pack("<BBHHBB6H", 1, 1, 0, XINPUT_BUTTON_MASK,
                                  0xFF, 0xFF, *(0xFFFF,) * 6)
XINPUT_MODULES = ("xinput1_4.dll", "xinput1_3.dll", "xinput9_1_0.dll")
XINPUT_SYMBOLS = ("XInputGetState", "XInputSetState", "XInputGetCapabilities")
XINPUT_EXTENDED_MODULES = XINPUT_MODULES[:2]
XINPUT_EXTENDED_SYMBOLS = ("XInputEnable", "XInputGetKeystroke", "XInputGetBatteryInformation")
XINPUT_AUDIO_KEYS = (("xinput1_4.dll", "XInputGetAudioDeviceIds"),
                     ("xinput1_3.dll", "XInputGetDSoundAudioDeviceGuids"),
                     ("xinput9_1_0.dll", "XInputGetDSoundAudioDeviceGuids"))
XINPUT_BATTERY_BYTES = 2
XINPUT_ANY = 0xFF
XINPUT_KEYSTROKE_BYTES = 8
XINPUT_KEYSTROKE_STATS_LAYOUT = struct.Struct("<6IQ")  # total, four slots, enabled, global loss
MAX_XINPUT_KEYSTROKES = 256
MAX_XINPUT_REPEAT_TICKS = 10_000_000
# Public VK_PAD_* values in virtual-key order, for the fourteen digital buttons.
_XINPUT_KEYS = ((0x1000, 0x5800), (0x2000, 0x5801), (0x4000, 0x5802),
                (0x8000, 0x5803), (0x0200, 0x5804), (0x0100, 0x5805),
                (0x0001, 0x5810), (0x0002, 0x5811), (0x0004, 0x5812),
                (0x0008, 0x5813), (0x0010, 0x5814), (0x0020, 0x5815),
                (0x0040, 0x5816), (0x0080, 0x5817))
# Fixed observation of the bounded held-key schedule (14 digital keys,
# two triggers and at most one direction per stick, for each slot).
XINPUT_REPEAT_SCHEDULE_HEADER = struct.Struct("<Q4I")
XINPUT_REPEAT_SCHEDULE_RECORD = struct.Struct("<IHHQ")
MAX_XINPUT_REPEAT_RECORDS = MAX_CONTROLLERS * (len(_XINPUT_KEYS) + 4)
XINPUT_REPEAT_SCHEDULE_BYTES = (XINPUT_REPEAT_SCHEDULE_HEADER.size +
                               MAX_XINPUT_REPEAT_RECORDS * XINPUT_REPEAT_SCHEDULE_RECORD.size)
# Synthetic axis classification uses the public XInput threshold magnitudes.
# One direction per stick, not radial native device quantization.
_XINPUT_STICK_DIRECTIONS = {
    (0, 1): 0, (0, -1): 1, (1, 0): 2, (-1, 0): 3,
    (-1, 1): 4, (1, 1): 5, (1, -1): 6, (-1, -1): 7,
}


ERROR_EMPTY = 4306
ERROR_INVALID_PARAMETER = 87
ERROR_DEVICE_NOT_CONNECTED = 1167
TRIGGER_MAX = 0xFF
STICK_MIN = -0x8000
STICK_MAX = 0x7FFF
CALIBRATION_BYTES = 24
FILTER_PROFILE_LAYOUT = struct.Struct("<12H14H2B4bH")
RADIAL_CALIBRATION_LAYOUT = struct.Struct("<4H")
FILTER_PROFILE_EX_LAYOUT = struct.Struct("<12H14H2B4bH4H")
AXIS_BUTTON_MAP_LAYOUT = struct.Struct("<20H")
FILTER_PROFILE_V3_LAYOUT = struct.Struct("<12H14H2B4bH4H20H")
RESPONSE_CURVE_LAYOUT = struct.Struct("<18I")
FILTER_PROFILE_V4_LAYOUT = struct.Struct("<12H14H2B4bH4H20H18I")
AXIS_BUTTON_RELEASE_LAYOUT = struct.Struct("<10H")
FILTER_PROFILE_V5_LAYOUT = struct.Struct("<12H14H2B4bH4H20H18I10H")
FILTER_BANK_BYTES = MAX_CONTROLLERS * FILTER_PROFILE_V5_LAYOUT.size
_RESPONSE_SCALE = 65536
_LINEAR_CURVE = (16384, 32768, 49152)
_DEFAULT_RESPONSE_CURVES = (_LINEAR_CURVE,) * 6
# Final projected trigger magnitudes, then positive/negative direction
# of each final projected stick axis. Each can drive one digital bit.
_AXIS_BUTTON_LIMITS = (TRIGGER_MAX, TRIGGER_MAX) + (STICK_MAX, -STICK_MIN) * 4
_DEFAULT_AXIS_BUTTON_MAP = ((0, 0),) * len(_AXIS_BUTTON_LIMITS)
_DEFAULT_AXIS_BUTTON_RELEASE = (0,) * len(_AXIS_BUTTON_LIMITS)
_DEFAULT_RADIAL = ((0, 0), (0, 0))
_RADIAL_SCALE = 1 << 16
_DEFAULT_CALIBRATION = ((0, TRIGGER_MAX),) * 2 + ((0, -STICK_MIN),) * 4
_AXES = ("lt", "rt", "lx", "ly", "rx", "ry")
_CHANGE_KEYS = frozenset(("buttons", "connected", *_AXES))


def _xinput_keys(visible):
    if visible is None:
        return set()
    buttons, lt, rt, lx, ly, rx, ry = visible
    keys = {key for bit, key in _XINPUT_KEYS if buttons & bit}
    if lt > 30:
        keys.add(0x5806)
    if rt > 30:
        keys.add(0x5807)
    for x, y, threshold, base in ((lx, ly, 7849, 0x5820), (rx, ry, 8689, 0x5830)):
        horizontal = int(x > threshold) - int(x < -threshold)
        vertical = int(y > threshold) - int(y < -threshold)
        direction = _XINPUT_STICK_DIRECTIONS.get((horizontal, vertical))
        if direction is not None:
            keys.add(base + direction)
    return keys


@dataclass
class ControllerState:
    """One controller's observable state."""

    buttons: int = 0
    left_trigger: int = 0
    right_trigger: int = 0
    left_x: int = 0
    left_y: int = 0
    right_x: int = 0
    right_y: int = 0

    def packed(self) -> bytes:
        """Return the 16-byte guest layout: u32 buttons, u8 triggers, s16 axes."""
        return (int(self.buttons & 0xFFFFFFFF).to_bytes(4, "little")
                + bytes((self.left_trigger & 0xFF, self.right_trigger & 0xFF))
                + int(self.left_x).to_bytes(2, "little", signed=True)
                + int(self.left_y).to_bytes(2, "little", signed=True)
                + int(self.right_x).to_bytes(2, "little", signed=True)
                + int(self.right_y).to_bytes(2, "little", signed=True)
                + b"\x00\x00")


@dataclass(frozen=True)
class VibrationSchedule:
    tick: int
    deadline: int | None
    requested: tuple[int, int]
    effective: tuple[int, int]
    enabled: bool


def _axis_calibration(value: int, calibration: tuple[int, int], limit: int) -> int:
    threshold, saturation = calibration
    # Positive and negative stick endpoints are asymmetric. In the default
    # range, 32768 is reachable only by negative values.
    saturation = min(saturation, limit)
    magnitude = min(abs(value), saturation)
    if magnitude <= threshold:
        return 0
    span = saturation - threshold
    scaled = ((magnitude - threshold) * limit + span // 2) // span
    return -scaled if value < 0 else scaled


def _stick_calibration(value: int, calibration: tuple[int, int]) -> int:
    return _axis_calibration(value, calibration, -STICK_MIN if value < 0 else STICK_MAX)


def _radial_calibration(x: int, y: int, calibration: tuple[int, int]) -> tuple[int, int]:
    """Project a calibrated stick pair through one fixed-point radial curve."""
    threshold, saturation = calibration
    if not saturation:
        return x, y  # Disabled is bit-exact, including -32768.
    radius = isqrt((x*x + y*y) << 32)
    if radius <= threshold * _RADIAL_SCALE:
        return 0, 0
    # Radius is floor(sqrt(x²+y²)*65536). Compose the radial magnitude
    # and original direction before rounding either signed component.
    if radius >= saturation * _RADIAL_SCALE:
        numerator = STICK_MAX * _RADIAL_SCALE
        denominator = radius
    else:
        numerator = STICK_MAX * (radius - threshold * _RADIAL_SCALE)
        denominator = (saturation - threshold) * radius
    result = []
    for value in (x, y):
        magnitude = min(STICK_MAX, (abs(value)*numerator + denominator//2)//denominator)
        result.append(-magnitude if value < 0 else magnitude)
    return tuple(result)


def _response_curve(value: int, knots: tuple[int, int, int], limit: int) -> int:
    """Map calibrated magnitude through a Q16 monotone piecewise-linear curve."""
    if knots == _LINEAR_CURVE:
        return value
    points = (0, *knots, _RESPONSE_SCALE)
    scaled = abs(value) * 4
    segment = min(3, scaled // limit)
    fraction = scaled - segment * limit
    # Compose normalized interpolation and conversion back to axis units,
    # then round only once. The endpoint scale depends on the input sign.
    magnitude = (points[segment] * (limit - fraction)
                 + points[segment + 1] * fraction + _RESPONSE_SCALE // 2) // _RESPONSE_SCALE
    return -magnitude if value < 0 else magnitude


def parse_buttons(text: str) -> int:
    """Parse ``a+b``, ``0x1000`` or ``0`` into a button bitmask."""
    text = text.strip()
    if not text:
        raise ValueError("empty button list")
    mask = 0
    for part in text.split("+"):
        name = part.strip().lower()
        if not name:
            raise ValueError("empty button name")
        if name in BUTTON_BITS:
            mask |= BUTTON_BITS[name]
            continue
        try:
            value = int(name, 0)
        except ValueError:
            raise ValueError(f"unknown button {part.strip()!r}") from None
        if not 0 <= value <= 0xFFFFFFFF:
            raise ValueError("button mask out of range")
        mask |= value
    return mask


def parse_script(text: str):
    """Parse a timeline of ``tick controller key=value ...`` lines.

    Blank lines and ``#`` comments are ignored. ``buttons`` accepts button
    names joined with ``+`` or a numeric mask; ``lt``/``rt`` are triggers and
    ``lx``/``ly``/``rx``/``ry`` are stick axes. ``connected=0|1`` changes
    whether the controller is visible to the guest.
    """
    events = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) < 2:
            raise ValueError(f"line {number}: expected 'tick controller ...'")
        try:
            tick = int(fields[0], 0)
            channel = int(fields[1], 0)
        except ValueError:
            raise ValueError(f"line {number}: tick and controller must be integers") from None
        if tick < 0:
            raise ValueError(f"line {number}: tick must not be negative")
        if not 0 <= channel < MAX_CONTROLLERS:
            raise ValueError(f"line {number}: controller out of range")
        changes = {}
        for field in fields[2:]:
            if "=" not in field:
                raise ValueError(f"line {number}: expected key=value, got {field!r}")
            key, value = (part.strip() for part in field.split("=", 1))
            key = key.lower()
            if key == "buttons":
                changes["buttons"] = parse_buttons(value)
                continue
            if key == "connected":
                if value not in ("0", "1"):
                    raise ValueError(f"line {number}: connected must be 0 or 1")
                changes[key] = int(value)
                continue
            if key not in _AXES:
                raise ValueError(f"line {number}: unknown key {key!r}")
            try:
                number_value = int(value, 0)
            except ValueError:
                raise ValueError(f"line {number}: {key} must be an integer") from None
            if key in ("lt", "rt") and not 0 <= number_value <= TRIGGER_MAX:
                raise ValueError(f"line {number}: {key} must be 0..255")
            if key in ("lx", "ly", "rx", "ry") and not STICK_MIN <= number_value <= STICK_MAX:
                raise ValueError(f"line {number}: {key} must fit in a signed 16-bit axis")
            changes[key] = number_value
        events.append((tick, channel, changes))
    events.sort(key=lambda event: event[0])
    return events


class InputDevice:
    """Four controllers whose state follows a scripted timeline."""

    def __init__(self, now=None, script=None) -> None:
        self.now = now if now is not None else (lambda: 0)
        self.states = [ControllerState() for _ in range(MAX_CONTROLLERS)]
        self.connected = [True, False, False, False]
        self.events = list(script or ())
        self.position = 0
        self._vibration = [(0, 0) for _ in range(MAX_CONTROLLERS)]
        self._motor_requests = [(0, 0) for _ in range(MAX_CONTROLLERS)]
        self._motor_deadlines = [None] * MAX_CONTROLLERS
        self._motor_sequences = [None] * MAX_CONTROLLERS
        self._xinput_enabled = True
        self._xinput_keystrokes = deque(maxlen=MAX_XINPUT_KEYSTROKES)
        self.xinput_keystrokes_dropped = 0
        self._xinput_repeat = (0, 0)
        self._xinput_repeat_due: dict[tuple[int, int], int] = {}
        self._vibration_events = deque(maxlen=MAX_VIBRATION_EVENTS)
        self.vibration_dropped = 0
        self._unread_vibration_events = deque(maxlen=MAX_VIBRATION_EVENTS)
        self._unread_vibration_dropped = 0
        self._button_events = [deque(maxlen=MAX_BUTTON_EVENTS) for _ in range(MAX_CONTROLLERS)]
        self._button_dropped = [0] * MAX_CONTROLLERS
        self._filtered_button_events = [deque(maxlen=MAX_BUTTON_EVENTS) for _ in range(MAX_CONTROLLERS)]
        self._filtered_button_dropped = [0] * MAX_CONTROLLERS
        self._calibrations = [_DEFAULT_CALIBRATION] * MAX_CONTROLLERS
        self._button_maps = [_BUTTON_MAP_SOURCES] * MAX_CONTROLLERS
        self._analog_maps = [_DEFAULT_ANALOG_MAP] * MAX_CONTROLLERS
        self._radial_calibrations = [_DEFAULT_RADIAL] * MAX_CONTROLLERS
        self._axis_button_maps = [_DEFAULT_AXIS_BUTTON_MAP] * MAX_CONTROLLERS
        self._axis_button_release = [_DEFAULT_AXIS_BUTTON_RELEASE] * MAX_CONTROLLERS
        self._axis_button_latches = [0] * MAX_CONTROLLERS
        self._response_curves = [_DEFAULT_RESPONSE_CURVES] * MAX_CONTROLLERS
        self._packet_revision = [0] * MAX_CONTROLLERS
        self._xinput_revision = [0] * MAX_CONTROLLERS
        self._packet_tick = [0] * MAX_CONTROLLERS
        self._packet_events = [deque(maxlen=MAX_PACKET_EVENTS) for _ in range(MAX_CONTROLLERS)]
        self._packet_dropped = [0] * MAX_CONTROLLERS
        self._filtered_packet_revision = [0] * MAX_CONTROLLERS
        self._filtered_packet_tick = [0] * MAX_CONTROLLERS
        self._filtered_packet_events = [deque(maxlen=MAX_PACKET_EVENTS) for _ in range(MAX_CONTROLLERS)]
        self._filtered_packet_dropped = [0] * MAX_CONTROLLERS

    def _set_connection(self, index: int, connected: bool, tick: int) -> None:
        self.connected[index] = connected
        if not connected:
            # Raw inputs remain latched; filtered hysteresis and output requests
            # do not survive disconnect.
            self._axis_button_latches[index] = 0
            self._motor_requests[index] = (0, 0)
            self._motor_deadlines[index] = None
            self._motor_sequences[index] = None
            self._set_motor_state(index, 0, 0, tick)

    def connect(self, index: int, connected: bool = True) -> bool:
        if not 0 <= index < MAX_CONTROLLERS:
            return False
        tick = int(self.now())
        self._sync_to(tick)
        previous = self._visible_buttons(index)
        previous_packet = self._visible_packet_state(index)
        previous_filtered = self._visible_filtered_packet_state(index)
        self._set_connection(index, bool(connected), tick)
        self._record_buttons(index, previous, tick)
        self._record_packet(index, previous_packet, tick)
        self._record_filtered_packet(index, previous_filtered, tick)
        return True

    def apply(self, index: int, changes) -> bool:
        """Merge one change set into a controller state."""
        if not 0 <= index < MAX_CONTROLLERS:
            return False
        tick = int(self.now())
        self._sync_to(tick)
        return self._apply(index, changes, tick)

    def _apply(self, index: int, changes, tick: int) -> bool:
        # Direct callers must supply the same representable values accepted
        # by a script, so an invalid late field cannot create a partial
        # update or an unencodable historical packet.
        for key, value in changes.items():
            if key not in _CHANGE_KEYS:
                return False
            if key == "connected":
                if type(value) not in (int, bool) or value not in (0, 1):
                    return False
            elif type(value) is not int:
                return False
            elif key == "buttons":
                if not 0 <= value <= 0xFFFFFFFF:
                    return False
            elif key in ("lt", "rt"):
                if not 0 <= value <= TRIGGER_MAX:
                    return False
            elif not STICK_MIN <= value <= STICK_MAX:
                return False
        previous = self._visible_buttons(index)
        previous_packet = self._visible_packet_state(index)
        previous_filtered = self._visible_filtered_packet_state(index)
        state = self.states[index]
        for key, value in changes.items():
            if key == "connected":
                self._set_connection(index, bool(value), tick)
            elif key == "buttons":
                state.buttons = value & 0xFFFFFFFF
            elif key == "lt":
                state.left_trigger = value
            elif key == "rt":
                state.right_trigger = value
            elif key == "lx":
                state.left_x = value
            elif key == "ly":
                state.left_y = value
            elif key == "rx":
                state.right_x = value
            elif key == "ry":
                state.right_y = value
        # A change set is one observable transition, regardless of the
        # order of connection and button fields within the scripted line.
        self._record_buttons(index, previous, tick)
        self._record_packet(index, previous_packet, tick)
        self._record_filtered_packet(index, previous_filtered, tick)
        return True

    def _visible_packet_state(self, index: int):
        if not self.connected[index]:
            return None
        state = self.states[index]
        return (state.buttons & 0xFFFFFFFF, state.left_trigger & 0xFF,
                state.right_trigger & 0xFF, state.left_x, state.left_y,
                state.right_x, state.right_y)

    def _xinput_visible(self, raw):
        # The XInput projection hides reserved and nonstandard button bits.
        if raw is None:
            return None
        if not self._xinput_enabled:
            return (0,) * 7
        return (raw[0] & XINPUT_BUTTON_MASK, *raw[1:])

    def xinput_state(self, index: int) -> bytes | None:
        """Return a nondestructive XINPUT_STATE for a connected slot."""
        if not self._valid_index(index):
            return None
        self.sync()
        return self._xinput_snapshot(index)

    def _xinput_snapshot(self, index: int) -> bytes | None:
        visible = self._xinput_visible(self._visible_packet_state(index))
        if visible is None:
            return None
        return struct.pack("<IHBBhhhh", self._xinput_revision[index], *visible)

    def xinput_capabilities(self, index: int) -> bytes | None:
        """Return the fixed capability record for a connected virtual slot."""
        if not self._valid_index(index) or self.state(index) is None:
            return None
        return XINPUT_CAPABILITIES

    def xinput_battery_information(self, index: int, dev_type: int) -> bytes | None:
        """Return fixed wired-controller or absent-headset metadata."""
        if dev_type not in (0, 1) or not self._valid_index(index) or self.state(index) is None:
            return None
        # BATTERY_TYPE_WIRED / BATTERY_TYPE_DISCONNECTED. Neither device
        # has a valid battery charge reading; use a deterministic zero byte.
        return bytes((1 if dev_type == 0 else 0, 0))

    def _append_xinput_key(self, index, key, flags):
        if len(self._xinput_keystrokes) == MAX_XINPUT_KEYSTROKES:
            self.xinput_keystrokes_dropped = min(_MAX_U64, self.xinput_keystrokes_dropped + 1)
        self._xinput_keystrokes.append((index, struct.pack("<HHHBB", key, 0, flags, index, 0)))

    def configure_xinput_repeat(self, delay: int, period: int) -> bool:
        """Opt into synthetic held-key repeats; zero/zero disables them."""
        if (type(delay) is not int or type(period) is not int
                or ((delay, period) != (0, 0) and
                    not (1 <= delay <= MAX_XINPUT_REPEAT_TICKS
                         and 1 <= period <= MAX_XINPUT_REPEAT_TICKS))):
            return False
        tick = int(self.now())
        self._sync_to(tick)
        if self._xinput_repeat == (delay, period):
            return True
        self._xinput_repeat = (delay, period)
        self._xinput_repeat_due.clear()
        if delay and self._xinput_enabled:
            for index in range(MAX_CONTROLLERS):
                for key in _xinput_keys(self._xinput_visible(self._visible_packet_state(index))):
                    self._xinput_repeat_due[index, key] = tick + delay
        return True

    def xinput_repeat_config(self) -> tuple[int, int]:
        return self._xinput_repeat

    def xinput_repeat_schedule(self) -> bytes | None:
        """Observe the next outstanding synthetic repeat for each held key."""
        tick = int(self.now())
        if not 0 <= tick <= _MAX_U64:
            return None
        self._sync_to(tick)
        entries = sorted(self._xinput_repeat_due.items())
        if (len(entries) > MAX_XINPUT_REPEAT_RECORDS
                or any(not 0 <= due <= _MAX_U64 for _, due in entries)):
            return None
        delay, period = self._xinput_repeat
        header = XINPUT_REPEAT_SCHEDULE_HEADER.pack(
            tick, delay, period, len(entries), int(self._xinput_enabled))
        records = b"".join(XINPUT_REPEAT_SCHEDULE_RECORD.pack(slot, key, 0, due)
                           for (slot, key), due in entries)
        return header + records + bytes(XINPUT_REPEAT_SCHEDULE_BYTES - len(header) - len(records))

    def _record_xinput_repeats(self, tick: int) -> None:
        # Count all owed repeats without stepping through an arbitrarily
        # large clock jump. Only the newest FIFO-capacity events per key
        # can survive globally. Merge those suffixes in timestamp order.
        period = self._xinput_repeat[1]
        if not period or not self._xinput_repeat_due:
            return
        tail = []
        total = 0
        for (index, key), due in self._xinput_repeat_due.items():
            if due > tick:
                continue
            count = 1 + (tick - due) // period
            total += count
            self._xinput_repeat_due[index, key] = due + count * period
            tail.extend((due + i * period, index, key)
                        for i in range(max(0, count - MAX_XINPUT_KEYSTROKES), count))
        if not total:
            return
        self.xinput_keystrokes_dropped = min(
            _MAX_U64, self.xinput_keystrokes_dropped +
            max(0, len(self._xinput_keystrokes) + total - MAX_XINPUT_KEYSTROKES))
        if total >= MAX_XINPUT_KEYSTROKES:
            self._xinput_keystrokes.clear()
        for _, index, key in sorted(tail)[-MAX_XINPUT_KEYSTROKES:]:
            self._xinput_keystrokes.append((index, struct.pack("<HHHBB", key, 0, 5, index, 0)))

    def _record_xinput_transition(self, index, previous, current, tick):
        if previous == current:
            return
        self._xinput_revision[index] = (self._xinput_revision[index] + 1) & 0xFFFFFFFF
        if current is None:
            # Remove only this disconnected slot's unread records and timers.
            self._xinput_keystrokes = deque(
                (event for event in self._xinput_keystrokes if event[0] != index),
                maxlen=MAX_XINPUT_KEYSTROKES)
            self._xinput_repeat_due = {k: v for k, v in self._xinput_repeat_due.items() if k[0] != index}
            return
        if not self._xinput_enabled:
            return
        before = _xinput_keys(previous)
        after = _xinput_keys(current)
        # Releases before presses; within each set use ascending VK_PAD.
        for changed, flags in ((before - after, 2), (after - before, 1)):
            for key in sorted(changed):
                self._append_xinput_key(index, key, flags)
                if flags == 2:
                    self._xinput_repeat_due.pop((index, key), None)
                elif self._xinput_repeat[0]:
                    self._xinput_repeat_due[index, key] = tick + self._xinput_repeat[0]

    def read_xinput_keystroke(self, index, consumer) -> int:
        """Deliver one oldest matching virtual key edge after the sink succeeds."""
        if index != XINPUT_ANY and not self._valid_index(index):
            return ERROR_INVALID_PARAMETER
        self.sync()
        if index != XINPUT_ANY and not self.connected[index]:
            return ERROR_DEVICE_NOT_CONNECTED
        for position, (slot, record) in enumerate(self._xinput_keystrokes):
            if index == XINPUT_ANY or slot == index:
                consumer(record)
                del self._xinput_keystrokes[position]
                return 0
        return ERROR_EMPTY

    def read_xinput_keystrokes(self, index, capacity, consumer, *, consume=True) -> int:
        """Deliver a bounded oldest matching batch, optionally without removal."""
        if (type(index) is not int or (index != XINPUT_ANY and not self._valid_index(index))
                or type(capacity) is not int or not 1 <= capacity <= MAX_XINPUT_KEYSTROKES
                or type(consume) is not bool):
            return 0
        self.sync()
        if index != XINPUT_ANY and not self.connected[index]:
            return 0
        positions, records = [], []
        for position, (slot, record) in enumerate(self._xinput_keystrokes):
            if index == XINPUT_ANY or slot == index:
                positions.append(position)
                records.append(record)
                if len(records) == capacity:
                    break
        if not records:
            return 0
        # Publish once, then remove only the delivered matching positions.
        # A rejecting sink cannot consume records or reorder other slots.
        consumer(tuple(records))
        if consume:
            for position in reversed(positions):
                del self._xinput_keystrokes[position]
        return len(records)

    def xinput_keystroke_stats(self):
        """Synchronized non-consuming shared FIFO occupancy and lifetime loss."""
        self.sync()
        counts = [0] * MAX_CONTROLLERS
        for index, _ in self._xinput_keystrokes:
            counts[index] += 1
        return (sum(counts), *counts, int(self._xinput_enabled), self.xinput_keystrokes_dropped)

    def xinput_enable(self, enabled: bool) -> None:
        """Gate the named XInput projection and shared virtual motor output."""
        tick = int(self.now())
        self._sync_to(tick)
        if self._xinput_enabled == enabled:
            return
        previous = [self._xinput_visible(self._visible_packet_state(i))
                    for i in range(MAX_CONTROLLERS)]
        self._xinput_enabled = enabled
        if not enabled:
            self._xinput_keystrokes.clear()
            self._xinput_repeat_due.clear()
        for index in range(MAX_CONTROLLERS):
            self._record_xinput_transition(index, previous[index],
                                           self._xinput_visible(self._visible_packet_state(index)), tick)
            if self.connected[index]:
                left, right = self._motor_requests[index] if enabled else (0, 0)
                self._set_motor_state(index, left, right, tick)

    def _record_packet(self, index: int, previous, tick: int) -> None:
        current = self._visible_packet_state(index)
        self._record_xinput_transition(index, self._xinput_visible(previous),
                                       self._xinput_visible(current), tick)
        if previous != current:
            self._packet_revision[index] = (self._packet_revision[index] + 1) & _MAX_U64
            self._packet_tick[index] = tick & _MAX_U64
            queue = self._packet_events[index]
            if len(queue) == MAX_PACKET_EVENTS:
                self._packet_dropped[index] = min(_MAX_U64, self._packet_dropped[index] + 1)
            queue.append(self._packet_snapshot(index))

    def _visible_filtered_packet_state(self, index: int) -> bytes | None:
        state = self._filtered_state(index)
        return None if state is None else state.packed()

    def _record_filtered_packet(self, index: int, previous, tick: int) -> None:
        # Update independent analog route latches even when merged output
        # bits do not change (another route or raw button can hold a bit).
        state = self._filtered_state(index, update_latches=True)
        current = None if state is None else state.packed()
        if current == previous:
            return
        before_buttons = int.from_bytes(previous[:4], "little") if previous is not None else 0
        after_buttons = int.from_bytes(current[:4], "little") if current is not None else 0
        self._append_button_transition(self._filtered_button_events, self._filtered_button_dropped,
                                       index, before_buttons, after_buttons, tick)
        revision = (self._filtered_packet_revision[index] + 1) & _MAX_U64
        stamp = tick & _MAX_U64
        self._filtered_packet_revision[index] = revision
        self._filtered_packet_tick[index] = stamp
        queue = self._filtered_packet_events[index]
        if len(queue) == MAX_PACKET_EVENTS:
            self._filtered_packet_dropped[index] = min(
                _MAX_U64, self._filtered_packet_dropped[index] + 1)
        queue.append(struct.pack("<QQII", revision, stamp, int(current is not None), 0)
                     + (current if current is not None else bytes(STATE_BYTES)))

    def filtered_packet(self, index: int) -> bytes | None:
        """Read the independent calibrated revision, tick and visible bytes."""
        if not self._valid_index(index):
            return None
        self.sync()
        return self._filtered_packet_snapshot(index)

    def _filtered_packet_snapshot(self, index: int) -> bytes:
        state = self._visible_filtered_packet_state(index)
        header = struct.pack("<QQII", self._filtered_packet_revision[index],
                             self._filtered_packet_tick[index], int(state is not None), 0)
        return header + (state if state is not None else bytes(STATE_BYTES))

    def filtered_packet_events(self, index: int) -> tuple[bytes, ...] | None:
        if not self._valid_index(index):
            return None
        self.sync()
        return tuple(self._filtered_packet_events[index])

    def filtered_packet_event_stats(self, index: int) -> tuple[int, int] | None:
        if not self._valid_index(index):
            return None
        self.sync()
        return len(self._filtered_packet_events[index]), self._filtered_packet_dropped[index]

    def read_filtered_packet_event(self, index: int, consumer) -> bool:
        return bool(self.read_filtered_packet_events(index, 1, lambda batch: consumer(batch[0])))

    def read_filtered_packet_events(self, index: int, capacity: int, consumer, *, consume=True) -> int:
        return self._read_events(self._filtered_packet_events, index, capacity,
                                 MAX_PACKET_EVENTS, consumer, consume=consume)

    def _packet_snapshot(self, index: int) -> bytes:
        # Never synchronize recursively while recording a scripted change.
        visible = self.connected[index]
        header = struct.pack("<QQII", self._packet_revision[index],
                             self._packet_tick[index], int(visible), 0)
        return header + (self.states[index].packed() if visible else bytes(STATE_BYTES))

    def packet(self, index: int) -> bytes | None:
        """Return a coherent raw snapshot, including a disconnected slot."""
        if not self._valid_index(index):
            return None
        self.sync()
        return self._packet_snapshot(index)

    def device_snapshot(self) -> bytes:
        """Observe all four slots and three projections at one guest tick."""
        tick = int(self.now())
        self._sync_to(tick)
        mask = sum(int(connected) << i for i, connected in enumerate(self.connected))
        header = DEVICE_SNAPSHOT_HEADER.pack(tick & _MAX_U64, mask, int(self._xinput_enabled))
        # Do not call the public per-slot accessors here: each would poll
        # the clock again, so later slots could include future events.
        return header + b"".join(
            self._packet_snapshot(i) + self._filtered_packet_snapshot(i)
            + (self._xinput_snapshot(i) or bytes(XINPUT_STATE_BYTES))
            for i in range(MAX_CONTROLLERS))

    def packet_events(self, index: int) -> tuple[bytes, ...] | None:
        """Observe unread immutable packet snapshots without draining them."""
        if not self._valid_index(index):
            return None
        self.sync()
        return tuple(self._packet_events[index])

    def packet_event_stats(self, index: int) -> tuple[int, int] | None:
        """Return unread count and cumulative overflow loss for one slot."""
        if not self._valid_index(index):
            return None
        self.sync()
        return len(self._packet_events[index]), self._packet_dropped[index]

    def read_packet_event(self, index: int, consumer) -> bool:
        """Deliver the oldest raw packet; dequeue only after sink success."""
        if not self._valid_index(index):
            return False
        self.sync()
        queue = self._packet_events[index]
        if not queue:
            return False
        consumer(queue[0])
        queue.popleft()
        return True

    def _read_events(self, queues, index: int, capacity: int, limit: int, consumer, *, consume=True) -> int:
        if (not self._valid_index(index) or type(capacity) is not int
                or not 1 <= capacity <= limit):
            return 0
        self.sync()
        queue = queues[index]
        batch = tuple(islice(queue, capacity))
        if not batch:
            return 0
        consumer(batch)
        if consume:
            for _ in batch:
                queue.popleft()
        return len(batch)

    def acknowledge_events(self, index, records, *, filtered=False, buttons=False) -> bool:
        """Remove only a complete matching prefix of one selected FIFO."""
        limit = MAX_BUTTON_EVENTS if buttons else MAX_PACKET_EVENTS
        if not self._valid_index(index) or not 1 <= len(records) <= limit:
            return False
        if buttons:
            queues = self._filtered_button_events if filtered else self._button_events
        else:
            queues = self._filtered_packet_events if filtered else self._packet_events
        # Freeze the supplied list before advancing the guest timeline.
        records = tuple(records)
        self.sync()
        queue = queues[index]
        if tuple(islice(queue, len(records))) != records:
            return False
        for _ in records:
            queue.popleft()
        return True

    def read_packet_events(self, index: int, capacity: int, consumer, *, consume=True) -> int:
        """Deliver up to capacity raw snapshots as one immutable batch."""
        return self._read_events(self._packet_events, index, capacity,
                                 MAX_PACKET_EVENTS, consumer, consume=consume)

    def read_button_events(self, index: int, capacity: int, consumer, *, consume=True) -> int:
        """Deliver up to capacity button transitions as one immutable batch."""
        return self._read_events(self._button_events, index, capacity,
                                 MAX_BUTTON_EVENTS, consumer, consume=consume)

    def _visible_buttons(self, index: int) -> int:
        return self.states[index].buttons & 0xFFFFFFFF if self.connected[index] else 0

    def _record_buttons(self, index: int, previous: int, tick: int) -> None:
        self._append_button_transition(self._button_events, self._button_dropped,
                                       index, previous, self._visible_buttons(index), tick)

    @staticmethod
    def _append_button_transition(queues, dropped, index, previous, current, tick):
        if current == previous:
            return
        queue = queues[index]
        if len(queue) == MAX_BUTTON_EVENTS:
            dropped[index] = min(_MAX_U64, dropped[index] + 1)
        queue.append((tick & _MAX_U64, current & ~previous, previous & ~current))

    def filtered_button_events(self, index: int):
        """Observe unread mapped button transitions without draining."""
        if not self._valid_index(index):
            return None
        self.sync()
        return tuple(self._filtered_button_events[index])

    def filtered_button_event_stats(self, index: int):
        if not self._valid_index(index):
            return None
        self.sync()
        return len(self._filtered_button_events[index]), self._filtered_button_dropped[index]

    def read_filtered_button_events(self, index: int, capacity: int, consumer, *, consume=True) -> int:
        return self._read_events(self._filtered_button_events, index, capacity,
                                 MAX_BUTTON_EVENTS, consumer, consume=consume)

    def read_filtered_button_event(self, index: int, consumer) -> bool:
        return bool(self.read_filtered_button_events(index, 1, lambda batch: consumer(batch[0])))

    @staticmethod
    def _valid_index(index: int) -> bool:
        return type(index) is int and 0 <= index < MAX_CONTROLLERS

    def button_events(self, index: int) -> tuple[tuple[int, int, int], ...] | None:
        """Observe the unread (tick, pressed, released) records without draining."""
        if not self._valid_index(index):
            return None
        self.sync()
        return tuple(self._button_events[index])

    def button_event_stats(self, index: int) -> tuple[int, int] | None:
        """Return pending count and cumulative overflow loss for this controller."""
        if not self._valid_index(index):
            return None
        self.sync()
        return len(self._button_events[index]), self._button_dropped[index]

    def button_events_dropped(self, index: int) -> int | None:
        stats = self.button_event_stats(index)
        return None if stats is None else stats[1]

    def read_button_event(self, index: int, consumer) -> bool:
        """Deliver the oldest record, consuming it only after the sink returns."""
        if not self._valid_index(index):
            return False
        self.sync()
        queue = self._button_events[index]
        if not queue:
            return False
        consumer(queue[0])
        queue.popleft()
        return True

    def sync(self) -> int:
        """Apply every scripted change whose tick has already passed."""
        return self._sync_to(int(self.now()))

    def _sync_to(self, now: int) -> int:
        applied = 0
        while self.position < len(self.events) and self.events[self.position][0] <= now:
            tick, index, changes = self.events[self.position]
            # Every scripted change at a tick precedes its same-tick
            # repeats; earlier repeats precede this transition.
            self._record_xinput_repeats(tick - 1)
            # Timed output expires at its absolute deadline, even when
            # this poll jumps over it. Expirations precede script changes
            # at the same tick (in slot order), avoiding double stops.
            self._expire_motor_requests(tick)
            if 0 <= index < MAX_CONTROLLERS:
                self._apply(index, changes, tick)
            self.position += 1
            applied += 1
        self._expire_motor_requests(now)
        self._record_xinput_repeats(now)
        return applied

    def _expire_motor_requests(self, through: int) -> None:
        # At most four finite sequences of 32 segments plus one-shot
        # requests are live. Re-select the earliest boundary after each
        # advance so a large clock jump preserves cross-slot ordering.
        while True:
            due = min(((deadline, index) for index, deadline
                       in enumerate(self._motor_deadlines)
                       if deadline is not None and deadline <= through), default=None)
            if due is None:
                return
            deadline, index = due
            sequence = self._motor_sequences[index]
            if sequence is not None:
                segments, ordinal = sequence
                ordinal += 1
                if ordinal < len(segments):
                    next_deadline, left, right = segments[ordinal]
                    self._motor_sequences[index] = (segments, ordinal)
                    self._motor_deadlines[index] = next_deadline
                    self._motor_requests[index] = (left, right)
                    if self._xinput_enabled:
                        self._set_motor_state(index, left, right, deadline)
                    continue
            self._motor_sequences[index] = None
            self._motor_deadlines[index] = None
            self._motor_requests[index] = (0, 0)
            self._set_motor_state(index, 0, 0, deadline)

    def _set_motor_state(self, index: int, left: int, right: int, tick: int) -> None:
        if self._vibration[index] == (left, right):
            return
        self._vibration[index] = (left, right)
        if len(self._vibration_events) == MAX_VIBRATION_EVENTS:
            self.vibration_dropped += 1
        self._vibration_events.append((tick, index, left, right))
        if len(self._unread_vibration_events) == MAX_VIBRATION_EVENTS:
            self._unread_vibration_dropped = min(
                _MAX_U64, self._unread_vibration_dropped + 1)
        self._unread_vibration_events.append((tick & _MAX_U64, index, left, right))

    def _set_vibration_request(self, index, left, right, duration=None) -> bool:
        if (not self._valid_index(index)
                or type(left) is not int or not 0 <= left <= VIBRATION_MAX
                or type(right) is not int or not 0 <= right <= VIBRATION_MAX
                or (duration is not None and
                    (type(duration) is not int or not 1 <= duration <= MAX_VIBRATION_DURATION_TICKS))):
            return False
        tick = int(self.now())
        if duration is not None and not 0 <= tick <= _MAX_U64 - duration:
            return False
        self._sync_to(tick)
        if not self.connected[index]:
            return False
        self._replace_vibration_requests(((index, duration, left, right),), tick)
        return True

    def _replace_vibration_requests(self, requests, tick):
        # Install every requested schedule before publishing motor edges.
        # Callers already validated values, connected slots and deadlines.
        for index, duration, left, right in requests:
            self._motor_requests[index] = (left, right)
            self._motor_sequences[index] = None
            self._motor_deadlines[index] = None if duration is None else tick + duration
        if self._xinput_enabled:
            for index, _, left, right in requests:
                self._set_motor_state(index, left, right, tick)

    def set_vibration_bank(self, mask, records) -> bool:
        """Replace selected connected slots at one synthetic time boundary."""
        if (type(mask) is not int or not 1 <= mask < 1 << MAX_CONTROLLERS
                or not isinstance(records, (tuple, list)) or len(records) != MAX_CONTROLLERS):
            return False
        frozen = []
        for index, row in enumerate(records):
            if (not isinstance(row, (tuple, list)) or len(row) != 3
                    or any(type(value) is not int for value in row)):
                return False
            duration, left, right = row
            if not mask & (1 << index):
                if (duration, left, right) != (0, 0, 0):
                    return False
                continue
            if (not 0 <= duration <= MAX_VIBRATION_DURATION_TICKS
                    or not 0 <= left <= VIBRATION_MAX or not 0 <= right <= VIBRATION_MAX):
                return False
            frozen.append((index, duration or None, left, right))
        tick = int(self.now())
        if not 0 <= tick <= _MAX_U64 - max(duration or 0 for _, duration, _, _ in frozen):
            return False
        self._sync_to(tick)
        if any(not self.connected[index] for index, _, _, _ in frozen):
            return False
        self._replace_vibration_requests(tuple(frozen), tick)
        return True

    def vibration_bank_state(self) -> bytes | None:
        """Read all connected request and sequence states at one tick."""
        tick = int(self.now())
        if not 0 <= tick <= _MAX_U64:
            return None
        self._sync_to(tick)
        mask = sum(1 << index for index, connected in enumerate(self.connected) if connected)
        result = bytearray(VIBRATION_BANK_HEADER.pack(tick, mask, int(self._xinput_enabled)))
        for index in range(MAX_CONTROLLERS):
            if not self.connected[index]:
                result.extend(bytes(VIBRATION_BANK_SLOT.size))
                continue
            deadline = self._motor_deadlines[index]
            final = deadline or 0
            ordinal = count = 0
            flags = VIBRATION_TIMED if deadline is not None else 0
            sequence = self._motor_sequences[index]
            if sequence is not None:
                segments, ordinal = sequence
                final, count = segments[-1][0], len(segments)
                flags |= VIBRATION_BANK_SEQUENCE
            result.extend(VIBRATION_BANK_SLOT.pack(deadline or 0, final, ordinal, count,
                *self._motor_requests[index], *self._vibration[index], flags, 0))
        return bytes(result)

    def set_vibration(self, index: int, left: int, right: int) -> bool:
        """Set an indefinite virtual motor request and cancel any deadline."""
        return self._set_vibration_request(index, left, right)

    def set_vibration_for(self, index: int, left: int, right: int, duration: int) -> bool:
        """Replace a request until tick+duration; no physical motor output."""
        if type(duration) is not int:
            return False
        return self._set_vibration_request(index, left, right, duration)

    def set_vibration_sequence(self, index: int, segments) -> bool:
        """Atomically replace a slot with a finite virtual motor timeline."""
        if (not self._valid_index(index) or not isinstance(segments, (list, tuple))
                or not 1 <= len(segments) <= MAX_VIBRATION_SEGMENTS):
            return False
        # Freeze the entire source, including future segments, before
        # polling or changing any request. No mutable guest references.
        frozen = []
        total = 0
        for segment in segments:
            if not isinstance(segment, (list, tuple)) or len(segment) != 3:
                return False
            duration, left, right = segment
            if (type(duration) is not int or not 1 <= duration <= MAX_VIBRATION_DURATION_TICKS
                    or type(left) is not int or not 0 <= left <= VIBRATION_MAX
                    or type(right) is not int or not 0 <= right <= VIBRATION_MAX):
                return False
            total += duration
            frozen.append((total, left, right))
        tick = int(self.now())
        if not 0 <= tick <= _MAX_U64 - total:
            return False
        self._sync_to(tick)
        if not self.connected[index]:
            return False
        absolute = tuple((tick + end, left, right) for end, left, right in frozen)
        deadline, left, right = absolute[0]
        self._motor_sequences[index] = (absolute, 0)
        self._motor_deadlines[index] = deadline
        self._motor_requests[index] = (left, right)
        if self._xinput_enabled:
            self._set_motor_state(index, left, right, tick)
        return True

    def vibration_sequence_state(self, index: int) -> tuple | None:
        """One checked snapshot: active ordinal/boundaries and current motors."""
        if not self._valid_index(index):
            return None
        tick = int(self.now())
        if not 0 <= tick <= _MAX_U64:
            return None
        self._sync_to(tick)
        if not self.connected[index]:
            return None
        sequence = self._motor_sequences[index]
        flags = VIBRATION_ENABLED if self._xinput_enabled else 0
        if sequence is None:
            next_boundary = final_boundary = ordinal = count = 0
        else:
            segments, ordinal = sequence
            count = len(segments)
            next_boundary, final_boundary = segments[ordinal][0], segments[-1][0]
            flags |= VIBRATION_SEQUENCE_ACTIVE
        return (tick, next_boundary, final_boundary, ordinal, count,
                *self._motor_requests[index], *self._vibration[index], flags, 0)

    def vibration_schedule(self, index: int) -> VibrationSchedule | None:
        """Sample one connected slot's requested/effective output together."""
        if not self._valid_index(index):
            return None
        tick = int(self.now())
        if not 0 <= tick <= _MAX_U64:
            return None
        self._sync_to(tick)
        if not self.connected[index]:
            return None
        return VibrationSchedule(tick, self._motor_deadlines[index],
                                 self._motor_requests[index], self._vibration[index],
                                 self._xinput_enabled)

    def vibration(self, index: int) -> tuple[int, int] | None:
        """Read the current virtual motor levels of a connected controller."""
        if type(index) is not int or not 0 <= index < MAX_CONTROLLERS:
            return None
        self.sync()
        return self._vibration[index] if self.connected[index] else None

    def vibration_events(self) -> tuple[tuple[int, int, int, int], ...]:
        """Snapshot the latest motor transitions as (tick, index, left, right)."""
        self.sync()
        return tuple(self._vibration_events)

    def vibration_event_stats(self) -> tuple[int, int]:
        """Unread guest records and cumulative overflow loss, across all slots."""
        self.sync()
        return len(self._unread_vibration_events), self._unread_vibration_dropped

    def read_vibration_events(self, capacity: int, consumer, *, consume=True) -> int:
        """Observe a global batch; optionally drain only after sink success."""
        if type(capacity) is not int or not 1 <= capacity <= MAX_VIBRATION_EVENTS:
            return 0
        self.sync()
        queue = self._unread_vibration_events
        batch = tuple(islice(queue, capacity))
        if not batch:
            return 0
        consumer(batch)
        if consume:
            for _ in batch:
                queue.popleft()
        return len(batch)

    def acknowledge_vibration_events(self, records) -> bool:
        """Consume only an exact current prefix of the global guest FIFO."""
        records = tuple(records)
        if not 1 <= len(records) <= MAX_VIBRATION_EVENTS:
            return False
        self.sync()
        queue = self._unread_vibration_events
        if tuple(islice(queue, len(records))) != records:
            return False
        for _ in records:
            queue.popleft()
        return True

    def read_vibration_event(self, consumer) -> bool:
        return bool(self.read_vibration_events(1, lambda batch: consumer(batch[0])))

    def count(self) -> int:
        self.sync()
        return sum(1 for flag in self.connected if flag)

    def state(self, index: int):
        """Return a controller state, or ``None`` when it is not connected."""
        self.sync()
        if not 0 <= index < MAX_CONTROLLERS or not self.connected[index]:
            return None
        return self.states[index]

    def set_dead_zones(self, index: int, left: int, right: int, trigger: int) -> bool:
        """Configure the optional axial filtered view for a controller slot."""
        if (not self._valid_index(index)
                or type(left) is not int or not 0 <= left < STICK_MAX
                or type(right) is not int or not 0 <= right < STICK_MAX
                or type(trigger) is not int or not 0 <= trigger < TRIGGER_MAX):
            return False
        return self.set_axis_calibration(
            index, ((trigger, TRIGGER_MAX),) * 2
            + ((left, -STICK_MIN),) * 2 + ((right, -STICK_MIN),) * 2)

    @staticmethod
    def _calibration_snapshot(calibration):
        if not isinstance(calibration, (tuple, list)) or len(calibration) != 6:
            return None
        for axis, pair in enumerate(calibration):
            positive_limit = TRIGGER_MAX if axis < 2 else STICK_MAX
            maximum = TRIGGER_MAX if axis < 2 else -STICK_MIN
            if (not isinstance(pair, (tuple, list)) or len(pair) != 2
                    or any(type(v) is not int for v in pair)):
                return None
            threshold, saturation = pair
            if not (0 <= threshold < min(saturation, positive_limit)
                    and saturation <= maximum):
                return None
        return tuple(tuple(pair) for pair in calibration)

    @staticmethod
    def _button_map_snapshot(mapping):
        if not isinstance(mapping, (tuple, list)) or len(mapping) != len(_BUTTON_MAP_SOURCES):
            return None
        snapshot = tuple(mapping)
        if any(type(value) is not int or value not in _BUTTON_MAP_OUTPUTS
               for value in snapshot):
            return None
        return snapshot

    @staticmethod
    def _analog_map_snapshot(mapping):
        if not isinstance(mapping, (tuple, list)) or len(mapping) != 6:
            return None
        snapshot = tuple(mapping)
        if (any(type(value) is not int or not 0 <= value <= 2 for value in snapshot[:2])
                or any(type(value) is not int or not -4 <= value <= 4 for value in snapshot[2:])):
            return None
        return snapshot

    @staticmethod
    def _radial_snapshot(calibration):
        if not isinstance(calibration, (tuple, list)) or len(calibration) != 2:
            return None
        snapshot = []
        for pair in calibration:
            if (not isinstance(pair, (tuple, list)) or len(pair) != 2
                    or any(type(v) is not int for v in pair)):
                return None
            low, high = pair
            if (low, high) != (0, 0) and not 0 <= low < high <= STICK_MAX:
                return None
            snapshot.append((low, high))
        return tuple(snapshot)

    def set_radial_calibration(self, index: int, calibration) -> bool:
        if not self._valid_index(index):
            return False
        snapshot = self._radial_snapshot(calibration)
        return snapshot is not None and self._install_filter(index, radial=snapshot)

    def radial_calibration(self, index: int):
        return self._radial_calibrations[index] if self._valid_index(index) else None

    @staticmethod
    def _axis_button_map_snapshot(mapping):
        if not isinstance(mapping, (tuple, list)) or len(mapping) != len(_AXIS_BUTTON_LIMITS):
            return None
        for pair, limit in zip(mapping, _AXIS_BUTTON_LIMITS):
            if (not isinstance(pair, (tuple, list)) or len(pair) != 2
                    or any(type(v) is not int for v in pair)):
                return None
            threshold, target = pair
            if (threshold, target) != (0, 0) and not (
                    1 <= threshold <= limit and target in _BUTTON_MAP_OUTPUTS and target != 0):
                return None
        return tuple(tuple(pair) for pair in mapping)

    def set_axis_button_map(self, index: int, mapping) -> bool:
        """Route ten final projected analog directions to filtered digital bits."""
        if not self._valid_index(index):
            return False
        snapshot = self._axis_button_map_snapshot(mapping)
        return snapshot is not None and self._install_filter(index, axis_buttons=snapshot)

    def axis_button_map(self, index: int):
        """Read the immutable configuration, without polling the timeline."""
        return self._axis_button_maps[index] if self._valid_index(index) else None

    @staticmethod
    def _axis_button_release_snapshot(release, mapping):
        if not isinstance(release, (tuple, list)) or len(release) != len(mapping):
            return None
        release = tuple(release)
        if any(type(value) is not int or not 0 <= value <= press
               for value, (press, _) in zip(release, mapping)):
            return None
        return release

    def set_axis_button_release_thresholds(self, index: int, release) -> bool:
        """Configure independent release boundaries; zero inherits the press threshold."""
        if not self._valid_index(index):
            return False
        snapshot = self._axis_button_release_snapshot(release, self._axis_button_maps[index])
        return snapshot is not None and self._install_filter(index, axis_release=snapshot)

    def axis_button_release_thresholds(self, index: int):
        return self._axis_button_release[index] if self._valid_index(index) else None

    @staticmethod
    def _response_snapshot(curves):
        if not isinstance(curves, (tuple, list)) or len(curves) != 6:
            return None
        for knots in curves:
            if (not isinstance(knots, (tuple, list)) or len(knots) != 3
                    or any(type(value) is not int for value in knots)):
                return None
            if not 0 <= knots[0] <= knots[1] <= knots[2] <= _RESPONSE_SCALE:
                return None
        return tuple(tuple(knots) for knots in curves)

    def set_response_curves(self, index: int, curves) -> bool:
        if not self._valid_index(index):
            return False
        snapshot = self._response_snapshot(curves)
        return snapshot is not None and self._install_filter(index, response=snapshot)

    def response_curves(self, index: int):
        return self._response_curves[index] if self._valid_index(index) else None

    def _replace_filter(self, index, *, calibration=None, buttons=None, analog=None, radial=None,
                        axis_buttons=None, response=None, axis_release=None):
        """Install already validated fields without polling or publishing."""
        if calibration is not None:
            self._calibrations[index] = calibration
        if buttons is not None:
            self._button_maps[index] = buttons
        if analog is not None:
            self._analog_maps[index] = analog
        if radial is not None:
            self._radial_calibrations[index] = radial
        old_routes = self._axis_button_maps[index]
        old_release = self._axis_button_release[index]
        new_routes = old_routes if axis_buttons is None else axis_buttons
        # Legacy changed routes revert to their original single threshold.
        # Unchanged routes retain their supplemental setting and latch.
        if axis_release is None:
            axis_release = tuple(release if old == new else 0 for
                                 old, new, release in zip(old_routes, new_routes, old_release))
        for i, (old, new, release_before, release_after) in enumerate(
                zip(old_routes, new_routes, old_release, axis_release)):
            if old != new or release_before != release_after:
                self._axis_button_latches[index] &= ~(1 << i)
        self._axis_button_maps[index] = new_routes
        self._axis_button_release[index] = axis_release
        if response is not None:
            self._response_curves[index] = response

    def _install_filter_bank(self, snapshots):
        """Publish selected validated configurations at one guest boundary."""
        tick = int(self.now())
        self._sync_to(tick)
        previous = {index: self._visible_filtered_packet_state(index)
                    for index, _ in snapshots}
        for index, fields in snapshots:
            self._replace_filter(index, **fields)
        for index, _ in snapshots:
            self._record_filtered_packet(index, previous[index], tick)
        return True

    def _install_filter(self, index, **fields):
        # Due script transitions use old configuration. Replace only
        # validated fields, then publish the final filtered state once.
        return self._install_filter_bank(((index, fields),))

    def set_axis_calibration(self, index: int, calibration) -> bool:
        """Replace all six threshold/saturation pairs as one checked record."""
        if not self._valid_index(index):
            return False
        snapshot = self._calibration_snapshot(calibration)
        return snapshot is not None and self._install_filter(index, calibration=snapshot)

    def axis_calibration(self, index: int):
        """Read configuration, also for disconnected slots, without polling."""
        return self._calibrations[index] if self._valid_index(index) else None

    def set_button_map(self, index: int, mapping) -> bool:
        """Replace the filtered view's fourteen independent digital routes."""
        if not self._valid_index(index):
            return False
        snapshot = self._button_map_snapshot(mapping)
        return snapshot is not None and self._install_filter(index, buttons=snapshot)

    def button_map(self, index: int):
        """Read an immutable slot configuration without polling the timeline."""
        return self._button_maps[index] if self._valid_index(index) else None

    def set_analog_map(self, index: int, mapping) -> bool:
        """Route calibrated axes to the filtered destinations only."""
        if not self._valid_index(index):
            return False
        snapshot = self._analog_map_snapshot(mapping)
        return snapshot is not None and self._install_filter(index, analog=snapshot)

    def analog_map(self, index: int):
        """Read configuration, also for disconnected slots, without polling."""
        return self._analog_maps[index] if self._valid_index(index) else None

    def set_filter_profile(self, index: int, calibration, buttons, analog, *, radial=None,
                           axis_buttons=None, response=None, axis_release=None) -> bool:
        """Validate all parts before publishing at most one filtered change."""
        fields = self._filter_profile_snapshot(index, calibration, buttons, analog,
                                               radial=radial, axis_buttons=axis_buttons,
                                               response=response, axis_release=axis_release)
        return fields is not None and self._install_filter(index, **fields)

    def _filter_profile_snapshot(self, index, calibration, buttons, analog, *, radial=None,
                                 axis_buttons=None, response=None, axis_release=None):
        """Freeze and validate a complete or legacy partial configuration."""
        if not self._valid_index(index):
            return None
        calibration = self._calibration_snapshot(calibration)
        buttons = self._button_map_snapshot(buttons)
        analog = self._analog_map_snapshot(analog)
        if calibration is None or buttons is None or analog is None:
            return None
        if radial is not None:
            radial = self._radial_snapshot(radial)
            if radial is None:
                return None
        if axis_buttons is not None:
            axis_buttons = self._axis_button_map_snapshot(axis_buttons)
            if axis_buttons is None:
                return None
        if response is not None:
            response = self._response_snapshot(response)
            if response is None:
                return None
        if axis_release is not None:
            axis_release = self._axis_button_release_snapshot(
                axis_release, self._axis_button_maps[index] if axis_buttons is None else axis_buttons)
            if axis_release is None:
                return None
        return dict(calibration=calibration, buttons=buttons, analog=analog,
                    radial=radial, axis_buttons=axis_buttons,
                    response=response, axis_release=axis_release)

    def filter_profile(self, index: int):
        """Return the three immutable configuration records without polling."""
        if not self._valid_index(index):
            return None
        return self._calibrations[index], self._button_maps[index], self._analog_maps[index]

    def _filtered_analog(self, index: int, triggers, sticks):
        left, right, *routes = self._analog_maps[index]
        # Optional paired radial calibration acts on the source sticks
        # after axial calibration, before the independent output routes.
        left_radial, right_radial = self._radial_calibrations[index]
        sticks = (*_radial_calibration(*sticks[:2], left_radial),
                  *_radial_calibration(*sticks[2:], right_radial))
        curves = self._response_curves[index]
        triggers = tuple(_response_curve(v, k, TRIGGER_MAX) for v, k in zip(triggers, curves[:2]))
        sticks = tuple(_response_curve(v, k, -STICK_MIN if v < 0 else STICK_MAX)
                       for v, k in zip(sticks, curves[2:]))
        # All routes read the same already-calibrated sources. Repeated
        # selectors duplicate a value; zero disables that output.
        mapped_triggers = tuple(triggers[route-1] if route else 0 for route in (left, right))
        mapped_sticks = []
        for route in routes:
            value = sticks[abs(route)-1] if route else 0
            # Saturating negation of the asymmetric signed short endpoint.
            mapped_sticks.append(min(STICK_MAX, -value) if route < 0 else value)
        return (*mapped_triggers, *mapped_sticks)

    def _filtered_buttons(self, index: int, raw: int) -> int:
        result = raw & (0xFFFFFFFF ^ XINPUT_BUTTON_MASK)
        for source, target in zip(_BUTTON_MAP_SOURCES, self._button_maps[index]):
            if raw & source:
                result |= target
        return result

    def filtered_state(self, index: int) -> ControllerState | None:
        """Return a separate calibrated snapshot without changing raw state."""
        if not self._valid_index(index):
            return None
        self.sync()
        return self._filtered_state(index)

    def _filtered_state(self, index: int, *, update_latches=False) -> ControllerState | None:
        # Never synchronize recursively during a timeline transition.
        if not self.connected[index]:
            return None
        state = self.states[index]
        lt, rt, lx, ly, rx, ry = self._calibrations[index]
        values = self._filtered_analog(
            index,
            (_axis_calibration(state.left_trigger, lt, TRIGGER_MAX),
             _axis_calibration(state.right_trigger, rt, TRIGGER_MAX)),
            (_stick_calibration(state.left_x, lx), _stick_calibration(state.left_y, ly),
             _stick_calibration(state.right_x, rx), _stick_calibration(state.right_y, ry)))
        buttons = self._filtered_buttons(index, state.buttons)
        axis_buttons = self._axis_button_maps[index]
        if axis_buttons != _DEFAULT_AXIS_BUTTON_MAP:
            magnitudes = (*values[:2], *(direction * v for v in values[2:]
                                         for direction in (1, -1)))
            # These are final destination bits, not raw source bits.
            # OR multiple routes and mapped digital inputs before the
            # existing filtered packet/button transition is recorded.
            release = self._axis_button_release[index]
            before = self._axis_button_latches[index]
            after = 0
            for i, (value, (threshold, target)) in enumerate(zip(magnitudes, axis_buttons)):
                boundary = (release[i] or threshold) if before & (1 << i) else threshold
                if target and value >= boundary:
                    buttons |= target
                    after |= 1 << i
            if update_latches:
                self._axis_button_latches[index] = after
        elif update_latches:
            self._axis_button_latches[index] = 0
        return ControllerState(buttons, *values)

    def packed(self, index: int):
        state = self.state(index)
        return None if state is None else state.packed()


INPUT_SYMBOLS = ("GetControllerCount", "GetControllerState",
                 "GetControllerButtons", "SetControllerVibration",
                 "GetControllerVibration", "SetControllerVibrationFor",
                 "GetControllerVibrationSchedule", "SetControllerVibrationSequence",
                 "GetControllerVibrationSequenceState", "SetControllerVibrationBank",
                 "GetControllerVibrationBank", "ReadControllerButtonEvent",
                 "ReadControllerVibrationEvent", "ReadControllerVibrationEvents",
                 "PeekControllerVibrationEvents", "AcknowledgeControllerVibrationEvents",
                 "GetControllerVibrationEventStats",
                 "GetControllerButtonEventStats", "SetControllerDeadZones",
                 "SetControllerAxisCalibration", "GetControllerAxisCalibration",
                 "SetControllerButtonMap", "GetControllerButtonMap",
                 "SetControllerAnalogMap", "GetControllerAnalogMap",
                 "SetControllerFilterProfile", "GetControllerFilterProfile",
                 "SetControllerRadialCalibration", "GetControllerRadialCalibration",
                 "SetControllerFilterProfileEx", "GetControllerFilterProfileEx",
                 "SetControllerAxisButtonMap", "GetControllerAxisButtonMap",
                 "SetControllerFilterProfileV3", "GetControllerFilterProfileV3",
                 "SetControllerResponseCurves", "GetControllerResponseCurves",
                 "SetControllerFilterProfileV4", "GetControllerFilterProfileV4",
                 "SetControllerAxisButtonReleaseThresholds", "GetControllerAxisButtonReleaseThresholds",
                 "SetControllerFilterProfileV5", "GetControllerFilterProfileV5",
                 "SetControllerFilterBank", "GetControllerFilterBank",
                 "GetControllerFilteredState", "GetControllerPacket", "GetControllerDeviceSnapshot",
                 "ReadControllerPacketEvent", "GetControllerPacketEventStats",
                 "ReadControllerPacketEvents", "ReadControllerButtonEvents",
                 "GetControllerFilteredPacket", "ReadControllerFilteredPacketEvent",
                 "ReadControllerFilteredPacketEvents", "GetControllerFilteredPacketEventStats",
                 "ReadControllerFilteredButtonEvent", "ReadControllerFilteredButtonEvents",
                 "GetControllerFilteredButtonEventStats",
                 "SetXInputKeyRepeat", "GetXInputKeyRepeat", "GetXInputRepeatSchedule",
                 "ReadXInputKeystrokes", "PeekXInputKeystrokes", "GetXInputKeystrokeStats")
EVENT_CONFIRMATION_SYMBOLS = tuple(verb + "Controller" + view + kind + "Events"
                                   for verb in ("Peek", "Acknowledge")
                                   for view in ("", "Filtered")
                                   for kind in ("Packet", "Button"))
INPUT_SYMBOLS += EVENT_CONFIRMATION_SYMBOLS


def input_services(device: InputDevice, memory):
    """Return the ``(dll, symbol)`` mapping for the synthetic controller API."""
    def xinput_get_state(index=0, pointer=0, *_rest):
        if (type(index) is not int or not device._valid_index(index & 0xFFFFFFFF)
                or type(pointer) is not int or pointer <= 0 or memory is None):
            return ERROR_INVALID_PARAMETER
        try:
            memory.check_write(pointer, XINPUT_STATE_BYTES)
            state = device.xinput_state(index & 0xFFFFFFFF)
            if state is None:
                return ERROR_DEVICE_NOT_CONNECTED
            memory.write(pointer, state)
        except MemoryFault:
            return ERROR_INVALID_PARAMETER
        return 0

    def xinput_set_state(index=0, pointer=0, *_rest):
        if (type(index) is not int or not device._valid_index(index & 0xFFFFFFFF)
                or type(pointer) is not int or pointer <= 0 or memory is None):
            return ERROR_INVALID_PARAMETER
        try:
            # Snapshot both WORDs before synchronizing the device timeline.
            left, right = struct.unpack("<HH", memory.read(pointer, 4))
        except MemoryFault:
            return ERROR_INVALID_PARAMETER
        return (0 if device.set_vibration(index & 0xFFFFFFFF, left, right)
                else ERROR_DEVICE_NOT_CONNECTED)

    def xinput_enable(enabled=0, *_rest):
        # BOOL is a low DWORD. The real API is void; the guest callback
        # convention returns zero without changing the last-error record.
        device.xinput_enable(bool(enabled & 0xFFFFFFFF))
        return 0

    def xinput_get_keystroke(index=0, reserved=0, pointer=0, *_rest):
        if (type(index) is not int or (index & 0xFFFFFFFF) not in (*range(MAX_CONTROLLERS), XINPUT_ANY)
                or type(reserved) is not int or reserved & 0xFFFFFFFF
                or type(pointer) is not int or pointer <= 0 or memory is None):
            return ERROR_INVALID_PARAMETER
        try:
            memory.check_write(pointer, XINPUT_KEYSTROKE_BYTES)
            return device.read_xinput_keystroke(index & 0xFFFFFFFF,
                                               lambda record: memory.write(pointer, record))
        except MemoryFault:
            return ERROR_INVALID_PARAMETER

    def set_xinput_key_repeat(delay=0, period=0, *_rest):
        if type(delay) is not int or type(period) is not int:
            return 0
        return int(device.configure_xinput_repeat(delay & 0xFFFFFFFF, period & 0xFFFFFFFF))

    def get_xinput_key_repeat(pointer=0, *_rest):
        if type(pointer) is not int or pointer <= 0 or memory is None:
            return 0
        try:
            memory.write(pointer, struct.pack("<II", *device.xinput_repeat_config()))
        except MemoryFault:
            return 0
        return 1

    def get_xinput_repeat_schedule(pointer=0, size=0, *_rest):
        if (type(pointer) is not int or not 0 < pointer <= _MAX_U64 or memory is None
                or type(size) is not int or not 0 <= size <= _MAX_U64
                or (size & 0xFFFFFFFF) != XINPUT_REPEAT_SCHEDULE_BYTES):
            return 0
        try:
            memory.check_write(pointer, XINPUT_REPEAT_SCHEDULE_BYTES)
            record = device.xinput_repeat_schedule()
            if record is None:
                return 0
            memory.write(pointer, record)
        except MemoryFault:
            return 0
        return 1

    def xinput_keystroke_batch(index=0, pointer=0, capacity=0, *_rest, consume=True):
        if (type(index) is not int or not 0 <= index <= _MAX_U64
                or (index & 0xFFFFFFFF) not in (*range(MAX_CONTROLLERS), XINPUT_ANY)
                or type(capacity) is not int or not 0 <= capacity <= _MAX_U64
                or not 1 <= (capacity & 0xFFFFFFFF) <= MAX_XINPUT_KEYSTROKES
                or type(pointer) is not int or pointer <= 0 or memory is None):
            return 0
        capacity &= 0xFFFFFFFF
        try:
            memory.check_write(pointer, capacity * XINPUT_KEYSTROKE_BYTES)
            return device.read_xinput_keystrokes(index & 0xFFFFFFFF, capacity,
                lambda batch: memory.write(pointer, b"".join(batch)), consume=consume)
        except MemoryFault:
            return 0

    def get_xinput_keystroke_stats(pointer=0, size=0, *_rest):
        if (type(pointer) is not int or pointer <= 0 or memory is None
                or type(size) is not int or not 0 <= size <= _MAX_U64
                or (size & 0xFFFFFFFF) != XINPUT_KEYSTROKE_STATS_LAYOUT.size):
            return 0
        try:
            memory.check_write(pointer, XINPUT_KEYSTROKE_STATS_LAYOUT.size)
            memory.write(pointer, XINPUT_KEYSTROKE_STATS_LAYOUT.pack(*device.xinput_keystroke_stats()))
        except MemoryFault:
            return 0
        return 1

    def xinput_get_capabilities(index=0, flags=0, pointer=0, *_rest):
        if (type(index) is not int or not device._valid_index(index & 0xFFFFFFFF)
                or type(flags) is not int or (flags & 0xFFFFFFFF) not in (0, XINPUT_FLAG_GAMEPAD)
                or type(pointer) is not int or pointer <= 0 or memory is None):
            return ERROR_INVALID_PARAMETER
        try:
            memory.check_write(pointer, len(XINPUT_CAPABILITIES))
            record = device.xinput_capabilities(index & 0xFFFFFFFF)
            if record is None:
                return ERROR_DEVICE_NOT_CONNECTED
            memory.write(pointer, record)
        except MemoryFault:
            return ERROR_INVALID_PARAMETER
        return 0

    def xinput_get_battery_information(index=0, dev_type=0, pointer=0, *_rest):
        if (type(index) is not int or not device._valid_index(index & 0xFFFFFFFF)
                or type(dev_type) is not int or (dev_type & 0xFF) not in (0, 1)
                or type(pointer) is not int or pointer <= 0 or memory is None):
            return ERROR_INVALID_PARAMETER
        try:
            memory.check_write(pointer, XINPUT_BATTERY_BYTES)
            record = device.xinput_battery_information(index & 0xFFFFFFFF, dev_type & 0xFF)
            if record is None:
                return ERROR_DEVICE_NOT_CONNECTED
            memory.write(pointer, record)
        except MemoryFault:
            return ERROR_INVALID_PARAMETER
        return 0

    def audio_index(index):
        return type(index) is int and device._valid_index(index & 0xFFFFFFFF)

    def publish_absent_audio(index, spans):
        # Preflight every selected output before the controller timeline
        # advances. Distinct records cannot partially overlap each other.
        for i, (pointer, size) in enumerate(spans):
            if any(pointer < other + width and other < pointer + size
                   for other, width in spans[:i]):
                return ERROR_INVALID_PARAMETER
            memory.check_write(pointer, size)
        if device.state(index & 0xFFFFFFFF) is None:
            return ERROR_DEVICE_NOT_CONNECTED
        for pointer, size in spans:
            memory.write(pointer, bytes(size))
        return 0

    def xinput_get_audio_device_ids(index=0, render=0, render_count=0,
                                    capture=0, capture_count=0, *_rest):
        if (not audio_index(index) or memory is None
                or any(type(p) is not int or not 0 <= p <= _MAX_U64
                       for p in (render, render_count, capture, capture_count))):
            return ERROR_INVALID_PARAMETER
        spans = []
        try:
            for buffer, count in ((render, render_count), (capture, capture_count)):
                if buffer and not count:
                    return ERROR_INVALID_PARAMETER
                if count:
                    spans.append((count, 4))
                # With no device attached, no string is required. If the
                # caller supplied capacity, publish one empty WCHAR only;
                # a null or zero-capacity buffer is not dereferenced.
                if buffer and int.from_bytes(memory.read(count, 4), "little"):
                    spans.append((buffer, 2))
            return publish_absent_audio(index, spans)
        except MemoryFault:
            return ERROR_INVALID_PARAMETER

    def xinput_get_dsound_audio_device_guids(index=0, render=0, capture=0, *_rest):
        if (not audio_index(index) or memory is None
                or any(type(p) is not int or not 0 < p <= _MAX_U64 for p in (render, capture))):
            return ERROR_INVALID_PARAMETER
        try:
            # The virtual controller has no headset or host identifiers.
            return publish_absent_audio(index, [(render, 16), (capture, 16)])
        except MemoryFault:
            return ERROR_INVALID_PARAMETER

    def get_controller_count(*_args):
        return device.count()

    def get_controller_state(index=0, pointer=0, *_rest):
        state = device.state(index)
        if state is None or memory is None:
            return 0
        if pointer:
            try:
                memory.write(pointer, state.packed())
            except MemoryFault:
                return 0
        return 1

    def get_controller_buttons(index=0, *_rest):
        state = device.state(index)
        return 0 if state is None else state.buttons & 0xFFFFFFFF

    def set_controller_vibration(index=0, left=0, right=0, *_rest):
        return int(device.set_vibration(index, left, right))

    def set_controller_vibration_for(index=0, left=0, right=0, duration=0, *_rest):
        return int(device.set_vibration_for(index, left, right, duration))

    def set_vibration_sequence(index=0, pointer=0, count=0, *_rest):
        if (not device._valid_index(index) or memory is None
                or type(pointer) is not int or pointer <= 0
                or type(count) is not int or not 0 <= count <= _MAX_U64
                or not 1 <= (count & 0xFFFFFFFF) <= MAX_VIBRATION_SEGMENTS):
            return 0
        try:
            raw = memory.read(pointer, (count & 0xFFFFFFFF) * VIBRATION_SEGMENT_LAYOUT.size)
        except MemoryFault:
            return 0
        return int(device.set_vibration_sequence(index, tuple(
            VIBRATION_SEGMENT_LAYOUT.iter_unpack(raw))))

    def vibration_bank_args(pointer, size, expected):
        return (memory is not None and type(pointer) is int
                and 0 < pointer <= (1 << 64) - expected
                and type(size) is int and size == expected)

    def set_vibration_bank(mask=0, pointer=0, size=0, *_rest):
        if (type(mask) is not int or not 1 <= mask < 1 << MAX_CONTROLLERS
                or not vibration_bank_args(pointer, size, VIBRATION_BANK_BYTES)):
            return 0
        try:
            raw = memory.read(pointer, size)
        except MemoryFault:
            return 0
        return int(device.set_vibration_bank(mask, tuple(VIBRATION_SEGMENT_LAYOUT.iter_unpack(raw))))

    def get_vibration_bank(pointer=0, size=0, *_rest):
        if not vibration_bank_args(pointer, size, VIBRATION_BANK_STATE_BYTES):
            return 0
        try:
            memory.check_write(pointer, size)
            snapshot = device.vibration_bank_state()
            if snapshot is None:
                return 0
            memory.write(pointer, snapshot)
        except MemoryFault:
            return 0
        return 1

    def get_vibration_sequence_state(index=0, pointer=0, size=0, *_rest):
        if (not device._valid_index(index) or memory is None
                or type(pointer) is not int or pointer <= 0
                or type(size) is not int or not 0 <= size <= _MAX_U64
                or (size & 0xFFFFFFFF) != VIBRATION_SEQUENCE_LAYOUT.size):
            return 0
        try:
            memory.check_write(pointer, VIBRATION_SEQUENCE_LAYOUT.size)
            state = device.vibration_sequence_state(index)
            if state is None:
                return 0
            memory.write(pointer, VIBRATION_SEQUENCE_LAYOUT.pack(*state))
        except MemoryFault:
            return 0
        return 1

    def get_controller_vibration_schedule(index=0, pointer=0, size=0, *_rest):
        if (not device._valid_index(index) or memory is None
                or type(pointer) is not int or pointer <= 0
                or type(size) is not int or not 0 <= size <= _MAX_U64
                or (size & 0xFFFFFFFF) != VIBRATION_SCHEDULE_LAYOUT.size):
            return 0
        try:
            memory.check_write(pointer, VIBRATION_SCHEDULE_LAYOUT.size)
            schedule = device.vibration_schedule(index)
            if schedule is None:
                return 0
            flags = (VIBRATION_TIMED if schedule.deadline is not None else 0)
            if schedule.enabled:
                flags |= VIBRATION_ENABLED
            memory.write(pointer, VIBRATION_SCHEDULE_LAYOUT.pack(
                schedule.tick, schedule.deadline or 0, *schedule.requested,
                *schedule.effective, flags, 0))
        except MemoryFault:
            return 0
        return 1

    def get_controller_vibration(index=0, pointer=0, *_rest):
        if not pointer or memory is None:
            return 0
        motors = device.vibration(index)
        if motors is None:
            return 0
        packed = b"".join(value.to_bytes(2, "little") for value in motors)
        try:
            memory.write(pointer, packed)
        except MemoryFault:
            return 0
        return 1

    def read_vibration_events(pointer=0, capacity=0, *_rest, consume=True):
        if (type(pointer) is not int or pointer <= 0 or memory is None
                or type(capacity) is not int or not 1 <= capacity <= MAX_VIBRATION_EVENTS):
            return 0
        try:
            memory.check_write(pointer, capacity * VIBRATION_EVENT_BYTES)
            return device.read_vibration_events(
                capacity, lambda batch: memory.write(pointer, b"".join(
                    struct.pack("<QIHH", *event) for event in batch)), consume=consume)
        except MemoryFault:
            return 0

    def acknowledge_vibration_events(pointer=0, count=0, *_rest):
        if (type(pointer) is not int or pointer <= 0 or memory is None
                or type(count) is not int or not 1 <= count <= MAX_VIBRATION_EVENTS):
            return 0
        try:
            raw = memory.read(pointer, count * VIBRATION_EVENT_BYTES)
        except MemoryFault:
            return 0
        return int(device.acknowledge_vibration_events(tuple(struct.iter_unpack("<QIHH", raw))))

    def read_vibration_event(pointer=0, *_rest):
        return read_vibration_events(pointer, 1)

    def get_vibration_event_stats(pointer=0, *_rest):
        if type(pointer) is not int or pointer <= 0 or memory is None:
            return 0
        try:
            memory.check_write(pointer, VIBRATION_EVENT_STATS_BYTES)
            pending, dropped = device.vibration_event_stats()
            memory.write(pointer, struct.pack("<IIQ", pending, 0, dropped))
        except MemoryFault:
            return 0
        return 1

    def set_controller_dead_zones(index=0, left=0, right=0, trigger=0, *_rest):
        return int(device.set_dead_zones(index, left, right, trigger))

    def calibration_args(index, pointer, size):
        return (device._valid_index(index) and type(pointer) is int
                and 0 < pointer <= _MAX_U64 and type(size) is int
                and size == CALIBRATION_BYTES and memory is not None)

    def set_axis_calibration(index=0, pointer=0, size=0, *_rest):
        if not calibration_args(index, pointer, size):
            return 0
        try:
            values = struct.unpack("<12H", memory.read(pointer, CALIBRATION_BYTES))
        except MemoryFault:
            return 0
        return int(device.set_axis_calibration(index, tuple(
            (values[i], values[i+1]) for i in range(0, 12, 2))))

    def get_axis_calibration(index=0, pointer=0, size=0, *_rest):
        if not calibration_args(index, pointer, size):
            return 0
        try:
            memory.write(pointer, struct.pack("<12H", *(
                v for pair in device.axis_calibration(index) for v in pair)))
        except MemoryFault:
            return 0
        return 1

    def button_map_args(index, pointer, size):
        return (device._valid_index(index) and type(pointer) is int
                and 0 < pointer <= (1 << 64)-BUTTON_MAP_BYTES
                and type(size) is int and size == BUTTON_MAP_BYTES
                and memory is not None)

    def set_button_map(index=0, pointer=0, size=0, *_rest):
        if not button_map_args(index, pointer, size):
            return 0
        try:
            mapping = struct.unpack("<14H", memory.read(pointer, BUTTON_MAP_BYTES))
        except MemoryFault:
            return 0
        return int(device.set_button_map(index, mapping))

    def get_button_map(index=0, pointer=0, size=0, *_rest):
        if not button_map_args(index, pointer, size):
            return 0
        try:
            memory.write(pointer, struct.pack("<14H", *device.button_map(index)))
        except MemoryFault:
            return 0
        return 1

    def analog_map_args(index, pointer, size):
        return (device._valid_index(index) and type(pointer) is int
                and 0 < pointer <= (1 << 64)-ANALOG_MAP_LAYOUT.size
                and type(size) is int and size == ANALOG_MAP_LAYOUT.size
                and memory is not None)

    def set_analog_map(index=0, pointer=0, size=0, *_rest):
        if not analog_map_args(index, pointer, size):
            return 0
        try:
            mapping = ANALOG_MAP_LAYOUT.unpack(memory.read(pointer, ANALOG_MAP_LAYOUT.size))
        except MemoryFault:
            return 0
        return int(device.set_analog_map(index, mapping))

    def get_analog_map(index=0, pointer=0, size=0, *_rest):
        if not analog_map_args(index, pointer, size):
            return 0
        try:
            memory.write(pointer, ANALOG_MAP_LAYOUT.pack(*device.analog_map(index)))
        except MemoryFault:
            return 0
        return 1

    def radial_args(index, pointer, size, layout):
        return (device._valid_index(index) and type(pointer) is int
                and 0 < pointer <= (1 << 64)-layout.size
                and type(size) is int and size == layout.size
                and memory is not None)

    def set_radial_calibration(index=0, pointer=0, size=0, *_rest):
        if not radial_args(index, pointer, size, RADIAL_CALIBRATION_LAYOUT):
            return 0
        try:
            values = RADIAL_CALIBRATION_LAYOUT.unpack(memory.read(pointer, size))
        except MemoryFault:
            return 0
        return int(device.set_radial_calibration(index, (values[:2], values[2:])))

    def get_radial_calibration(index=0, pointer=0, size=0, *_rest):
        if not radial_args(index, pointer, size, RADIAL_CALIBRATION_LAYOUT):
            return 0
        try:
            memory.write(pointer, RADIAL_CALIBRATION_LAYOUT.pack(
                *(v for pair in device.radial_calibration(index) for v in pair)))
        except MemoryFault:
            return 0
        return 1

    def set_axis_button_map(index=0, pointer=0, size=0, *_rest):
        if not radial_args(index, pointer, size, AXIS_BUTTON_MAP_LAYOUT):
            return 0
        try:
            values = AXIS_BUTTON_MAP_LAYOUT.unpack(memory.read(pointer, size))
        except MemoryFault:
            return 0
        return int(device.set_axis_button_map(index, tuple(zip(values[::2], values[1::2]))))

    def get_axis_button_map(index=0, pointer=0, size=0, *_rest):
        if not radial_args(index, pointer, size, AXIS_BUTTON_MAP_LAYOUT):
            return 0
        try:
            memory.write(pointer, AXIS_BUTTON_MAP_LAYOUT.pack(
                *(v for pair in device.axis_button_map(index) for v in pair)))
        except MemoryFault:
            return 0
        return 1

    def set_response_curves(index=0, pointer=0, size=0, *_rest):
        if not radial_args(index, pointer, size, RESPONSE_CURVE_LAYOUT):
            return 0
        try:
            values = RESPONSE_CURVE_LAYOUT.unpack(memory.read(pointer, size))
        except MemoryFault:
            return 0
        return int(device.set_response_curves(index, tuple(values[i:i+3] for i in range(0, 18, 3))))

    def get_response_curves(index=0, pointer=0, size=0, *_rest):
        if not radial_args(index, pointer, size, RESPONSE_CURVE_LAYOUT):
            return 0
        try:
            memory.write(pointer, RESPONSE_CURVE_LAYOUT.pack(
                *(v for knots in device.response_curves(index) for v in knots)))
        except MemoryFault:
            return 0
        return 1

    def set_axis_button_release_thresholds(index=0, pointer=0, size=0, *_rest):
        if not radial_args(index, pointer, size, AXIS_BUTTON_RELEASE_LAYOUT):
            return 0
        try:
            values = AXIS_BUTTON_RELEASE_LAYOUT.unpack(memory.read(pointer, size))
        except MemoryFault:
            return 0
        return int(device.set_axis_button_release_thresholds(index, values))

    def get_axis_button_release_thresholds(index=0, pointer=0, size=0, *_rest):
        if not radial_args(index, pointer, size, AXIS_BUTTON_RELEASE_LAYOUT):
            return 0
        try:
            memory.write(pointer, AXIS_BUTTON_RELEASE_LAYOUT.pack(
                *device.axis_button_release_thresholds(index)))
        except MemoryFault:
            return 0
        return 1

    def profile_values(index, values, version):
        if values[32] != 0:
            return None
        calibration = tuple((values[i], values[i+1]) for i in range(0, 12, 2))
        axis_buttons = tuple(zip(values[37:57:2], values[38:57:2])) if version >= 3 else None
        response = tuple(values[i:i+3] for i in range(57, 75, 3)) if version >= 4 else None
        return device._filter_profile_snapshot(
            index, calibration, values[12:26], values[26:32],
            radial=(values[33:35], values[35:37]), axis_buttons=axis_buttons,
            response=response, axis_release=values[75:85] if version == 5 else None)

    def pack_profile(index, version):
        layout = (FILTER_PROFILE_EX_LAYOUT, FILTER_PROFILE_V3_LAYOUT, FILTER_PROFILE_V4_LAYOUT,
                  FILTER_PROFILE_V5_LAYOUT)[version-2]
        calibration, buttons, analog = device.filter_profile(index)
        axis_buttons = device.axis_button_map(index) if version >= 3 else ()
        response = device.response_curves(index) if version >= 4 else ()
        release = device.axis_button_release_thresholds(index) if version == 5 else ()
        return layout.pack(
            *(v for pair in calibration for v in pair), *buttons, *analog, 0,
            *(v for pair in device.radial_calibration(index) for v in pair),
            *(v for pair in axis_buttons for v in pair),
            *(v for knots in response for v in knots), *release)

    def set_filter_profile_ex(index=0, pointer=0, size=0, *_rest, version=2):
        layout = (FILTER_PROFILE_EX_LAYOUT, FILTER_PROFILE_V3_LAYOUT, FILTER_PROFILE_V4_LAYOUT,
                  FILTER_PROFILE_V5_LAYOUT)[version-2]
        if not radial_args(index, pointer, size, layout):
            return 0
        try:
            values = layout.unpack(memory.read(pointer, size))
        except MemoryFault:
            return 0
        fields = profile_values(index, values, version)
        return int(fields is not None and device._install_filter(index, **fields))

    def get_filter_profile_ex(index=0, pointer=0, size=0, *_rest, version=2):
        layout = (FILTER_PROFILE_EX_LAYOUT, FILTER_PROFILE_V3_LAYOUT, FILTER_PROFILE_V4_LAYOUT,
                  FILTER_PROFILE_V5_LAYOUT)[version-2]
        if not radial_args(index, pointer, size, layout):
            return 0
        try:
            memory.write(pointer, pack_profile(index, version))
        except MemoryFault:
            return 0
        return 1

    def bank_args(pointer, size):
        return (type(pointer) is int and 0 < pointer <= (1 << 64)-FILTER_BANK_BYTES
                and type(size) is int and size == FILTER_BANK_BYTES and memory is not None)

    def set_filter_bank(mask=0, pointer=0, size=0, *_rest):
        if (type(mask) is not int or not 1 <= mask < 1 << MAX_CONTROLLERS
                or not bank_args(pointer, size)):
            return 0
        try:
            raw = memory.read(pointer, size)
        except MemoryFault:
            return 0
        snapshots = []
        for index in range(MAX_CONTROLLERS):
            if not mask & (1 << index):
                continue
            values = FILTER_PROFILE_V5_LAYOUT.unpack_from(raw, index * FILTER_PROFILE_V5_LAYOUT.size)
            fields = profile_values(index, values, 5)
            if fields is None:
                return 0
            snapshots.append((index, fields))
        return int(device._install_filter_bank(tuple(snapshots)))

    def get_filter_bank(pointer=0, size=0, *_rest):
        if not bank_args(pointer, size):
            return 0
        try:
            memory.write(pointer, b"".join(pack_profile(index, 5)
                                          for index in range(MAX_CONTROLLERS)))
        except MemoryFault:
            return 0
        return 1

    def filter_profile_args(index, pointer, size):
        return (device._valid_index(index) and type(pointer) is int
                and 0 < pointer <= (1 << 64)-FILTER_PROFILE_LAYOUT.size
                and type(size) is int and size == FILTER_PROFILE_LAYOUT.size
                and memory is not None)

    def set_filter_profile(index=0, pointer=0, size=0, *_rest):
        if not filter_profile_args(index, pointer, size):
            return 0
        try:
            values = FILTER_PROFILE_LAYOUT.unpack(memory.read(pointer, FILTER_PROFILE_LAYOUT.size))
        except MemoryFault:
            return 0
        if values[-1] != 0:
            return 0
        calibration = tuple((values[i], values[i+1]) for i in range(0, 12, 2))
        return int(device.set_filter_profile(index, calibration, values[12:26], values[26:32]))

    def get_filter_profile(index=0, pointer=0, size=0, *_rest):
        if not filter_profile_args(index, pointer, size):
            return 0
        calibration, buttons, analog = device.filter_profile(index)
        try:
            memory.write(pointer, FILTER_PROFILE_LAYOUT.pack(
                *(v for pair in calibration for v in pair), *buttons, *analog, 0))
        except MemoryFault:
            return 0
        return 1

    def get_controller_filtered_state(index=0, pointer=0, *_rest):
        if not device._valid_index(index) or not pointer or memory is None:
            return 0
        try:
            memory.check_write(pointer, STATE_BYTES)
            state = device.filtered_state(index)
            if state is None:
                return 0
            memory.write(pointer, state.packed())
        except MemoryFault:
            return 0
        return 1

    def get_controller_packet(index=0, pointer=0, *_rest, filtered=False):
        if not device._valid_index(index) or not pointer or memory is None:
            return 0
        try:
            memory.check_write(pointer, PACKET_BYTES)
            memory.write(pointer, (device.filtered_packet if filtered else device.packet)(index))
        except MemoryFault:
            return 0
        return 1

    def get_controller_device_snapshot(pointer=0, size=0, *_rest):
        if (type(pointer) is not int or pointer <= 0 or memory is None
                or type(size) is not int or not 0 <= size <= _MAX_U64
                or (size & 0xFFFFFFFF) != DEVICE_SNAPSHOT_BYTES):
            return 0
        try:
            memory.check_write(pointer, DEVICE_SNAPSHOT_BYTES)
            memory.write(pointer, device.device_snapshot())
        except MemoryFault:
            return 0
        return 1

    def read_packet_event(index=0, pointer=0, *_rest, filtered=False):
        if not device._valid_index(index) or not pointer or memory is None:
            return 0
        try:
            memory.check_write(pointer, PACKET_BYTES)
            read = device.read_filtered_packet_event if filtered else device.read_packet_event
            return int(read(index, lambda packet: memory.write(pointer, packet)))
        except MemoryFault:
            return 0

    def read_event_batch(index, pointer, capacity, size, limit, read, encode, *, consume=True):
        if (not device._valid_index(index) or memory is None
                or type(capacity) is not int or not 1 <= capacity <= limit
                or type(pointer) is not int
                or not 0 < pointer <= (1 << 64) - capacity*size):
            return 0
        try:
            # Validate the entire requested output capacity, even if fewer
            # events happen to be available. Do not drain on a failed write.
            memory.check_write(pointer, capacity * size)
            return read(index, capacity, lambda batch: memory.write(pointer, encode(batch)),
                        consume=consume)
        except MemoryFault:
            return 0

    def read_packet_events(index=0, pointer=0, capacity=0, *_rest, filtered=False, consume=True):
        read = device.read_filtered_packet_events if filtered else device.read_packet_events
        return read_event_batch(index, pointer, capacity, PACKET_BYTES,
                                MAX_PACKET_EVENTS, read, b"".join, consume=consume)

    def read_button_events(index=0, pointer=0, capacity=0, *_rest, filtered=False, consume=True):
        return read_event_batch(
            index, pointer, capacity, BUTTON_EVENT_BYTES, MAX_BUTTON_EVENTS,
            device.read_filtered_button_events if filtered else device.read_button_events,
            lambda batch: b"".join(struct.pack("<QII", *event) for event in batch),
            consume=consume)

    def acknowledge_events(index=0, pointer=0, count=0, *_rest, filtered=False, buttons=False):
        size = BUTTON_EVENT_BYTES if buttons else PACKET_BYTES
        limit = MAX_BUTTON_EVENTS if buttons else MAX_PACKET_EVENTS
        if (not device._valid_index(index) or type(count) is not int
                or not 1 <= count <= limit or type(pointer) is not int
                or not 0 < pointer <= (1 << 64) - count*size or memory is None):
            return 0
        # The complete expected prefix is immutable before synchronizing.
        # No writes to the source even if the record is stale or unmatched.
        try:
            raw = memory.read(pointer, count*size)
        except MemoryFault:
            return 0
        records = (tuple(struct.iter_unpack("<QII", raw)) if buttons else
                   tuple(raw[i:i+size] for i in range(0, len(raw), size)))
        return int(device.acknowledge_events(index, records, filtered=filtered, buttons=buttons))

    def get_packet_event_stats(index=0, pointer=0, *_rest, filtered=False):
        if not device._valid_index(index) or not pointer or memory is None:
            return 0
        try:
            memory.check_write(pointer, PACKET_EVENT_STATS_BYTES)
            stats = device.filtered_packet_event_stats if filtered else device.packet_event_stats
            pending, dropped = stats(index)
            memory.write(pointer, struct.pack("<IIQ", pending, 0, dropped))
        except MemoryFault:
            return 0
        return 1

    def read_button_event(index=0, pointer=0, *_rest, filtered=False):
        if not device._valid_index(index) or not pointer or memory is None:
            return 0
        try:
            memory.check_write(pointer, BUTTON_EVENT_BYTES)
            read = device.read_filtered_button_event if filtered else device.read_button_event
            return int(read(
                index, lambda event: memory.write(pointer, struct.pack("<QII", *event))))
        except MemoryFault:
            return 0

    def get_button_event_stats(index=0, pointer=0, *_rest, filtered=False):
        if not device._valid_index(index) or not pointer or memory is None:
            return 0
        try:
            memory.check_write(pointer, BUTTON_EVENT_STATS_BYTES)
            stats = device.filtered_button_event_stats if filtered else device.button_event_stats
            pending, dropped = stats(index)
            memory.write(pointer, struct.pack("<IIQ", pending, 0, dropped))
        except MemoryFault:
            return 0
        return 1

    return {
        **{(module, "XInputGetState"): xinput_get_state for module in XINPUT_MODULES},
        **{(module, "XInputSetState"): xinput_set_state for module in XINPUT_MODULES},
        **{(module, "XInputGetCapabilities"): xinput_get_capabilities
           for module in XINPUT_MODULES},
        **{(module, "XInputEnable"): xinput_enable for module in XINPUT_EXTENDED_MODULES},
        **{(module, "XInputGetKeystroke"): xinput_get_keystroke for module in XINPUT_EXTENDED_MODULES},
        **{(module, "XInputGetBatteryInformation"): xinput_get_battery_information
           for module in XINPUT_EXTENDED_MODULES},
        XINPUT_AUDIO_KEYS[0]: xinput_get_audio_device_ids,
        **{key: xinput_get_dsound_audio_device_guids for key in XINPUT_AUDIO_KEYS[1:]},
        ("input.dll", "SetXInputKeyRepeat"): set_xinput_key_repeat,
        ("input.dll", "GetXInputKeyRepeat"): get_xinput_key_repeat,
        ("input.dll", "GetXInputRepeatSchedule"): get_xinput_repeat_schedule,
        ("input.dll", "ReadXInputKeystrokes"): xinput_keystroke_batch,
        ("input.dll", "PeekXInputKeystrokes"):
            lambda *args: xinput_keystroke_batch(*args, consume=False),
        ("input.dll", "GetXInputKeystrokeStats"): get_xinput_keystroke_stats,
        ("input.dll", "GetControllerPacket"): get_controller_packet,
        ("input.dll", "GetControllerDeviceSnapshot"): get_controller_device_snapshot,
        ("input.dll", "GetControllerFilteredPacket"):
            lambda *args: get_controller_packet(*args, filtered=True),
        ("input.dll", "ReadControllerFilteredPacketEvent"):
            lambda *args: read_packet_event(*args, filtered=True),
        ("input.dll", "ReadControllerFilteredPacketEvents"):
            lambda *args: read_packet_events(*args, filtered=True),
        ("input.dll", "GetControllerFilteredPacketEventStats"):
            lambda *args: get_packet_event_stats(*args, filtered=True),
        ("input.dll", "ReadControllerPacketEvent"): read_packet_event,
        ("input.dll", "ReadControllerPacketEvents"): read_packet_events,
        ("input.dll", "ReadControllerButtonEvents"): read_button_events,
        **{("input.dll", "PeekController" + view + kind + "Events"):
           partial(read, filtered=bool(view), consume=False)
           for view in ("", "Filtered")
           for kind, read in (("Packet", read_packet_events), ("Button", read_button_events))},
        **{("input.dll", "AcknowledgeController" + view + kind + "Events"):
           partial(acknowledge_events, filtered=bool(view), buttons=kind == "Button")
           for view in ("", "Filtered") for kind in ("Packet", "Button")},
        ("input.dll", "ReadControllerFilteredButtonEvent"):
            lambda *args: read_button_event(*args, filtered=True),
        ("input.dll", "ReadControllerFilteredButtonEvents"):
            lambda *args: read_button_events(*args, filtered=True),
        ("input.dll", "GetControllerFilteredButtonEventStats"):
            lambda *args: get_button_event_stats(*args, filtered=True),
        ("input.dll", "GetControllerPacketEventStats"): get_packet_event_stats,
        ("input.dll", "SetControllerDeadZones"): set_controller_dead_zones,
        ("input.dll", "SetControllerAxisCalibration"): set_axis_calibration,
        ("input.dll", "GetControllerAxisCalibration"): get_axis_calibration,
        ("input.dll", "SetControllerButtonMap"): set_button_map,
        ("input.dll", "GetControllerButtonMap"): get_button_map,
        ("input.dll", "SetControllerAnalogMap"): set_analog_map,
        ("input.dll", "GetControllerAnalogMap"): get_analog_map,
        ("input.dll", "SetControllerFilterProfile"): set_filter_profile,
        ("input.dll", "GetControllerFilterProfile"): get_filter_profile,
        ("input.dll", "SetControllerRadialCalibration"): set_radial_calibration,
        ("input.dll", "GetControllerRadialCalibration"): get_radial_calibration,
        ("input.dll", "SetControllerFilterProfileEx"): set_filter_profile_ex,
        ("input.dll", "GetControllerFilterProfileEx"): get_filter_profile_ex,
        ("input.dll", "SetControllerAxisButtonMap"): set_axis_button_map,
        ("input.dll", "GetControllerAxisButtonMap"): get_axis_button_map,
        ("input.dll", "SetControllerFilterProfileV3"): lambda *args: set_filter_profile_ex(*args, version=3),
        ("input.dll", "GetControllerFilterProfileV3"): lambda *args: get_filter_profile_ex(*args, version=3),
        ("input.dll", "SetControllerResponseCurves"): set_response_curves,
        ("input.dll", "GetControllerResponseCurves"): get_response_curves,
        ("input.dll", "SetControllerFilterProfileV4"): lambda *args: set_filter_profile_ex(*args, version=4),
        ("input.dll", "GetControllerFilterProfileV4"): lambda *args: get_filter_profile_ex(*args, version=4),
        ("input.dll", "SetControllerAxisButtonReleaseThresholds"): set_axis_button_release_thresholds,
        ("input.dll", "GetControllerAxisButtonReleaseThresholds"): get_axis_button_release_thresholds,
        ("input.dll", "SetControllerFilterProfileV5"): lambda *args: set_filter_profile_ex(*args, version=5),
        ("input.dll", "GetControllerFilterProfileV5"): lambda *args: get_filter_profile_ex(*args, version=5),
        ("input.dll", "SetControllerFilterBank"): set_filter_bank,
        ("input.dll", "GetControllerFilterBank"): get_filter_bank,
        ("input.dll", "GetControllerFilteredState"): get_controller_filtered_state,
        ("input.dll", "ReadControllerButtonEvent"): read_button_event,
        ("input.dll", "GetControllerButtonEventStats"): get_button_event_stats,
        ("input.dll", "ReadControllerVibrationEvent"): read_vibration_event,
        ("input.dll", "ReadControllerVibrationEvents"): read_vibration_events,
        ("input.dll", "PeekControllerVibrationEvents"): partial(read_vibration_events, consume=False),
        ("input.dll", "AcknowledgeControllerVibrationEvents"): acknowledge_vibration_events,
        ("input.dll", "GetControllerVibrationEventStats"): get_vibration_event_stats,
        ("input.dll", "GetControllerVibration"): get_controller_vibration,
        ("input.dll", "SetControllerVibration"): set_controller_vibration,
        ("input.dll", "SetControllerVibrationFor"): set_controller_vibration_for,
        ("input.dll", "GetControllerVibrationSchedule"): get_controller_vibration_schedule,
        ("input.dll", "SetControllerVibrationSequence"): set_vibration_sequence,
        ("input.dll", "GetControllerVibrationSequenceState"): get_vibration_sequence_state,
        ("input.dll", "SetControllerVibrationBank"): set_vibration_bank,
        ("input.dll", "GetControllerVibrationBank"): get_vibration_bank,
        ("input.dll", "GetControllerCount"): get_controller_count,
        ("input.dll", "GetControllerState"): get_controller_state,
        ("input.dll", "GetControllerButtons"): get_controller_buttons,
    }


def input_service_placeholders():
    """Return placeholder callbacks so preflight can resolve the imports."""
    return {**{("input.dll", name): (lambda *_args: 0) for name in INPUT_SYMBOLS},
            **{(module, name): (lambda *_args: ERROR_DEVICE_NOT_CONNECTED)
               for module in XINPUT_MODULES for name in XINPUT_SYMBOLS},
            **{(module, "XInputEnable"): (lambda *_args: 0)
               for module in XINPUT_EXTENDED_MODULES},
            **{(module, name): (lambda *_args: ERROR_DEVICE_NOT_CONNECTED)
               for module in XINPUT_EXTENDED_MODULES
               for name in XINPUT_EXTENDED_SYMBOLS if name != "XInputEnable"},
            **{key: (lambda *_args: ERROR_DEVICE_NOT_CONNECTED) for key in XINPUT_AUDIO_KEYS}}
