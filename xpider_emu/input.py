"""A deterministic synthetic controller device with a scripted timeline.

This is **not** XInput, not a gamepad driver and not a host input hook. It
models a small part of what a console gives a game: a fixed number of
controllers, a button bitmask, analogue triggers and two thumbsticks, plus a
timeline of changes that is applied as guest time advances.

Because the timeline is keyed on the same microsecond counter the rest of the
runtime uses (one instruction per microsecond), a program that polls the device
always observes the same states in the same order.
"""

from dataclasses import dataclass

from .memory import MemoryFault


MAX_CONTROLLERS = 4
STATE_BYTES = 16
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
TRIGGER_MAX = 0xFF
STICK_MIN = -0x8000
STICK_MAX = 0x7FFF
_AXES = ("lt", "rt", "lx", "ly", "rx", "ry")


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

    def connect(self, index: int, connected: bool = True) -> bool:
        if not 0 <= index < MAX_CONTROLLERS:
            return False
        self.connected[index] = bool(connected)
        return True

    def apply(self, index: int, changes) -> bool:
        """Merge one change set into a controller state."""
        if not 0 <= index < MAX_CONTROLLERS:
            return False
        state = self.states[index]
        for key, value in changes.items():
            if key == "connected":
                self.connect(index, bool(value))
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
            else:
                return False
        return True

    def sync(self) -> int:
        """Apply every scripted change whose tick has already passed."""
        now = int(self.now())
        applied = 0
        while self.position < len(self.events) and self.events[self.position][0] <= now:
            _tick, index, changes = self.events[self.position]
            self.apply(index, changes)
            self.position += 1
            applied += 1
        return applied

    def count(self) -> int:
        self.sync()
        return sum(1 for flag in self.connected if flag)

    def state(self, index: int):
        """Return a controller state, or ``None`` when it is not connected."""
        self.sync()
        if not 0 <= index < MAX_CONTROLLERS or not self.connected[index]:
            return None
        return self.states[index]

    def packed(self, index: int):
        state = self.state(index)
        return None if state is None else state.packed()


INPUT_SYMBOLS = ("GetControllerCount", "GetControllerState",
                 "GetControllerButtons")


def input_services(device: InputDevice, memory):
    """Return the ``(dll, symbol)`` mapping for the synthetic controller API."""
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

    return {
        ("input.dll", "GetControllerCount"): get_controller_count,
        ("input.dll", "GetControllerState"): get_controller_state,
        ("input.dll", "GetControllerButtons"): get_controller_buttons,
    }


def input_service_placeholders():
    """Return placeholder callbacks so preflight can resolve the imports."""
    return {("input.dll", name): (lambda *_args: 0) for name in INPUT_SYMBOLS}
