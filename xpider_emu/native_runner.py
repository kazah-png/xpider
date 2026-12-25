"""Run a CPU's supported instructions on the native core.

The C core works over one host buffer per guest region, so this runner mirrors
every mapped region into its own bytearray, keeps both sides in sync, and hands
each instruction it does not implement back to the Python interpreter one step
at a time. Guest-visible behavior therefore stays the interpreter's: the same
flags, the same timestamp on every executed instruction, the same faults.

The mirror is rebuilt whenever the guest maps, unmaps or reprotects a region. Writes made
by Python code (device services, imported callbacks, fallback steps) are
tracked with the memory write hook and pushed in before the next segment.
"""

from . import blockcompiler, codegen
from .cpu import MASK64, StepLimitExceeded
from .memory import MemoryFault
from .native import FAULT_NONE, FAULT_UNSUPPORTED, NativeCore, load_library


class _Region:
    """One guest mapping, mirrored into ``data`` and compared with ``saved``."""

    __slots__ = ("start", "end", "data", "saved")

    def __init__(self, start: int, end: int, data: bytearray) -> None:
        self.start = start
        self.end = end
        self.data = data
        self.saved = bytearray(data)

    def contains(self, address: int, size: int) -> bool:
        return self.start <= address and address + size <= self.end


class NativeRunner:
    def __init__(self, cpu, path=None) -> None:
        self.cpu = cpu
        self.library = load_library() if path is None else load_library(path)
        if self.library is None:
            raise RuntimeError("the native core is not built")
        self.core = None
        self.regions = []
        self._mapping_revision = -1
        self._dirty = []
        self._writing = False
        self._hooked = False
        self.executed = 0
        self.fallbacks = 0
        self.segments = 0
        self.last_fallback = 0
        # Every address the core handed back, so a caller can see which
        # instructions are outside the subset instead of guessing.
        self.fallback_sites = set()
        cpu.memory.add_write_hook(self._on_write)
        self._hooked = True
        self._rebuild()

    # -- memory mirror ---------------------------------------------------
    def _on_write(self, address: int, size: int) -> None:
        if not self._writing:
            self._dirty.append((address, size))

    def _read(self, address: int, size: int) -> bytes:
        """Read guest bytes for the mirror, ignoring the permission letter."""
        try:
            return self.cpu.memory.read(address, size)
        except MemoryFault:
            return self.cpu.memory.read(address, size, execute=True)

    def _rebuild(self) -> None:
        if self.core is not None:
            self.core.close()
        self.core = NativeCore(self.library)
        self.regions = []
        ranges = self.cpu.memory.mapped_ranges()
        for start, end in ranges:
            data = bytearray(self._read(start, end - start))
            region = _Region(start, end, data)
            permissions = self.cpu.memory.permissions_at(start)
            if not self.core.map_span(start, end, data, permissions):
                raise RuntimeError(f"native core rejected the span at {start:#x}")
            self.regions.append(region)
        self._mapping_revision = self.cpu.memory.mapping_revision
        self._dirty.clear()
        self._sync_registers()

    def _sync_in(self) -> None:
        """Push guest writes made outside the core into the mirrored buffers."""
        for address, size in self._dirty:
            for region in self.regions:
                if not region.contains(address, size):
                    continue
                offset = address - region.start
                chunk = self._read(address, size)
                region.data[offset:offset + size] = chunk
                region.saved[offset:offset + size] = chunk
                break
        self._dirty.clear()

    def _sync_out(self) -> None:
        """Copy back the regions the native core changed.

        The core counts the stores that have landed in guest memory, in its own
        instructions and in a block's inlined path, so a run that wrote nothing
        costs one call instead of comparing every mapped region.
        """
        if not self.core.take_writes():
            return
        for region in self.regions:
            if region.data == region.saved:
                continue
            data = bytes(region.data)
            region.saved[:] = data
            self._writing = True
            try:
                self.cpu.memory.write(region.start, data)
            finally:
                self._writing = False

    SYNC_XMM = True
    SYNC_YMM = True

    @staticmethod
    def _upper_vectors(cpu):
        """The YMM upper halves as ``(low, high)`` pairs."""
        return [(value & 0xFFFFFFFFFFFFFFFF, value >> 64)
                for value in (cpu.ymm_high[index] for index in range(16))]

    @staticmethod
    def _vectors(cpu):
        """The guest's XMM file as ``(low, high)`` pairs."""
        return [(value & 0xFFFFFFFFFFFFFFFF, value >> 64)
                for value in (cpu.xmm[f"xmm{index}"] for index in range(16))]

    def _sync_registers(self) -> None:
        cpu = self.cpu
        self.core.load_state(cpu.regs, cpu.rip, cpu.tsc, cpu.flags)
        self.core.set_df(cpu.df)
        if self.SYNC_XMM:
            self.core.load_xmm(self._vectors(cpu))
        if self.SYNC_YMM:
            self.core.load_ymm(self._upper_vectors(cpu))
        if not cpu.halted:
            self.core.clear_halted()

    def _adopt(self) -> None:
        cpu = self.cpu
        regs, rip, tsc, flags = self.core.save_state()
        if self.SYNC_XMM:
            for index, (low, high) in enumerate(self.core.save_xmm()):
                cpu.xmm[f"xmm{index}"] = low | (high << 64)
        if self.SYNC_YMM:
            for index, (low, high) in enumerate(self.core.save_ymm()):
                cpu.ymm_high[index] = low | (high << 64)
        cpu.regs.update(regs)
        cpu.flags.update(flags)
        cpu.rip = rip
        cpu.tsc = tsc
        cpu.last_instruction_address = self.core.last_instruction()
        if self.core.halted():
            cpu.halted = True

    # -- execution -------------------------------------------------------
    def _refresh(self) -> None:
        if self.cpu.memory.mapping_revision != self._mapping_revision:
            self._rebuild()

    def _hand_back(self) -> None:
        """Restore the faulting instruction so the interpreter can run it."""
        cpu = self.cpu
        start = self.core.last_instruction()
        cpu.rip = start
        cpu.tsc = (self.core.get_tsc() - 1) & MASK64
        cpu.last_instruction_address = start
        self.last_fallback = start
        self.fallback_sites.add(start)

    def run(self, max_steps: int = 100_000) -> int:
        if not isinstance(max_steps, int) or isinstance(max_steps, bool) or max_steps <= 0:
            raise ValueError("max_steps must be positive")
        cpu = self.cpu
        steps = 0
        while not cpu.halted and steps < max_steps:
            cpu._raise_if_terminal()
            self._refresh()
            self._sync_in()
            self._sync_registers()
            executed = self.core.run(max_steps - steps)
            self.segments += 1
            self.executed += executed
            self._sync_out()
            self._adopt()
            steps += executed
            if cpu.halted:
                break
            if self.core.fault() == FAULT_NONE:
                continue                       # the step limit ended the segment
            # A memory fault or an instruction outside the subset: the
            # interpreter runs it, which either executes it or raises.
            self._hand_back()
            steps += 1
            self.fallbacks += 1
            cpu.step()
        if not cpu.halted:
            raise StepLimitExceeded(f"execution exceeded {max_steps} instructions")
        return steps

    def summary(self) -> str:
        total = self.executed + self.fallbacks
        share = 100.0 * self.fallbacks / total if total else 0.0
        return (f"Native core: {self.executed} instructions in "
                f"{self.segments} segments, {self.fallbacks} interpreted "
                f"({share:.1f}%)")

    def close(self) -> None:
        if self._hooked:
            self.cpu.memory.remove_write_hook(self._on_write)
            self._hooked = False
        if self.core is not None:
            self.core.close()
            self.core = None


class BlockRunner(NativeRunner):
    """Run the guest with compiled blocks, and the interpreter where it cannot.

    The mirror, the write hook and the handover to the interpreter are the
    native runner's; what changes is the unit of work. A block is decoded at the
    guest's RIP, compiled once, put in the dispatch table, and from then on the
    core runs it and everything it jumps to without coming back out. Python is
    only involved when the guest reaches an address nothing has been compiled
    for, when a block faults, or when the instruction is outside the subset.
    """

    # Stay on scalar state until a vector block actually enters the table.
    # No compiled operation touches the upper YMM halves yet.
    SYNC_XMM = False
    SYNC_YMM = False

    def __init__(self, cpu, path=None) -> None:
        super().__init__(cpu, path)
        if not codegen.available(self.library):
            raise RuntimeError("this platform cannot run emitted code")
        self.dispatch = codegen.Dispatch(self.library)
        self.compiled = 0
        self.decoded = {}

    def close(self) -> None:
        super().close()
        if getattr(self, "dispatch", None) is not None:
            self.dispatch.close()
            self.dispatch = None

    def run(self, max_steps: int = 100_000) -> int:
        if not isinstance(max_steps, int) or isinstance(max_steps, bool)                 or max_steps <= 0:
            raise ValueError("max_steps must be positive")
        cpu = self.cpu
        steps = 0
        need_sync = True
        while not cpu.halted and steps < max_steps:
            cpu._raise_if_terminal()
            if need_sync:
                self._refresh()
                self._sync_in()
                self._sync_registers()
                self.core.reset_fault()
                need_sync = False
            retired, last_start, last_done = self.dispatch.run(
                self.core, max_steps - steps)
            if retired:
                self.executed += retired
                steps += retired
                # A block does not tick the core's timestamp, so the chain's
                # instructions are added before the state is adopted.
                self.core.set_tsc((self.core.get_tsc() + retired) & MASK64)
                self._sync_out()
                self._adopt()
            if self.core.fault() != FAULT_NONE:
                # A fault can occur on the very first instruction, before
                # dispatch retires anything. Replay that instruction through
                # the interpreter rather than dispatching the block again.
                decoded = self.decoded.get(last_start)
                offset = 0
                if decoded is not None and last_done > 0:
                    offset = decoded.ends[last_done - 1]
                cpu.rip = last_start + offset
                self.core.set_rip(cpu.rip)
                self._fallback_step()
                steps += 1
                need_sync = True
                continue
            if retired:
                continue
            if cpu.halted:
                break
            start = cpu.rip
            remaining = max_steps - steps
            cached = self.decoded.get(start)
            if cached is not None and len(cached.operations) > remaining:
                # The dispatcher left the whole block untouched. Interpret the
                # short tail without shrinking the cached block for later runs.
                while steps < max_steps and not cpu.halted:
                    self._fallback_step()
                    steps += 1
                break
            decoded = blockcompiler.decode_block(cpu.memory, start,
                                                 limit=min(32, remaining))
            if not decoded.operations:
                self._fallback_step()
                steps += 1
                need_sync = True
                continue
            block = codegen.compile_block(decoded.operations, self.library,
                                          start=start)
            block.set_span(start, decoded.length)
            if self.dispatch.insert(start, block):
                if not self.SYNC_XMM and any(
                        (op[0] & 0xFF) in codegen.XMM_OPERATIONS for op in decoded.operations):
                    self.SYNC_XMM = True
                    self.core.load_xmm(self._vectors(cpu))
                self.decoded[start] = decoded
                self.compiled += 1
            else:
                # The table is full. Use the interpreter's normal single-step
                # path rather than running a block outside the dispatcher.
                self._fallback_step()
                steps += 1
                need_sync = True
        if not cpu.halted:
            raise StepLimitExceeded(f"execution exceeded {max_steps} instructions")
        return steps

    def _fallback_step(self) -> None:
        """Let the interpreter run the instruction the block engine would not.

        The mirror is not rebuilt here: the caller marks the state as needing a
        sync, and the next pass refreshes it before pushing anything into the
        core.
        """
        self.fallbacks += 1
        self.fallback_sites.add(self.cpu.rip)
        self.cpu.step()

    def summary(self) -> str:
        total = self.executed + self.fallbacks
        share = 100.0 * self.fallbacks / total if total else 0.0
        return (f"Block engine: {self.executed} instructions in "
                f"{self.compiled} blocks, {self.fallbacks} interpreted "
                f"({share:.1f}%)")
