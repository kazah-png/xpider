"""Bounds, ownership and reuse checks for the synthetic guest arena."""

import unittest
from unittest.mock import patch

from xpider_emu.allocator import GuestArena, MAX_ALLOCATION_SIZE, MAX_ARENA_SIZE
from xpider_emu.memory import Memory, MemoryFault


class MemoryUnmapTests(unittest.TestCase):
    def test_only_exact_region_can_be_unmapped(self):
        memory = Memory()
        token = memory.map(0x1000, 32, "rw", b"abc")
        for address, size in ((0x1000, 16), (0x1001, 31), (0x1000, 33)):
            with self.subTest(address=address, size=size), self.assertRaises(ValueError):
                memory.unmap(address, size)
            self.assertEqual(memory.read(0x1000, 3), b"abc")
        with self.assertRaisesRegex(ValueError, "ownership"):
            memory.unmap(0x1000, 32, token=object())
        memory.unmap(0x1000, 32, token=token)
        with self.assertRaises(MemoryFault):
            memory.read(0x1000, 1)

    def test_old_token_cannot_unmap_replacement(self):
        memory = Memory()
        old = memory.map(0x1000, 16, "rw")
        memory.unmap(0x1000, 16, token=old)
        new = memory.map(0x1000, 16, "rw", b"new")
        with self.assertRaisesRegex(ValueError, "ownership"):
            memory.unmap(0x1000, 16, token=old)
        self.assertEqual(memory.read(0x1000, 3), b"new")
        memory.unmap(0x1000, 16, token=new)


class GuestArenaTests(unittest.TestCase):
    def test_first_fit_respects_other_guest_mappings(self):
        memory = Memory()
        memory.map(0x1010, 16, "r")
        arena = GuestArena(memory, 0x1000, 0x80)
        self.assertEqual(arena.allocate(1), 0x1000)
        self.assertEqual(arena.allocate(17), 0x1020)
        self.assertEqual(arena.used_bytes, 48)
        self.assertEqual(arena.allocation_count, 2)
        self.assertEqual(memory.read(0x1020, 32), bytes(32))

    def test_free_reuse_is_zeroed_and_preserves_other_blocks(self):
        memory = Memory()
        arena = GuestArena(memory, 0x2000, 64)
        first, second = arena.allocate(16), arena.allocate(16)
        memory.write(first, b"secret")
        memory.write(second, b"other")
        self.assertTrue(arena.free(first))
        with self.assertRaises(MemoryFault):
            memory.read(first, 1)
        self.assertFalse(arena.free(first))
        self.assertEqual(arena.allocate(16), first)
        self.assertEqual(memory.read(first, 16), bytes(16))
        self.assertEqual(memory.read(second, 5), b"other")

    def test_limits_and_fragmentation_leave_state_unchanged(self):
        memory = Memory()
        arena = GuestArena(memory, 0x3000, 64, max_allocation=32, max_allocations=2)
        first, second = arena.allocate(16), arena.allocate(16)
        self.assertIsNone(arena.allocate(1))  # Count quota.
        self.assertTrue(arena.free(first))
        memory.map(0x3020, 16, "r")
        self.assertIsNone(arena.allocate(32))  # No contiguous space.
        self.assertEqual((arena.used_bytes, arena.allocation_count), (16, 1))
        self.assertEqual(memory.read(second, 16), bytes(16))
        for size in (0, -1, 33, True, 1.5):
            with self.subTest(size=size), self.assertRaises(ValueError):
                arena.allocate(size)
        self.assertEqual((arena.used_bytes, arena.allocation_count), (16, 1))

    def test_cannot_free_a_mapping_replaced_by_another_owner(self):
        memory = Memory()
        arena = GuestArena(memory, 0x4000, 32)
        address = arena.allocate(16)
        memory.unmap(address, 16)
        memory.map(address, 16, "rw", b"other")
        self.assertFalse(arena.free(address))
        self.assertEqual(memory.read(address, 5), b"other")
        self.assertEqual((arena.used_bytes, arena.allocation_count), (16, 1))

    def test_host_allocation_failure_is_atomic(self):
        memory = Memory()
        arena = GuestArena(memory, 0x4800, 32)
        with patch.object(memory, "map", side_effect=MemoryError):
            self.assertIsNone(arena.allocate(16))
        self.assertEqual(memory.mapped_ranges(), ())
        self.assertEqual((arena.used_bytes, arena.allocation_count), (0, 0))
        self.assertEqual(arena.allocate(16), 0x4800)


    def test_memory_quota_is_treated_as_arena_exhaustion(self):
        memory = Memory(max_region_size=16, max_total_size=16)
        arena = GuestArena(memory, 0x4800, 32, max_allocation=16)
        self.assertEqual(arena.allocate(16), 0x4800)
        self.assertIsNone(arena.allocate(1))
        self.assertEqual((arena.used_bytes, arena.allocation_count), (16, 1))

    def test_allocation_at_end_of_64bit_address_space(self):
        memory = Memory()
        arena = GuestArena(memory, (1 << 64) - 32, 32)
        address = arena.allocate(32)
        self.assertEqual(address, (1 << 64) - 32)
        self.assertIsNone(arena.allocate(1))
        self.assertTrue(arena.free(address))

    def test_invalid_arena_parameters_are_rejected(self):
        memory = Memory()
        for base, size in ((1, 16), (-16, 16), (0x1000, 0), (0x1000, MAX_ARENA_SIZE + 1),
                           ((1 << 64) - 16, 32), (True, 16), (0x1000, True)):
            with self.subTest(base=base, size=size), self.assertRaises(ValueError):
                GuestArena(memory, base, size)
        for kwargs in ({"max_allocation": 0}, {"max_allocation": MAX_ALLOCATION_SIZE + 1},
                       {"max_allocations": 0}, {"max_allocations": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                GuestArena(memory, 0x1000, 256, **kwargs)
        self.assertEqual(memory.mapped_ranges(), ())

    def test_distinct_memories_are_isolated(self):
        left, right = Memory(), Memory()
        a, b = GuestArena(left, 0x5000, 64), GuestArena(right, 0x5000, 64)
        address = a.allocate(16)
        self.assertEqual(b.allocate(16), address)
        left.write(address, b"a")
        self.assertEqual(right.read(address, 1), b"\0")
        self.assertTrue(a.free(address))
        self.assertEqual(right.read(address, 1), b"\0")


if __name__ == "__main__":
    unittest.main()
