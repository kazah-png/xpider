"""Movable local objects with stable handles and a separate ownership ledger."""

import random
import struct
import unittest

from tests.test_global_memory import guest
from tests.test_local_memory import services
from tests.test_sse41_extrema import backends
from tests.test_tls import IMAGE_BASE
from xpider_emu.local_memory import LOCAL_MEMORY_BASE as BASE, LOCAL_HANDLE_BASE as HANDLE
from xpider_emu.memory import Memory, MemoryFault
from xpider_emu.pe_runner import create_pe_cpu


class MovableLocalTests(unittest.TestCase):
    def setUp(self):
        self.mem = Memory()
        self.errors = [123]
        self.s = services(self.mem, self.errors)

    def test_move_discard_revive_and_fixed_unlock(self):
        s = self.s
        fixed = s["LocalAlloc"](0, 8)
        h = s["LocalAlloc"](0x100000042, 5)
        self.assertEqual((fixed, h), (BASE, HANDLE))
        self.assertEqual(s["LocalUnlock"](fixed), 0)
        self.assertEqual(self.errors[-1], 158)
        p = s["LocalLock"](h)
        self.assertEqual(p, BASE + 16)
        with self.assertRaises(MemoryFault):
            self.mem.read(h, 1)
        self.mem.write(p, b"HELLO")
        self.assertEqual(s["LocalLock"](h), p)
        self.assertEqual(s["LocalHandle"](p), h)
        self.assertEqual(s["LocalFlags"](h), 2)
        self.assertEqual(s["LocalReAlloc"](h, 33, 0), 0)
        self.assertEqual(self.errors[-1], 8)
        self.assertEqual(s["LocalReAlloc"](h, 0, 2), 0)
        self.assertEqual(self.errors[-1], 212)
        self.assertEqual(s["LocalReAlloc"](h, 12, 0x40), h)
        self.assertEqual(self.mem.read(p, 12), b"HELLO" + bytes(7))
        self.assertEqual(s["LocalUnlock"](h), 1)
        self.assertEqual(s["LocalUnlock"](h), 0)
        self.assertEqual(self.errors[-1], 0)
        self.assertEqual(s["LocalUnlock"](h), 0)
        self.assertEqual(self.errors[-1], 158)
        self.assertEqual(s["LocalReAlloc"](h, 33, 0), h)
        q = s["LocalLock"](h)
        self.assertEqual(q, BASE + 32)
        self.assertEqual(self.mem.read(q, 33), b"HELLO" + bytes(28))
        self.assertEqual(s["LocalHandle"](p), 0)
        self.assertEqual(s["LocalReAlloc"](h, 65, 2), h)
        r = s["LocalLock"](h)
        self.assertNotEqual(r, q)
        self.assertEqual(self.mem.read(r, 65), b"HELLO" + bytes(60))
        self.assertEqual(s["LocalFlags"](h), 2)
        self.assertEqual(s["LocalUnlock"](h), 1)
        self.assertEqual(s["LocalUnlock"](h), 0)
        self.assertEqual(s["LocalReAlloc"](h, 0, 2), h)
        self.assertEqual(s["LocalFlags"](h), 0x4000)
        self.assertEqual(s["LocalSize"](h), 0)
        self.assertEqual(s["LocalLock"](h), 0)
        self.assertEqual(self.errors[-1], 157)
        self.assertEqual(s["LocalReAlloc"](h, 7, 0), h)
        self.assertEqual(self.mem.read(s["LocalLock"](h), 7), bytes(7))
        self.assertEqual(s["LocalFree"](h), 0)
        self.assertEqual(s["LocalFlags"](h), 0x8000)
        self.assertEqual(s["LocalAlloc"](2, 0), h + 16)

    def test_shared_local_quota_and_independent_global_quota(self):
        s = self.s
        fixed = s["LocalAlloc"](0, 1)
        handles = [s["LocalAlloc"](2, 0) for _ in range(511)]
        self.assertEqual(handles, [HANDLE + 16*i for i in range(511)])
        self.assertEqual(self.mem.mapped_size, 16)
        self.assertEqual(s["LocalAlloc"](0, 1), 0)
        self.assertEqual(s["LocalAlloc"](2, 0), 0)
        self.assertEqual(self.errors[-1], 8)
        global_handle = s["GlobalAlloc"](2, 1)
        self.assertNotIn(global_handle, handles)
        self.assertEqual(s["LocalFree"](fixed), 0)
        self.assertEqual(s["LocalAlloc"](2, 0), HANDLE + 16*511)
        h = handles[0]
        self.assertEqual(s["LocalReAlloc"](h, 1, 0), h)
        for i in range(1, 256):
            self.assertEqual(s["LocalLock"](h), BASE)
            self.assertEqual(s["LocalFlags"](h), i)
        self.assertEqual(s["LocalLock"](h), 0)
        self.assertEqual(self.errors[-1], 8)
        for i in range(254, -1, -1):
            self.assertEqual(s["LocalUnlock"](h), int(i != 0))
            self.assertEqual(s["LocalFlags"](h), i)
        self.assertEqual(self.errors[-1], 0)
        self.assertEqual(s["GlobalFlags"](global_handle), 0)

    def test_foreign_stale_and_replaced_backing(self):
        s = self.s
        h = s["LocalAlloc"](2, 17)
        p = s["LocalLock"](h)
        g = s["GlobalAlloc"](2, 17)
        gp = s["GlobalLock"](g)
        self.mem.write(p, b"local")
        self.mem.write(gp, b"global")
        for bad in (p, p+1, h+1, g, gp):
            self.assertEqual(s["LocalSize"](bad), 0)
            self.assertEqual(s["LocalLock"](bad), 0)
            self.assertEqual(s["LocalFlags"](bad), 0x8000)
            self.assertEqual(s["LocalReAlloc"](bad, 5, 2), 0)
            self.assertEqual(s["LocalFree"](bad), bad)
            self.assertEqual(self.errors[-1], 6)
        for bad in (h, p):
            self.assertEqual(s["GlobalFree"](bad), bad)
            self.assertEqual(s["GlobalFlags"](bad), 0x8000)
        self.assertEqual(self.mem.read(gp, 6), b"global")
        self.mem.unmap(p, 32)
        self.mem.map(p, 32, "rw", b"replacement")
        self.assertEqual(s["LocalFree"](h), h)
        self.assertEqual(s["LocalHandle"](p), 0)
        self.assertEqual(s["LocalFlags"](h), 0x8000)
        self.assertEqual(self.mem.read(p, 11), b"replacement")

    def test_failure_retains_payload_and_lock_count(self):
        mem = Memory(max_region_size=64, max_total_size=64)
        errors = []
        s = services(mem, errors)
        h = s["LocalAlloc"](2, 17)
        p = s["LocalLock"](h)
        mem.write(p, b"retained")
        for n, flags, error in ((33, 2, 8), (0, 2, 212), (0, 0, 87),
                                (1 << 64, 2, 87), (10, 0x80, 87)):
            self.assertEqual(s["LocalReAlloc"](h, n, flags), 0)
            self.assertEqual(errors[-1], error)
            self.assertEqual(s["LocalFlags"](h), 1)
            self.assertEqual(s["LocalSize"](h), 17)
            self.assertEqual(mem.read(p, 8), b"retained")
        other = Memory()
        other_s = services(other, [])
        self.assertEqual(other_s["LocalAlloc"](2, 17), h)
        self.assertEqual(other.read(other_s["LocalLock"](h), 17), bytes(17))

    def test_seeded_movable_ledger(self):
        rng = random.Random(0x10CA1B)
        s = self.s
        live = {}
        next_identity = 0

        def capacity(n):
            return (n+15)//16*16

        def first_fit(n):
            pos = BASE
            for p, cap, _, _ in sorted(live.values()):
                if not p:
                    continue
                if pos+capacity(n) <= p:
                    break
                pos = max(pos, p+cap)
            return pos

        for step in range(2048):
            action = rng.randrange(5) if live else 0
            if len(live) >= 64 and action == 0:
                action = 4
            if action == 0:
                n = rng.randrange(100)
                p = first_fit(n) if n else 0
                h = s["LocalAlloc"](rng.choice((2, 0x42)), n)
                self.assertEqual(h, HANDLE+16*next_identity)
                next_identity += 1
                live[h] = (p, capacity(n), bytes(n), 0)
            else:
                h = rng.choice(tuple(live))
                p, cap, data, locks = live[h]
                if action == 1:
                    self.assertEqual(s["LocalLock"](h), p)
                    if p:
                        data = rng.randbytes(len(data))
                        self.mem.write(p, data)
                        live[h] = (p, cap, data, locks+1)
                elif action == 2:
                    self.assertEqual(s["LocalUnlock"](h), int(locks > 1))
                    if locks:
                        live[h] = (p, cap, data, locks-1)
                elif action == 3:
                    n = rng.randrange(130)
                    move = bool(rng.getrandbits(1))
                    result = s["LocalReAlloc"](h, n, 2 if move else 0)
                    if (not n and (not move or locks)) or (n > cap and p and locks and not move):
                        self.assertEqual(result, 0)
                    else:
                        self.assertEqual(result, h)
                        new_p = 0 if not n else first_fit(n) if not p or n > cap else p
                        new_cap = 0 if not n else capacity(n) if new_p != p else cap
                        kept = data[:n] + bytes(max(0, n-len(data)))
                        live[h] = (new_p, new_cap, kept, locks)
                else:
                    self.assertEqual(s["LocalFree"](h), 0)
                    del live[h]
            for h, (p, cap, data, locks) in live.items():
                self.assertEqual(s["LocalSize"](h), len(data), step)
                self.assertEqual(s["LocalFlags"](h), locks | (0 if p else 0x4000), step)
                if p:
                    self.assertEqual(s["LocalHandle"](p), h, step)
                    self.assertEqual(self.mem.read(p, len(data)), data, step)
            self.assertEqual(self.mem.mapped_size, sum(v[1] for v in live.values()), step)

    def test_repeated_real_iat_on_all_backends(self):
        image = guest("Local")
        for backend in backends():
            cpu = create_pe_cpu(image, return_from_entry=True, win32_threads=True,
                                win32_memory=True, backend=backend)
            try:
                cpu.run(1000)
                self.assertEqual(struct.unpack("<16Q", cpu.memory.read(IMAGE_BASE+0x3000, 128)),
                                 (HANDLE, BASE, BASE, 2, HANDLE, 1, 0, 0, HANDLE,
                                  BASE+16, 0x12345678, 0, HANDLE, 0x4000, 0, 0), backend)
                self.assertIsNone(cpu.local_memory.lookup(HANDLE))
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()
