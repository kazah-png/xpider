"""Bounded DOS-style leaf matching in all virtual enumeration entry points."""
from functools import lru_cache
import itertools
import random
import struct
import unittest

from tests import test_vfs_find_ex as fixture
from tests.test_sse41_extrema import backends
from xpider_emu.memory import Memory
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.vfs import VirtualFiles, file_services, _matches_find_pattern

INVALID = (1 << 64) - 1
PATH, OUT, WOUT = fixture.PATH, fixture.OUT, fixture.WOUT


def reference(name, pattern):
    """Independent suffix recursion over short authored strings."""
    if not name:
        return False
    if pattern == "*.*":
        return True

    @lru_cache(None)
    def visit(i, j):
        if i == len(pattern):
            return j == len(name)
        token = pattern[i]
        if token == "*":
            return visit(i + 1, j) or (j < len(name) and visit(i, j + 1))
        if token == "?":
            if j == len(name) or name[j] == ".":
                # The remaining adjacent question marks also collapse.
                while i < len(pattern) and pattern[i] == "?":
                    i += 1
                return visit(i, j)
            return visit(i + 1, j + 1)
        if j == len(name):
            return (token == "." and i + 1 < len(pattern)
                    and pattern[i + 1] in "*?" and visit(i + 1, j))
        return token == name[j] and visit(i + 1, j + 1)

    return visit(0, 0)


def names(table, pattern, directories=False):
    handle, record, error = table.find_first_checked(pattern, directories_only=directories)
    if error:
        return error, []
    result = []
    while record is not None:
        result.append(record[44:564].decode("utf-16-le").rstrip("\0"))
        record, error = table.find_next_checked(handle)
    assert error == 18
    assert table.find_close(handle) == 1
    return 0, result


class WildcardTests(unittest.TestCase):
    def test_examples_boundaries_and_literal_brackets(self):
        files = {name: b"x" for name in
                 ("readme", "readme.txt", "readme.a.b", "readmes", "file.t",
                  "file.at", "file.tx", "file.txt", "file.abct", "file.ab.t", "file",
                  "a", "ab", "a.txt", "ab.txt", "abc.txt", "[a]", "[ab]",
                  "a[", "é", "😀", "😀.t", "ß")}
        for tree in (False, True):
            table = VirtualFiles(files, tree=tree)
            for pattern, expected in {
                "README.*": ["readme", "readme.a.b", "readme.txt"],
                "file.t??": ["file.t", "file.tx", "file.txt"],
                "file.??t": ["file.txt"],
                "file.??": ["file", "file.t", "file.at", "file.tx"],
                "a??.txt": ["a.txt", "ab.txt", "abc.txt"],
                "a??": ["a", "ab", "a["],
                "[?]": ["[a]"],
                "[a]": ["[a]"],
                "?": ["a", "é", "😀"],
                "?.t": ["😀.t"],
                "ss?": ["ss"],
                "*.*": sorted(name.casefold() for name in files),
                "missing.*": [],
            }.items():
                error, actual = names(table, pattern)
                self.assertEqual(actual, sorted(expected), (tree, pattern))
                self.assertEqual(error, 0 if expected else 2)

    def test_exhaustive_short_names_and_seeded_patterns(self):
        def strings(alphabet, lo, hi):
            return ["".join(chars) for count in range(lo, hi + 1)
                    for chars in itertools.product(alphabet, repeat=count)]
        for name in strings("a.[", 1, 4):
            for pattern in strings("a.*?[", 1, 4):
                self.assertEqual(_matches_find_pattern(name, pattern),
                                 reference(name, pattern), (name, pattern))
        rng = random.Random(0x5D05)
        for _ in range(4096):
            name = "".join(rng.choices("ab.[]é😀", k=rng.randrange(1, 18)))
            pattern = "".join(rng.choices("ab.[]é😀*?", k=rng.randrange(1, 18)))
            self.assertEqual(_matches_find_pattern(name, pattern),
                             reference(name, pattern), (name, pattern))

    def test_bounded_long_names_and_patterns(self):
        long = "a" * 259
        table = VirtualFiles({long: b"x", "a" * 260: b"y", "ab": b"z"})
        for pattern, want in (("*a"*129+"b", []),
                              ("*a"*129+"*", [long]),
                              ("?"*259, [long, "ab"]),
                              ("*"*259, [long, "ab"]),
                              ("a"*259, [long])):
            error, result = names(table, pattern)
            self.assertEqual(error, 0 if want else 2)
            self.assertEqual(result, sorted(want))
        self.assertEqual(names(table, "?"*260), (87, []))
        self.assertEqual(names(table, "a"*258+"b"), (2, []))
        self.assertEqual(table._searches, {})

    def test_tree_parent_filter_and_shared_ansi_unicode_cursor(self):
        table = VirtualFiles({"d/readme": b"x", "d/readme.txt": b"xx",
                              "d/readme.é": b"xxx", "d/readme.dir/child": b"x",
                              "readme": b"outside"}, tree=True)
        self.assertEqual(names(table, "d/readme.*", True), (0, ["readme.dir"]))
        self.assertEqual(names(table, "d*/readme.*"), (87, []))
        self.assertEqual(names(table, "missing/readme.*"), (3, []))
        self.assertEqual(names(table, "d/readme."), (87, []))
        mem = Memory()
        for addr in (PATH, OUT, WOUT):
            mem.map(addr, 1024, "rw", b"!"*1024)
        errors = [123]
        api = file_services(table, mem, set_last_error=errors.append)
        def call(name, *args):
            return api["kernel32.dll", name](*args)
        for wide in (False, True):
            for extended in (False, True):
                mem.write(PATH, ("d/readme.*\0").encode("utf-16-le" if wide else "ascii"))
                suffix = "W" if wide else "A"
                addr = WOUT if wide else OUT
                h = (call("FindFirstFileEx"+suffix, PATH, 1, addr, 0, 0, 2)
                     if extended else call("FindFirstFile"+suffix, PATH, addr))
                self.assertNotEqual(h, INVALID)
                self.assertEqual(mem.read(addr, 592 if wide else 320),
                                 fixture.record("readme", 1, wide=wide))
                self.assertEqual(call("FindNextFileA", h, OUT), 1)
                self.assertEqual(mem.read(OUT, 320), fixture.record("readme.dir", 0, 16))
                self.assertEqual(call("FindNextFileW", h, WOUT), 1)
                self.assertEqual(mem.read(WOUT, 592), fixture.record("readme.txt", 2, wide=True))
                before = mem.read(OUT, 1024)
                self.assertEqual(call("FindNextFileA", h, OUT), 0)
                self.assertEqual(errors[-1], 1113)
                self.assertEqual(mem.read(OUT, 1024), before)
                self.assertEqual(call("FindNextFileW", h, WOUT), 1)
                self.assertEqual(mem.read(WOUT, 592), fixture.record("readme.é", 3, wide=True))
                self.assertEqual(call("FindNextFileW", h, WOUT), 0)
                self.assertEqual(errors[-1], 18)
                self.assertEqual(call("FindClose", h), 1)

    def test_authored_guest_find_extended_repeated_imports(self):
        image = fixture.guest(pattern="b??.*")
        for backend in backends():
            cpu = create_pe_cpu(image, return_from_entry=True, win32_threads=True,
                                files={"a": b"x", "b/asset": b"b", "bbc/leaf": b"c",
                                       "c/leaf": b"c", "bcd.txt": b"x"},
                                file_tree=True, backend=backend)
            try:
                cpu.memory.map(OUT, 320, "rw", b"!"*320)
                cpu.memory.map(WOUT, 592, "rw", b"!"*592)
                cpu.run(1000)
                self.assertEqual(cpu.memory.read(OUT, 320), fixture.record("b", 0, 16))
                self.assertEqual(cpu.memory.read(WOUT, 592), fixture.record("b", 0, 16, wide=True))
                self.assertEqual(struct.unpack("<10I", cpu.memory.read(fixture.IMAGE_BASE+0x3100, 40)),
                                 (0x20000,1,0x20001,1,0xffffffff,87,
                                  0x20002,1,0xffffffff,87))
            finally:
                if cpu.native_runner is not None:
                    cpu.native_runner.close()
