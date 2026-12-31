"""Empty directory manifests share the immutable tree and guest ABI."""
import random
import struct
import unittest

from tests.test_vfs import IMAGE_BASE, find_record
from tests.test_vfs_directory_handles import dir_legacy
from tests.test_vfs_tree import OUT, directory_record, inventory, make_directory_guest
from xpider_emu import codegen
from xpider_emu.native import load_library
from xpider_emu.pe_runner import create_pe_cpu
from xpider_emu.vfs import (FIND_DATA_SIZE, INVALID_HANDLE, MAX_EXPLICIT_DIRECTORIES, MAX_FILES,
                            MAX_TREE_DEPTH, VirtualFiles)


class ExplicitDirectoryTests(unittest.TestCase):
    def test_empty_tree_namespace_and_metadata(self):
        names = ["scratch/cache", "Scratch/logs", "empty", "Scratch"]
        table = VirtualFiles({"data.bin": b"x"}, tree=True, directories=names)
        names.clear()  # The manifest is consumed at admission.
        self.assertEqual(inventory(table, "*"), [
            find_record("data.bin", 1), directory_record("empty"), directory_record("scratch")])
        self.assertEqual(inventory(table, "scratch/*"), [
            directory_record("cache"), directory_record("logs")])
        self.assertEqual(table.find_first_checked("empty/*"), (INVALID_HANDLE, None, 2))
        self.assertEqual(table.named_information("empty"), ((0x10, 0), 0))
        h, error = table.open_directory("EMPTY", read_attributes=True, list_directory=True)
        self.assertEqual(error, 0)
        self.assertEqual(table.information(h), (dir_legacy(3), 0))
        self.assertEqual(table.directory_information(h, 4096, publish=self.fail), 18)
        self.assertEqual(table.directory_information(h, 4096, restart=True, publish=self.fail), 18)
        self.assertEqual(table.size_checked(h), (None, 5))
        self.assertEqual(table.change_directory("scratch/cache"), 0)
        self.assertEqual(table.current_directory, r"C:\Xpider\scratch\cache")
        self.assertEqual(table.named_information("."), ((0x10, 0), 0))
        self.assertEqual(table.full_path("."), (
            (table.current_directory + chr(0)).encode("utf-16-le"), None))
        self.assertEqual(table.open("data.bin"), INVALID_HANDLE)
        self.assertEqual(table.volume_capacity(None), (1, 0))
        self.assertEqual(table.close(h), 1)

    def test_manifest_validation_and_alias_conflicts(self):
        bad = ["", ".", "../x", "/x", "C:/x", "a/../x", "a//x", "a/x/",
               "x*", "x:", "x.", "x ", "x\0y", "x\t", "\ud800",
               "😀"*130, "İ"*130, "/".join(["a"]*(MAX_TREE_DEPTH+1)), None, 2]
        for name in bad:
            with self.subTest(name=repr(name)):
                with self.assertRaises(ValueError):
                    VirtualFiles(tree=True, directories=[name])
        for manifest in ("empty", {"empty"}, {"empty": 1}, None, iter(["empty"]),
                         ["A", "a"], ["straße", "STRASSE"],
                         ["a/b", "A\\B"], [f"d{i}" for i in range(MAX_EXPLICIT_DIRECTORIES+1)]):
            with self.subTest(manifest=repr(manifest)):
                with self.assertRaises(ValueError):
                    VirtualFiles(tree=True, directories=manifest)
        for files, directories in (({"a": b""}, ["A"]), ({"a": b""}, ["a/sub"]),
                                   ({"a/file": b""}, ["A/File/child"])):
            with self.assertRaises(ValueError):
                VirtualFiles(files, tree=True, directories=directories)
        with self.assertRaises(ValueError):
            VirtualFiles(directories=["empty"])
        with self.assertRaises(ValueError):
            create_pe_cpu(make_directory_guest(), file_directories=["empty"])
        with self.assertRaises(ValueError):
            create_pe_cpu(make_directory_guest(), file_tree=True, file_directories=None)
        # Declaring a prefix already implied by a file is not a conflict.
        table = VirtualFiles({"a/file": b""}, tree=True, directories=["A"])
        self.assertEqual(inventory(table, "a/*"), [find_record("file", 0)])

    def test_maximum_manifest_and_stable_ids_under_permutation(self):
        paths = ["/".join([f"d{i:02}"] + [f"p{j}" for j in range(7)])
                 for i in range(MAX_EXPLICIT_DIRECTORIES)]
        canonical = sorted({""} | {
            "\\".join(name.split("/")[:n]) for name in paths for n in range(1, MAX_TREE_DEPTH+1)})
        # Disjoint deepest file and directory paths attain the joint bound.
        deep_files = {"/".join([f"f{i:02}"] + [f"p{j}" for j in range(7)]): b""
                      for i in range(MAX_FILES)}
        full = VirtualFiles(deep_files, tree=True, directories=paths)
        all_dirs = {""} | {
            "\\".join(name.split("/")[:n])
            for name in paths for n in range(1, MAX_TREE_DEPTH+1)} | {
            "\\".join(name.split("/")[:n])
            for name in deep_files for n in range(1, MAX_TREE_DEPTH)}
        self.assertEqual(len(all_dirs), 481)
        for index, name in enumerate(sorted(all_dirs), MAX_FILES+1):
            h, error = full.open_directory(name or ".")
            self.assertEqual(error, 0)
            self.assertEqual(full.information(h), (dir_legacy(index), 0))
            full.close(h)
        self.assertEqual(full.volume_capacity(None), (0, 0))
        rng = random.Random(391)
        for _ in range(8):
            rng.shuffle(paths)
            table = VirtualFiles({"z": b"zero", "a": b"a"}, tree=True, directories=paths)
            for index, name in enumerate(canonical, 3):
                h, error = table.open_directory(name or ".")
                self.assertEqual(error, 0)
                self.assertEqual(table.information(h), (dir_legacy(index), 0))
                table.close(h)
            for index, name in enumerate(("a", "z"), 1):
                h = table.open(name)
                record, error = table.information(h)
                self.assertEqual(error, 0)
                self.assertEqual(struct.unpack_from("<I", record, 48)[0], index)
                table.close(h)

    def test_guest_observes_empty_child_on_all_engines(self):
        for backend in ("interpreter", "jit", "native", "block"):
            if backend == "native" and load_library() is None:
                continue
            if backend == "block" and not codegen.available():
                continue
            with self.subTest(backend=backend):
                for files, directories, first in (
                        ({"Dir/a": b"abc"}, ("Dir/Child",), find_record("a", 3)),
                        (None, ("Dir/a", "Dir/Child"), directory_record("a"))):
                    cpu = create_pe_cpu(make_directory_guest(), return_from_entry=True,
                                        backend=backend, files=files,
                                        file_tree=True, file_directories=directories)
                    try:
                        cpu.memory.map(OUT, 2*FIND_DATA_SIZE+36, "rw")
                        cpu.run(1000)
                        self.assertEqual(cpu.memory.read(OUT, 2*FIND_DATA_SIZE+36),
                                         first+directory_record("child")+
                                         directory_record("child")[:36])
                        self.assertEqual(cpu.memory.read(IMAGE_BASE+0x3000, 12),
                                         struct.pack("<3I", 1, 1, 1))
                    finally:
                        if cpu.native_runner is not None:
                            cpu.native_runner.close()
