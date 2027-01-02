"""A tiny virtual file system for controlled guests.

Only the caller-supplied contents exist: the runtime never reads a host path on
its own, never writes anywhere, and never exposes the host file system. Handles
are opaque integers in their own range, reads are bounded by the buffer the guest supplies, and the
API mirrors the shape of the Windows calls so test fixtures look familiar.
"""

import struct
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial

from .handle_services import DUPLICATE_SAME_ACCESS, duplicate_handle_service
from .memory import MemoryFault
from .threads import CURRENT_PROCESS, ERROR_INVALID_HANDLE, ERROR_INVALID_PARAMETER, FILETIME_EPOCH


MAX_FILES = 32
MAX_EXPLICIT_DIRECTORIES = 32
MAX_FILE_BYTES = 16 * 1024 * 1024
MAX_TOTAL_BYTES = 64 * 1024 * 1024
MAX_PATH_CODE_UNITS = 32767
MAX_ANSI_PATH_BYTES = 260
INVALID_HANDLE = 0xFFFFFFFFFFFFFFFF
IO_COUNTER_MAX = (1 << 64) - 1
MAX_FILE_POSITION = (1 << 63) - 1
FILE_HANDLE_BASE = 0x20000
FILE_ATTRIBUTE_READONLY = 1
FILE_ATTRIBUTE_DIRECTORY = 0x10
FILE_ATTRIBUTE_NORMAL = 0x80
VIRTUAL_VOLUME_SERIAL = 1
VIRTUAL_VOLUME_ROOT = "C:\\"
VIRTUAL_VOLUME_LABEL = "Xpider"
VIRTUAL_FILESYSTEM_NAME = "XpiderVFS"
FILE_UNICODE_ON_DISK = 4
FILE_READ_ONLY_VOLUME = 0x00080000
DRIVE_UNKNOWN = 0
DRIVE_NO_ROOT_DIR = 1
DRIVE_FIXED = 3
FILE_BASIC_INFO = 0
FILE_STANDARD_INFO = 1
FILE_NAME_INFO = 2
FILE_STREAM_INFO = 7
UNNAMED_STREAM_NAME = "::$DATA".encode("utf-16-le")
FILE_COMPRESSION_INFO = 8
FILE_ATTRIBUTE_TAG_INFO = 9
FILE_ID_BOTH_DIRECTORY_INFO = 10
FILE_ID_BOTH_DIRECTORY_RESTART_INFO = 11
FILE_FULL_DIRECTORY_INFO = 14
FILE_FULL_DIRECTORY_RESTART_INFO = 15
FILE_STORAGE_INFO = 16
FILE_ALIGNMENT_INFO = 17
VIRTUAL_SECTOR_BYTES = 512
DISK_SPACE_INFORMATION_LAYOUT = struct.Struct("<11Q2I")
STORAGE_INFO_FLAGS_ALIGNED_DEVICE = 1
STORAGE_INFO_FLAGS_PARTITION_ALIGNED_ON_DEVICE = 2
FILE_BYTE_ALIGNMENT = 0
FILE_FULL_DIRECTORY_HEADER = struct.Struct("<II6QIII")
# FILE_ID_BOTH_DIR_INFO tail after the 68-byte full prefix: zero
# ShortNameLength, alignment byte, 12 WCHAR short name, two alignment
# bytes, then the ordinary 64-bit FileId at offset 96.
FILE_ID_BOTH_DIRECTORY_TAIL = struct.Struct("<28xQ")
FILE_ID_INFO = 18
FILE_ID_EXTD_DIRECTORY_INFO = 19
FILE_ID_EXTD_DIRECTORY_RESTART_INFO = 20
FILE_CASE_SENSITIVE_INFO = 23
FILE_NORMALIZED_NAME_INFO = 24
GENERIC_READ = 0x80000000
FILE_READ_ATTRIBUTES = 0x80
FILE_READ_DATA = 1
FILE_LIST_DIRECTORY = FILE_READ_DATA
FILE_FLAG_BACKUP_SEMANTICS = 0x02000000
CREATEFILE2_LAYOUT = struct.Struct("<4I2Q")
FILE_TYPE_DISK = 1
VOLUME_NAME_DOS = 0
VOLUME_NAME_NONE = 4
MAX_DIRECTORY_HANDLES = 32
MAX_FILE_HANDLES = 1024
OPEN_EXISTING = 3
FILE_SHARE_READ = 1
FILE_SHARE_MASK = 7
INVALID_FILE_ATTRIBUTES = 0xFFFFFFFF
MAX_SEARCHES = 32
MAX_RANGE_LOCKS = 256
LOCKFILE_FAIL_IMMEDIATELY = 1
LOCKFILE_EXCLUSIVE_LOCK = 2
MAX_TREE_DEPTH = 8
TREE_ROOT = "C:\\Xpider"
EXTENDED_DOS_PREFIX = "\\\\?\\"
VIRTUAL_VOLUME_GUID = EXTENDED_DOS_PREFIX + "Volume{00000000-0000-0000-0000-000000000001}\\"
CURRENT_DIRECTORY_UNITS = 260
FIND_NAME_UNITS = 260
FIND_DATA_SIZE = 592
FIND_DATA_ANSI_SIZE = 320
# WIN32_FIND_STREAM_DATA: LARGE_INTEGER and WCHAR[MAX_PATH + 36].
FIND_STREAM_LAYOUT = struct.Struct("<q592s")
FIND_STREAM_INFO_STANDARD = 0
FIND_EX_INFO_STANDARD = 0
FIND_EX_INFO_BASIC = 1
FIND_EX_SEARCH_NAME_MATCH = 0
FIND_EX_SEARCH_LIMIT_TO_DIRECTORIES = 1
FIND_FIRST_EX_LARGE_FETCH = 2
ERROR_FILE_NOT_FOUND = 2
ERROR_PATH_NOT_FOUND = 3
ERROR_TOO_MANY_OPEN_FILES = 4
ERROR_ACCESS_DENIED = 5
ERROR_NOT_ENOUGH_MEMORY = 8
ERROR_NO_MORE_FILES = 18
ERROR_SHARING_VIOLATION = 32
ERROR_LOCK_VIOLATION = 33
ERROR_HANDLE_EOF = 38
ERROR_INSUFFICIENT_BUFFER = 122
ERROR_NEGATIVE_SEEK = 131
ERROR_NOT_LOCKED = 158
ERROR_MORE_DATA = 234
ERROR_DIRECTORY = 267
ERROR_INVALID_ADDRESS = 487
ERROR_FILE_INVALID = 1006
ERROR_NO_UNICODE_TRANSLATION = 1113
ERROR_MAPPED_ALIGNMENT = 1132
PAGE_READONLY = 2
PAGE_WRITECOPY = 8
FILE_MAP_COPY = 1
FILE_MAP_READ = 4
MAX_MAPPINGS = 32
MAX_VIEWS = 32
VIEW_GRANULARITY = 64 * 1024
VIEW_BASE = 0x7FF800000000
VIEW_SIZE = 64 * 1024 * 1024


def _attribute_record(size: int, attributes: int = FILE_ATTRIBUTE_READONLY) -> bytes:
    """Immutable synthetic metadata shared by all virtual file queries."""
    return struct.pack("<IQQQII", attributes,
                       FILETIME_EPOCH, FILETIME_EPOCH, FILETIME_EPOCH,
                       size >> 32, size & 0xFFFFFFFF)


def _narrow_find_record(record: bytes) -> bytes:
    """Project a canonical Unicode record into the explicit ASCII subset."""
    name = record[44:564].decode("utf-16-le").rstrip("\0").encode("ascii")
    # CHAR[260] filename, CHAR[14] alternate filename and two bytes of
    # tail alignment. Keep the existing immutable 44-byte header.
    return record[:44] + struct.pack("<260s16x", name)


def normalize_name(name: str) -> str:
    """Reduce a guest path to a case-insensitive base name."""
    name = name.replace("/", "\\")
    if name.startswith("\\\\?\\"):
        name = name[4:]
    return name.rsplit("\\", 1)[-1].casefold()



def _matches_find_pattern(name: str, pattern: str) -> bool:
    """Match the admitted case-folded Win32 wildcard subset, without regex.

    Keep one row of reachable name positions for each pattern character.
    The input and result names are both bounded before this is called.
    """
    if pattern in ("*", "*.*"):
        return bool(name)
    if "*" not in pattern and "?" not in pattern:
        return name == pattern
    n = len(name)
    reachable = [True] + [False] * n
    for i, char in enumerate(pattern):
        following = [False] * (n + 1)
        if char == "*":
            # Any position at or after the first reachable one.
            first = next((j for j, valid in enumerate(reachable) if valid), n + 1)
            following[first:] = [True] * (n + 1 - first)
        elif char == "?":
            # DOS question marks consume one non-period character, but
            # collapse at a period or at end of name.
            for j, valid in enumerate(reachable):
                if valid:
                    following[j if j == n or name[j] == "." else j + 1] = True
        else:
            for j, valid in enumerate(reachable[:-1]):
                if valid and name[j] == char:
                    following[j + 1] = True
            # A dot immediately before a wildcard can match the end of
            # the name, e.g. readme.* also matches "readme".
            if (char == "." and i + 1 < len(pattern)
                    and pattern[i + 1] in "*?" and reachable[n]):
                following[n] = True
        if not any(following):
            return False
        reachable = following
    return reachable[n]

def _tree_path(name: str, *, search: bool = False) -> str:
    """Canonical relative path in the explicit tree, never a host path."""
    if not isinstance(name, str) or not name:
        raise ValueError("empty virtual path")
    name = name.replace("/", "\\")
    if not search and name == ".":
        return ""
    if name.startswith(".\\"):
        name = name[2:]
    parts = name.split("\\")
    if len(parts) > MAX_TREE_DEPTH:
        raise ValueError("virtual path is too deep")
    canonical = []
    for i, part in enumerate(parts):
        forbidden = '<>:"|' if search and i == len(parts)-1 else '<>:"|*?'
        if (not part or part in (".", "..") or part.endswith((".", " "))
                or any(c in forbidden or ord(c) < 32 for c in part)):
            raise ValueError("invalid virtual path component")
        folded = part.casefold()
        try:
            if (len(part.encode("utf-16-le")) >= 2 * FIND_NAME_UNITS
                    or len(folded.encode("utf-16-le")) >= 2 * FIND_NAME_UNITS):
                raise ValueError("virtual path component is too long")
        except UnicodeEncodeError as exc:
            raise ValueError("invalid virtual path text") from exc
        canonical.append(folded)
    return "\\".join(canonical)


@dataclass
class _FileHandle:
    data: bytes
    readable: bool
    file_index: int
    canonical_name: str
    position: int = 0
    directory: bool = False
    listable: bool = False
    directory_cursor: int = 0
    read_attributes: bool = False
    share: int = FILE_SHARE_MASK


class VirtualFiles:
    """Read-only files provided by the caller, opened through handles."""

    def __init__(self, files: Mapping[str, bytes] | None = None, *, tree: bool = False,
                 directories: tuple[str, ...] | list[str] = ()) -> None:
        if type(tree) is not bool:
            raise ValueError("tree mode must be boolean")
        # A finite caller-owned manifest only; no enumeration of host paths.
        if not isinstance(directories, (tuple, list)):
            raise ValueError("directory manifest must be a tuple or list")
        if len(directories) > MAX_EXPLICIT_DIRECTORIES:
            raise ValueError("too many explicit virtual directories")
        if directories and not tree:
            raise ValueError("explicit directories require tree mode")
        self._tree = tree
        self._current_directory = ""
        self._contents: dict[str, bytes] = {}
        self._directories: set[str] = {""} if tree else set()
        total = 0
        for name, data in (files or {}).items():
            if not isinstance(name, str) or not name:
                raise ValueError("file names must be nonempty strings")
            if not isinstance(data, (bytes, bytearray, memoryview)):
                raise TypeError("file contents must be bytes-like")
            data = bytes(data)
            if len(data) > MAX_FILE_BYTES:
                raise ValueError("file exceeds the per-file size limit")
            total += len(data)
            if total > MAX_TOTAL_BYTES:
                raise ValueError("files exceed the total size limit")
            if len(self._contents) >= MAX_FILES:
                raise ValueError("too many files")
            canonical = _tree_path(name) if tree else normalize_name(name)
            if tree:
                if not canonical or canonical in self._contents:
                    raise ValueError("duplicate virtual file or root entry")
                parts = canonical.split("\\")
                self._directories.update("\\".join(parts[:i]) for i in range(1, len(parts)))
            self._contents[canonical] = data
        explicit = set()
        for name in directories:
            canonical = _tree_path(name)
            if not canonical or canonical in explicit:
                raise ValueError("duplicate virtual directory or root entry")
            explicit.add(canonical)
            parts = canonical.split("\\")
            self._directories.update("\\".join(parts[:i]) for i in range(1, len(parts)+1))
        if self._directories.intersection(self._contents):
            raise ValueError("virtual file conflicts with a directory")
        # Stable identities for the immutable canonical names, not handles
        # or content hashes. Different names with equal bytes remain distinct.
        self._file_indexes = {name: i for i, name in enumerate(sorted(self._contents), 1)}
        # Keep the established file IDs; directories get distinct ordinals
        # after them, sorted by canonical path (the root sorts first).
        self._directory_indexes = {
            name: i for i, name in enumerate(sorted(self._directories), len(self._file_indexes)+1)}
        self._identities = {index: (name, False) for name, index in self._file_indexes.items()}
        self._identities.update({index: (name, True) for name, index in self._directory_indexes.items()})
        self._handles: dict[int, _FileHandle] = {}
        self._searches: dict[int, deque[bytes]] = {}
        # Ranges belong to open objects, not numeric aliases. The final
        # field distinguishes exclusive from shared acquisition.
        self._range_locks: list[tuple[_FileHandle, int, int, bool]] = []
        self._stream_searches: set[int] = set()
        self._volume_searches: set[int] = set()
        self._next_handle = FILE_HANDLE_BASE
        self._mappings: dict[int, tuple[bytes, int]] = {}
        self._views: dict[int, tuple[object, int, object, int]] = {}
        # Lifetime counters of completed guest ReadFile calls, separate
        # from open objects and positions. No host I/O is observed.
        self._read_operations = self._read_transfer_bytes = 0

    def record_completed_read(self, transferred: int) -> None:
        self._read_operations = min(IO_COUNTER_MAX, self._read_operations + 1)
        self._read_transfer_bytes = min(IO_COUNTER_MAX, self._read_transfer_bytes + transferred)

    def read_io_counters(self) -> tuple[int, int]:
        """Successful ReadFile operations and actual bytes published."""
        return self._read_operations, self._read_transfer_bytes

    def handle_count(self) -> int:
        """Issued file, directory, mapping and search references, not views."""
        return len(self._handles) + len(self._mappings) + self._search_count()

    def _search_count(self) -> int:
        return len(self._searches) + len(self._stream_searches) + len(self._volume_searches)

    def _allocate_handle(self) -> int:
        # Files, mappings and searches share one non-recycling namespace, but have
        # different object tables and cannot be used interchangeably.
        if self._next_handle >= INVALID_HANDLE - 1:
            return INVALID_HANDLE
        handle = self._next_handle
        self._next_handle += 1
        return handle

    def _resolve_tree_path(self, name: str, *, search: bool = False) -> str:
        """Resolve only within the explicitly supplied synthetic root."""
        if not isinstance(name, str) or not name:
            raise ValueError("empty virtual path")
        name = name.replace("/", "\\")
        root = TREE_ROOT.casefold()
        if name.startswith(EXTENDED_DOS_PREFIX):
            # Accept exactly the synthetic DOS alias emitted by the
            # handle query, never a generic device or extended namespace.
            name = name[len(EXTENDED_DOS_PREFIX):]
            folded = name.casefold()
            if folded != root and not folded.startswith(root + "\\"):
                raise ValueError("extended path is outside the virtual root")
        if name.casefold() in (root, root + "\\"):
            if search:
                raise ValueError("the root has no parent search")
            return ""
        if name[:len(TREE_ROOT)+1].casefold() == root + "\\":
            # Only this exact root prefix is recognised, never another
            # drive, UNC path, other device namespace or parent traversal.
            relative = name[len(TREE_ROOT)+1:]
            if not relative or relative == "." or relative.startswith(".\\"):
                raise ValueError("invalid rooted virtual path")
            return _tree_path(relative, search=search)
        relative = _tree_path(name, search=search)
        parts = [part for part in (self._current_directory, relative) if part]
        full = "\\".join(parts)
        if full and len(full.split("\\")) > MAX_TREE_DEPTH:
            raise ValueError("virtual path is too deep")
        return full

    def _canonical(self, name: str) -> str:
        return self._resolve_tree_path(name) if self._tree else normalize_name(name)

    @property
    def current_directory(self) -> str:
        """The deterministic synthetic DOS path, independent of the host."""
        return TREE_ROOT + ("\\" + self._current_directory if self._current_directory else "")

    def full_path(self, name: str) -> tuple[bytes, int | None]:
        """Resolve a bounded DOS path and optional leaf byte offset.

        The lexical result uses the same canonical identities as file
        lookups. A missing leaf is allowed; known directories have no
        file part. No host lookup or directory mutation is involved.
        """
        if not self._tree:
            raise ValueError("full paths require an explicit virtual tree")
        canonical = self._resolve_tree_path(name)
        absolute = TREE_ROOT + ("\\" + canonical if canonical else "")
        data = absolute.encode("utf-16-le") + bytes(2)
        if len(data) > 2 * CURRENT_DIRECTORY_UNITS:
            raise ValueError("absolute virtual path is too long")
        leaf_offset = (None if canonical in self._directories else
                       len(absolute[:absolute.rfind("\\")+1].encode("utf-16-le")))
        return data, leaf_offset

    def search_path(self, directories: str | None, filename: str,
                    extension: str | None) -> tuple[bytes | None, int | None, int]:
        """Search an explicit ordered directory list for an ordinary file.

        A null list selects only the virtual current directory. No host,
        system search path, environment or module-loading policy participates.
        """
        if not self._tree:
            return None, None, ERROR_INVALID_PARAMETER
        try:
            if not filename or "\\" in filename or "/" in filename or filename == ".":
                raise ValueError("search requires a leaf")
            leaf = _tree_path(filename)
            if extension is not None:
                if (not extension.startswith(".") or len(extension) < 2
                        or "/" in extension or "\\" in extension):
                    raise ValueError("invalid extension")
                # Validate even if the filename already has an extension.
                _tree_path("x" + extension)
                if "." not in filename:
                    leaf = _tree_path(filename + extension)
            if directories is None:
                paths = [self._current_directory]
            else:
                paths = []
                for part in directories.split(";"):
                    # Accept one ordinary trailing separator, not an empty
                    # component or doubled separator.
                    if part.endswith(("/", "\\")):
                        part = part[:-1]
                        if part.endswith(("/", "\\")):
                            raise ValueError("doubled separator")
                    paths.append(self._resolve_tree_path(part))
            # Validate the entire list before accepting a match.
            for parent in paths:
                canonical = parent + "\\" + leaf if parent else leaf
                if len(canonical.split("\\")) > MAX_TREE_DEPTH:
                    raise ValueError("search path is too deep")
        except ValueError:
            return None, None, ERROR_INVALID_PARAMETER
        for parent in paths:
            canonical = parent + "\\" + leaf if parent else leaf
            if canonical in self._contents:
                try:
                    data, offset = self.full_path(TREE_ROOT + "\\" + canonical)
                except ValueError:
                    return None, None, ERROR_INVALID_PARAMETER
                return data, offset, 0
        return None, None, (ERROR_FILE_NOT_FOUND if any(p in self._directories for p in paths)
                            else ERROR_PATH_NOT_FOUND)

    def final_path(self, handle: int, flags: int = VOLUME_NAME_DOS) -> tuple[bytes | None, int]:
        """Resolve the immutable canonical identity held by a live file/directory."""
        if not self._tree or flags not in (VOLUME_NAME_DOS, VOLUME_NAME_NONE):
            return None, ERROR_INVALID_PARAMETER
        entry = self._handles.get(handle)
        if entry is None:
            return None, ERROR_INVALID_HANDLE
        absolute = TREE_ROOT + ("\\" + entry.canonical_name if entry.canonical_name else "")
        # Only the normalized synthetic DOS path and its driveless form
        # are available. There is no host volume, GUID or NT device name.
        path = (EXTENDED_DOS_PREFIX + absolute if flags == VOLUME_NAME_DOS else absolute[2:])
        return path.encode("utf-16-le") + bytes(2), 0

    def change_directory(self, name: str, *, publish=None) -> int:
        """Select an existing virtual directory; publish before committing."""
        if not self._tree:
            return ERROR_INVALID_PARAMETER
        try:
            canonical = self._resolve_tree_path(name)
        except ValueError:
            return ERROR_INVALID_PARAMETER
        if canonical not in self._directories:
            return ERROR_DIRECTORY if canonical in self._contents else ERROR_PATH_NOT_FOUND
        absolute = TREE_ROOT + ("\\" + canonical if canonical else "")
        data = absolute.encode("utf-16-le") + bytes(2)
        if len(data) > 2 * CURRENT_DIRECTORY_UNITS:
            return ERROR_INVALID_PARAMETER
        if publish is not None and not publish(data):
            return ERROR_INVALID_PARAMETER
        self._current_directory = canonical
        return 0

    @staticmethod
    def _valid_share(share: int) -> bool:
        return type(share) is int and 0 <= share <= FILE_SHARE_MASK

    def _read_share_compatible(self, canonical: str, read_data: bool, share: int) -> bool:
        """Check the only share-consuming right in the immutable subset."""
        # Metadata-only opens neither consume a data-read share nor
        # restrict it. A duplicate handle is another reference to the
        # same open object, so scanning live references also preserves
        # an exclusive open until its last alias closes.
        if not read_data:
            return True
        return all((share & FILE_SHARE_READ) and (entry.share & FILE_SHARE_READ)
                   for entry in self._handles.values()
                   if entry.canonical_name == canonical and (entry.readable or entry.listable))

    def open(self, name: str, *, readable: bool = True,
             read_attributes: bool | None = None, share: int = FILE_SHARE_MASK) -> int:
        """Open an immutable file; ordinary direct callers share by default."""
        return self.open_checked(name, readable=readable, read_attributes=read_attributes, share=share)[0]

    def open_checked(self, name: str, *, readable: bool = True,
                     read_attributes: bool | None = None, share: int = FILE_SHARE_MASK) -> tuple[int, int]:
        # Existing callers keep the historical combined permission: a
        # readable open can query times; a zero-rights open cannot.
        if read_attributes is None:
            read_attributes = readable
        if (not isinstance(name, str) or type(readable) is not bool
                or type(read_attributes) is not bool or not self._valid_share(share)):
            return INVALID_HANDLE, ERROR_INVALID_PARAMETER
        try:
            canonical = self._canonical(name)
        except ValueError:
            return INVALID_HANDLE, ERROR_INVALID_PARAMETER
        data = self._contents.get(canonical)
        if data is None:
            if canonical in self._directories:
                return INVALID_HANDLE, ERROR_DIRECTORY
            parent = canonical.rpartition("\\")[0]
            error = ERROR_PATH_NOT_FOUND if self._tree and parent not in self._directories else ERROR_FILE_NOT_FOUND
            return INVALID_HANDLE, error
        return self._open_file_identity(canonical, data, readable, read_attributes, share)

    def _open_file_identity(self, canonical, data, readable, read_attributes, share):
        # Both path opens and handle-based reopens use the same immutable
        # identity, sharing rules, quota and non-recycling allocator.
        if not self._read_share_compatible(canonical, readable, share):
            return INVALID_HANDLE, ERROR_SHARING_VIOLATION
        # Preserve the ordinary file-open failure convention.
        if len(self._handles) >= MAX_FILE_HANDLES:
            return INVALID_HANDLE, ERROR_NOT_ENOUGH_MEMORY
        handle = self._allocate_handle()
        if handle == INVALID_HANDLE:
            return handle, ERROR_NOT_ENOUGH_MEMORY
        self._handles[handle] = _FileHandle(
            data, readable, self._file_indexes[canonical], canonical,
            read_attributes=read_attributes, share=share)
        return handle, 0

    def reopen_file(self, handle: int, *, readable: bool, read_attributes: bool,
                    share: int) -> tuple[int, int]:
        """Fresh independent position at a live regular file's identity.

        This deliberately restricted model allows only a subset of the
        original data/attribute rights, not general Windows access checks.
        It never resolves a path again or grants rights to a host file.
        """
        if (type(readable) is not bool or type(read_attributes) is not bool
                or not self._valid_share(share)):
            return INVALID_HANDLE, ERROR_INVALID_PARAMETER
        entry = self._handles.get(handle) if type(handle) is int else None
        if entry is None:
            return INVALID_HANDLE, ERROR_INVALID_HANDLE
        if entry.directory:
            return INVALID_HANDLE, ERROR_INVALID_PARAMETER
        if ((readable and not entry.readable)
                or (read_attributes and not entry.read_attributes)):
            return INVALID_HANDLE, ERROR_ACCESS_DENIED
        return self._open_file_identity(entry.canonical_name, entry.data,
                                        readable, read_attributes, share)

    def open_by_id(self, hint: int, index: int, *, readable: bool,
                   read_attributes: bool, share: int, directory: bool) -> tuple[int, int]:
        """Fresh open of one supplied immutable identity, never a host path."""
        if (type(index) is not int or not 0 < index < 1 << 128
                or type(readable) is not bool or type(read_attributes) is not bool
                or type(directory) is not bool or not self._valid_share(share)):
            return INVALID_HANDLE, ERROR_INVALID_PARAMETER
        if type(hint) is not int or hint not in self._handles:
            return INVALID_HANDLE, ERROR_INVALID_HANDLE
        identity = self._identities.get(index)
        if identity is None:
            return INVALID_HANDLE, ERROR_FILE_NOT_FOUND
        canonical, is_directory = identity
        if is_directory != directory:
            return INVALID_HANDLE, ERROR_ACCESS_DENIED if is_directory else ERROR_INVALID_PARAMETER
        if is_directory:
            return self._open_directory_identity(canonical, read_attributes, readable, share)
        return self._open_file_identity(canonical, self._contents[canonical],
                                        readable, read_attributes, share)

    def open_directory(self, name: str, *, read_attributes: bool = False,
                       list_directory: bool = False, share: int = FILE_SHARE_MASK) -> tuple[int, int]:
        """Open an existing virtual directory, never a data stream."""
        if (not self._tree or type(read_attributes) is not bool
                or type(list_directory) is not bool or not self._valid_share(share)):
            return INVALID_HANDLE, ERROR_INVALID_PARAMETER
        try:
            canonical = self._resolve_tree_path(name)
        except ValueError:
            return INVALID_HANDLE, ERROR_INVALID_PARAMETER
        if canonical not in self._directories:
            if canonical in self._contents:
                return INVALID_HANDLE, ERROR_DIRECTORY
            parent = canonical.rpartition("\\")[0]
            error = ERROR_FILE_NOT_FOUND if parent in self._directories else ERROR_PATH_NOT_FOUND
            return INVALID_HANDLE, error
        return self._open_directory_identity(canonical, read_attributes, list_directory, share)

    def _open_directory_identity(self, canonical, read_attributes, list_directory, share):
        if not self._read_share_compatible(canonical, list_directory, share):
            return INVALID_HANDLE, ERROR_SHARING_VIOLATION
        if (len(self._handles) >= MAX_FILE_HANDLES
                or sum(entry.directory for entry in self._handles.values()) >= MAX_DIRECTORY_HANDLES):
            return INVALID_HANDLE, ERROR_TOO_MANY_OPEN_FILES
        handle = self._allocate_handle()
        if handle == INVALID_HANDLE:
            return handle, ERROR_NOT_ENOUGH_MEMORY
        self._handles[handle] = _FileHandle(
            b"", False, self._directory_indexes[canonical], canonical,
            directory=True, listable=list_directory, read_attributes=read_attributes, share=share)
        return handle, 0

    def _tree_children(self, parent):
        entries = []
        for name in self._directories:
            directory, _, leaf = name.rpartition("\\")
            if name and directory == parent:
                entries.append((leaf, 0, FILE_ATTRIBUTE_DIRECTORY))
        for name, data in self._contents.items():
            directory, _, leaf = name.rpartition("\\")
            if directory == parent:
                entries.append((leaf, len(data), FILE_ATTRIBUTE_READONLY))
        return sorted(entries)

    def directory_information(self, handle, capacity, *, restart=False, extended=False,
                              both=False, publish):
        """Publish complete directory records from one per-open-object cursor."""
        entry = self._handles.get(handle)
        if entry is None:
            return ERROR_INVALID_HANDLE
        if not entry.directory:
            return ERROR_INVALID_PARAMETER
        if not entry.listable:
            return ERROR_ACCESS_DENIED
        entries = self._tree_children(entry.canonical_name)
        cursor = 0 if restart else entry.directory_cursor
        if cursor >= len(entries):
            return ERROR_NO_MORE_FILES
        # A following record starts on an eight-byte boundary. The last
        # record ends at the last name byte; no terminator or suffix write.
        records = bytearray()
        previous = None
        next_cursor = cursor
        for leaf, size, attributes in entries[cursor:]:
            name = leaf.encode("utf-16-le")
            record = FILE_FULL_DIRECTORY_HEADER.pack(
                0, 0, *([FILETIME_EPOCH]*4), size, size, attributes, len(name), 0)
            if extended or both:
                # The identity is the same 128-bit value as FileIdInfo on
                # a handle for this child, not the enumeration ordinal.
                child = "\\".join(part for part in (entry.canonical_name, leaf) if part)
                indexes = self._directory_indexes if attributes == FILE_ATTRIBUTE_DIRECTORY else self._file_indexes
                index = indexes[child]
                if both:
                    record += FILE_ID_BOTH_DIRECTORY_TAIL.pack(index)
                else:
                    record += bytes(4) + index.to_bytes(16, "little")
            record += name
            start = (len(records)+7) & ~7
            if start + len(record) > capacity:
                break
            if previous is not None:
                struct.pack_into("<I", records, previous, start-previous)
            records.extend(bytes(start-len(records)))
            records.extend(record)
            previous = start
            next_cursor += 1
        if not records:
            return ERROR_INSUFFICIENT_BUFFER
        # A bad output or failed restart must not consume any name or
        # change the existing cursor. Publish before committing it.
        publish(bytes(records))
        entry.directory_cursor = next_cursor
        return 0

    def find_first(self, pattern: str) -> tuple[int, bytes | None]:
        """Start a bounded search of the mapped namespace."""
        handle, record, _ = self.find_first_checked(pattern)
        return handle, record

    def find_first_checked(self, pattern: str, *, wide=True,
                           directories_only=False) -> tuple[int, bytes | None, int]:
        if self._tree:
            try:
                full = self._resolve_tree_path(pattern, search=True)
            except ValueError:
                return INVALID_HANDLE, None, ERROR_INVALID_PARAMETER
            parent, _, pattern = full.rpartition("\\")
            if parent not in self._directories:
                return INVALID_HANDLE, None, ERROR_PATH_NOT_FOUND
            entries = self._tree_children(parent)
        else:
            pattern = normalize_name(pattern)
            entries = [(name, len(data), FILE_ATTRIBUTE_READONLY)
                       for name, data in self._contents.items()]
        if not pattern:
            return INVALID_HANDLE, None, ERROR_INVALID_PARAMETER
        if self._search_count() >= MAX_SEARCHES:
            return INVALID_HANDLE, None, ERROR_TOO_MANY_OPEN_FILES
        try:
            if len(pattern.encode("utf-16-le")) >= 2 * FIND_NAME_UNITS:
                return INVALID_HANDLE, None, ERROR_INVALID_PARAMETER
        except UnicodeEncodeError:
            return INVALID_HANDLE, None, ERROR_INVALID_PARAMETER
        # Keep brackets literal, and match only bounded canonical leaf names.
        matches = deque()
        for name, size, attributes in sorted(entries):
            if directories_only and not attributes & FILE_ATTRIBUTE_DIRECTORY:
                continue
            if not name or "\0" in name:
                continue
            try:
                encoded = name.encode("utf-16-le")
            except UnicodeEncodeError:
                continue
            if (len(encoded) >= 2 * FIND_NAME_UNITS
                    or not _matches_find_pattern(name, pattern)):
                continue
            # 44-byte fixed header, WCHAR[260] name, WCHAR[14] alternate
            # name. Synthetic fixed timestamps, no reserved values or short names.
            record = _attribute_record(size, attributes) + struct.pack("<8x520s28x", encoded)
            matches.append(record)
        if not matches:
            return INVALID_HANDLE, None, ERROR_FILE_NOT_FOUND
        # A conversion failure cannot allocate a search or consume its
        # first result. Remaining records stay in the shared Unicode format.
        first = matches[0]
        if not wide:
            try:
                first = _narrow_find_record(first)
            except UnicodeEncodeError:
                return INVALID_HANDLE, None, ERROR_NO_UNICODE_TRANSLATION
        handle = self._allocate_handle()
        if handle == INVALID_HANDLE:
            return handle, None, ERROR_NOT_ENOUGH_MEMORY
        matches.popleft()
        self._searches[handle] = matches
        return handle, first, 0

    def find_next(self, handle: int) -> bytes | None:
        record, _ = self.find_next_checked(handle)
        return record

    def find_next_checked(self, handle: int, *, wide=True) -> tuple[bytes | None, int]:
        matches = self._searches.get(handle)
        if matches is None:
            return None, ERROR_INVALID_HANDLE
        if not matches:
            return None, ERROR_NO_MORE_FILES
        record = matches[0]
        if not wide:
            try:
                record = _narrow_find_record(record)
            except UnicodeEncodeError:
                return None, ERROR_NO_UNICODE_TRANSLATION
        matches.popleft()
        return record, 0

    def find_first_stream(self, name: str) -> tuple[int, bytes | None, int]:
        """Enumerate the one immutable unnamed stream of an ordinary file."""
        if not isinstance(name, str) or not name or "\0" in name:
            return INVALID_HANDLE, None, ERROR_INVALID_PARAMETER
        # The flat namespace still collapses paths to their base name,
        # but stream selectors/wildcards are not file identities here.
        if not self._tree:
            leaf = normalize_name(name)
            if not leaf or any(ch in leaf for ch in ":*?"):
                return INVALID_HANDLE, None, ERROR_INVALID_PARAMETER
        info, error = self.named_information(name)
        if error:
            return INVALID_HANDLE, None, error
        attributes, size = info
        if attributes == FILE_ATTRIBUTE_DIRECTORY:
            return INVALID_HANDLE, None, ERROR_HANDLE_EOF
        if self._search_count() >= MAX_SEARCHES:
            return INVALID_HANDLE, None, ERROR_TOO_MANY_OPEN_FILES
        handle = self._allocate_handle()
        if handle == INVALID_HANDLE:
            return handle, None, ERROR_NOT_ENOUGH_MEMORY
        # The first result consumes the only stream, but the typed
        # search reference remains live until FindClose.
        self._stream_searches.add(handle)
        return handle, FIND_STREAM_LAYOUT.pack(size, UNNAMED_STREAM_NAME), 0

    def find_next_stream(self, handle: int) -> int:
        """A live stream search is exhausted; all other handles are invalid."""
        return (ERROR_HANDLE_EOF if type(handle) is int and handle in self._stream_searches
                else ERROR_INVALID_HANDLE)

    def find_first_volume(self) -> tuple[int, int]:
        """Consume the only synthetic volume and retain a typed search handle."""
        if not self._tree:
            return INVALID_HANDLE, ERROR_INVALID_PARAMETER
        if self._search_count() >= MAX_SEARCHES:
            return INVALID_HANDLE, ERROR_TOO_MANY_OPEN_FILES
        handle = self._allocate_handle()
        if handle == INVALID_HANDLE:
            return handle, ERROR_NOT_ENOUGH_MEMORY
        self._volume_searches.add(handle)
        return handle, 0

    def find_next_volume(self, handle: int) -> int:
        """The one admitted volume has already been returned by FindFirst."""
        return (ERROR_NO_MORE_FILES if type(handle) is int and handle in self._volume_searches
                else ERROR_INVALID_HANDLE)

    def find_volume_close(self, handle: int) -> int:
        if type(handle) is not int or handle not in self._volume_searches:
            return 0
        self._volume_searches.remove(handle)
        return 1

    def find_close(self, handle: int) -> int:
        if type(handle) is not int:
            return 0
        if handle in self._stream_searches:
            self._stream_searches.remove(handle)
            return 1
        return int(self._searches.pop(handle, None) is not None)

    def handle_error(self, handle: int, *, require_readable: bool = False,
                     require_attributes: bool = False) -> int:
        entry = self._handles.get(handle)
        if entry is None:
            return ERROR_INVALID_HANDLE
        if ((require_readable and (not entry.readable or entry.directory))
                or (require_attributes and not entry.read_attributes)):
            return ERROR_ACCESS_DENIED
        return 0

    def _range_conflict(self, entry, start, end):
        # Shared locks allow all readers. Only another object's exclusive
        # range can block an actual nonempty read.
        return start < end and any(
            owner.file_index == entry.file_index and owner is not entry
            and exclusive and start < stop and first < end
            for owner, first, stop, exclusive in self._range_locks)

    def range_lock(self, handle: int, start: int, length: int, *,
                   unlock=False, exclusive=True) -> int:
        """Immediate shared/exclusive acquisition or exact private unlock."""
        error = self.handle_error(handle, require_readable=True)
        if error:
            return error
        if (type(start) is not int or type(length) is not int
                or not 0 <= start <= MAX_FILE_POSITION
                or not 0 < length <= MAX_FILE_POSITION + 1 - start
                or type(exclusive) is not bool):
            return ERROR_INVALID_PARAMETER
        entry = self._handles[handle]
        end = start + length
        if unlock:
            # An identical owner-exclusive lock (if present) precedes
            # any shared overlay; release it first, then one shared lock
            # per call. Adjacent/partially overlapping records stay distinct.
            matches = [(not mode, i) for i, (owner, first, stop, mode)
                       in enumerate(self._range_locks)
                       if owner is entry and (first, stop) == (start, end)]
            if not matches:
                return ERROR_NOT_LOCKED
            del self._range_locks[min(matches)[1]]
            return 0
        if any(owner.file_index == entry.file_index
               and start < stop and first < end
               and (exclusive or (mode and owner is not entry))
               for owner, first, stop, mode in self._range_locks):
            return ERROR_LOCK_VIOLATION
        if len(self._range_locks) >= MAX_RANGE_LOCKS:
            return ERROR_NOT_ENOUGH_MEMORY
        self._range_locks.append((entry, start, end, exclusive))
        return 0

    def read(self, handle: int, size: int, *, advance: bool = True,
             position: int | None = None) -> bytes | None:
        return self.read_checked(handle, size, advance=advance, position=position)[0]

    def read_checked(self, handle: int, size: int, *, advance: bool = True,
                     position: int | None = None) -> tuple[bytes | None, int]:
        """Read at the shared cursor or an explicit bounded byte position."""
        error = self.handle_error(handle, require_readable=True)
        if error:
            return None, error
        entry = self._handles[handle]
        start = entry.position if position is None else position
        if (type(start) is not int or not 0 <= start <= MAX_FILE_POSITION
                or type(size) is not int or size < 0):
            return None, ERROR_INVALID_PARAMETER
        # Only the actual immutable byte span participates; EOF/empty
        # transfers have no bytes to conflict with. Do not copy on failure.
        end = min(start + size, len(entry.data))
        if self._range_conflict(entry, start, end):
            return None, ERROR_LOCK_VIOLATION
        chunk = entry.data[start:end]
        if advance:
            entry.position = start + len(chunk)
        return chunk, 0

    def seek(self, handle: int, offset: int, method: int = 0,
             *, allow_past_end: bool = False,
             max_position: int = MAX_FILE_POSITION) -> int | None:
        position, _ = self.seek_checked(handle, offset, method,
                                        allow_past_end=allow_past_end,
                                        max_position=max_position)
        return position

    def seek_checked(self, handle: int, offset: int, method: int = 0,
                     *, allow_past_end: bool = False,
                     max_position: int = MAX_FILE_POSITION) -> tuple[int | None, int]:
        error = self.handle_error(handle, require_readable=True)
        if error:
            return None, error
        entry = self._handles[handle]
        base = {0: 0, 1: entry.position, 2: len(entry.data)}.get(method)
        if base is None:
            return None, ERROR_INVALID_PARAMETER
        new_position = base + offset
        limit = min(max_position,
                    MAX_FILE_POSITION if allow_past_end else len(entry.data))
        if new_position < 0:
            return None, ERROR_NEGATIVE_SEEK
        if new_position > limit:
            return None, ERROR_INVALID_PARAMETER
        entry.position = new_position
        return new_position, 0

    def size(self, handle: int) -> int | None:
        size, _ = self.size_checked(handle)
        return size

    def size_checked(self, handle: int) -> tuple[int | None, int]:
        entry = self._handles.get(handle)
        if entry is None:
            return None, ERROR_INVALID_HANDLE
        if entry.directory:
            return None, ERROR_ACCESS_DENIED
        return len(entry.data), 0

    def information(self, handle: int, info_class: int | None = None) -> tuple[bytes | None, int]:
        """Return a synthetic handle metadata record, including metadata-only opens."""
        entry = self._handles.get(handle)
        if entry is None:
            return None, ERROR_INVALID_HANDLE
        size, index = len(entry.data), entry.file_index
        attr = FILE_ATTRIBUTE_DIRECTORY if entry.directory else FILE_ATTRIBUTE_READONLY
        if info_class is None:
            attributes = _attribute_record(size, attr)
            return (attributes[:28] + struct.pack("<I", VIRTUAL_VOLUME_SERIAL)
                    + attributes[28:] + struct.pack("<III", 1, index >> 32,
                                                    index & 0xFFFFFFFF)), 0
        if info_class == FILE_BASIC_INFO:
            return struct.pack("<QQQQI4x", *([FILETIME_EPOCH] * 4),
                               attr), 0
        if info_class == FILE_STANDARD_INFO:
            # No disk clusters, sparse extents or pending deletes.
            # A directory has no byte stream; its synthetic extent is zero.
            return struct.pack("<QQIBB2x", size, size, 1, 0, int(entry.directory)), 0
        if info_class == FILE_STREAM_INFO:
            # One unnamed data stream, no alternate names or disk allocation.
            # Directories are metadata objects and have no data stream at all.
            if entry.directory:
                return None, ERROR_NO_MORE_FILES
            name = UNNAMED_STREAM_NAME
            return struct.pack("<IIQQ", 0, len(name), size, size) + name, 0
        if info_class == FILE_COMPRESSION_INFO:
            # COMPRESSION_FORMAT_NONE, no compression units or disk clusters.
            return struct.pack("<Q8x", size), 0
        if info_class == FILE_ATTRIBUTE_TAG_INFO:
            return struct.pack("<II", attr, 0), 0
        if info_class in (FILE_NAME_INFO, FILE_NORMALIZED_NAME_INFO):
            # Flat lookup intentionally collapses parent names and has no
            # canonical volume-relative namespace to report. Both classes
            # share the already-normalized, casefolded synthetic name.
            path, error = self.final_path(handle, VOLUME_NAME_NONE)
            if error:
                return None, error
            name = path[:-2]
            return struct.pack("<I", len(name)) + name, 0
        if info_class == FILE_CASE_SENSITIVE_INFO:
            # The explicit tree has one case-insensitive lookup policy.
            # Only directory handles with read-attributes access can query it.
            if not entry.directory:
                return None, ERROR_INVALID_PARAMETER
            if not entry.read_attributes:
                return None, ERROR_ACCESS_DENIED
            return bytes(4), 0
        if info_class == FILE_STORAGE_INFO:
            # One descriptive, aligned virtual geometry. It does not
            # allocate clusters, authorize writes or inspect a host disk.
            return struct.pack("<7I", *([VIRTUAL_SECTOR_BYTES] * 4),
                               STORAGE_INFO_FLAGS_ALIGNED_DEVICE |
                               STORAGE_INFO_FLAGS_PARTITION_ALIGNED_ON_DEVICE,
                               0, 0), 0
        if info_class == FILE_ALIGNMENT_INFO:
            # The existing synchronous virtual byte reads accept unaligned buffers.
            return struct.pack("<I", FILE_BYTE_ALIGNMENT), 0
        if info_class == FILE_ID_INFO:
            return struct.pack("<Q", VIRTUAL_VOLUME_SERIAL) + index.to_bytes(16, "little"), 0
        return None, ERROR_INVALID_PARAMETER

    def named_size(self, name: str) -> int | None:
        """Query a file by name without allocating a handle."""
        info, error = self.named_information(name)
        if error or info[0] == FILE_ATTRIBUTE_DIRECTORY:
            return None
        return info[1]

    def named_information(self, name: str) -> tuple[tuple[int, int] | None, int]:
        """Resolve attributes and extent without allocating a file handle."""
        try:
            name = self._canonical(name)
        except ValueError:
            return None, ERROR_INVALID_PARAMETER
        if name in self._directories:
            return (FILE_ATTRIBUTE_DIRECTORY, 0), 0
        data = self._contents.get(name)
        if data is not None:
            return (FILE_ATTRIBUTE_READONLY, len(data)), 0
        if self._tree and name.rpartition("\\")[0] not in self._directories:
            return None, ERROR_PATH_NOT_FOUND
        return None, ERROR_FILE_NOT_FOUND

    def volume_path(self, name: str) -> tuple[str | None, int]:
        """Resolve the descriptive volume of a bounded lexical tree path.

        Missing files and directories do not change the volume identity.
        No path is opened, and unsupported namespaces remain rejected.
        """
        if not self._tree or not isinstance(name, str):
            return None, ERROR_INVALID_PARAMETER
        if not name:
            return None, 0
        normalized = name.replace("/", "\\")
        root = VIRTUAL_VOLUME_ROOT.casefold()
        extended = normalized.startswith(EXTENDED_DOS_PREFIX)
        if normalized.casefold() not in (root[:-1], root, EXTENDED_DOS_PREFIX + root):
            if normalized.endswith("\\\\"):
                return None, ERROR_INVALID_PARAMETER
            # One trailing separator is allowed even for an absent leaf.
            if normalized.endswith("\\"):
                normalized = normalized[:-1]
            try:
                self.full_path(normalized)
            except ValueError:
                return None, ERROR_INVALID_PARAMETER
        return (EXTENDED_DOS_PREFIX if extended else "") + VIRTUAL_VOLUME_ROOT, 0

    def volume_capacity(self, name: str | None) -> tuple[int, int]:
        """Describe only the immutable byte payload of the explicit tree."""
        if not self._tree:
            return 0, ERROR_INVALID_PARAMETER
        if name is not None:
            if not isinstance(name, str):
                return 0, ERROR_INVALID_PARAMETER
            normalized = name.replace("/", "\\")
            if normalized.endswith("\\\\"):
                return 0, ERROR_INVALID_PARAMETER
            root = VIRTUAL_VOLUME_ROOT.casefold()
            if normalized.casefold() not in (root, EXTENDED_DOS_PREFIX+root):
                # Accept one trailing directory separator without introducing
                # parent traversal, device aliases or another host namespace.
                if normalized.endswith("\\"):
                    normalized = normalized[:-1]
                info, error = self.named_information(normalized)
                if error:
                    return 0, ERROR_PATH_NOT_FOUND if error == ERROR_FILE_NOT_FOUND else error
                if info[0] != FILE_ATTRIBUTE_DIRECTORY:
                    return 0, ERROR_DIRECTORY
        # Each canonical file contributes its logical length once, including
        # different names with equal content. Handles and mapped views add no
        # capacity. In this fixed read-only model there is no free space.
        return sum(len(data) for data in self._contents.values()), 0

    def create_mapping(self, handle: int, size: int) -> tuple[int, int]:
        """Retain immutable file bytes independently of the source handle."""
        error = self.handle_error(handle, require_readable=True)
        if error:
            return 0, error
        data = self._handles[handle].data
        if not data:
            return 0, ERROR_FILE_INVALID
        if type(size) is not int or not 0 <= size <= len(data):
            return 0, ERROR_INVALID_PARAMETER
        if len(self._mappings) >= MAX_MAPPINGS:
            return 0, ERROR_NOT_ENOUGH_MEMORY
        mapping = self._allocate_handle()
        if mapping == INVALID_HANDLE:
            return 0, ERROR_NOT_ENOUGH_MEMORY
        self._mappings[mapping] = (data, size or len(data))
        return mapping, 0

    def map_view(self, memory, handle: int, offset: int, size: int,
                 *, access: int = FILE_MAP_READ, requested_base: int = 0) -> tuple[int, int]:
        """Copy an exact slice into a bounded read-only or private writable view.

        File contents and the mapping object remain immutable. FILE_MAP_COPY
        is modeled by an eager private copy of the complete selected span,
        not native page-fault-driven copy-on-write or writable file backing.
        """
        if type(access) is not int or access not in (FILE_MAP_READ, FILE_MAP_COPY):
            return 0, ERROR_ACCESS_DENIED
        entry = self._mappings.get(handle)
        if entry is None:
            return 0, ERROR_INVALID_HANDLE
        data, extent = entry
        if (type(offset) is not int or type(size) is not int
                or not 0 <= offset < extent or not 0 <= size <= extent - offset):
            return 0, ERROR_INVALID_PARAMETER
        if type(requested_base) is not int or not 0 <= requested_base < 1 << 64:
            return 0, ERROR_INVALID_PARAMETER
        if offset % VIEW_GRANULARITY or requested_base % VIEW_GRANULARITY:
            return 0, ERROR_MAPPED_ALIGNMENT
        size = size or extent - offset
        if len(self._views) >= MAX_VIEWS:
            return 0, ERROR_NOT_ENOUGH_MEMORY
        # The table belongs to a single guest memory while views are live.
        if any(view[0] is not memory for view in self._views.values()):
            return 0, ERROR_INVALID_PARAMETER
        end = VIEW_BASE + VIEW_SIZE
        # Also retain the address of an owned view whose mapping was
        # externally removed: its numeric record must not be overwritten.
        owned = [(start, start + view[1]) for start, view in self._views.items()]
        ranges = (*memory.mapped_ranges(), *owned)
        if requested_base:
            # Explicit placement is exact and remains confined to the same
            # synthetic arena. Never replace or silently relocate a view.
            candidate = requested_base
            if (not VIEW_BASE <= candidate <= end - size
                    or any(start < candidate + size and candidate < stop
                           for start, stop in ranges)):
                return 0, ERROR_INVALID_ADDRESS
        else:
            candidate = VIEW_BASE
            for start, stop in sorted(ranges):
                if stop <= candidate:
                    continue
                if start >= end or candidate + size <= start:
                    break
                candidate = (stop + VIEW_GRANULARITY - 1) & -VIEW_GRANULARITY
                if candidate >= end:
                    return 0, ERROR_NOT_ENOUGH_MEMORY
            if candidate + size > end:
                return 0, ERROR_NOT_ENOUGH_MEMORY
        try:
            token = memory.map(candidate, size, "rw" if access == FILE_MAP_COPY else "r",
                               data[offset:offset+size])
        except MemoryError:
            return 0, ERROR_NOT_ENOUGH_MEMORY
        except ValueError:
            return 0, ERROR_INVALID_PARAMETER
        self._views[candidate] = (memory, size, token, access)
        return candidate, 0

    def query_view(self, memory, address: int) -> tuple[int, int, str] | None:
        """Describe only a live owned view and its original access mode."""
        if type(address) is not int or not VIEW_BASE <= address < VIEW_BASE + VIEW_SIZE:
            return None
        for base, (owner, size, token, access) in self._views.items():
            if base <= address < base + size:
                if owner is not memory or not memory.owns_mapping(base, size, token):
                    return None
                return base, size, "rw" if access == FILE_MAP_COPY else "r"
        return None

    def unmap_view(self, memory, address: int) -> bool:
        view = self._views.get(address)
        if view is None or view[0] is not memory:
            return False
        _, size, token, _ = view
        try:
            memory.unmap(address, size, token=token)
        except ValueError:
            return False
        del self._views[address]
        return True

    def duplicate(self, handle: int) -> tuple[int, int]:
        """Retain the same file/directory or mapping object under a new handle."""
        if type(handle) is not int:
            return 0, ERROR_INVALID_HANDLE
        entry = self._handles.get(handle)
        if entry is not None:
            if (len(self._handles) >= MAX_FILE_HANDLES
                    or (entry.directory and
                        sum(obj.directory for obj in self._handles.values()) >= MAX_DIRECTORY_HANDLES)):
                return 0, ERROR_TOO_MANY_OPEN_FILES
            alias = self._allocate_handle()
            if alias == INVALID_HANDLE:
                return 0, ERROR_NOT_ENOUGH_MEMORY
            # This is the same open object, not another CreateFile call:
            # reads, seeks and directory continuation are shared. Closing
            # one numeric handle removes only that reference.
            self._handles[alias] = entry
            return alias, 0
        mapping = self._mappings.get(handle)
        if mapping is None:
            # Search handles and view addresses are not file/mapping objects.
            return 0, ERROR_INVALID_HANDLE
        if len(self._mappings) >= MAX_MAPPINGS:
            return 0, ERROR_NOT_ENOUGH_MEMORY
        alias = self._allocate_handle()
        if alias == INVALID_HANDLE:
            return 0, ERROR_NOT_ENOUGH_MEMORY
        self._mappings[alias] = mapping
        return alias, 0

    def close(self, handle: int) -> int:
        entry = self._handles.pop(handle, None)
        if entry is not None:
            if (self._range_locks
                    and not any(other is entry for other in self._handles.values())):
                self._range_locks = [lock for lock in self._range_locks if lock[0] is not entry]
            return 1
        return int(self._mappings.pop(handle, None) is not None)


def _read_utf16(memory, address: int, limit: int = MAX_PATH_CODE_UNITS) -> str | None:
    """Read a NUL-terminated UTF-16LE string from guest memory."""
    raw = bytearray()
    for offset in range(0, limit * 2, 2):
        try:
            chunk = memory.read(address + offset, 2)
        except MemoryFault:
            return None
        if chunk == b"\0\0":
            break
        raw += chunk
    else:
        return None
    try:
        return raw.decode("utf-16-le")
    except UnicodeDecodeError:
        return None


def _read_ascii_path(memory, address: int) -> str | None:
    """Bounded ASCII-only subset of the Win32 narrow path ABI."""
    if type(address) is not int or address <= 0:
        return None
    raw = bytearray()
    for offset in range(MAX_ANSI_PATH_BYTES):
        try:
            byte = memory.read(address + offset, 1)[0]
        except MemoryFault:
            return None
        if not byte:
            return raw.decode("ascii")
        if byte > 127:
            return None
        raw.append(byte)
    return None


def file_services(table: VirtualFiles, memory, *, set_last_error=None,
                  current_directory_record=None):
    """Return virtual file services, with optional per-thread error reporting."""
    def fail(code, result=0):
        if set_last_error is not None:
            set_last_error(code)
        return result
    def create_file(name_pointer, access, share, security, disposition, flags, template, *, wide=True):
        # Only synchronous, existing-file read access and explicitly
        # requested virtual-directory metadata/listing are modelled.
        # DWORD arguments live in the low half of their ABI slots.
        access &= 0xFFFFFFFF
        share &= 0xFFFFFFFF
        disposition &= 0xFFFFFFFF
        flags &= 0xFFFFFFFF
        backup = bool(flags & FILE_FLAG_BACKUP_SEMANTICS)
        base_flags = flags & ~FILE_FLAG_BACKUP_SEMANTICS
        # GENERIC_READ includes both modeled read rights. The same
        # FILE_READ_DATA bit means FILE_LIST_DIRECTORY for directories.
        # All other rights stay outside the bounded read-only subset.
        valid_access = not access & ~(GENERIC_READ | FILE_READ_DATA | FILE_READ_ATTRIBUTES)
        read_data = bool(access & (GENERIC_READ | FILE_READ_DATA))
        read_attributes = bool(access & (GENERIC_READ | FILE_READ_ATTRIBUTES))
        if (not name_pointer or not valid_access
                or share & ~FILE_SHARE_MASK or security or template
                or disposition != OPEN_EXISTING
                or (backup and not table._tree)
                or base_flags not in (0, FILE_ATTRIBUTE_NORMAL, FILE_ATTRIBUTE_READONLY)):
            return fail(ERROR_INVALID_PARAMETER, INVALID_HANDLE)
        name = (_read_utf16 if wide else _read_ascii_path)(memory, name_pointer)
        if name is None:
            return fail(ERROR_INVALID_PARAMETER, INVALID_HANDLE)
        info, error = table.named_information(name)
        if error:
            return fail(error, INVALID_HANDLE)
        if info[0] == FILE_ATTRIBUTE_DIRECTORY:
            if not backup:
                return fail(ERROR_ACCESS_DENIED, INVALID_HANDLE)
            handle, error = table.open_directory(
                name, read_attributes=read_attributes, list_directory=read_data, share=share)
            return fail(error, INVALID_HANDLE) if error else handle
        # The flag is scoped to directories in the explicit tree.
        if backup:
            return fail(ERROR_INVALID_PARAMETER, INVALID_HANDLE)
        handle, error = table.open_checked(
            name, readable=read_data, read_attributes=read_attributes, share=share)
        return fail(error, INVALID_HANDLE) if error else handle

    def create_file2(name_pointer=0, access=0, share=0, disposition=0, params=0, *_rest):
        # Modern opening ABI for the same immutable manifest. Snapshot and
        # validate the optional x64 parameter record before allocating a
        # reference, and never admit a new access right or namespace.
        if (type(name_pointer) is not int or not 0 < name_pointer < 1 << 64
                or any(type(value) is not int or not 0 <= value < 1 << 64
                       for value in (access, share, disposition, params))):
            return fail(ERROR_INVALID_PARAMETER, INVALID_HANDLE)
        flags = attributes = 0
        if params:
            try:
                size, attributes, flags, qos, security, template = CREATEFILE2_LAYOUT.unpack(
                    memory.read(params, CREATEFILE2_LAYOUT.size))
            except MemoryFault:
                return fail(ERROR_INVALID_PARAMETER, INVALID_HANDLE)
            if (size != CREATEFILE2_LAYOUT.size or qos or security or template
                    or attributes not in (0, FILE_ATTRIBUTE_NORMAL, FILE_ATTRIBUTE_READONLY)
                    or flags not in (0, FILE_FLAG_BACKUP_SEMANTICS)):
                return fail(ERROR_INVALID_PARAMETER, INVALID_HANDLE)
        return create_file(name_pointer, access, share, 0, disposition, attributes | flags, 0)

    def reopen_file(handle, access, share, flags):
        # Only zero flags and the existing synthetic read-only rights
        # are modeled. No backup/privilege, write or other open flags.
        access &= 0xFFFFFFFF
        share &= 0xFFFFFFFF
        flags &= 0xFFFFFFFF
        if (access & ~(GENERIC_READ | FILE_READ_DATA | FILE_READ_ATTRIBUTES)
                or share & ~FILE_SHARE_MASK or flags):
            return fail(ERROR_INVALID_PARAMETER, INVALID_HANDLE)
        result, error = table.reopen_file(
            handle, readable=bool(access & (GENERIC_READ | FILE_READ_DATA)),
            read_attributes=bool(access & (GENERIC_READ | FILE_READ_ATTRIBUTES)),
            share=share)
        return fail(error, INVALID_HANDLE) if error else result

    def open_file_by_id(hint, pointer, access, share, security, flags):
        # Only the synthetic manifest's own identities are visible; no
        # object IDs, host-volume handles, write rights or privilege flags.
        access, share, flags = (value & 0xFFFFFFFF for value in (access, share, flags))
        if (type(pointer) is not int or not 0 < pointer < 1 << 64
                or access & ~(GENERIC_READ | FILE_READ_DATA | FILE_READ_ATTRIBUTES)
                or share & ~FILE_SHARE_MASK or security
                or flags not in (0, FILE_FLAG_BACKUP_SEMANTICS)):
            return fail(ERROR_INVALID_PARAMETER, INVALID_HANDLE)
        try:
            raw = memory.read(pointer, 24)
        except MemoryFault:
            return fail(ERROR_INVALID_PARAMETER, INVALID_HANDLE)
        size, kind = struct.unpack_from("<II", raw)
        if size != 24 or kind not in (0, 2):
            return fail(ERROR_INVALID_PARAMETER, INVALID_HANDLE)
        # FileIdType's active union member is eight bytes; the unused
        # upper half is ignored. ExtendedFileIdType uses all 16 bytes.
        index = int.from_bytes(raw[8:16 if kind == 0 else 24], "little")
        handle, error = table.open_by_id(
            hint, index, readable=bool(access & (GENERIC_READ | FILE_READ_DATA)),
            read_attributes=bool(access & (GENERIC_READ | FILE_READ_ATTRIBUTES)),
            share=share, directory=bool(flags))
        return fail(error, INVALID_HANDLE) if error else handle

    def range_lock(handle, low, high, length_low, length_high, *, unlock=False):
        # Four DWORD arguments in five Win64 slots.
        low, high, length_low, length_high = (
            v & 0xFFFFFFFF for v in (low, high, length_low, length_high))
        error = table.range_lock(handle, (high << 32) | low,
                                 (length_high << 32) | length_low, unlock=unlock)
        return fail(error) if error else 1

    def range_lock_ex(handle, flags, reserved, length_low, length_high, overlapped,
                      *, unlock=False):
        flags, reserved, length_low, length_high = (
            v & 0xFFFFFFFF for v in (flags, reserved, length_low, length_high))
        # Only nonblocking synchronous acquisitions are modeled. The
        # OVERLAPPED record supplies a position, not an async completion;
        # no event or pending operation is created.
        if (reserved or not overlapped
                or (not unlock and flags not in (
                    LOCKFILE_FAIL_IMMEDIATELY,
                    LOCKFILE_FAIL_IMMEDIATELY | LOCKFILE_EXCLUSIVE_LOCK))):
            return fail(ERROR_INVALID_PARAMETER)
        try:
            _, _, start, event = struct.unpack("<4Q", memory.read(overlapped, 32))
        except MemoryFault:
            return fail(ERROR_INVALID_PARAMETER)
        if event:
            return fail(ERROR_INVALID_PARAMETER)
        error = table.range_lock(
            handle, start, (length_high << 32) | length_low, unlock=unlock,
            exclusive=bool(flags & LOCKFILE_EXCLUSIVE_LOCK))
        return fail(error) if error else 1

    def range_unlock_ex(handle, reserved, length_low, length_high, overlapped):
        return range_lock_ex(handle, 0, reserved, length_low, length_high,
                             overlapped, unlock=True)

    def read_file(handle, buffer, size, read_pointer, overlapped):
        # The opt-in file table only opens synchronous immutable handles.
        # A nonnull fifth argument supplies an explicit position in a
        # complete Win64 OVERLAPPED record, not a pending I/O operation.
        size &= 0xFFFFFFFF
        if (not overlapped and not read_pointer) or (size and not buffer):
            return fail(ERROR_INVALID_PARAMETER)
        error = table.handle_error(handle, require_readable=True)
        if error:
            return fail(error)
        position = None
        if overlapped:
            try:
                _, _, position, event = struct.unpack("<4Q", memory.read(overlapped, 32))
            except MemoryFault:
                return fail(ERROR_INVALID_PARAMETER)
            if event or position > MAX_FILE_POSITION:
                return fail(ERROR_INVALID_PARAMETER)
        data, error = table.read_checked(handle, size, advance=False, position=position)
        if error:
            return fail(error)
        if position is not None and size and not data:
            # Positive explicit reads at or beyond EOF fail, with no
            # publication (the synthetic checked-error convention).
            return fail(ERROR_HANDLE_EOF)
        records = []
        if data:
            records.append((buffer, data))
        if read_pointer:
            records.append((read_pointer, struct.pack("<I", len(data))))
        if position is not None:
            # Complete synchronously: success, transferred byte count,
            # updated 64-bit offset and unchanged null event.
            records.append((overlapped, struct.pack("<4Q", 0, len(data),
                                                   position + len(data), 0)))
        records.sort()
        if any(a+len(raw) > b for (a, raw), (b, _) in zip(records, records[1:])):
            return fail(ERROR_INVALID_PARAMETER)
        try:
            for pointer, raw in records:
                memory.check_write(pointer, len(raw))
        except MemoryFault:
            return fail(ERROR_INVALID_PARAMETER)
        for pointer, raw in records:
            memory.write(pointer, raw)
        if position is None:
            table.seek(handle, len(data), 1, allow_past_end=True)
        else:
            table.seek(handle, position + len(data), 0, allow_past_end=True)
        # Only a successfully published, synchronous guest completion
        # contributes. Preview, invalid output and explicit EOF do not.
        table.record_completed_read(len(data))
        return 1

    def set_file_pointer(handle=0, offset=0, high_pointer=0, method=0, *_rest):
        # The low LONG and move method occupy the low DWORD of ABI slots.
        low = offset & 0xFFFFFFFF
        method &= 0xFFFFFFFF
        if high_pointer:
            try:
                high = int.from_bytes(memory.read(high_pointer, 4), "little",
                                      signed=True)
                memory.check_write(high_pointer, 4)
            except MemoryFault:
                return fail(ERROR_INVALID_PARAMETER, 0xFFFFFFFF)
            distance = (high << 32) | low
            limit = MAX_FILE_POSITION
        else:
            distance = low if low < (1 << 31) else low - (1 << 32)
            limit = 0xFFFFFFFF
        position, error = table.seek_checked(handle, distance, method, allow_past_end=True,
                                             max_position=limit)
        if error:
            return fail(error, 0xFFFFFFFF)
        if high_pointer:
            memory.write(high_pointer, (position >> 32).to_bytes(4, "little"))
        low_result = position & 0xFFFFFFFF
        if low_result == 0xFFFFFFFF and set_last_error is not None:
            set_last_error(0)  # The same low DWORD is also the failure sentinel.
        return low_result

    def get_file_size(handle=0, high_pointer=0, *_rest):
        size, error = table.size_checked(handle)
        if error:
            return fail(error, 0xFFFFFFFF)
        if high_pointer:
            try:
                memory.write(high_pointer, (size >> 32).to_bytes(4, "little"))
            except MemoryFault:
                return fail(ERROR_INVALID_PARAMETER, 0xFFFFFFFF)
        return size & 0xFFFFFFFF

    def set_file_pointer_ex(handle=0, distance=0, output=0, method=0, *_rest):
        method &= 0xFFFFFFFF
        distance &= (1 << 64) - 1
        # Absolute seeks are unsigned; current/end offsets are signed.
        if method != 0 and distance > MAX_FILE_POSITION:
            distance -= 1 << 64
        if output:
            try:
                memory.check_write(output, 8)
            except MemoryFault:
                return fail(ERROR_INVALID_PARAMETER)
        position, error = table.seek_checked(handle, distance, method, allow_past_end=True)
        if error:
            return fail(error)
        if output:
            memory.write(output, position.to_bytes(8, "little"))
        return 1

    def get_file_size_ex(handle=0, output=0, *_rest):
        size, error = table.size_checked(handle)
        if error:
            return fail(error)
        if not output:
            return fail(ERROR_INVALID_PARAMETER)
        try:
            memory.write(output, size.to_bytes(8, "little"))
        except MemoryFault:
            return fail(ERROR_INVALID_PARAMETER)
        return 1

    def named_information(name_pointer, *, wide):
        if not name_pointer:
            return None, ERROR_INVALID_PARAMETER
        name = (_read_utf16 if wide else _read_ascii_path)(memory, name_pointer)
        if name is None:
            return None, ERROR_INVALID_PARAMETER
        return table.named_information(name)

    def get_file_type(handle=0, *_rest):
        error = table.handle_error(handle)
        return fail(error) if error else FILE_TYPE_DISK

    def get_file_attributes(name_pointer=0, *_rest, wide=True):
        info, error = named_information(name_pointer, wide=wide)
        return fail(error, INVALID_FILE_ATTRIBUTES) if error else info[0]

    def get_file_attributes_ex(name_pointer=0, level=0, output=0, *_rest, wide=True):
        if level & 0xFFFFFFFF or not output:
            return fail(ERROR_INVALID_PARAMETER)
        info, error = named_information(name_pointer, wide=wide)
        if error:
            return fail(error)
        attributes, size = info
        record = _attribute_record(size, attributes)
        try:
            memory.write(output, record)
        except MemoryFault:
            return fail(ERROR_INVALID_PARAMETER)
        return 1

    def get_compressed_file_size(name_pointer=0, high_pointer=0, *_rest, wide=True):
        # Resolve and snapshot the name before writing an overlapping
        # high DWORD. The immutable store has no sparse or compressed extents.
        if type(name_pointer) is not int or not 0 < name_pointer < 1 << 64:
            return fail(ERROR_INVALID_PARAMETER, 0xFFFFFFFF)
        info, error = named_information(name_pointer, wide=wide)
        if error:
            return fail(error, 0xFFFFFFFF)
        attributes, size = info
        if attributes == FILE_ATTRIBUTE_DIRECTORY:
            return fail(ERROR_ACCESS_DENIED, 0xFFFFFFFF)
        if type(high_pointer) is not int or not 0 <= high_pointer < 1 << 64:
            return fail(ERROR_INVALID_PARAMETER, 0xFFFFFFFF)
        if high_pointer:
            try:
                memory.write(high_pointer, (size >> 32).to_bytes(4, "little"))
            except MemoryFault:
                return fail(ERROR_INVALID_PARAMETER, 0xFFFFFFFF)
        # MAX_FILE_BYTES is below the ambiguous INVALID_FILE_SIZE sentinel.
        return size & 0xFFFFFFFF

    def get_file_time(handle=0, creation=0, access=0, modified=0, *_rest):
        error = table.handle_error(handle, require_attributes=True)
        if error:
            return fail(error)
        # Each requested FILETIME is optional. Validate all distinct
        # spans before writing anything, just like the thread time APIs.
        pointers = sorted(p for p in (creation, access, modified) if p)
        if any(a + 8 > b for a, b in zip(pointers, pointers[1:])):
            return fail(ERROR_INVALID_PARAMETER)
        try:
            for pointer in pointers:
                memory.check_write(pointer, 8)
        except MemoryFault:
            return fail(ERROR_INVALID_PARAMETER)
        stamp = FILETIME_EPOCH.to_bytes(8, "little")
        for pointer in pointers:
            memory.write(pointer, stamp)
        return 1

    def write_file_information(handle, output, info_class=None, capacity=None):
        record, error = table.information(handle, info_class)
        if error:
            return fail(error)
        if not output:
            return fail(ERROR_INVALID_PARAMETER)
        if info_class == FILE_STREAM_INFO and (type(output) is not int
                                               or not 0 < output < 1 << 64
                                               or output % 8):
            return fail(ERROR_INVALID_PARAMETER)
        if capacity is not None and capacity < len(record):
            if info_class == FILE_STREAM_INFO:
                return fail(ERROR_INSUFFICIENT_BUFFER)
            if info_class not in (FILE_NAME_INFO, FILE_NORMALIZED_NAME_INFO) or capacity < 4:
                return fail(ERROR_INVALID_PARAMETER)
            # FILE_NAME_INFO publishes the required byte length on a
            # short buffer. This subset never writes a partial name.
            try:
                memory.write(output, record[:4])
            except MemoryFault:
                return fail(ERROR_INVALID_PARAMETER)
            return fail(ERROR_MORE_DATA)
        # Write only the actual record, never the unused buffer suffix.
        try:
            memory.write(output, record)
        except MemoryFault:
            return fail(ERROR_INVALID_PARAMETER)
        return 1

    def get_file_information(handle=0, output=0, *_rest):
        return write_file_information(handle, output)

    def get_file_information_ex(handle=0, info_class=0, output=0, capacity=0, *_rest):
        info_class &= 0xFFFFFFFF
        capacity &= 0xFFFFFFFF
        if info_class in (FILE_FULL_DIRECTORY_INFO, FILE_FULL_DIRECTORY_RESTART_INFO,
                          FILE_ID_EXTD_DIRECTORY_INFO, FILE_ID_EXTD_DIRECTORY_RESTART_INFO,
                          FILE_ID_BOTH_DIRECTORY_INFO, FILE_ID_BOTH_DIRECTORY_RESTART_INFO):
            if type(output) is not int or not 0 < output < 1 << 64:
                return fail(ERROR_INVALID_PARAMETER)
            try:
                error = table.directory_information(
                    handle, capacity,
                    restart=info_class in (FILE_FULL_DIRECTORY_RESTART_INFO,
                                           FILE_ID_EXTD_DIRECTORY_RESTART_INFO,
                                           FILE_ID_BOTH_DIRECTORY_RESTART_INFO),
                    extended=info_class in (FILE_ID_EXTD_DIRECTORY_INFO, FILE_ID_EXTD_DIRECTORY_RESTART_INFO),
                    both=info_class in (FILE_ID_BOTH_DIRECTORY_INFO, FILE_ID_BOTH_DIRECTORY_RESTART_INFO),
                    publish=lambda record: memory.write(output, record))
            except MemoryFault:
                return fail(ERROR_INVALID_PARAMETER)
            return fail(error) if error else 1
        return write_file_information(handle, output, info_class, capacity)

    def writable_find_record(output, *, wide):
        if not output:
            return False
        try:
            memory.check_write(output, FIND_DATA_SIZE if wide else FIND_DATA_ANSI_SIZE)
        except MemoryFault:
            return False
        return True

    def find_first_file(pattern_pointer=0, output=0, *_rest, wide=True,
                        directories_only=False):
        if not pattern_pointer or not writable_find_record(output, wide=wide):
            return fail(ERROR_INVALID_PARAMETER, INVALID_HANDLE)
        pattern = (_read_utf16 if wide else _read_ascii_path)(memory, pattern_pointer)
        if pattern is None:
            return fail(ERROR_INVALID_PARAMETER, INVALID_HANDLE)
        handle, record, error = table.find_first_checked(
            pattern, wide=wide, directories_only=directories_only)
        if error:
            return fail(error, INVALID_HANDLE)
        memory.write(output, record)
        return handle

    def find_first_file_ex(pattern_pointer=0, level=0, output=0, search=0,
                           search_filter=0, flags=0, *, wide=True):
        # The info and search enums and flags occupy DWORD slots. Short
        # names are absent for both info levels. Large fetch is advisory:
        # our bounded Unicode queue is already captured at first search.
        level &= 0xFFFFFFFF
        search &= 0xFFFFFFFF
        flags &= 0xFFFFFFFF
        if (level not in (FIND_EX_INFO_STANDARD, FIND_EX_INFO_BASIC)
                or search not in (FIND_EX_SEARCH_NAME_MATCH, FIND_EX_SEARCH_LIMIT_TO_DIRECTORIES)
                or search_filter or flags & ~FIND_FIRST_EX_LARGE_FETCH):
            return fail(ERROR_INVALID_PARAMETER, INVALID_HANDLE)
        return find_first_file(
            pattern_pointer, output, wide=wide,
            directories_only=search == FIND_EX_SEARCH_LIMIT_TO_DIRECTORIES)

    def find_next_file(handle=0, output=0, *_rest, wide=True):
        # Check the whole record before consuming a match.
        if not writable_find_record(output, wide=wide):
            return fail(ERROR_INVALID_PARAMETER)
        record, error = table.find_next_checked(handle, wide=wide)
        if error:
            return fail(error)
        memory.write(output, record)
        return 1

    def writable_stream_record(output):
        if type(output) is not int or not 0 < output <= (1 << 64)-FIND_STREAM_LAYOUT.size:
            return False
        try:
            memory.check_write(output, FIND_STREAM_LAYOUT.size)
        except MemoryFault:
            return False
        return True

    def find_first_stream(name_pointer=0, level=0, output=0, flags=0, *_rest):
        if (type(name_pointer) is not int or not 0 < name_pointer < 1 << 64
                or type(level) is not int or not 0 <= level < 1 << 64
                or level & 0xFFFFFFFF != FIND_STREAM_INFO_STANDARD
                or type(flags) is not int or not 0 <= flags < 1 << 64
                or flags & 0xFFFFFFFF or not writable_stream_record(output)):
            return fail(ERROR_INVALID_PARAMETER, INVALID_HANDLE)
        name = _read_utf16(memory, name_pointer)
        if not name:
            return fail(ERROR_INVALID_PARAMETER, INVALID_HANDLE)
        # Snapshot the complete terminated name before allocating a
        # search or publishing a potentially aliased output.
        try:
            memory.read(name_pointer, len(name.encode("utf-16-le"))+2)
        except (MemoryFault, UnicodeError):
            return fail(ERROR_INVALID_PARAMETER, INVALID_HANDLE)
        handle, record, error = table.find_first_stream(name)
        if error:
            return fail(error, INVALID_HANDLE)
        memory.write(output, record)
        return handle

    def find_next_stream(handle=0, output=0, *_rest):
        if not writable_stream_record(output):
            return fail(ERROR_INVALID_PARAMETER)
        # No second stream exists in this immutable virtual store.
        return fail(table.find_next_stream(handle))

    def find_close(handle=0, *_rest):
        return 1 if table.find_close(handle) else fail(ERROR_INVALID_HANDLE)

    def create_file_mapping(handle, security, protection, high, low, name):
        if security or name or protection & 0xFFFFFFFF not in (PAGE_READONLY, PAGE_WRITECOPY):
            return fail(ERROR_INVALID_PARAMETER)
        size = ((high & 0xFFFFFFFF) << 32) | (low & 0xFFFFFFFF)
        mapping, error = table.create_mapping(handle, size)
        return fail(error) if error else mapping

    def map_view_of_file_ex(handle, access, high, low, size, base):
        offset = ((high & 0xFFFFFFFF) << 32) | (low & 0xFFFFFFFF)
        address, error = table.map_view(memory, handle, offset, size, access=access & 0xFFFFFFFF,
                                        requested_base=base)
        return fail(error) if error else address

    def map_view_of_file(handle, access, high, low, size):
        return map_view_of_file_ex(handle, access, high, low, size, 0)

    def unmap_view_of_file(address=0, *_rest):
        return 1 if table.unmap_view(memory, address) else fail(ERROR_INVALID_ADDRESS)

    def get_current_directory(capacity=0, output=0, *_rest, wide=True):
        try:
            data = (table.current_directory.encode("utf-16-le") + bytes(2) if wide
                    else table.current_directory.encode("ascii") + bytes(1))
        except UnicodeEncodeError:
            return fail(ERROR_NO_UNICODE_TRANSLATION)
        units = len(data) // (2 if wide else 1)
        if (capacity & 0xFFFFFFFF) < units:
            return units
        if not output:
            return fail(ERROR_INVALID_PARAMETER)
        try:
            memory.write(output, data)
        except MemoryFault:
            return fail(ERROR_INVALID_PARAMETER)
        return units - 1

    def get_full_path_name(pointer=0, capacity=0, output=0, file_part=0, *_rest, wide=True):
        if not pointer:
            return fail(ERROR_INVALID_PARAMETER)
        # Snapshot the input before publishing either output, which may
        # deliberately reuse the input buffer.
        name = (_read_utf16(memory, pointer, CURRENT_DIRECTORY_UNITS) if wide
                else _read_ascii_path(memory, pointer))
        if name is None:
            return fail(ERROR_INVALID_PARAMETER)
        try:
            data, leaf_offset = table.full_path(name)
        except ValueError:
            return fail(ERROR_INVALID_PARAMETER)
        return publish_path(data, leaf_offset, capacity, output, file_part, wide=wide)

    def publish_path(data, leaf_offset, capacity, output, file_part, *, wide):
        if not wide:
            try:
                data = data.decode("utf-16-le").encode("ascii")
            except UnicodeEncodeError:
                return fail(ERROR_NO_UNICODE_TRANSLATION)
            # Exact ASCII conversion means every WCHAR is now one byte.
            if leaf_offset is not None:
                leaf_offset //= 2
        units = len(data) // (2 if wide else 1)
        if (capacity & 0xFFFFFFFF) < units:
            return units
        if not output or (file_part and output < file_part + 8
                          and file_part < output + len(data)):
            return fail(ERROR_INVALID_PARAMETER)
        try:
            memory.check_write(output, len(data))
            if file_part:
                memory.check_write(file_part, 8)
        except MemoryFault:
            return fail(ERROR_INVALID_PARAMETER)
        memory.write(output, data)
        if file_part:
            value = 0 if leaf_offset is None else output + leaf_offset
            memory.write(file_part, struct.pack("<Q", value))
        return units - 1

    def search_path(directories, filename, extension, capacity, output, file_part, *, wide=True):
        read = (lambda ptr: _read_utf16(memory, ptr, CURRENT_DIRECTORY_UNITS)
                if wide else _read_ascii_path(memory, ptr))
        # Snapshot all supplied strings before writing, including aliases.
        path = read(directories) if directories else None
        name = read(filename) if filename else None
        suffix = read(extension) if extension else None
        if name is None or (directories and path is None) or (extension and suffix is None):
            return fail(ERROR_INVALID_PARAMETER)
        data, offset, error = table.search_path(path, name, suffix)
        if error:
            return fail(error)
        return publish_path(data, offset, capacity, output, file_part, wide=wide)

    def get_existing_path_name(pointer=0, output=0, capacity=0, *_rest, wide=True):
        # The tree contains only ordinary names: no 8.3 alias table is
        # generated and there is no alternate long-name spelling. Both
        # name conversions return the supplied spelling of an existing
        # identity, preserving absolute/relative syntax, case and separators.
        if (type(pointer) is not int or not 0 < pointer < 1 << 64
                or type(capacity) is not int or not 0 <= capacity < 1 << 64):
            return fail(ERROR_INVALID_PARAMETER)
        name = (_read_utf16(memory, pointer, CURRENT_DIRECTORY_UNITS)
                if wide else _read_ascii_path(memory, pointer))
        if name is None:
            return fail(ERROR_INVALID_PARAMETER)
        _, error = table.named_information(name)
        if error:
            return fail(error)
        data = name.encode("utf-16-le" if wide else "ascii") + bytes(2 if wide else 1)
        units = len(data) // (2 if wide else 1)
        if (capacity & 0xFFFFFFFF) < units:
            return units
        if type(output) is not int or not 0 < output < 1 << 64:
            return fail(ERROR_INVALID_PARAMETER)
        # Input is captured before publishing; in-place and other
        # overlapping destinations cannot change name resolution.
        try:
            memory.write(output, data)
        except MemoryFault:
            return fail(ERROR_INVALID_PARAMETER)
        return units - 1

    def get_final_path_name(handle=0, output=0, capacity=0, flags=0, *_rest, wide=True):
        data, error = table.final_path(handle, flags & 0xFFFFFFFF)
        if error:
            return fail(error)
        if not wide:
            try:
                data = data.decode("utf-16-le").encode("ascii")
            except UnicodeEncodeError:
                return fail(ERROR_NO_UNICODE_TRANSLATION)
        units = len(data) // (2 if wide else 1)
        if (capacity & 0xFFFFFFFF) < units:
            return units
        if not output:
            return fail(ERROR_INVALID_PARAMETER)
        try:
            memory.write(output, data)
        except MemoryFault:
            return fail(ERROR_INVALID_PARAMETER)
        return units - 1

    def volume_root_error(pointer, *, wide=True):
        # The drive letter is descriptive metadata for the explicit tree,
        # not access to a host drive or to paths above C:\\Xpider.
        if not pointer:
            return 0
        name = (_read_utf16(memory, pointer, CURRENT_DIRECTORY_UNITS) if wide
                else _read_ascii_path(memory, pointer))
        if name is None:
            return ERROR_INVALID_PARAMETER
        name = name.replace("/", "\\").casefold()
        root = VIRTUAL_VOLUME_ROOT.casefold()
        if name in (root, EXTENDED_DOS_PREFIX+root):
            return 0
        return ERROR_PATH_NOT_FOUND

    def get_logical_drives(*_rest):
        return 1 << (ord(VIRTUAL_VOLUME_ROOT[0])-ord("A"))

    def get_logical_drive_strings(capacity=0, output=0, *_rest, wide=True):
        data = (VIRTUAL_VOLUME_ROOT+"\0\0").encode("utf-16-le" if wide else "ascii")
        units = len(data)//(2 if wide else 1)
        if (capacity & 0xFFFFFFFF) < units:
            return units
        if not output:
            return fail(ERROR_INVALID_PARAMETER)
        try:
            memory.write(output, data)
        except MemoryFault:
            return fail(ERROR_INVALID_PARAMETER)
        return units-1

    def get_drive_type(root_pointer=0, *_rest, wide=True):
        error = volume_root_error(root_pointer, wide=wide)
        if error == ERROR_INVALID_PARAMETER:
            return fail(error, DRIVE_UNKNOWN)
        return DRIVE_NO_ROOT_DIR if error else DRIVE_FIXED

    def write_volume_information(label, label_units, serial, component, flags,
                                 filesystem, filesystem_units, *, wide=True):
        records = []
        for pointer, capacity, text in (
                (label, label_units, VIRTUAL_VOLUME_LABEL),
                (filesystem, filesystem_units, VIRTUAL_FILESYSTEM_NAME)):
            if not pointer:
                continue
            data = (text+"\0").encode("utf-16-le" if wide else "ascii")
            if (capacity & 0xFFFFFFFF) < len(data)//(2 if wide else 1):
                return fail(ERROR_INSUFFICIENT_BUFFER)
            records.append((pointer, data))
        for pointer, value in (
                (serial, VIRTUAL_VOLUME_SERIAL), (component, FIND_NAME_UNITS-1),
                (flags, FILE_UNICODE_ON_DISK | FILE_READ_ONLY_VOLUME)):
            if pointer:
                records.append((pointer, struct.pack("<I", value)))
        records.sort()
        if any(a+len(data) > b for (a, data), (b, _) in zip(records, records[1:])):
            return fail(ERROR_INVALID_PARAMETER)
        try:
            for pointer, data in records:
                memory.check_write(pointer, len(data))
        except MemoryFault:
            return fail(ERROR_INVALID_PARAMETER)
        for pointer, data in records:
            memory.write(pointer, data)
        return 1

    def get_volume_information(root, label, label_units, serial, component, flags,
                               filesystem, filesystem_units, *, wide=True):
        # Read the complete root first so the caller may reuse its buffer
        # for a result. All actual output spans are checked as a group.
        error = volume_root_error(root, wide=wide)
        return fail(error) if error else write_volume_information(
            label, label_units, serial, component, flags, filesystem, filesystem_units, wide=wide)

    def get_volume_information_by_handle(handle, label, label_units, serial, component, flags,
                                         filesystem, filesystem_units):
        error = table.handle_error(handle)
        return fail(error) if error else write_volume_information(
            label, label_units, serial, component, flags, filesystem, filesystem_units)

    def get_volume_path_name(pointer=0, output=0, capacity=0, *_rest, wide=True):
        if type(pointer) is not int or pointer <= 0:
            return fail(ERROR_INVALID_PARAMETER)
        # Snapshot the complete string before writing any result, including
        # when the caller uses its input buffer as the destination.
        name = (_read_utf16(memory, pointer, CURRENT_DIRECTORY_UNITS) if wide
                else _read_ascii_path(memory, pointer))
        if name is None:
            return fail(ERROR_INVALID_PARAMETER)
        root, error = table.volume_path(name)
        if root is None:
            return fail(error)
        units = capacity & 0xFFFFFFFF
        if units == len(root):
            # The documented one-character-short case omits only the
            # trailing separator and still has room for the terminator.
            root = root[:-1]
        elif units < len(root) + 1:
            return fail(ERROR_INSUFFICIENT_BUFFER)
        if type(output) is not int or output <= 0:
            return fail(ERROR_INVALID_PARAMETER)
        data = (root + "\0").encode("utf-16-le" if wide else "ascii")
        try:
            memory.write(output, data)
        except MemoryFault:
            return fail(ERROR_INVALID_PARAMETER)
        return 1

    def read_volume_identity(pointer, *, wide):
        if type(pointer) is not int or not 0 < pointer < 1 << 64:
            return None
        return (_read_utf16(memory, pointer, CURRENT_DIRECTORY_UNITS) if wide
                else _read_ascii_path(memory, pointer))

    def checked_volume_output(output, capacity, *, wide):
        # The GUID and its terminator are always exactly 50 character units.
        if type(capacity) is not int or not 0 <= capacity <= IO_COUNTER_MAX:
            return None, ERROR_INVALID_PARAMETER
        if (capacity & 0xFFFFFFFF) < len(VIRTUAL_VOLUME_GUID) + 1:
            return None, ERROR_INSUFFICIENT_BUFFER
        data = (VIRTUAL_VOLUME_GUID+"\0").encode("utf-16-le" if wide else "ascii")
        if type(output) is not int or not 0 < output <= (1 << 64)-len(data):
            return None, ERROR_INVALID_PARAMETER
        try:
            memory.check_write(output, len(data))
        except MemoryFault:
            return None, ERROR_INVALID_PARAMETER
        return data, 0

    def find_first_volume(output=0, capacity=0, *_rest, wide=True):
        data, error = checked_volume_output(output, capacity, wide=wide)
        if error:
            return fail(error, INVALID_HANDLE)
        handle, error = table.find_first_volume()
        if error:
            return fail(error, INVALID_HANDLE)
        memory.write(output, data)
        return handle

    def find_next_volume(handle=0, output=0, capacity=0, *_rest, wide=True):
        _, error = checked_volume_output(output, capacity, wide=wide)
        if error:
            return fail(error)
        return fail(table.find_next_volume(handle))

    def find_volume_close(handle=0, *_rest):
        return 1 if table.find_volume_close(handle) else fail(ERROR_INVALID_HANDLE)

    def get_volume_name_for_mount(pointer=0, output=0, capacity=0, *_rest, wide=True):
        name = read_volume_identity(pointer, wide=wide)
        if name is None or type(capacity) is not int:
            return fail(ERROR_INVALID_PARAMETER)
        root = VIRTUAL_VOLUME_ROOT.casefold()
        identity = VIRTUAL_VOLUME_GUID.casefold()
        if name.casefold() not in (root, EXTENDED_DOS_PREFIX+root, identity):
            return fail(ERROR_PATH_NOT_FOUND)
        data = (VIRTUAL_VOLUME_GUID+"\0").encode("utf-16-le" if wide else "ascii")
        if (capacity & 0xFFFFFFFF) < len(VIRTUAL_VOLUME_GUID)+1:
            return fail(ERROR_INSUFFICIENT_BUFFER)
        if type(output) is not int or output <= 0:
            return fail(ERROR_INVALID_PARAMETER)
        try:
            memory.write(output, data)
        except MemoryFault:
            return fail(ERROR_INVALID_PARAMETER)
        return 1

    def get_volume_paths_for_name(pointer=0, output=0, capacity=0, required=0, *_rest, wide=True):
        name = read_volume_identity(pointer, wide=wide)
        if name is None or type(capacity) is not int:
            return fail(ERROR_INVALID_PARAMETER)
        if name.casefold() != VIRTUAL_VOLUME_GUID.casefold():
            return fail(ERROR_PATH_NOT_FOUND)
        units = capacity & 0xFFFFFFFF
        data = (VIRTUAL_VOLUME_ROOT+"\0\0").encode("utf-16-le" if wide else "ascii")
        width = 2 if wide else 1
        needed = len(data)//width
        checked = min(units, needed)*width
        if (type(required) is not int or required <= 0
                or type(output) is not int or not 0 <= output < 1 << 64
                or (checked and (not output or
                                 output < required+4 and required < output+checked))):
            return fail(ERROR_INVALID_PARAMETER)
        try:
            memory.check_write(required, 4)
            if checked:
                memory.check_write(output, checked)
        except MemoryFault:
            return fail(ERROR_INVALID_PARAMETER)
        # One complete MULTI_SZ or none; on a short buffer only the
        # required length is written, never a partial mount path.
        if units < needed:
            memory.write(required, struct.pack("<I", needed))
            return fail(ERROR_MORE_DATA)
        memory.write(output, data)
        memory.write(required, struct.pack("<I", needed))
        return 1

    def root_geometry(root, *, wide):
        # Both root-only APIs share the same logical aggregate and fixed
        # sector geometry. No per-file rounding or physical allocation.
        if type(root) is not int or not 0 <= root < 1 << 64:
            return 0, ERROR_INVALID_PARAMETER
        error = volume_root_error(root, wide=wide)
        if error:
            return 0, error
        capacity, error = table.volume_capacity(None)
        if error:
            return 0, error
        return (capacity + VIRTUAL_SECTOR_BYTES - 1) // VIRTUAL_SECTOR_BYTES, 0

    def get_disk_free_space(root=0, sectors=0, sector_bytes=0, free=0, total=0,
                            *_rest, wide=True):
        clusters, error = root_geometry(root, wide=wide)
        if error:
            return fail(error)
        outputs = (sectors, sector_bytes, free, total)
        if any(type(pointer) is not int or pointer <= 0 for pointer in outputs):
            return fail(ERROR_INVALID_PARAMETER)
        records = sorted(zip(outputs, (1, VIRTUAL_SECTOR_BYTES, 0, clusters)))
        if any(a+4 > b for (a, _), (b, _) in zip(records, records[1:])):
            return fail(ERROR_INVALID_PARAMETER)
        try:
            for pointer, _ in records:
                memory.check_write(pointer, 4)
        except MemoryFault:
            return fail(ERROR_INVALID_PARAMETER)
        for pointer, value in records:
            memory.write(pointer, struct.pack("<I", value))
        return 1

    def get_disk_space_information(root=0, output=0, *_rest, wide=True):
        # Modern HRESULT form: caller and actual capacity are identical
        # because this immutable guest volume has no quotas or pools.
        def hresult(error):
            return fail(error, 0x80070000 | error)

        clusters, error = root_geometry(root, wide=wide)
        if error:
            return hresult(error)
        if (type(output) is not int
                or not 0 < output <= (1 << 64) - DISK_SPACE_INFORMATION_LAYOUT.size):
            return hresult(ERROR_INVALID_PARAMETER)
        record = DISK_SPACE_INFORMATION_LAYOUT.pack(
            clusters, 0, 0, clusters, 0, 0, clusters, 0, 0, 0, 0,
            1, VIRTUAL_SECTOR_BYTES)
        try:
            # One complete record, including aliasing the already-read root.
            memory.write(output, record)
        except MemoryFault:
            return hresult(ERROR_INVALID_PARAMETER)
        return 0  # S_OK; retain successful last-error state.

    def get_disk_free_space_ex(directory=0, available=0, total=0, free=0, *_rest, wide=True):
        if type(directory) is not int or directory < 0:
            return fail(ERROR_INVALID_PARAMETER)
        name = None
        if directory:
            name = (_read_utf16 if wide else _read_ascii_path)(memory, directory)
            if name is None:
                return fail(ERROR_INVALID_PARAMETER)
        capacity, error = table.volume_capacity(name)
        if error:
            return fail(error)
        outputs = (available, total, free)
        if any(type(pointer) is not int or pointer < 0 for pointer in outputs):
            return fail(ERROR_INVALID_PARAMETER)
        records = sorted((pointer, struct.pack("<Q", value))
                         for pointer, value in zip(outputs, (0, capacity, 0)) if pointer)
        if any(a+8 > b for (a, _), (b, _) in zip(records, records[1:])):
            return fail(ERROR_INVALID_PARAMETER)
        try:
            for pointer, _ in records:
                memory.check_write(pointer, 8)
        except MemoryFault:
            return fail(ERROR_INVALID_PARAMETER)
        for pointer, data in records:
            memory.write(pointer, data)
        return 1

    def publish_current_directory(data):
        if current_directory_record is None:
            return True
        record, buffer = current_directory_record
        capacity = CURRENT_DIRECTORY_UNITS * 2
        if record < buffer + capacity and buffer < record + 16:
            return False
        prior = table.current_directory.encode("utf-16-le") + bytes(2)
        expected = struct.pack("<HH4xQ", len(prior)-2, capacity, buffer)
        try:
            if memory.read(record, 16) != expected:
                return False
            memory.check_write(record, 2)
            memory.check_write(buffer, capacity)
        except MemoryFault:
            return False
        # Both disjoint spans were checked, and the callback never changes
        # the caller's PEB pointer or capacity. Clear the unused suffix.
        memory.write(buffer, data.ljust(capacity, b"\0"))
        memory.write(record, (len(data)-2).to_bytes(2, "little"))
        return True

    def set_current_directory(pointer=0, *_rest, wide=True):
        if not pointer:
            return fail(ERROR_INVALID_PARAMETER)
        name = (_read_utf16(memory, pointer, CURRENT_DIRECTORY_UNITS) if wide
                else _read_ascii_path(memory, pointer))
        if name is None:
            return fail(ERROR_INVALID_PARAMETER)
        error = table.change_directory(name, publish=publish_current_directory)
        return fail(error) if error else 1

    def close_handle(handle=0, *_rest):
        return 1 if table.close(handle) else fail(ERROR_INVALID_HANDLE)

    callbacks = {
        ("kernel32.dll", "ReOpenFile"): reopen_file,
        ("kernel32.dll", "OpenFileById"): open_file_by_id,
        ("kernel32.dll", "CreateFile2"): create_file2,
        ("kernel32.dll", "CreateFileW"): create_file,
        ("kernel32.dll", "CreateFileA"): partial(create_file, wide=False),
        ("kernel32.dll", "ReadFile"): read_file,
        ("kernel32.dll", "LockFile"): range_lock,
        ("kernel32.dll", "UnlockFile"): partial(range_lock, unlock=True),
        ("kernel32.dll", "LockFileEx"): range_lock_ex,
        ("kernel32.dll", "UnlockFileEx"): range_unlock_ex,
        ("kernel32.dll", "SetFilePointer"): set_file_pointer,
        ("kernel32.dll", "SetFilePointerEx"): set_file_pointer_ex,
        ("kernel32.dll", "GetFileSize"): get_file_size,
        ("kernel32.dll", "GetFileSizeEx"): get_file_size_ex,
        ("kernel32.dll", "GetFileType"): get_file_type,
        ("kernel32.dll", "GetFileAttributesW"): get_file_attributes,
        ("kernel32.dll", "GetFileAttributesExW"): get_file_attributes_ex,
        ("kernel32.dll", "GetFileAttributesA"): partial(get_file_attributes, wide=False),
        ("kernel32.dll", "GetFileAttributesExA"): partial(get_file_attributes_ex, wide=False),
        ("kernel32.dll", "GetCompressedFileSizeW"): get_compressed_file_size,
        ("kernel32.dll", "GetCompressedFileSizeA"): partial(get_compressed_file_size, wide=False),
        ("kernel32.dll", "GetFileTime"): get_file_time,
        ("kernel32.dll", "GetFileInformationByHandle"): get_file_information,
        ("kernel32.dll", "GetFileInformationByHandleEx"): get_file_information_ex,
        ("kernel32.dll", "FindFirstFileW"): find_first_file,
        ("kernel32.dll", "FindNextFileW"): find_next_file,
        ("kernel32.dll", "FindFirstFileA"): partial(find_first_file, wide=False),
        ("kernel32.dll", "FindFirstFileExW"): find_first_file_ex,
        ("kernel32.dll", "FindFirstFileExA"): partial(find_first_file_ex, wide=False),
        ("kernel32.dll", "FindNextFileA"): partial(find_next_file, wide=False),
        ("kernel32.dll", "FindFirstStreamW"): find_first_stream,
        ("kernel32.dll", "FindNextStreamW"): find_next_stream,
        ("kernel32.dll", "FindClose"): find_close,
        ("kernel32.dll", "CreateFileMappingW"): create_file_mapping,
        ("kernel32.dll", "MapViewOfFile"): map_view_of_file,
        ("kernel32.dll", "MapViewOfFileEx"): map_view_of_file_ex,
        ("kernel32.dll", "UnmapViewOfFile"): unmap_view_of_file,
        ("kernel32.dll", "CloseHandle"): close_handle,
        ("kernel32.dll", "DuplicateHandle"): duplicate_handle_service(
            memory, table.duplicate, set_last_error=set_last_error),
    }
    if table._tree:
        callbacks.update({
            ("kernel32.dll", "GetCurrentDirectoryW"): get_current_directory,
            ("kernel32.dll", "SetCurrentDirectoryW"): set_current_directory,
            ("kernel32.dll", "GetFullPathNameW"): get_full_path_name,
            ("kernel32.dll", "GetFinalPathNameByHandleW"): get_final_path_name,
            ("kernel32.dll", "GetCurrentDirectoryA"): partial(get_current_directory, wide=False),
            ("kernel32.dll", "SetCurrentDirectoryA"): partial(set_current_directory, wide=False),
            ("kernel32.dll", "GetFullPathNameA"): partial(get_full_path_name, wide=False),
            ("kernel32.dll", "GetLongPathNameW"): get_existing_path_name,
            ("kernel32.dll", "GetLongPathNameA"): partial(get_existing_path_name, wide=False),
            ("kernel32.dll", "GetShortPathNameW"): get_existing_path_name,
            ("kernel32.dll", "GetShortPathNameA"): partial(get_existing_path_name, wide=False),
            ("kernel32.dll", "SearchPathW"): search_path,
            ("kernel32.dll", "SearchPathA"): partial(search_path, wide=False),
            ("kernel32.dll", "GetFinalPathNameByHandleA"): partial(get_final_path_name, wide=False),
            ("kernel32.dll", "GetLogicalDrives"): get_logical_drives,
            ("kernel32.dll", "GetLogicalDriveStringsW"): get_logical_drive_strings,
            ("kernel32.dll", "GetDriveTypeW"): get_drive_type,
            ("kernel32.dll", "GetVolumeInformationW"): get_volume_information,
            ("kernel32.dll", "GetLogicalDriveStringsA"): partial(get_logical_drive_strings, wide=False),
            ("kernel32.dll", "GetDriveTypeA"): partial(get_drive_type, wide=False),
            ("kernel32.dll", "GetVolumeInformationA"): partial(get_volume_information, wide=False),
            ("kernel32.dll", "GetVolumeInformationByHandleW"): get_volume_information_by_handle,
            ("kernel32.dll", "GetVolumePathNameW"): get_volume_path_name,
            ("kernel32.dll", "GetVolumePathNameA"): partial(get_volume_path_name, wide=False),
            ("kernel32.dll", "FindFirstVolumeW"): find_first_volume,
            ("kernel32.dll", "FindFirstVolumeA"): partial(find_first_volume, wide=False),
            ("kernel32.dll", "FindNextVolumeW"): find_next_volume,
            ("kernel32.dll", "FindNextVolumeA"): partial(find_next_volume, wide=False),
            ("kernel32.dll", "FindVolumeClose"): find_volume_close,
            ("kernel32.dll", "GetVolumeNameForVolumeMountPointW"): get_volume_name_for_mount,
            ("kernel32.dll", "GetVolumeNameForVolumeMountPointA"): partial(get_volume_name_for_mount, wide=False),
            ("kernel32.dll", "GetVolumePathNamesForVolumeNameW"): get_volume_paths_for_name,
            ("kernel32.dll", "GetVolumePathNamesForVolumeNameA"): partial(get_volume_paths_for_name, wide=False),
            ("kernel32.dll", "GetDiskFreeSpaceW"): get_disk_free_space,
            ("kernel32.dll", "GetDiskFreeSpaceA"): partial(get_disk_free_space, wide=False),
            ("kernel32.dll", "GetDiskFreeSpaceExW"): get_disk_free_space_ex,
            ("kernel32.dll", "GetDiskSpaceInformationW"): get_disk_space_information,
            ("kernel32.dll", "GetDiskSpaceInformationA"): partial(get_disk_space_information, wide=False),
            ("kernel32.dll", "GetDiskFreeSpaceExA"): partial(get_disk_free_space_ex, wide=False),
        })
    return callbacks


FILE_TREE_SYMBOLS = ("GetCurrentDirectoryW", "SetCurrentDirectoryW", "GetFullPathNameW",
                     "GetFinalPathNameByHandleW", "GetCurrentDirectoryA", "SetCurrentDirectoryA",
                     "GetFullPathNameA", "GetFinalPathNameByHandleA", "SearchPathW", "SearchPathA",
                     "GetLongPathNameW", "GetLongPathNameA", "GetShortPathNameW", "GetShortPathNameA",
                     "GetLogicalDrives", "GetLogicalDriveStringsW",
                     "GetDriveTypeW", "GetVolumeInformationW", "GetVolumeInformationByHandleW",
                     "GetLogicalDriveStringsA", "GetDriveTypeA", "GetVolumeInformationA",
                     "GetVolumePathNameW", "GetVolumePathNameA",
                     "FindFirstVolumeW", "FindFirstVolumeA", "FindNextVolumeW", "FindNextVolumeA", "FindVolumeClose",
                     "GetVolumeNameForVolumeMountPointW", "GetVolumeNameForVolumeMountPointA",
                     "GetVolumePathNamesForVolumeNameW", "GetVolumePathNamesForVolumeNameA",
                     "GetDiskFreeSpaceW", "GetDiskFreeSpaceA",
                     "GetDiskFreeSpaceExW", "GetDiskFreeSpaceExA",
                     "GetDiskSpaceInformationW", "GetDiskSpaceInformationA")
FILE_SYMBOLS = ("CreateFileW", "CreateFileA", "CreateFile2", "ReOpenFile", "OpenFileById", "ReadFile", "LockFile", "UnlockFile", "LockFileEx", "UnlockFileEx", "SetFilePointer", "SetFilePointerEx",
                "GetFileSize", "GetFileSizeEx", "GetFileType", "GetFileAttributesW",
                "GetFileAttributesA", "GetFileAttributesExW", "GetFileAttributesExA",
                "GetCompressedFileSizeW", "GetCompressedFileSizeA", "GetFileTime", "GetFileInformationByHandle",
                "GetFileInformationByHandleEx", "FindFirstFileW", "FindNextFileW",
                "FindFirstFileA", "FindNextFileA", "FindFirstFileExW", "FindFirstFileExA",
                "FindFirstStreamW", "FindNextStreamW", "FindClose", "CreateFileMappingW", "MapViewOfFile", "MapViewOfFileEx",
                "UnmapViewOfFile", "CloseHandle", "DuplicateHandle")


def file_service_placeholders(*, tree=False):
    """Return placeholder callbacks so preflight can resolve the imports."""
    return {("kernel32.dll", name): (lambda *_args: 0)
            for name in FILE_SYMBOLS + (FILE_TREE_SYMBOLS if tree else ())}


def load_directory(directory, limit: int = MAX_TOTAL_BYTES) -> dict[str, bytes]:
    """Read an explicitly chosen directory into guest-visible files.

    Only regular files are loaded, the total size is bounded and nothing is
    written back. Callers are responsible for using data they may run.
    """
    from pathlib import Path
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError("virtual file directory does not exist")
    files: dict[str, bytes] = {}
    total = 0
    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue
        data = path.read_bytes()
        total += len(data)
        if total > limit:
            raise ValueError("virtual file directory exceeds the size limit")
        files[path.name] = data
    return files
