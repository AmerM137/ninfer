"""Keep large offline transfers from retaining whole artifacts in Linux's page cache.

The cache hints are POSIX-only; elsewhere they are no-ops and only memory residency differs.
"""

from __future__ import annotations

import mmap
import os

IO_CHUNK_BYTES = 8 * 1024 * 1024
WRITEBACK_BYTES = 64 * 1024 * 1024
_PAGE_BYTES = mmap.PAGESIZE
_POSIX_CACHE_HINTS = hasattr(os, "posix_fadvise") and hasattr(os, "fdatasync")
_O_BINARY = getattr(os, "O_BINARY", 0)


def open_read(path: os.PathLike[str] | str) -> int:
    return os.open(path, os.O_RDONLY | _O_BINARY)


# Windows has no positional I/O in os; the seek fallback is not safe for concurrent use of one fd.
def pread(fd: int, count: int, offset: int) -> bytes:
    if hasattr(os, "pread"):
        return os.pread(fd, count, offset)
    os.lseek(fd, offset, os.SEEK_SET)
    chunks = []
    while count > 0:
        chunk = os.read(fd, count)
        if not chunk:
            break
        chunks.append(chunk)
        count -= len(chunk)
    return b"".join(chunks)


def pwrite(fd: int, data: bytes | memoryview, offset: int) -> int:
    if hasattr(os, "pwrite"):
        return os.pwrite(fd, data, offset)
    os.lseek(fd, offset, os.SEEK_SET)
    return os.write(fd, data)


def discard_cached_pages(fd: int, offset: int = 0, count: int | None = None) -> None:
    if not _POSIX_CACHE_HINTS:
        return
    if count is None:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    elif count > 0:
        begin = offset // _PAGE_BYTES * _PAGE_BYTES
        end = (offset + count + _PAGE_BYTES - 1) // _PAGE_BYTES * _PAGE_BYTES
        os.posix_fadvise(fd, begin, end - begin, os.POSIX_FADV_DONTNEED)


class Writeback:
    """Bound dirty output across all open shards; release clean pages after writeback."""

    def __init__(self) -> None:
        self._bytes = 0
        self._fds: set[int] = set()

    def written(self, fd: int, count: int) -> None:
        self._fds.add(fd)
        self._bytes += count
        if self._bytes >= WRITEBACK_BYTES:
            self.flush()

    def flush(self) -> None:
        if _POSIX_CACHE_HINTS:
            for fd in self._fds:
                os.fdatasync(fd)
                discard_cached_pages(fd)
        self._fds.clear()
        self._bytes = 0
