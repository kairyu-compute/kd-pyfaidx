"""Pure-Python standard-library BGZF block scanner and reader.

Used as a zero-dependency fallback when `KAIINDEX_FORCE_PYTHON=1` is active
or when reading BGZF files via `fsspec` remote handles without Biopython.
"""

from __future__ import annotations

import struct
import zlib
from collections import OrderedDict


BGZF_MAX_BLOCK_SIZE = 65536


def _parse_block_header(fileobj, offset=None):
    """Parse a BGZF block header at current position (or `offset`).

    Returns `(cstart, clen, ulen, header_len)` or `None` at EOF.
    Raises `ValueError` if bytes are not a valid BGZF block.
    """
    if offset is not None:
        fileobj.seek(offset)
    cstart = fileobj.tell()
    fixed = fileobj.read(12)
    if not fixed:
        return None
    if len(fixed) < 12:
        raise ValueError("Truncated BGZF header.")
    id1, id2, cm, flg, _mtime, _xfl, _os, xlen = struct.unpack("<BBBBIBBH", fixed)
    if id1 != 31 or id2 != 139 or cm != 8 or not (flg & 0x04):
        raise ValueError("Not a BGZF file (missing gzip magic or FEXTRA flag).")
    extra = fileobj.read(xlen)
    if len(extra) != xlen:
        raise ValueError("Truncated BGZF extra subfields.")
    bsize = None
    pos = 0
    while pos + 4 <= xlen:
        si1, si2, slen = struct.unpack("<BBH", extra[pos : pos + 4])
        pos += 4
        if pos + slen > xlen:
            raise ValueError("Malformed BGZF extra subfield length.")
        if si1 == 66 and si2 == 67 and slen == 2:
            bsize = struct.unpack("<H", extra[pos : pos + 2])[0]
            break
        pos += slen
    if bsize is None:
        raise ValueError("Not a BGZF file (missing BC extra subfield).")
    clen = bsize + 1
    header_len = 12 + xlen
    if clen < header_len + 8:
        raise ValueError("Invalid BGZF BSIZE.")
    return cstart, clen, header_len


def scan_bgzf_blocks_py(fileobj):
    """Yield `(cstart, clen, ustart, ulen)` tuples for every BGZF block in `fileobj`."""
    fileobj.seek(0)
    ustart = 0
    while True:
        hdr = _parse_block_header(fileobj)
        if hdr is None:
            break
        cstart, clen, header_len = hdr
        rem = clen - header_len
        payload = fileobj.read(rem)
        if len(payload) != rem:
            raise ValueError("Truncated BGZF block payload.")
        ulen = struct.unpack("<I", payload[-4:])[0]
        yield (cstart, clen, ustart, ulen)
        ustart += ulen


class PyBgzfReader:
    """Standard-library `zlib` BGZF reader supporting `seek(virtual_offset)`,
    `read(n)`, line iteration, and bounded LRU block caching.
    """

    def __init__(self, fileobj, cache_bytes=16 * 1024 * 1024):
        self._handle = fileobj
        self._max_blocks = max(2, int(cache_bytes) // BGZF_MAX_BLOCK_SIZE)
        self._cache = OrderedDict()  # cstart -> (next_cstart, bytes)
        self._block_cstart = 0
        self._next_cstart = 0
        self._buffer = b""
        self._within = 0
        self._eof = False
        # Validate header immediately and load block 0
        self._load_block(0)

    def _decompress_at(self, cstart):
        cached = self._cache.get(cstart)
        if cached is not None:
            self._cache.move_to_end(cstart)
            return cached
        hdr = _parse_block_header(self._handle, cstart)
        if hdr is None:
            return None
        cstart, clen, header_len = hdr
        rem = clen - header_len
        body = self._handle.read(rem)
        if len(body) != rem:
            raise IOError("Truncated BGZF block.")
        deflate_data = body[:-8]
        crc_expected, isize = struct.unpack("<II", body[-8:])
        raw = zlib.decompress(deflate_data, -15)
        if len(raw) != isize or (zlib.crc32(raw) & 0xFFFFFFFF) != crc_expected:
            raise IOError("BGZF CRC or ISIZE mismatch.")
        entry = (cstart + clen, raw)
        self._cache[cstart] = entry
        if len(self._cache) > self._max_blocks:
            self._cache.popitem(last=False)
        return entry

    def _load_block(self, cstart):
        entry = self._decompress_at(cstart)
        if entry is None:
            self._block_cstart = cstart
            self._next_cstart = cstart
            self._buffer = b""
            self._within = 0
            self._eof = True
            return False
        next_cstart, raw = entry
        self._block_cstart = cstart
        self._next_cstart = next_cstart
        self._buffer = raw
        self._within = 0
        self._eof = False
        return True

    def seek(self, virtual_offset):
        cstart = virtual_offset >> 16
        within = virtual_offset & 0xFFFF
        if cstart != self._block_cstart or self._eof:
            if not self._load_block(cstart):
                if within != 0:
                    raise IOError("Seek past BGZF EOF.")
                return virtual_offset
        if within > len(self._buffer):
            raise IOError("Within-block offset exceeds BGZF block length.")
        self._within = within
        return virtual_offset

    def tell(self):
        return (self._block_cstart << 16) | self._within

    def read(self, size=-1):
        if size == 0:
            return b""
        chunks = []
        remaining = size
        while True:
            if self._within < len(self._buffer):
                if remaining < 0:
                    chunks.append(self._buffer[self._within :])
                    self._within = len(self._buffer)
                else:
                    take = min(remaining, len(self._buffer) - self._within)
                    chunks.append(self._buffer[self._within : self._within + take])
                    self._within += take
                    remaining -= take
                    if remaining == 0:
                        break
            if not self._load_block(self._next_cstart):
                break
            if len(self._buffer) == 0:
                # Could be empty intermediate block or EOF block; keep stepping until true EOF
                continue
        return b"".join(chunks)

    def readline(self):
        chunks = []
        while True:
            if self._within < len(self._buffer):
                nl = self._buffer.find(b"\n", self._within)
                if nl != -1:
                    chunks.append(self._buffer[self._within : nl + 1])
                    self._within = nl + 1
                    break
                chunks.append(self._buffer[self._within :])
                self._within = len(self._buffer)
            if not self._load_block(self._next_cstart):
                break
        return b"".join(chunks)

    def __iter__(self):
        return self

    def __next__(self):
        line = self.readline()
        if not line:
            raise StopIteration
        return line

    def close(self):
        self._cache.clear()
        if self._handle is not None:
            self._handle.close()
            self._handle = None
