# pylint: disable=R0913, R0914, C0301
"""
KaiIndex: BSD-3-Clause Rust-accelerated FASTA and BGZF indexing and slicing
compatible with pyfaidx (mdshw5/pyfaidx v0.9.3) and samtools faidx.

Fasta file -> Faidx -> Fasta -> FastaRecord -> Sequence
Bounded-RAM streaming -> ChunkedFasta / Fasta.windowed_iter
"""

from __future__ import annotations

import bisect
import datetime
import os
import re
import shutil
import string
import struct
import warnings
from collections import OrderedDict, namedtuple
from importlib.metadata import PackageNotFoundError, version as _pkg_version
from itertools import islice, zip_longest
from math import ceil
from os.path import getmtime
from tempfile import TemporaryFile
from threading import Lock

try:
    import fsspec
except ImportError:
    fsspec = None

try:
    from . import _rust_core
except ImportError:
    _rust_core = None

from ._bgzf_py import PyBgzfReader, scan_bgzf_blocks_py

try:
    __version__ = _pkg_version("kaiindex")
except PackageNotFoundError:
    __version__ = "0.1.0rc2"

DEFAULT_CACHE_BYTES = 16 * 1024 * 1024  # 16 MiB high-tier API default (RAM-aware policy overrides on low/moderate hosts)

dna_bases = re.compile(r"([ACTGNactgnYRWSKMDVHBXyrwskmdvhbx]+)")


def _identity_key_fn(x):
    return x


def _true_filt_fn(x):
    return True


def _force_python_enabled() -> bool:
    val = os.environ.get("KAIINDEX_FORCE_PYTHON", "").strip().lower()
    return val in ("1", "true", "yes", "on")


def _use_rust() -> bool:
    return _rust_core is not None and not _force_python_enabled()


def _detect_host_memory_python() -> tuple[int, int, int | None]:
    """Pure-Python fallback host/cgroup memory detector when Rust core is disabled."""
    gib = 1024 ** 3
    total = 8 * gib
    avail = 2 * gib
    cg_limit = None
    if os.path.exists("/proc/meminfo"):
        try:
            mem = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        mem[parts[0]] = int(parts[1]) * 1024
            if "MemTotal:" in mem:
                total = mem["MemTotal:"]
                avail = min(total, mem.get("MemAvailable:", mem.get("MemFree:", total // 2)))
        except OSError:
            pass
        for lim_path, cur_path in (
            ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
            ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
        ):
            if os.path.exists(lim_path):
                try:
                    raw = open(lim_path, "r", encoding="utf-8").read().strip()
                    if raw.isdigit():
                        val = int(raw)
                        if 0 < val < (1 << 60) and val < total:
                            cg_limit = val if cg_limit is None else min(cg_limit, val)
                            total = min(total, val)
                            if os.path.exists(cur_path):
                                used = int(open(cur_path, "r", encoding="utf-8").read().strip())
                                avail = min(avail, max(0, val - used), total)
                            else:
                                avail = min(avail, total)
                except (OSError, ValueError):
                    pass
    elif hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_sz = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_sz > 0:
                total = pages * page_sz
                avail = total // 2
        except (ValueError, OSError):
            pass
    return total, min(avail, total), cg_limit


def memory_profile(memory_budget=None, *, for_cli: bool = False) -> dict:
    """Return the active RAM-aware KaiIndex resource policy.

    Priority order: explicit `memory_budget` > `KAIINDEX_MEMORY_BUDGET` env var >
    automatic host/cgroup RAM detection.
    """
    explicit_bytes = None
    if memory_budget is not None:
        explicit_bytes = parse_memory_budget(memory_budget)

    if _use_rust():
        return dict(_rust_core.memory_profile_native(explicit_bytes, bool(for_cli)))

    # Pure-Python parity computation matching crates/kaiindex-core/src/memory.rs
    source = "auto"
    budget = explicit_bytes
    if budget is not None:
        source = "explicit"
    else:
        env_val = os.environ.get("KAIINDEX_MEMORY_BUDGET", "").strip()
        if env_val:
            budget = parse_memory_budget(env_val)
            source = "env"

    total, avail, cg_limit = _detect_host_memory_python()
    cpus = max(1, os.cpu_count() or 2)
    mib = 1024 ** 2
    gib = 1024 ** 3
    min_cache = 256 * 1024

    if total <= 8 * gib or avail <= 2 * gib:
        host_tier = "low"
    elif total <= 16 * gib or avail <= 6 * gib:
        host_tier = "moderate"
    else:
        host_tier = "high"

    if budget is not None:
        if budget <= 128 * mib:
            tier = "low"
        elif budget <= 512 * mib:
            tier = "low" if host_tier == "low" else "moderate"
        else:
            tier = host_tier
    else:
        tier = host_tier

    if tier == "low":
        if budget is not None:
            api_cache = max(65536, budget) if budget < min_cache else max(min_cache, min(4 * mib, budget // 4))
        else:
            api_cache = max(min_cache, min(4 * mib, avail // 8))
        cli_cache = min(api_cache, 2 * mib)
        cli_chunk, iter_chunk = 256, 256
        bgzf_batch = max(4, min(32, api_cache // 65536))
        max_threads = min(cpus, 2) if (budget is not None and budget <= 4 * mib) else min(cpus, 4)
    elif tier == "moderate":
        api_cache = (
            max(min_cache, min(8 * mib, budget // 4)) if budget is not None else 8 * mib
        )
        cli_cache = min(api_cache, 4 * mib)
        cli_chunk, iter_chunk = 512, 512
        bgzf_batch = 48
        max_threads = min(cpus, 6)
    else:
        api_cache = (
            max(min_cache, min(16 * mib, budget // 4)) if budget is not None else 16 * mib
        )
        cli_cache = min(api_cache, 4 * mib)
        cli_chunk, iter_chunk = 512, 1024
        bgzf_batch = 64
        max_threads = min(cpus, 8)

    return {
        "total_bytes": total,
        "available_bytes": avail,
        "cgroup_limit_bytes": cg_limit,
        "tier": tier,
        "cache_bytes": cli_cache if for_cli else api_cache,
        "api_cache_bytes": api_cache,
        "cli_cache_bytes": cli_cache,
        "cli_chunk_size": cli_chunk,
        "iter_chunk_size": iter_chunk,
        "bgzf_index_batch_blocks": bgzf_batch,
        "max_threads": max_threads,
        "budget_source": source,
        "explicit_budget_bytes": budget,
    }


def backend_info() -> dict:
    """Return metadata describing the active KaiIndex execution backend."""
    if _use_rust():
        meta = dict(_rust_core.backend_metadata())
        meta["active"] = "rust"
        meta["forced_python"] = False
        meta["version"] = __version__
        return meta
    prof = memory_profile()
    return {
        "engine": "python-fallback",
        "abi": "pure-python",
        "crate_version": None,
        "libhts_linked": False,
        "bgzf_engine": "stdlib-zlib",
        "simd_memchr": False,
        "mmap": False,
        "ram_aware": True,
        "tier": prof["tier"],
        "default_cache_bytes": prof["cache_bytes"],
        "max_threads": prof["max_threads"],
        "active": "python",
        "forced_python": _force_python_enabled(),
        "version": __version__,
    }


def parse_memory_budget(value) -> int:
    """Parse a memory budget in bytes from an int or string (e.g. '64M', '128MiB', '1G')."""
    if value is None:
        return DEFAULT_CACHE_BYTES
    if isinstance(value, bool):
        raise ValueError("memory budget must be a positive integer or size string")
    if isinstance(value, int):
        if value <= 0:
            raise ValueError("memory budget must be > 0 bytes")
        return value
    text = str(value).strip()
    m = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*([kKmMgGtT]?i?[bB]?)", text)
    if not m:
        raise ValueError(f"Invalid memory budget specification: {value!r}")
    num = float(m.group(1))
    unit = m.group(2).lower()
    mult = {
        "": 1,
        "b": 1,
        "k": 1024,
        "kb": 1024,
        "kib": 1024,
        "m": 1024 ** 2,
        "mb": 1024 ** 2,
        "mib": 1024 ** 2,
        "g": 1024 ** 3,
        "gb": 1024 ** 3,
        "gib": 1024 ** 3,
        "t": 1024 ** 4,
        "tb": 1024 ** 4,
        "tib": 1024 ** 4,
    }.get(unit)
    if mult is None or num <= 0:
        raise ValueError(f"Invalid memory budget specification: {value!r}")
    return max(65536, int(num * mult))


class KeyFunctionError(ValueError):
    """Raised if the key_function argument is invalid."""


class FastaIndexingError(Exception):
    """Raised if we encounter malformed FASTA that prevents indexing."""


class IndexNotFoundError(IOError):
    """Raised if read_fai cannot open the index file."""


class VcfIndexNotFoundError(IOError):
    """Raised if vcf cannot find a tbi file."""


class FastaNotFoundError(IOError):
    """Raised if the fasta file cannot be opened."""


class FetchError(IndexError):
    """Raised if a request to fetch a FASTA sequence cannot be fulfilled."""


class BedError(ValueError):
    """Indicates a malformed BED entry."""


class RegionError(Exception):
    """A region error occurred."""


class UnsupportedCompressionFormat(IOError):
    """
    Raised when a FASTA file is given with a recognized but unsupported
    compression extension.
    """


class Sequence(object):
    """
    name = FASTA entry name
    seq = FASTA sequence
    start, end = coordinates of subsequence (optional)
    comp = boolean switch for complement property
    """

    def __init__(self, name="", seq="", start=None, end=None, comp=False):
        self.name = name
        self.seq = seq
        self.start = start
        self.end = end
        self.comp = comp
        assert isinstance(name, str)
        assert isinstance(seq, str)

    def __getitem__(self, n):
        if self.start is None or self.end is None or len(self.seq) == 0:
            correction_factor = 0
        elif len(self.seq) == abs(self.end - self.start) + 1:
            correction_factor = -1
        elif len(self.seq) == abs(self.end - self.start):
            correction_factor = 0
        elif len(self.seq) != abs(self.end - self.start):
            raise ValueError(
                "Coordinates (Sequence.start=%s and Sequence.end=%s) imply a different length than Sequence.seq (len=%s). Did you modify Sequence.seq?"
                % (self.start, self.end, len(self.seq))
            )

        if isinstance(n, slice):
            slice_start, slice_stop, slice_step = n.indices(len(self))
            if self.start is None or self.end is None:
                return self.__class__(self.name, self.seq[n], None, None, self.comp)
            self_end, self_start = (self.end, self.start)
            if abs(slice_step) > 1:
                start = None
                end = None
            elif slice_step == -1:
                direction = -1 if self_start > self_end else 1
                start = self_start + direction * (slice_start + 1 + correction_factor)
                end = self_start + direction * (slice_stop + 1)
            else:
                if self_start is not None and self_end is not None and self_start > self_end:
                    start = self_start - slice_start
                    end = self_start - slice_stop - correction_factor
                else:
                    start = self_start + slice_start
                    end = self_start + slice_stop + correction_factor
            return self.__class__(self.name, self.seq[n], start, end, self.comp)
        elif isinstance(n, int):
            if n < 0:
                n = len(self) + n
            if not 0 <= n < len(self):
                raise IndexError("String index out of range")
            return self[n : n + 1]

    def __str__(self):
        return self.seq

    def __neg__(self):
        if _use_rust() and self.start is not None and self.end is not None and len(self.seq) > 0:
            rc_seq = reverse_complement(self.seq)
            return self.__class__(
                self.name, rc_seq, start=self.end, end=self.start, comp=not self.comp
            )
        return self[::-1].complement

    def __repr__(self):
        return "\n".join(["".join([">", self.fancy_name]), self.seq])

    def __len__(self):
        return len(self.seq)

    def __eq__(self, other):
        return str(self) == str(other)

    @property
    def fancy_name(self):
        name = self.name
        if self.start is not None and self.end is not None:
            name = ":".join([name, "-".join([str(self.start), str(self.end)])])
        if self.comp:
            name += " (complement)"
        return name

    @property
    def long_name(self):
        msg = (
            "The `Sequence.long_name` property is deprecated, and will be removed "
            "in future versions. Please use `Sequence.fancy_name` instead."
        )
        warnings.warn(msg, DeprecationWarning, stacklevel=2)
        return self.fancy_name

    @property
    def complement(self):
        comp = self.__class__(
            self.name, complement(self.seq), start=self.start, end=self.end
        )
        comp.comp = not self.comp
        return comp

    @property
    def reverse(self):
        return self[::-1]

    @property
    def orientation(self):
        if self.start < self.end and not self.comp:
            return 1
        elif self.start > self.end and self.comp:
            return -1
        else:
            return None

    @property
    def gc(self):
        g = self.seq.count("G") + self.seq.count("g")
        c = self.seq.count("C") + self.seq.count("c")
        return (g + c) / len(self.seq)

    @property
    def gc_strict(self):
        trim_seq = re.sub(r"[^ACGT]", "", self.seq.upper())
        gc = sum(trim_seq.count(i) for i in ["G", "C"])
        return gc / len(trim_seq)

    @property
    def gc_iupac(self):
        trim_seq = re.sub(r"[^ACGTMRWSYKVHDBN]", "", self.seq.upper())
        gc = sum(trim_seq.count(i) for i in ["S", "C", "G"])
        gc += sum(trim_seq.count(i) for i in ["B", "V"]) * 0.67
        gc += sum(trim_seq.count(i) for i in ["M", "R", "Y", "K"]) * 0.5
        gc += sum(trim_seq.count(i) for i in ["H", "D"]) * 0.33
        gc += trim_seq.count("N") * 0.25
        return gc / len(trim_seq)


class IndexRecord(
    namedtuple("IndexRecord", ["rlen", "offset", "lenc", "lenb", "bend", "prev_bend"])
):
    __slots__ = ()

    def __getitem__(self, key):
        if type(key) == str:
            return getattr(self, key)
        return tuple.__getitem__(self, key)

    def __str__(self):
        return "{rlen:d}\t{offset:d}\t{lenc:d}\t{lenb:d}".format(**self._asdict())

    def __len__(self):
        return self.rlen


class BgzfBlock(namedtuple("BgzfBlock", ["cstart", "clen", "ustart", "ulen"])):
    __slots__ = ()

    def __getitem__(self, key):
        if type(key) == str:
            return getattr(self, key)
        return tuple.__getitem__(self, key)

    def as_bytes(self):
        return struct.pack("<QQ", self.cstart, self.ustart)

    def __lt__(self, other):
        if isinstance(other, BgzfBlock):
            return self.ustart < other.ustart
        elif isinstance(other, (int, float)):
            return self.ustart < other
        return NotImplemented

    def __gt__(self, other):
        if isinstance(other, BgzfBlock):
            return self.ustart > other.ustart
        elif isinstance(other, (int, float)):
            return self.ustart > other
        return NotImplemented

    def __len__(self):
        return self.ulen

    @property
    def empty(self):
        return self.ulen == 0


class Faidx(object):
    """Rust-accelerated drop-in implementation of pyfaidx / samtools faidx indexing."""

    def __init__(
        self,
        filename,
        indexname=None,
        default_seq=None,
        key_function=_identity_key_fn,
        as_raw=False,
        strict_bounds=False,
        read_ahead=None,
        mutable=False,
        split_char=None,
        duplicate_action="stop",
        filt_function=_true_filt_fn,
        one_based_attributes=True,
        read_long_names=False,
        sequence_always_upper=False,
        rebuild=True,
        build_index=True,
        gzi_indexname=None,
        cache_bytes=None,
        memory_budget=None,
        _for_cli=False,
    ):
        self._rust = None
        self.file = None
        if cache_bytes is not None:
            explicit_cache = parse_memory_budget(cache_bytes)
            prof = memory_profile(
                memory_budget if memory_budget is not None else explicit_cache,
                for_cli=_for_cli,
            )
            self._cache_bytes = explicit_cache
        else:
            prof = memory_profile(memory_budget, for_cli=_for_cli)
            self._cache_bytes = prof["cli_cache_bytes"] if _for_cli else prof["cache_bytes"]
        self._memory_policy = prof
        self._max_threads = prof["max_threads"]
        self._bgzf_batch_blocks = prof["bgzf_index_batch_blocks"]
        self._iter_chunk_size = prof["iter_chunk_size"]
        self._cli_chunk_size = prof["cli_chunk_size"]

        if fsspec and isinstance(filename, fsspec.core.OpenFile):
            self.filename = filename.path
            assert getattr(filename, "mode", "rb") == "rb"
            assert getattr(filename, "compression", None) is None
            try:
                self.file = filename.open()
            except IOError:
                raise FastaNotFoundError("Cannot read FASTA from OpenFile %s" % filename)
            self._fs = filename.fs
        elif isinstance(filename, str) or hasattr(filename, "__fspath__"):
            self.filename = str(filename)
            self._fs = None
            if not os.path.exists(self.filename):
                raise FastaNotFoundError("Cannot read FASTA from file %s" % filename)
        else:
            raise TypeError(
                "filename expected str, os.PathLike or fsspec.OpenFile, got: %r" % filename
            )

        if fsspec and isinstance(indexname, fsspec.core.OpenFile):
            self.indexname = indexname.path
            self._fai_fs = indexname.fs
        elif isinstance(indexname, str) or hasattr(indexname, "__fspath__"):
            self.indexname = str(indexname)
            self._fai_fs = None
        elif indexname is None:
            self.indexname = self.filename + ".fai"
            self._fai_fs = self._fs
        else:
            raise TypeError(
                "indexname expected NoneType, str, os.PathLike or fsspec.OpenFile, got: %r"
                % indexname
            )

        lower_name = self.filename.lower()
        if lower_name.endswith((".bgz", ".gz")):
            if fsspec and isinstance(gzi_indexname, fsspec.core.OpenFile):
                self.gzi_indexname = gzi_indexname.path
                self._gzi_fs = gzi_indexname.fs
            elif isinstance(gzi_indexname, str) or hasattr(gzi_indexname, "__fspath__"):
                self.gzi_indexname = str(gzi_indexname)
                self._gzi_fs = None
            elif gzi_indexname is None:
                self.gzi_indexname = self.filename + ".gzi"
                self._gzi_fs = self._fs
            else:
                raise TypeError(
                    "gzi_indexname expected NoneType, str, os.PathLike or fsspec.OpenFile, got: %r"
                    % gzi_indexname
                )
            self._bgzf = True
        elif lower_name.endswith((".bz2", ".zip")):
            raise UnsupportedCompressionFormat(
                "Compressed FASTA is only supported in BGZF format. Use "
                "bgzip to compresss your FASTA."
            )
        else:
            self._bgzf = False
            self.gzi_indexname = None
            self._gzi_fs = None

        self.read_long_names = read_long_names
        self.key_function = key_function
        try:
            key_fn_test = self.key_function("TestingReturnType of_key_function")
            if not isinstance(key_fn_test, str):
                raise KeyFunctionError(
                    "key_function argument should return a string, not {0}".format(
                        type(key_fn_test)
                    )
                )
        except KeyFunctionError:
            raise
        except Exception:
            pass
        self.filt_function = filt_function
        assert duplicate_action in ("stop", "first", "last", "longest", "shortest", "drop")
        self.duplicate_action = duplicate_action
        self.as_raw = as_raw
        self.default_seq = default_seq
        self.strict_bounds = True if self._bgzf else strict_bounds
        self.split_char = split_char
        self.one_based_attributes = one_based_attributes
        self.sequence_always_upper = sequence_always_upper
        self.index = OrderedDict()
        self.gzi_index = []
        self.lock = Lock()
        self.buffer = dict((("seq", None), ("name", None), ("start", None), ("end", None)))
        if not read_ahead or isinstance(read_ahead, int):
            self.read_ahead = read_ahead
        else:
            raise ValueError("read_ahead value must be int, not {0}".format(type(read_ahead)))
        self.mutable = mutable

        self._can_use_rust = (
            _use_rust()
            and self._fs is None
            and self._fai_fs is None
            and self._gzi_fs is None
            and not self.mutable
        )

        # Open Python file handle if we are on the Python fallback / mutable / fsspec path.
        if not self._can_use_rust:
            self._open_python_file_handle()
        else:
            # Verify local file is readable immediately (exact FastaNotFoundError parity).
            try:
                with open(self.filename, "rb"):
                    pass
            except IOError:
                raise FastaNotFoundError("Cannot read FASTA from file %s" % filename)

        with self.lock:
            if self._fai_fs is None:
                index_exists = os.path.exists(self.indexname)
            else:
                index_exists = self._fai_fs.exists(self.indexname)

            if index_exists:
                f_mtime = getmtime_fsspec(self.filename, self._fs)
                i_mtime = getmtime_fsspec(self.indexname, self._fai_fs)
                if f_mtime is None or i_mtime is None:
                    warnings.warn(
                        "for fsspec: %s assuming index is current" % type(self._fs).__name__
                    )
                    index_is_stale = False
                else:
                    index_is_stale = f_mtime > i_mtime
            else:
                index_is_stale = False

            if self._bgzf:
                if self._gzi_fs is None:
                    gzi_exists = os.path.exists(self.gzi_indexname)
                else:
                    gzi_exists = self._gzi_fs.exists(self.gzi_indexname)
            else:
                gzi_exists = False

            rust_built_fai = None

            if self._can_use_rust and self._bgzf:
                gzi_stale = False
                if gzi_exists:
                    gzi_mtime = getmtime_fsspec(self.gzi_indexname, self._gzi_fs)
                    fa_mtime = getmtime_fsspec(self.filename, self._fs)
                    gzi_stale = gzi_mtime < fa_mtime

                need_fai = (not gzi_exists) or (
                    build_index and (not index_exists or (index_is_stale and rebuild))
                )
                need_gzi = (not gzi_exists) or (gzi_stale and rebuild)

                if need_fai or need_gzi:
                    try:
                        recs_opt, blocks = _rust_core.build_bgzf_indices_native(
                            self.filename,
                            self.indexname if need_fai else None,
                            self.gzi_indexname if need_gzi else None,
                            self._cache_bytes,
                            self._bgzf_batch_blocks,
                            self._max_threads,
                        )
                    except _rust_core.RustUnsupportedCompressionError as exc:
                        raise UnsupportedCompressionFormat(str(exc)) from exc
                    except _rust_core.RustIndexingError as exc:
                        raise FastaIndexingError(str(exc)) from exc
                    if need_fai:
                        rust_built_fai = recs_opt
                        index_exists = True
                        index_is_stale = False
                    self.gzi_index = [BgzfBlock(*b) for b in blocks]
                else:
                    if gzi_stale and not rebuild:
                        warnings.warn(
                            "BGZF Index file {0} is older than FASTA file {1}.".format(
                                self.gzi_indexname, self.filename
                            ),
                            RuntimeWarning,
                        )
                    try:
                        pairs = _rust_core.read_gzi_native(self.gzi_indexname)
                    except _rust_core.RustIndexingError as exc:
                        raise IndexError(str(exc)) from exc
                    self.gzi_index = [BgzfBlock(c, None, u, None) for c, u in pairs]
            else:
                if self._bgzf and not gzi_exists:
                    try:
                        self.build_index()
                    except FastaIndexingError:
                        self._close_handles()
                        raise
                    index_exists = True
                    index_is_stale = False

                if build_index and (not index_exists or (index_is_stale and rebuild)):
                    try:
                        self.build_index()
                    except FastaIndexingError:
                        self._close_handles()
                        raise

                if self._bgzf:
                    if self._gzi_fs is None:
                        gzi_exists = os.path.exists(self.gzi_indexname)
                    else:
                        gzi_exists = self._gzi_fs.exists(self.gzi_indexname)
                    if gzi_exists and getmtime_fsspec(
                        self.gzi_indexname, self._gzi_fs
                    ) >= getmtime_fsspec(self.filename, self._fs):
                        self.read_gzi()
                    elif (
                        gzi_exists
                        and getmtime_fsspec(self.gzi_indexname, self._gzi_fs)
                        < getmtime_fsspec(self.filename, self._fs)
                        and not rebuild
                    ):
                        warnings.warn(
                            "BGZF Index file {0} is older than FASTA file {1}.".format(
                                self.gzi_indexname, self.filename
                            ),
                            RuntimeWarning,
                        )
                        self.read_gzi()
                    else:
                        self.build_gzi()
                        self.write_gzi()

            try:
                self._load_fai_and_init_rust(rust_built_fai)
            except Exception:
                self._close_handles()
                raise

            if index_is_stale and not rebuild:
                warnings.warn(
                    "Index file {0} is older than FASTA file {1}.".format(
                        self.indexname, self.filename
                    ),
                    RuntimeWarning,
                )

    def _open_python_file_handle(self):
        if self.file is None:
            try:
                raw_fh = open(self.filename, "r+b" if self.mutable else "rb")
            except IOError:
                raise FastaNotFoundError("Cannot read FASTA from file %s" % self.filename)
            if self._bgzf:
                try:
                    self.file = PyBgzfReader(raw_fh, cache_bytes=self._cache_bytes)
                except (ValueError, IOError):
                    raw_fh.close()
                    raise UnsupportedCompressionFormat(
                        "Compressed FASTA is only supported in BGZF format. Use "
                        "the samtools bgzip utility (instead of gzip) to "
                        "compress your FASTA. "
                        "For example: gunzip file.fa.gz; bgzip file.fa"
                    )
            else:
                self.file = raw_fh
        elif self._bgzf and not isinstance(self.file, PyBgzfReader):
            try:
                self.file = PyBgzfReader(self.file, cache_bytes=self._cache_bytes)
            except (ValueError, IOError):
                raise UnsupportedCompressionFormat(
                    "Compressed FASTA is only supported in BGZF format. Use "
                    "the samtools bgzip utility (instead of gzip) to "
                    "compress your FASTA. "
                    "For example: gunzip file.fa.gz; bgzip file.fa"
                )

    def _ensure_python_file(self):
        if self.file is None:
            self._open_python_file_handle()

    def _load_fai_and_init_rust(self, prebuilt_records=None):
        is_default_mapping = (
            not self.read_long_names
            and self.split_char is None
            and self.key_function is _identity_key_fn
            and self.filt_function is _true_filt_fn
        )

        if self._can_use_rust and is_default_mapping:
            try:
                raw_recs = (
                    prebuilt_records
                    if prebuilt_records is not None
                    else _rust_core.read_fai_native(self.indexname)
                )
            except OSError as exc:
                raise IndexNotFoundError(
                    "Could not read index file %s" % self.indexname
                ) from exc
            except _rust_core.RustIndexingError as exc:
                raise FastaIndexingError(str(exc)) from exc

            drop_keys = []
            for name, rlen, offset, lenc, lenb, bend, prev_bend in raw_recs:
                rec = IndexRecord(rlen, offset, lenc, lenb, bend, prev_bend)
                if name in self.index:
                    if self.duplicate_action == "stop":
                        raise ValueError('Duplicate key "%s"' % name)
                    elif self.duplicate_action == "first":
                        continue
                    elif self.duplicate_action == "last":
                        self.index[name] = rec
                    elif self.duplicate_action == "longest":
                        if len(rec) > len(self.index[name]):
                            self.index[name] = rec
                    elif self.duplicate_action == "shortest":
                        if len(rec) < len(self.index[name]):
                            self.index[name] = rec
                    elif self.duplicate_action == "drop":
                        if name not in drop_keys:
                            drop_keys.append(name)
                else:
                    self.index[name] = rec
            for dup in drop_keys:
                self.index.pop(dup, None)
        else:
            if self._can_use_rust and self.read_long_names:
                # Open Rust core with raw records so long_name lookup uses Rust mmap/BGZF
                try:
                    raw_recs = (
                        prebuilt_records
                        if prebuilt_records is not None
                        else _rust_core.read_fai_native(self.indexname)
                    )
                except OSError as exc:
                    raise IndexNotFoundError(
                        "Could not read index file %s" % self.indexname
                    ) from exc
                self._init_rust_with_records(raw_recs)
            self.read_fai()

        if self._can_use_rust:
            mapped_recs = [
                (k, rec.rlen, rec.offset, rec.lenc, rec.lenb, rec.bend, rec.prev_bend)
                for k, rec in self.index.items()
            ]
            if self._rust is not None:
                self._rust.set_index(mapped_recs)
            else:
                self._init_rust_with_records(mapped_recs)

    def _init_rust_with_records(self, rust_records):
        try:
            if self._bgzf:
                gzi_pairs = [(b.cstart, b.ustart) for b in self.gzi_index]
                self._rust = _rust_core.RustFaidx.open_bgzf(
                    self.filename,
                    rust_records,
                    gzi_pairs,
                    self._cache_bytes,
                    self._max_threads,
                )
            else:
                self._rust = _rust_core.RustFaidx.open_plain(
                    self.filename,
                    rust_records,
                    self._cache_bytes,
                    self._max_threads,
                )
        except _rust_core.RustUnsupportedCompressionError as exc:
            raise UnsupportedCompressionFormat(str(exc)) from exc

    @property
    def cache_bytes(self) -> int:
        if self._rust is not None:
            return self._rust.cache_bytes
        return self._cache_bytes

    @cache_bytes.setter
    def cache_bytes(self, value) -> None:
        budget = parse_memory_budget(value)
        self._cache_bytes = budget
        if self._rust is not None:
            self._rust.cache_bytes = budget

    def clear_cache(self) -> None:
        self.buffer = dict((("seq", None), ("name", None), ("start", None), ("end", None)))
        if self._rust is not None:
            self._rust.clear_cache()

    def cache_stats(self) -> dict:
        if self._rust is not None:
            return dict(self._rust.cache_stats())
        return {
            "max_bytes": self._cache_bytes,
            "current_bytes": 0,
            "cached_blocks": 0,
            "hits": 0,
            "misses": 0,
            "evictions": 0,
        }

    def __contains__(self, region):
        if not self.buffer["name"]:
            return False
        name, start, end = region
        return (
            self.buffer["name"] == name
            and self.buffer["start"] <= start
            and self.buffer["end"] >= end
        )

    def __repr__(self):
        return 'Faidx("%s")' % (self.filename)

    def _index_as_string(self):
        for k, v in self.index.items():
            yield "{k}\t{v}\n".format(k=k, v=str(v))

    def read_fai(self):
        try:
            with self._open_fai(mode="r") as index:
                prev_bend = 0
                drop_keys = []
                for line in index:
                    line = line.rstrip()
                    if not line:
                        continue
                    rname, rlen, offset, lenc, lenb = line.split("\t")
                    rlen, offset, lenc, lenb = map(int, (rlen, offset, lenc, lenb))
                    newlines = int(ceil(rlen / lenc) * (lenb - lenc)) if lenc else 0
                    bend = offset + newlines + rlen
                    rec = IndexRecord(rlen, offset, lenc, lenb, bend, prev_bend)
                    if self.read_long_names:
                        if self._rust is not None:
                            rname = self._rust.get_long_name(rname)
                        elif self._bgzf:
                            rname = self._long_name_from_bgzf(rec)
                        else:
                            rname = self._long_name_from_index_record(rec)
                    if self.split_char:
                        rname = filter(
                            self.filt_function,
                            self.key_function(rname).split(self.split_char),
                        )
                    else:
                        rname = filter(self.filt_function, [self.key_function(rname)])
                    for key in rname:
                        if key in self.index:
                            if self.duplicate_action == "stop":
                                raise ValueError('Duplicate key "%s"' % key)
                            elif self.duplicate_action == "first":
                                continue
                            elif self.duplicate_action == "last":
                                self.index[key] = rec
                            elif self.duplicate_action == "longest":
                                if len(rec) > len(self.index[key]):
                                    self.index[key] = rec
                            elif self.duplicate_action == "shortest":
                                if len(rec) < len(self.index[key]):
                                    self.index[key] = rec
                            elif self.duplicate_action == "drop":
                                if key not in drop_keys:
                                    drop_keys.append(key)
                        else:
                            self.index[key] = rec
                    prev_bend = bend
            for dup in drop_keys:
                self.index.pop(dup, None)
        except IOError:
            raise IndexNotFoundError("Could not read index file %s" % self.indexname)

    def build_index(self):
        if self._can_use_rust:
            try:
                if self._bgzf:
                    _rust_core.build_bgzf_indices_native(
                        self.filename,
                        self.indexname,
                        None,
                        self._cache_bytes,
                        self._bgzf_batch_blocks,
                        self._max_threads,
                    )
                else:
                    _rust_core.build_plain_fai_native(self.filename, self.indexname)
                return
            except _rust_core.RustUnsupportedCompressionError as exc:
                raise UnsupportedCompressionFormat(str(exc)) from exc
            except _rust_core.RustIndexingError as exc:
                raise FastaIndexingError(str(exc)) from exc

        self._ensure_python_file()
        assert self.file.tell() == 0
        try:
            with Rewind(self.file) as fastafile:
                with TemporaryFile(mode="w+") as indexfile:
                    rname = None
                    offset = 0
                    rlen = 0
                    blen = 0
                    clen = 0
                    bad_lines = []
                    thisoffset = offset
                    valid_entry = False
                    lastline = None
                    for i, line in enumerate(fastafile):
                        line_blen = len(line)
                        line = line.decode()
                        line_clen = len(line.rstrip("\n\r"))
                        lastline = i
                        if rname is None and line[0] != ">":
                            if line[0] == ";" or not line.strip():
                                offset += line_blen
                                continue
                            raise FastaIndexingError(
                                "Unexpected text before the first sequence "
                                "definition line in %s at line %d. Check that "
                                "sequence definition lines start with '>' and "
                                "comment lines with ';'." % (self.filename, i + 1)
                            )
                        if line[0] == ">":
                            valid_entry = check_bad_lines(rname, bad_lines, i - 1)
                            if valid_entry and rname is not None:
                                indexfile.write(
                                    "{0}\t{1:d}\t{2:d}\t{3:d}\t{4:d}\n".format(
                                        rname, rlen, thisoffset, clen, blen
                                    )
                                )
                            elif not valid_entry:
                                raise FastaIndexingError(
                                    "Line length of fasta file is not consistent! "
                                    "Inconsistent line found in >{0} at line {1:n}.".format(
                                        rname, bad_lines[0][0] + 1
                                    )
                                )
                            blen = 0
                            rlen = 0
                            clen = 0
                            bad_lines = []
                            try:
                                rname = line.rstrip("\n\r")[1:].split()[0]
                            except IndexError:
                                raise FastaIndexingError(
                                    "Bad sequence name %s at line %s."
                                    % (line.rstrip("\n\r"), str(i))
                                )
                            offset += line_blen
                            thisoffset = offset
                        else:
                            if not blen:
                                blen = line_blen
                            if not clen:
                                clen = line_clen
                            if line_blen != blen or line_blen == 1:
                                bad_lines.append((i, line_blen))
                            offset += line_blen
                            rlen += line_clen

                    if not valid_entry:
                        raise FastaIndexingError(
                            "The FASTA file %s does not contain a valid sequence. "
                            "Check that sequence definition lines start with '>'." % self.filename
                        )

                    if lastline is not None:
                        valid_entry = check_bad_lines(rname, bad_lines, lastline)
                        if valid_entry:
                            indexfile.write(
                                "{0:s}\t{1:d}\t{2:d}\t{3:d}\t{4:d}\n".format(
                                    rname, rlen, thisoffset, clen, blen
                                )
                            )
                        else:
                            raise FastaIndexingError(
                                "Line length of fasta file is not consistent! "
                                "Inconsistent line found in >{0} at line {1:n}.".format(
                                    rname, bad_lines[0][0] + 1
                                )
                            )

                    indexfile.seek(0)
                    with self._open_fai(mode="w") as target:
                        shutil.copyfileobj(indexfile, target)
        except (IOError, FastaIndexingError) as e:
            if isinstance(e, IOError):
                raise IOError(
                    "%s may not be writable. Please use Fasta(rebuild=False), Faidx(rebuild=False) or kaiindex --no-rebuild."
                    % self.indexname
                )
            elif isinstance(e, FastaIndexingError):
                raise e

    def build_gzi(self):
        """Build the htslib .gzi index format."""
        if self._can_use_rust:
            try:
                blocks = _rust_core.scan_bgzf_gzi_native(self.filename, None)
            except _rust_core.RustUnsupportedCompressionError as exc:
                raise UnsupportedCompressionFormat(str(exc)) from exc
            self.gzi_index = [BgzfBlock(*b) for b in blocks]
            return

        if self._fs is None:
            file_ctx = open(self.filename, "rb")
        else:
            file_ctx = self._fs.open(self.filename, "rb")
        with file_ctx as bgzf_file:
            self.gzi_index = [BgzfBlock(*values) for values in scan_bgzf_blocks_py(bgzf_file)]
        if not self.gzi_index:
            raise IOError("BGZF EOF marker not found. File %s is not a valid BGZF file." % self.filename)
        eof = self.gzi_index.pop()
        if not eof.empty:
            raise IOError(
                "BGZF EOF marker not found. File %s is not a valid BGZF file." % self.filename
            )

    def write_gzi(self):
        non_empty = [b for b in self.gzi_index[1:] if b.ulen is None or b.ulen > 0]
        with self._open_gzi("wb") as bzi_file:
            bzi_file.write(struct.pack("<Q", len(non_empty)))
            for block in non_empty:
                bzi_file.write(block.as_bytes())

    def read_gzi(self):
        if self._can_use_rust:
            try:
                pairs = _rust_core.read_gzi_native(self.gzi_indexname)
            except _rust_core.RustIndexingError as exc:
                raise IndexError(str(exc)) from exc
            self.gzi_index = [BgzfBlock(c, None, u, None) for c, u in pairs]
            return

        with self._open_gzi("rb") as bzi_file:
            hdr = bzi_file.read(8)
            if len(hdr) < 8:
                raise IndexError("Unexpected end of .gzi file. ")
            number_of_blocks = struct.unpack("<Q", hdr)[0]
            self.gzi_index = [BgzfBlock(0, None, 0, None)]
            for _ in range(number_of_blocks):
                pair = bzi_file.read(16)
                if len(pair) < 16:
                    raise IndexError("Unexpected end of .gzi file. ")
                cstart, ustart = struct.unpack("<QQ", pair)
                self.gzi_index.append(BgzfBlock(cstart, None, ustart, None))

    def write_fai(self):
        with self.lock:
            with self._open_fai(mode="w") as outfile:
                for line in self._index_as_string():
                    outfile.write(line)

    def _open_fai(self, mode):
        if self._fai_fs:
            return self._fai_fs.open(self.indexname, mode=mode)
        return open(self.indexname, mode=mode)

    def _open_gzi(self, mode):
        if self._gzi_fs:
            return self._gzi_fs.open(self.gzi_indexname, mode=mode)
        return open(self.gzi_indexname, mode=mode)

    def from_buffer(self, start, end):
        i_start = start - self.buffer["start"]
        i_end = end - self.buffer["start"] + 1
        return self.buffer["seq"][i_start:i_end]

    def fill_buffer(self, name, start, end):
        try:
            seq = self.from_file(name, start, end)
            self.buffer["seq"] = seq
            self.buffer["start"] = start
            self.buffer["end"] = end
            self.buffer["name"] = name
        except FetchError:
            pass

    def fetch(self, name, start, end):
        if self._rust is not None and not self.read_ahead:
            assert start == int(start)
            assert end == int(end)
            s_int = int(start)
            e_int = int(end)
            try:
                if self.as_raw:
                    return self._rust.fetch_raw(
                        name,
                        s_int,
                        e_int,
                        self.strict_bounds,
                        self.default_seq,
                        self.sequence_always_upper,
                        False,
                        False,
                    )
                seq, final_end = self._rust.fetch_with_end(
                    name,
                    s_int,
                    e_int,
                    self.strict_bounds,
                    self.default_seq,
                    self.sequence_always_upper,
                    False,
                    False,
                )
            except _rust_core.RustFetchError as exc:
                raise FetchError(str(exc)) from exc
            out_start = s_int if self.one_based_attributes else s_int - 1
            return Sequence(name=name, start=out_start, end=int(final_end), seq=seq)

        if self.read_ahead and not (name, start, end) in self:
            self.fill_buffer(name, start, end + self.read_ahead)

        if (name, start, end) in self:
            seq = self.from_buffer(start, end)
        else:
            seq = self.from_file(name, start, end)

        return self.format_seq(seq, name, start, end)

    def fetch_many(self, regions, *, one_based=True, rc=False, as_raw=None):
        """Batch-fetch multiple `(name, start, end)` regions.

        When `one_based=True` (default on `Faidx`), intervals are 1-based closed `[start, end]`.
        When `one_based=False`, intervals are 0-based half-open `[start, end)`.
        """
        raw_flag = self.as_raw if as_raw is None else bool(as_raw)
        region_list = [(str(n), int(s), int(e)) for n, s, e in regions]
        if not region_list:
            return []

        if self._rust is not None:
            try:
                seqs = self._rust.fetch_many(
                    region_list,
                    one_based,
                    self.strict_bounds,
                    self.default_seq,
                    self.sequence_always_upper,
                    rc,
                    rc,
                )
            except _rust_core.RustFetchError as exc:
                raise FetchError(str(exc)) from exc
            if raw_flag:
                return seqs
            out = []
            for (name, s, e), seq in zip(region_list, seqs):
                s0 = (s - 1) if one_based else s
                start_attr = (s0 + 1) if self.one_based_attributes else s0
                end_attr = s0 + len(seq)
                if rc and len(seq) > 0:
                    out.append(
                        Sequence(name=name, seq=seq, start=end_attr, end=start_attr, comp=True)
                    )
                else:
                    s_obj = Sequence(
                        name=name, seq=seq, start=start_attr, end=end_attr, comp=False
                    )
                    out.append(-s_obj if rc else s_obj)
            return out

        out = []
        for name, s, e in region_list:
            s1, e1 = (s, e) if one_based else (s + 1, e)
            item = self.fetch(name, s1, e1)
            if rc:
                if isinstance(item, Sequence):
                    item = -item
                else:
                    item = reverse_complement(item)
            if raw_flag and isinstance(item, Sequence):
                out.append(item.seq)
            elif not raw_flag and isinstance(item, str):
                s0 = s1 - 1
                start_attr = s1 if self.one_based_attributes else s0
                end_attr = s0 + len(item)
                out.append(
                    Sequence(
                        name=name,
                        seq=item,
                        start=end_attr if (rc and len(item) > 0) else start_attr,
                        end=start_attr if (rc and len(item) > 0) else end_attr,
                        comp=rc,
                    )
                )
            else:
                out.append(item)
        return out

    def iter_fetch_many(
        self, regions, *, chunk_size=None, one_based=True, rc=False, as_raw=None
    ):
        """Stream extracted sequences in RAM-bounded chunks without holding all results in memory.

        Defaults `chunk_size` to the active RAM-tier size (`256` low / `512` moderate / `1024` high).
        """
        eff_chunk = self._iter_chunk_size if chunk_size is None else int(chunk_size)
        if eff_chunk <= 0:
            raise ValueError("chunk_size must be a positive integer")
        it = iter(regions)
        while True:
            batch = list(islice(it, eff_chunk))
            if not batch:
                break
            yield from self.fetch_many(batch, one_based=one_based, rc=rc, as_raw=as_raw)

    def from_file(self, rname, start, end, internals=False):
        assert start == int(start)
        assert end == int(end)
        if self._rust is not None and not internals:
            try:
                return self._rust.fetch_raw(
                    rname,
                    int(start),
                    int(end),
                    self.strict_bounds,
                    None,
                    False,
                    False,
                    False,
                )
            except _rust_core.RustFetchError as exc:
                raise FetchError(str(exc)) from exc

        self._ensure_python_file()
        try:
            i = self.index[rname]
        except KeyError:
            raise FetchError(
                "Requested rname {0} does not exist! Please check your FASTA file.".format(rname)
            )
        start0 = start - 1
        if start0 < 0:
            raise FetchError("Requested start coordinate must be greater than 1.")
        seq_len = end - start0

        newlines_before = int((start0 - 1) / i.lenc) if start0 > 0 and i.lenc else 0
        newlines_to_end = int(end / i.lenc) if i.lenc else 0
        newlines_inside = newlines_to_end - newlines_before
        newline_blen = i.lenb - i.lenc
        seq_blen = (newlines_inside * newline_blen) + seq_len
        bstart = i.offset + (newlines_before * newline_blen) + start0
        if seq_blen < 0 and self.strict_bounds:
            raise FetchError(
                "Requested coordinates start={0:n} end={1:n} are invalid.\n".format(start, end)
            )
        elif end > i.rlen and self.strict_bounds:
            if self._bgzf:
                raise FetchError(
                    "Requested end coordinate {0:n} outside of {1}. "
                    "strict_bounds=False is incompatible with BGZF compressed files.\n".format(
                        end, rname
                    )
                )
            raise FetchError(
                "Requested end coordinate {0:n} outside of {1}.\n".format(end, rname)
            )

        with self.lock:
            if bstart + seq_blen > i.bend and not self.strict_bounds:
                seq_blen = i.bend - bstart
            if seq_blen > 0:
                if self._bgzf:
                    self.file.seek(self._bgzf_virtual_offset(bstart))
                else:
                    self.file.seek(bstart)
                seq = self.file.read(seq_blen).decode()
            else:
                seq = ""

        if not internals:
            return seq.replace("\n", "").replace("\r", "")
        else:
            return (seq, locals())

    def format_seq(self, seq, rname, start, end):
        start0 = start - 1
        if len(seq) < end - start0 and self.default_seq:
            pad_len = end - start0 - len(seq)
            seq = "".join([seq, pad_len * self.default_seq])
        else:
            end = start0 + len(seq)

        if self.sequence_always_upper:
            seq = seq.upper()

        if not self.one_based_attributes:
            start = start0

        if self.as_raw:
            return seq
        else:
            return Sequence(name=rname, start=int(start), end=int(end), seq=seq)

    def to_file(self, rname, start, end, seq):
        if not self.mutable:
            raise IOError(
                "Write attempted for immutable Faidx instance. Set mutable=True to modify original FASTA."
            )
        elif self.mutable and self._fs:
            raise NotImplementedError(
                "Writing to mutable instances is not implemented for fsspec objects."
            )
        file_seq, internals = self.from_file(rname, start, end, internals=True)

        with self.lock:
            line_breaks = file_seq.splitlines(keepends=True)
            sequence_length = sum(len(line.rstrip("\r\n")) for line in line_breaks)
            if len(seq) != sequence_length:
                raise IOError(
                    "Specified replacement sequence needs to have the same length as original."
                )
            else:
                if "\r\n" in file_seq:
                    newline_char = "\r\n"
                elif "\r" in file_seq:
                    newline_char = "\r"
                else:
                    newline_char = "\n"
                self.file.seek(internals["bstart"])
                if internals["newlines_inside"] == 0:
                    self.file.write(seq.encode())
                else:
                    lines = file_seq.split(newline_char)
                    offset = 0
                    replacement = []
                    for line in lines:
                        replacement.append(seq[offset : offset + len(line)])
                        offset += len(line)
                    self.file.write(newline_char.join(replacement).encode())
                self.file.flush()
                self.buffer["name"] = None

    def get_long_name(self, rname):
        if self._rust is not None:
            return self._rust.get_long_name(rname)
        index_record = self.index[rname]
        if self._bgzf:
            return self._long_name_from_bgzf(index_record)
        return self._long_name_from_index_record(index_record)

    def _long_name_from_index_record(self, index_record):
        self._ensure_python_file()
        prev_bend = index_record.prev_bend
        defline_end = index_record.offset
        self.file.seek(prev_bend)
        return _defline_from_chunk(self.file.read(defline_end - prev_bend).decode())

    def _bgzf_virtual_offset(self, offset):
        insertion_i = bisect.bisect_right(self.gzi_index, offset)
        start_block = self.gzi_index[max(0, insertion_i - 1)]
        within_block_offset = offset - start_block.ustart
        return make_virtual_offset(start_block.cstart, within_block_offset)

    def _long_name_from_bgzf(self, index_record):
        self._ensure_python_file()
        offset_to_seq = index_record.offset
        prev_bend = index_record.prev_bend
        self.file.seek(self._bgzf_virtual_offset(prev_bend))
        defline_length = offset_to_seq - prev_bend
        return _defline_from_chunk(self.file.read(defline_length).decode())

    def _close_handles(self):
        if getattr(self, "_rust", None) is not None:
            self._rust.close()
            self._rust = None
        if getattr(self, "file", None) is not None:
            try:
                self.file.close()
            except Exception:
                pass
            self.file = None

    def close(self):
        self.__exit__()

    def __del__(self):
        self.__exit__()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self._close_handles()


class FastaRecord(object):
    __slots__ = ["name", "_fa"]

    def __init__(self, name, fa):
        self.name = name
        self._fa = fa

    def __getitem__(self, n):
        """Return sequence from region [start, end) (0-based, end-exclusive)."""
        faidx = self._fa.faidx
        rust = faidx._rust
        if type(n) is slice:
            step = n.step
            if step is None or step == 1:
                start = n.start
                stop = n.stop
                if start is None:
                    start = 0
                elif start < 0:
                    start += faidx.index[self.name].rlen
                if stop is None:
                    stop = faidx.index[self.name].rlen
                elif stop < 0:
                    stop += faidx.index[self.name].rlen
                if rust is not None and not faidx.read_ahead and type(self._fa) is Fasta:
                    try:
                        if faidx.as_raw:
                            return rust.fetch_raw(
                                self.name,
                                int(start) + 1,
                                int(stop),
                                faidx.strict_bounds,
                                faidx.default_seq,
                                faidx.sequence_always_upper,
                                False,
                                False,
                            )
                        seq_str, final_end = rust.fetch_with_end(
                            self.name,
                            int(start) + 1,
                            int(stop),
                            faidx.strict_bounds,
                            faidx.default_seq,
                            faidx.sequence_always_upper,
                            False,
                            False,
                        )
                    except _rust_core.RustFetchError as exc:
                        raise FetchError(str(exc)) from exc
                    s_int = int(start) + 1
                    out_start = s_int if faidx.one_based_attributes else s_int - 1
                    end_int = int(final_end)
                    if len(seq_str) == 0 and out_start > end_int:
                        end_int = out_start
                    return Sequence(name=self.name, start=out_start, end=end_int, seq=seq_str)
                seq = self._fa.get_seq(self.name, start + 1, stop)
                if (
                    isinstance(seq, Sequence)
                    and len(seq.seq) == 0
                    and seq.start is not None
                    and seq.end is not None
                    and seq.start > seq.end
                ):
                    seq.end = seq.start
                return seq
            if step < 0:
                start, stop, step = n.indices(len(self))
                if start <= stop:
                    return self._fa.get_seq(self.name, 1, 0)[::step]
                return self._fa.get_seq(self.name, stop + 2, start + 1)[::step]
            start = 0 if n.start is None else (n.start + len(self) if n.start < 0 else n.start)
            stop = len(self) if n.stop is None else (n.stop + len(self) if n.stop < 0 else n.stop)
            return self._fa.get_seq(self.name, start + 1, stop)[::step]
        elif isinstance(n, int):
            if n < 0:
                n = len(self) + n
            return self._fa.get_seq(self.name, n + 1, n + 1)

    def windowed_iter(self, window_size=1_000_000, overlap=0, start=0, end=None, as_raw=None):
        """Yield `(win_start, win_end, seq)` tiles across this record with bounded RAM."""
        return self._fa.windowed_iter(
            self.name,
            window_size=window_size,
            overlap=overlap,
            start=start,
            end=end,
            as_raw=as_raw,
        )

    def __iter__(self):
        line_len = self._fa.faidx.index[self.name].lenc
        if line_len <= 0 or len(self) == 0:
            return
        start = 0
        total = len(self)
        while True:
            end = start + line_len
            if end < total:
                yield self[start:end]
            else:
                yield self[start:]
                return
            start += line_len

    def __reversed__(self):
        line_len = self._fa.faidx.index[self.name].lenc
        if line_len <= 0 or len(self) == 0:
            return
        last_line = len(self) % line_len
        if last_line == 0:
            last_line = line_len
        end = len(self)
        start = end - last_line
        while True:
            if start > 0:
                yield self[start:end][::-1]
            else:
                yield self[:end][::-1]
                return
            if end == len(self):
                end -= last_line
            else:
                end -= line_len
            start = end - line_len

    def __repr__(self):
        return 'FastaRecord("%s")' % (self.name)

    def __len__(self):
        return self._fa.faidx.index[self.name].rlen

    @property
    def unpadded_len(self):
        length = len(self)
        if length == 0:
            return 0
        stop = False
        for line in iter(self):
            if stop:
                break
            if isinstance(line, Sequence):
                line = line.seq
            for base in line.upper():
                if base == "N":
                    length -= 1
                else:
                    stop = True
                    break
        if length == 0:
            return 0
        stop = False
        for line in reversed(self):
            if stop:
                break
            if isinstance(line, Sequence):
                line = line.seq
            for base in line.upper():
                if base == "N":
                    length -= 1
                else:
                    stop = True
                    break
        return length

    def __str__(self):
        return str(self[:])

    @property
    def variant_sites(self):
        if isinstance(self._fa, FastaVariant):
            return tuple(pos for pos, _ in self._fa._snp_variants(self.name, 0, len(self)))
        else:
            raise NotImplementedError("variant_sites() only valid for FastaVariant.")

    @property
    def long_name(self):
        return self._fa.faidx.get_long_name(self.name)

    @property
    def __array_interface__(self):
        return {
            "shape": (len(self),),
            "typestr": "|S1",
            "version": 3,
            "data": memoryview(str(self).encode("ascii")),
        }


class MutableFastaRecord(FastaRecord):
    def __init__(self, name, fa):
        super(MutableFastaRecord, self).__init__(name, fa)
        if self._fa.faidx._bgzf:
            raise UnsupportedCompressionFormat(
                "BGZF compressed FASTA is not supported for MutableFastaRecord. "
                "Please decompress your FASTA file."
            )

    def __setitem__(self, n, value):
        try:
            if isinstance(n, slice):
                start, stop, step = n.start, n.stop, n.step
                if step:
                    raise IndexError("Step operator is not implemented.")
                if not start:
                    start = 0
                if stop is None:
                    stop = len(self)
                if stop < 0:
                    stop = len(self) + stop
                if start < 0:
                    start = len(self) + start
                self._fa.faidx.to_file(self.name, start + 1, stop, value)
            elif isinstance(n, int):
                if n < 0:
                    n = len(self) + n
                return self._fa.faidx.to_file(self.name, n + 1, n + 1, value)
        except (FetchError, IOError):
            raise


class Fasta(object):
    def __init__(
        self,
        filename,
        indexname=None,
        default_seq=None,
        key_function=_identity_key_fn,
        as_raw=False,
        strict_bounds=False,
        read_ahead=None,
        mutable=False,
        split_char=None,
        filt_function=_true_filt_fn,
        one_based_attributes=True,
        read_long_names=False,
        duplicate_action="stop",
        sequence_always_upper=False,
        rebuild=True,
        build_index=True,
        gzi_indexname=None,
        cache_bytes=None,
        memory_budget=None,
        _for_cli=False,
    ):
        self.mutable = mutable
        self.faidx = Faidx(
            filename,
            indexname=indexname,
            gzi_indexname=gzi_indexname,
            key_function=key_function,
            as_raw=as_raw,
            default_seq=default_seq,
            strict_bounds=strict_bounds,
            read_ahead=read_ahead,
            mutable=mutable,
            split_char=split_char,
            filt_function=filt_function,
            one_based_attributes=one_based_attributes,
            read_long_names=read_long_names,
            duplicate_action=duplicate_action,
            sequence_always_upper=sequence_always_upper,
            rebuild=rebuild,
            build_index=build_index,
            cache_bytes=cache_bytes,
            memory_budget=memory_budget,
            _for_cli=_for_cli,
        )
        self.filename = self.faidx.filename
        _record_constructor = MutableFastaRecord if self.mutable else FastaRecord
        self.records = OrderedDict(
            [(rname, _record_constructor(rname, self)) for rname in self.faidx.index.keys()]
        )

    @property
    def cache_bytes(self) -> int:
        return self.faidx.cache_bytes

    @cache_bytes.setter
    def cache_bytes(self, value) -> None:
        self.faidx.cache_bytes = value

    def clear_cache(self) -> None:
        self.faidx.clear_cache()

    def cache_stats(self) -> dict:
        return self.faidx.cache_stats()

    def __contains__(self, rname):
        return rname in self.faidx.index

    def __getitem__(self, rname):
        if isinstance(rname, int):
            try:
                rname = next(islice(self.records.keys(), rname, None))
            except StopIteration:
                raise IndexError("Index {0} out of range for {1}.".format(rname, self.filename))
        if not isinstance(rname, str):
            raise TypeError(
                "Record name must be a string, not {0}.".format(type(rname).__name__)
            )
        try:
            return self.records[rname]
        except KeyError:
            raise KeyError("{0} not in {1}.".format(rname, self.filename))

    def __repr__(self):
        return 'Fasta("%s")' % (self.filename)

    def __iter__(self):
        return iter(self.records.values())

    def __len__(self):
        return sum(len(record) for record in self)

    def get_seq(self, name, start, end, rc=False):
        """Return a sequence by record name and 1-based closed interval [start, end]."""
        if rc and self.faidx._rust is not None and not self.faidx.read_ahead:
            assert start == int(start)
            assert end == int(end)
            s_int = int(start)
            e_int = int(end)
            try:
                if self.faidx.as_raw:
                    return self.faidx._rust.fetch_raw(
                        name,
                        s_int,
                        e_int,
                        self.faidx.strict_bounds,
                        self.faidx.default_seq,
                        self.faidx.sequence_always_upper,
                        True,
                        True,
                    )
                seq, final_end = self.faidx._rust.fetch_with_end(
                    name,
                    s_int,
                    e_int,
                    self.faidx.strict_bounds,
                    self.faidx.default_seq,
                    self.faidx.sequence_always_upper,
                    True,
                    True,
                )
            except _rust_core.RustFetchError as exc:
                raise FetchError(str(exc)) from exc
            start_attr = s_int if self.faidx.one_based_attributes else s_int - 1
            if len(seq) > 0:
                return Sequence(
                    name=name, start=int(final_end), end=int(start_attr), seq=seq, comp=True
                )
            return -Sequence(name=name, start=int(start_attr), end=int(final_end), seq="")

        seq = self.faidx.fetch(name, start, end)
        if rc:
            if self.faidx.as_raw:
                return reverse_complement(seq)
            return -seq
        return seq

    def fetch_many(self, regions, *, one_based=False, rc=False, as_raw=None):
        """Batch-fetch `(chrom, start, end)` regions in original order.

        By default `one_based=False` (0-based half-open `[start, end)`, matching Python
        slicing and BED intervals). Pass `one_based=True` for 1-based closed `[start, end]`.
        """
        return self.faidx.fetch_many(regions, one_based=one_based, rc=rc, as_raw=as_raw)

    def iter_fetch_many(
        self, regions, *, chunk_size=None, one_based=False, rc=False, as_raw=None
    ):
        """Stream `(chrom, start, end)` extractions in RAM-bounded chunks.

        Defaults `chunk_size` to the active RAM-tier size (`256` low / `512` moderate / `1024` high).
        By default `one_based=False` (0-based half-open `[start, end)`).
        """
        return self.faidx.iter_fetch_many(
            regions, chunk_size=chunk_size, one_based=one_based, rc=rc, as_raw=as_raw
        )

    def fetch_bed(self, bed_path, *, rc=False, as_raw=None):
        """Batch-fetch all valid regions from a BED file in original order."""
        regions = []
        with open(bed_path, "r", encoding="utf-8") as fh:
            for line in fh:
                rname, start, end = bed_split(line)
                if rname is not None:
                    regions.append((rname, start, end))
        return self.fetch_many(regions, one_based=False, rc=rc, as_raw=as_raw)

    def windowed_iter(
        self,
        chrom,
        window_size=1_000_000,
        overlap=0,
        start=0,
        end=None,
        as_raw=None,
    ):
        """Yield `(win_start, win_end, seq)` windows across `chrom` with bounded RAM.

        Coordinates are 0-based half-open `[win_start, win_end)`. Callers iterate over
        windows directly without ever materializing an entire chromosome in memory.
        """
        if window_size <= 0:
            raise ValueError("window_size must be a positive integer")
        if overlap < 0 or overlap >= window_size:
            raise ValueError("overlap must satisfy 0 <= overlap < window_size")
        if chrom not in self.faidx.index:
            raise KeyError("{0} not in {1}.".format(chrom, self.filename))
        rec = self.faidx.index[chrom]
        rlen = rec.rlen
        cur = max(0, int(start))
        stop = rlen if end is None else min(rlen, int(end))
        if cur >= stop:
            return
        step = window_size - overlap
        raw_flag = self.faidx.as_raw if as_raw is None else bool(as_raw)
        while cur < stop:
            win_end = min(cur + window_size, stop)
            if self.faidx._rust is not None and not self.faidx.read_ahead:
                try:
                    seq_str, final_end = self.faidx._rust.fetch_with_end(
                        chrom,
                        cur + 1,
                        win_end,
                        self.faidx.strict_bounds,
                        self.faidx.default_seq,
                        self.faidx.sequence_always_upper,
                        False,
                        False,
                    )
                except _rust_core.RustFetchError as exc:
                    raise FetchError(str(exc)) from exc
                if raw_flag:
                    payload = seq_str
                else:
                    start_attr = (cur + 1) if self.faidx.one_based_attributes else cur
                    payload = Sequence(
                        name=chrom, start=start_attr, end=int(final_end), seq=seq_str
                    )
            else:
                fetched = self.faidx.fetch(chrom, cur + 1, win_end)
                if raw_flag:
                    payload = fetched if isinstance(fetched, str) else fetched.seq
                else:
                    if isinstance(fetched, Sequence):
                        payload = fetched
                    else:
                        start_attr = (cur + 1) if self.faidx.one_based_attributes else cur
                        payload = Sequence(
                            name=chrom, start=start_attr, end=win_end, seq=fetched
                        )
            yield (cur, win_end, payload)
            if win_end >= stop:
                break
            cur += step

    def get_spliced_seq(self, name, intervals, rc=False):
        chunks = [self.get_seq(name, s, e) for s, e in intervals]
        if rc:
            seq = "".join([(-chunk).seq for chunk in chunks[::-1]])
        else:
            seq = "".join([chunk.seq for chunk in chunks])
        return Sequence(name=name, seq=seq, start=None, end=None)

    def keys(self):
        return self.records.keys()

    def values(self):
        return self.records.values()

    def items(self):
        return self.records.items()

    def close(self):
        self.__exit__()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.faidx.__exit__(*args)


class ChunkedRecord:
    """Bounded-RAM slice view for a single chromosome inside `ChunkedFasta`."""

    __slots__ = ("name", "_parent")

    def __init__(self, name: str, parent: "ChunkedFasta"):
        self.name = name
        self._parent = parent

    def __len__(self) -> int:
        return self._parent.chrom_length(self.name)

    def __getitem__(self, key):
        rlen = len(self)
        if isinstance(key, int):
            idx = key + rlen if key < 0 else key
            if not 0 <= idx < rlen:
                raise IndexError("Index out of range")
            return self._parent.fetch(self.name, idx, idx + 1)
        if isinstance(key, slice):
            start, stop, step = key.indices(rlen)
            if step == 1:
                return self._parent.fetch(self.name, start, stop)
            if step > 0:
                return self._parent.fetch(self.name, start, stop)[::step]
            if start <= stop:
                return ""
            return self._parent.fetch(self.name, stop + 1, start + 1)[::-1][:: -step]
        raise TypeError("ChunkedRecord indices must be int or slice")

    def windowed_iter(self, window_size=None, overlap=None, start=0, end=None):
        return self._parent.windowed_iter(
            self.name,
            window_size=window_size,
            overlap=overlap,
            start=start,
            end=end,
        )


class ChunkedFasta:
    """Bounded-RAM windowed FASTA reader that avoids whole-chromosome materialization.

    Maintains a single active sliding chunk buffer (bounded by `chunk_size`) plus the
    underlying bounded-RAM BGZF LRU block cache (`cache_bytes` / `memory_budget`).
    """

    def __init__(
        self,
        filename,
        chunk_size: int = 1_000_000,
        overlap: int = 0,
        cache_bytes=None,
        memory_budget=None,
        **fasta_kwargs,
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")
        budget = memory_profile(memory_budget)["cache_bytes"] if cache_bytes is None else parse_memory_budget(cache_bytes)
        self.chunk_size = int(chunk_size)
        self.overlap = int(overlap)
        fasta_kwargs["as_raw"] = True
        if cache_bytes is not None:
            fasta_kwargs["cache_bytes"] = budget
        elif memory_budget is not None:
            fasta_kwargs["memory_budget"] = memory_budget
        self.fasta = Fasta(filename, **fasta_kwargs)
        self.filename = self.fasta.filename
        self._buf_chrom = None
        self._buf_start = 0
        self._buf_end = 0
        self._buf_seq = ""

    @property
    def cache_bytes(self) -> int:
        return self.fasta.cache_bytes

    @cache_bytes.setter
    def cache_bytes(self, value) -> None:
        self.fasta.cache_bytes = value

    def clear_cache(self) -> None:
        self._buf_chrom = None
        self._buf_start = 0
        self._buf_end = 0
        self._buf_seq = ""
        self.fasta.clear_cache()

    def cache_stats(self) -> dict:
        stats = self.fasta.cache_stats()
        stats["active_chunk_bytes"] = len(self._buf_seq)
        stats["chunk_size"] = self.chunk_size
        return stats

    def keys(self):
        return self.fasta.keys()

    def __contains__(self, chrom: str) -> bool:
        return chrom in self.fasta

    def __len__(self) -> int:
        return len(self.fasta)

    def chrom_length(self, chrom: str) -> int:
        return self.fasta.faidx.index[chrom].rlen

    def __getitem__(self, chrom: str) -> ChunkedRecord:
        if chrom not in self.fasta:
            raise KeyError("{0} not in {1}.".format(chrom, self.filename))
        return ChunkedRecord(chrom, self)

    def fetch(self, chrom: str, start: int, end: int, rc: bool = False) -> str:
        """Fetch 0-based half-open `[start, end)` slice using the bounded chunk cache."""
        if chrom not in self.fasta.faidx.index:
            raise FetchError(
                "Requested rname {0} does not exist! Please check your FASTA file.".format(chrom)
            )
        rlen = self.fasta.faidx.index[chrom].rlen
        s = max(0, int(start))
        e = min(rlen, int(end))
        if s >= e:
            return ""
        span = e - s
        if (
            self._buf_chrom == chrom
            and self._buf_start <= s
            and e <= self._buf_end
        ):
            seq = self._buf_seq[s - self._buf_start : e - self._buf_start]
            return reverse_complement(seq) if rc else seq

        if span > self.chunk_size:
            # Direct bounded fetch without storing an oversized buffer in the chunk slot
            return self.fasta.get_seq(chrom, s + 1, e, rc=rc)

        # Center or forward-align a single `chunk_size` window to serve nearby queries
        win_start = max(0, s - self.overlap)
        win_end = min(rlen, max(e, win_start + self.chunk_size))
        self._buf_seq = self.fasta.get_seq(chrom, win_start + 1, win_end, rc=False)
        self._buf_chrom = chrom
        self._buf_start = win_start
        self._buf_end = win_start + len(self._buf_seq)
        seq = self._buf_seq[s - self._buf_start : e - self._buf_start]
        return reverse_complement(seq) if rc else seq

    def windowed_iter(self, chrom: str, window_size=None, overlap=None, start=0, end=None):
        """Yield `(win_start, win_end, seq_str)` across `chrom` with bounded RAM."""
        ws = self.chunk_size if window_size is None else int(window_size)
        ov = self.overlap if overlap is None else int(overlap)
        return self.fasta.windowed_iter(
            chrom, window_size=ws, overlap=ov, start=start, end=end, as_raw=True
        )

    def close(self) -> None:
        self.clear_cache()
        self.fasta.close()

    def __enter__(self) -> "ChunkedFasta":
        return self

    def __exit__(self, *args) -> None:
        self.close()


class FastaVariant(Fasta):
    """Return consensus sequence from FASTA and VCF inputs."""

    expr = set((">", "<", "=", "!"))

    def __init__(
        self,
        filename,
        vcf_file,
        sample=None,
        het=True,
        hom=True,
        call_filter=None,
        indels=False,
        **kwargs,
    ):
        super(FastaVariant, self).__init__(filename, **kwargs)
        try:
            import vcf
        except ImportError:
            raise ImportError("PyVCF3 must be installed for FastaVariant.")
        if call_filter is not None:
            try:
                key, expr, value = call_filter.split()
            except IndexError:
                raise ValueError("call_filter must be a string in the format 'XX <>!= NN'")
            assert all([x in self.expr for x in list(expr)])
            assert all([x in string.ascii_uppercase for x in list(key)])
            assert all([x in string.printable for x in list(value)])
            self.filter = "sample['{key}'] {expr} {value}".format(**locals())
        else:
            self.filter = "True"
        self._has_filter = call_filter is not None
        if os.path.exists(vcf_file):
            self.vcf = vcf.Reader(filename=vcf_file)
        else:
            raise IOError("File {0} does not exist.".format(vcf_file))
        if not os.path.exists(vcf_file + ".tbi"):
            raise VcfIndexNotFoundError("File {0} has not tabix index.".format(vcf_file))
        if sample is not None:
            self.sample = sample
        else:
            self.sample = self.vcf.samples[0]
            if len(self.vcf.samples) > 1 and sample is None:
                warnings.warn("Using sample {0} genotypes.".format(self.sample), RuntimeWarning)
        if het and hom:
            self.gt_type = set((1, 2))
        elif het:
            self.gt_type = set((1,))
        elif hom:
            self.gt_type = set((2,))
        else:
            self.gt_type = set()
        self.indels = indels

    def __repr__(self):
        return 'FastaVariant("%s", "%s", gt="%s")' % (
            self.filename,
            self.vcf.filename,
            str(self.gt_type),
        )

    @staticmethod
    def _called_alt_index(sample):
        return min(
            (int(allele) for allele in sample.gt_alleles if allele not in (None, "0")),
            default=0,
        )

    @staticmethod
    def _is_anchored_indel(ref, alt):
        ref_upper = ref.upper()
        alt_upper = alt.upper()
        if len(ref_upper) == len(alt_upper):
            return False
        return alt_upper.startswith(ref_upper) or ref_upper.startswith(alt_upper)

    def _snp_variants(self, name, start, end):
        try:
            variants = self.vcf.fetch(name, start, end)
        except ValueError:
            if self.vcf._tabix is not None and name not in self.vcf._tabix.contigs:
                return
            raise

        for record in variants:
            if not record.is_snp:
                continue
            sample = record.genotype(self.sample)
            if sample.gt_type in self.gt_type and (not self._has_filter or eval(self.filter)):
                allele_index = self._called_alt_index(sample)
                if allele_index:
                    yield record.POS, str(record.ALT[allele_index - 1])

    def _get_seq_snps(self, name, start, end):
        seq = self.faidx.fetch(name, start, end)
        text = seq if self.faidx.as_raw else seq.seq
        window_length = end - start + 1
        try:
            sequence = bytearray(text, "latin-1")
        except UnicodeEncodeError:
            sequence = list(text)
            for pos, alt in self._snp_variants(name, start - 1, end):
                i = pos - start
                sequence[i : i + len(alt)] = alt
            final = "".join(sequence[:window_length])
        else:
            for pos, alt in self._snp_variants(name, start - 1, end):
                i = pos - start
                sequence[i : i + len(alt)] = alt.encode("latin-1")
            final = (
                sequence.decode("latin-1")
                if len(sequence) == window_length
                else sequence[:window_length].decode("latin-1")
            )

        if self.faidx.as_raw:
            return final
        else:
            seq.seq = final
            return seq

    def get_seq(self, name, start, end):
        if not self.indels:
            return self._get_seq_snps(name, start, end)
        seq = self.faidx.fetch(name, start, end)
        reference = seq if self.faidx.as_raw else seq.seq
        window_end = start + len(reference) - 1
        parts = []
        cursor = start
        last_ref_end = None
        prev_is_insert = False
        has_indel = False
        try:
            var = self.vcf.fetch(name, start - 1, end)
            for record in var:
                sample = record.genotype(self.sample)
                if sample.gt_type in self.gt_type and (not self._has_filter or eval(self.filter)):
                    ref = str(record.REF)
                    allele_index = self._called_alt_index(sample)
                    if not allele_index:
                        continue
                    alt = str(record.ALT[allele_index - 1])
                    if not re.fullmatch(r"[ACGTRYKMSWBDHVN]+", ref, re.IGNORECASE):
                        continue
                    if not re.fullmatch(r"[ACGTRYKMSWBDHVN]+", alt, re.IGNORECASE):
                        continue

                    ref_start = record.POS
                    ref_end = record.POS + len(ref) - 1
                    if ref_end < start or ref_start > window_end:
                        continue
                    if last_ref_end is not None and ref_start <= last_ref_end:
                        boundary_indel = (
                            ref_start == last_ref_end
                            and not prev_is_insert
                            and self._is_anchored_indel(ref, alt)
                        )
                        if not boundary_indel:
                            continue
                        right = min(ref_end, window_end)
                        if cursor <= right:
                            if len(alt) > len(ref):
                                parts.append(reference[cursor - start : right - start + 1])
                            elif len(alt) < len(ref):
                                alt_start = max(0, cursor - ref_start)
                                alt_end = min(len(alt), window_end - ref_start + 1)
                                if alt_start < alt_end:
                                    parts.append(alt[alt_start:alt_end])
                            cursor = right + 1
                        if len(alt) > len(ref) and ref_end <= window_end:
                            parts.append(alt[len(ref) :])
                        last_ref_end = ref_end
                        prev_is_insert = len(alt) > len(ref)
                        has_indel = True
                        continue

                    last_ref_end = ref_end
                    prev_is_insert = len(alt) > len(ref)
                    left = max(ref_start, start)
                    right = min(ref_end, window_end)
                    parts.append(reference[cursor - start : left - start])
                    alt_start = left - ref_start
                    alt_end = right - ref_start + 1
                    if right == ref_end:
                        alt_end = len(alt)
                    parts.append(alt[alt_start:alt_end])
                    cursor = right + 1
                    has_indel = has_indel or len(ref) != len(alt)
        except ValueError as e:
            if self.vcf._tabix is not None and name not in self.vcf._tabix.contigs:
                pass
            else:
                raise e

        parts.append(reference[cursor - start :])
        final = "".join(parts)
        if self.faidx.as_raw:
            return final
        else:
            if has_indel:
                return Sequence(name=name, seq=final, start=None, end=None)
            else:
                seq.seq = final
                return seq


def _defline_from_chunk(chunk):
    return chunk.rstrip("\r\n").rsplit("\n", 1)[-1].rstrip("\r")[1:]


def wrap_sequence(n, sequence, fillvalue="", newline="\n"):
    if not sequence:
        return
    if not n or n <= 0:
        yield sequence + newline
        return
    if fillvalue == "":
        for i in range(0, len(sequence), n):
            yield sequence[i : i + n] + newline
    else:
        args = [iter(sequence)] * n
        for line in zip_longest(fillvalue=fillvalue, *args):
            yield "".join(line) + newline


class Rewind:
    """Use a fileobject in a context manager and rewind it back to its original position."""

    def __init__(self, fileobj):
        self.fileobj = fileobj
        self.origin = None

    def __enter__(self):
        self.origin = self.fileobj.tell()
        return self.fileobj

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.fileobj.seek(self.origin)
        self.origin = None


def getmtime_fsspec(path, fs):
    if fs is None:
        mtime = getmtime(path)
    else:
        f_info = fs.stat(path)
        if "mtime" in f_info:
            mtime = f_info["mtime"]
        elif "LastModified" in f_info:
            mtime = f_info["LastModified"]
        elif "updated" in f_info:
            mtime = f_info["updated"]
        elif "created" in f_info:
            mtime = f_info["created"]
        else:
            return None
    if isinstance(mtime, float):
        return mtime
    elif isinstance(mtime, str):
        return datetime.datetime.fromisoformat(mtime.replace("Z", "+00:00")).timestamp()
    elif isinstance(mtime, datetime.datetime):
        return mtime.timestamp()
    else:
        return None


complement_map = (
    "ACTGNactgnYRWSKMDVHBXyrwskmdvhbx",
    "TGACNtgacnRYWSMKHBDVXrywsmkhbdvx",
)
invalid_characters_set = set(chr(x) for x in range(256) if chr(x) not in complement_map[0])
invalid_characters_string = "".join(invalid_characters_set)
complement_table = str.maketrans(
    complement_map[0], complement_map[1], invalid_characters_string
)
translate_arguments = (complement_table,)


def complement(seq):
    """Return the complement of DNA/IUPAC sequence `seq`."""
    seq = str(seq)
    if _use_rust():
        return _rust_core.complement_native(seq)
    result = seq.translate(*translate_arguments)
    if len(result) != len(seq):
        first_invalid_position = next(
            i for i in range(len(seq)) if seq[i] in invalid_characters_set
        )
        raise ValueError(
            "Sequence contains non-DNA character '{0}' at position {1:n}\n".format(
                seq[first_invalid_position], first_invalid_position + 1
            )
        )
    return result


def reverse_complement(seq):
    """Return the reverse complement of DNA/IUPAC sequence `seq`."""
    seq = str(seq)
    if _use_rust():
        return _rust_core.reverse_complement_native(seq)
    return complement(seq[::-1])


def bed_split(bed_entry):
    bed_entry = bed_entry.strip()
    if not bed_entry or bed_entry.startswith("#"):
        return (None, None, None)
    fields = bed_entry.split()
    if len(fields) < 3:
        raise BedError("Malformed BED entry! {0}\n".format(bed_entry.rstrip()))
    rname, start, end = fields[:3]
    if not rname or any(char in rname for char in ('"', "'", "&")):
        raise BedError("Malformed BED entry! {0}\n".format(bed_entry.rstrip()))
    if not re.fullmatch(r"[0-9]+", start) or not re.fullmatch(r"[0-9]+", end):
        raise BedError("Malformed BED entry! {0}\n".format(bed_entry.rstrip()))
    try:
        start, end = int(start), int(end)
    except ValueError:
        raise BedError("Malformed BED entry! {0}\n".format(bed_entry.rstrip()))
    if start > end:
        raise BedError("Malformed BED entry! {0}\n".format(bed_entry.rstrip()))
    return (rname, start, end)


def ucsc_split(region):
    try:
        rname, interval = region.split(":")
    except ValueError:
        rname = region
        interval = None
    try:
        start, end = interval.split("-")
        start, end = (int(start) - 1, int(end))
    except (AttributeError, ValueError):
        start, end = (None, None)
    return (rname, start, end)


def check_bad_lines(rname, bad_lines, i):
    if len(bad_lines) == 0:
        return True
    elif len(bad_lines) == 1:
        return bad_lines[0][0] == i
    elif len(bad_lines) == 2:
        if bad_lines[0][0] == i:
            return False
        elif bad_lines[1][0] == i and bad_lines[1][1] == 1:
            if bad_lines[0][0] + 1 == i and bad_lines[0][1] > 1:
                return True
        else:
            return False
    if len(bad_lines) > 2:
        return False
    raise RuntimeError("Unhandled exception during fasta indexing at entry " + str(rname))


def get_valid_filename(s):
    s = str(s).strip().replace(" ", "_")
    return re.sub(r"(?u)[^-\w.]", "", s)


def make_virtual_offset(block_start_offset, within_block_offset):
    if within_block_offset < 0 or within_block_offset >= 65536:
        raise ValueError(
            "Require 0 <= within_block_offset < 2**16, got %i" % within_block_offset
        )
    if block_start_offset < 0 or block_start_offset >= 281474976710656:
        raise ValueError(
            "Require 0 <= block_start_offset < 2**48, got %i" % block_start_offset
        )
    return (block_start_offset << 16) | within_block_offset


__all__ = [
    "__version__",
    "DEFAULT_CACHE_BYTES",
    "backend_info",
    "memory_profile",
    "parse_memory_budget",
    "Fasta",
    "Faidx",
    "FastaRecord",
    "MutableFastaRecord",
    "FastaVariant",
    "ChunkedFasta",
    "ChunkedRecord",
    "Sequence",
    "IndexRecord",
    "BgzfBlock",
    "KeyFunctionError",
    "FastaIndexingError",
    "IndexNotFoundError",
    "VcfIndexNotFoundError",
    "FastaNotFoundError",
    "FetchError",
    "BedError",
    "RegionError",
    "UnsupportedCompressionFormat",
    "complement",
    "reverse_complement",
    "bed_split",
    "ucsc_split",
    "wrap_sequence",
    "check_bad_lines",
    "get_valid_filename",
    "make_virtual_offset",
    "Rewind",
    "getmtime_fsspec",
]
