# KaiIndex accelerates FASTA and BGZF indexing and slicing with a RAM-aware Rust core

`KaiIndex` (`0.1.0rc2`) is a BSD-3-Clause derivative of `mdshw5/pyfaidx v0.9.3` (`aa63515a2f32e66b91e86e234cf1f89f5c29f9b4`) built with a compiled `PyO3 0.30` (`cp311-abi3`) Rust extension (`kaiindex._rust_core`). It installs cleanly side-by-side with stock `pyfaidx` without shadowing `pyfaidx` modules or the `faidx` script, and links zero `libhts` libraries.

## What KaiIndex changes relative to stock pyfaidx 0.9.3

- **Automatic host and cgroup RAM-aware policy**: Detects host total/available RAM (Linux `/proc/meminfo` + cgroup v1/v2 limits, macOS `sysctl` + Mach `vm_statistics64`) and scales BGZF LRU cache size, streaming chunk size, BGZF index batching, and bounded worker thread count across `low`, `moderate`, and `high` tiers. Inspect via `kaiindex.memory_profile()`, and override with `--memory-budget`, `memory_budget=`, `cache_bytes=`, or `KAIINDEX_MEMORY_BUDGET`.
- **SIMD plain FASTA `.fai` indexing**: Scans lines over a read-only `mmap` with `memchr` and matches `samtools faidx` and `pyfaidx` `.fai` output byte-for-byte across `\n`, `\r\n`, zero-length entries, leading comments, and arbitrary line widths.
- **Parallel `libdeflater` BGZF `.fa.gz` + `.gzi` indexing**: Builds both `.fai` and htslib-compatible `.gzi` indexes in a single bounded-RAM parallel pass using `libdeflater` and a bounded `rayon` pool (`<= 32` blocks in low-RAM mode, `<= 64` blocks normally), removing the Biopython (`Bio.bgzf`) dependency.
- **Zero-copy `mmap`, LRU-cached BGZF, and O(1)-RAM streaming CLI**: Serves `fetch`, `fetch_many`, streaming `iter_fetch_many`, `complement`, and `reverse_complement` in Rust. `kaiindex -b` streams BED files in bounded chunks (`256` low-RAM / `512` moderate & high) into a single reused byte buffer without loading the whole BED file into memory.
- **Bounded-RAM streaming APIs**: Adds `Fasta.iter_fetch_many(...)`, `Fasta.windowed_iter(chrom, window_size, overlap)`, and `ChunkedFasta` so pipelines never need to materialize entire chromosomes or 20,000-region lists at once.
- **Drop-in API and `kaiindex` CLI**: Preserves `Fasta`, `Faidx`, `FastaRecord`, `Sequence`, `FastaIndexingError`, and `FetchError`. Set `KAIINDEX_FORCE_PYTHON=1` to force the pure-Python fallback path at runtime.

## Quick usage

```python
from kaiindex import Fasta, ChunkedFasta, memory_profile

print(memory_profile())

with Fasta("genome.fa.gz", as_raw=True) as fa:
    seq = fa["chr1"][100:250]
    for extracted in fa.iter_fetch_many([("chr1", 0, 100), ("chr2", 500, 650)]):
        pass
    for win_start, win_end, chunk in fa.windowed_iter("chr1", window_size=100_000, overlap=500):
        pass

with ChunkedFasta("genome.fa", chunk_size=1_000_000, memory_budget="16M") as cf:
    region = cf.fetch("chr1", 10_000, 10_500)
```

```bash
# Build .fai (and .gzi for BGZF) without printing sequence
kaiindex --build-index genome.fa.gz

# Stream BED extraction under an explicit low-RAM budget
kaiindex -b intervals.bed --memory-budget 8M genome.fa.gz -o extracted.fa
KAIINDEX_MEMORY_BUDGET=8M kaiindex -b intervals.bed genome.fa -o extracted.fa
kaiindex -i -r -n 60 genome.fa chr1:1-1000
```

## License and notices

KaiIndex retains the upstream **BSD-3-Clause** license (`LICENSE`, Copyright 2015, The Johns Hopkins University) and bundles `THIRD_PARTY_NOTICES.md` with the full Cargo crate inventory in both wheels and source distributions.
