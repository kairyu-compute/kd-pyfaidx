# KaiIndex accelerates FASTA and BGZF indexing and slicing with a Rust core

`KaiIndex` (`0.1.0rc1`) is a BSD-3-Clause derivative of `mdshw5/pyfaidx v0.9.3` (`aa63515a2f32e66b91e86e234cf1f89f5c29f9b4`) built with a compiled `PyO3 0.30` (`cp311-abi3`) Rust extension (`kaiindex._rust_core`). It installs cleanly side-by-side with stock `pyfaidx` without shadowing `pyfaidx` modules or the `faidx` script, and links zero `libhts` libraries.

## What KaiIndex changes relative to stock pyfaidx 0.9.3

- **SIMD plain FASTA `.fai` indexing**: Scans lines over a read-only `mmap` with `memchr` and matches `samtools faidx` and `pyfaidx` `.fai` output byte-for-byte across `\n`, `\r\n`, zero-length entries, leading comments, and arbitrary line widths.
- **Parallel `libdeflater` BGZF `.fa.gz` + `.gzi` indexing**: Builds both `.fai` and htslib-compatible `.gzi` indexes in a single bounded-RAM parallel pass using `libdeflater` and `rayon`, removing the Biopython (`Bio.bgzf`) dependency.
- **Zero-copy `mmap` and windowed LRU-cached BGZF slicing**: Serves `fetch`, `fetch_many`, `complement`, and `reverse_complement` in Rust. BGZF reads reuse a bounded-byte LRU cache (`cache_bytes`, default `64 MiB`), and `fetch_many` groups block reads into parallel windows within that budget.
- **Bounded-RAM streaming APIs**: Adds `Fasta.windowed_iter(chrom, window_size, overlap)` and `ChunkedFasta` so pipelines never need to load whole chromosomes with `ref[:]`.
- **Drop-in API and `kaiindex` CLI**: Preserves `Fasta`, `Faidx`, `FastaRecord`, `Sequence`, `FastaIndexingError`, and `FetchError`. Set `KAIINDEX_FORCE_PYTHON=1` to force the pure-Python fallback path at runtime.

## Quick usage

```python
from kaiindex import Fasta, ChunkedFasta

with Fasta("genome.fa.gz", as_raw=True, cache_bytes="64M") as fa:
    seq = fa["chr1"][100:250]
    batch = fa.fetch_many([("chr1", 0, 100), ("chr2", 500, 650)])
    for win_start, win_end, chunk in fa.windowed_iter("chr1", window_size=100_000, overlap=500):
        pass

with ChunkedFasta("genome.fa", chunk_size=1_000_000, cache_bytes="64M") as cf:
    region = cf.fetch("chr1", 10_000, 10_500)
```

```bash
# Build .fai (and .gzi for BGZF) without printing sequence
kaiindex --build-index genome.fa.gz

# Extract a UCSC region or BED file with bounded cache budget
kaiindex genome.fa chr1:1-1000
kaiindex -b intervals.bed --memory-budget 64M genome.fa.gz -o extracted.fa
kaiindex -i -r -n 60 genome.fa chr1:1-1000
```

## License and notices

KaiIndex retains the upstream **BSD-3-Clause** license (`LICENSE`, Copyright 2015, The Johns Hopkins University) and bundles `THIRD_PARTY_NOTICES.md` with the full Cargo crate inventory in both wheels and source distributions.
