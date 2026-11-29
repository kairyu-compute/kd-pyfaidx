# Third-Party Notices

KaiIndex (`0.1.0rc1`) is derived from **pyfaidx `v0.9.3`** (`https://github.com/mdshw5/pyfaidx`, commit `aa63515a2f32e66b91e86e234cf1f89f5c29f9b4`), licensed under the BSD-3-Clause License (`Copyright 2015, The Johns Hopkins University All rights reserved.`). See `LICENSE` for the full license text.

## Python runtime dependencies

KaiIndex (`0.1.0rc1`) requires zero third-party Python runtime packages. Standard-library modules handle fallback BGZF decompression (`zlib`), file timestamps, and CLI parsing. Optional integrations (`fsspec` for remote files, `PyVCF3` for `FastaVariant`) remain optional imports.

## Rust (`kaiindex._rust_core`) Cargo crate inventory (`Cargo.lock`)

All 27 external Cargo dependencies linked or used at build time for `crates/kaiindex-core` carry permissive licenses (MIT, Apache-2.0, Unlicense, Unicode-3.0, or Apache-2.0 WITH LLVM-exception). `libdeflate-sys` vendors the upstream `libdeflate` C library (MIT License). `kaiindex._rust_core` has zero `libhts` linkage.

- `cc` (`1.12.0`): MIT OR Apache-2.0
- `crossbeam-deque` (`0.8.8`): MIT OR Apache-2.0
- `crossbeam-epoch` (`0.9.21`): MIT OR Apache-2.0
- `crossbeam-utils` (`0.8.23`): MIT OR Apache-2.0
- `either` (`1.19.0`): MIT OR Apache-2.0
- `find-msvc-tools` (`0.1.16`): MIT OR Apache-2.0
- `heck` (`0.5.0`): MIT OR Apache-2.0
- `libc` (`0.2.191`): MIT OR Apache-2.0
- `libdeflate-sys` (`1.26.1`): Apache-2.0 (vendored `libdeflate` C library: MIT)
- `libdeflater` (`1.26.1`): Apache-2.0
- `memchr` (`2.8.3`): Unlicense OR MIT
- `memmap2` (`0.9.12`): MIT OR Apache-2.0
- `once_cell` (`1.21.4`): MIT OR Apache-2.0
- `portable-atomic` (`1.15.0`): Apache-2.0 OR MIT
- `proc-macro2` (`1.0.107`): MIT OR Apache-2.0
- `pyo3` (`0.30.1`): MIT OR Apache-2.0
- `pyo3-build-config` (`0.30.1`): MIT OR Apache-2.0
- `pyo3-ffi` (`0.30.1`): MIT OR Apache-2.0
- `pyo3-macros` (`0.30.1`): MIT OR Apache-2.0
- `pyo3-macros-backend` (`0.30.1`): MIT OR Apache-2.0
- `quote` (`1.0.47`): MIT OR Apache-2.0
- `rayon` (`1.12.0`): MIT OR Apache-2.0
- `rayon-core` (`1.13.0`): MIT OR Apache-2.0
- `shlex` (`2.0.1`): MIT OR Apache-2.0
- `syn` (`3.0.10`): MIT OR Apache-2.0
- `target-lexicon` (`0.13.6`): Apache-2.0 WITH LLVM-exception
- `unicode-ident` (`1.0.27`): (MIT OR Apache-2.0) AND Unicode-3.0

Additional modifications developed by Kairyu Compute contributors (`0.1.0rc1`) remain in a private release candidate repository pending institutional release clearance.
