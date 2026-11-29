//! PyO3 `cp311-abi3` Rust acceleration core for KaiIndex 0.1.0rc2.
//!
//! Provides host/cgroup RAM-aware resource policies, SIMD-accelerated `.fai` indexing,
//! bounded-RAM parallel `libdeflater` BGZF `.fa.gz` + `.gzi` indexing, zero-copy `mmap`
//! random-access FASTA slicing, windowed LRU-cached BGZF random-access slicing, fast LUT
//! complement/reverse-complement, and O(1)-RAM streaming CLI BED extraction.

pub mod bgzf;
pub mod cli_fast;
pub mod complement;
pub mod fai;
pub mod memory;
pub mod reader;

#[cfg(feature = "extension-module")]
use std::path::Path;

#[cfg(feature = "extension-module")]
use pyo3::exceptions::{PyIndexError, PyOSError, PyValueError};
#[cfg(feature = "extension-module")]
use pyo3::prelude::*;
#[cfg(feature = "extension-module")]
use pyo3::types::{PyBytes, PyDict, PyList, PyString};

#[cfg(feature = "extension-module")]
use crate::bgzf::{
    build_bgzf_indices, read_gzi_file, scan_bgzf_blocks, write_gzi_file, GziEntry,
};
#[cfg(feature = "extension-module")]
use crate::cli_fast::{cli_extract, CliExtractOptions};
#[cfg(feature = "extension-module")]
use crate::complement::{complement_bytes, reverse_complement_bytes};
#[cfg(feature = "extension-module")]
use crate::fai::{build_plain_fai, read_fai_file, FaiRecord, KaiError};
#[cfg(feature = "extension-module")]
use crate::memory::resolve_memory_policy;
#[cfg(feature = "extension-module")]
use crate::reader::IndexedFastaCore;

#[cfg(feature = "extension-module")]
pyo3::create_exception!(_rust_core, RustIndexingError, pyo3::exceptions::PyException);
#[cfg(feature = "extension-module")]
pyo3::create_exception!(_rust_core, RustFetchError, PyIndexError);
#[cfg(feature = "extension-module")]
pyo3::create_exception!(_rust_core, RustBedError, PyValueError);
#[cfg(feature = "extension-module")]
pyo3::create_exception!(_rust_core, RustUnsupportedCompressionError, PyOSError);

#[cfg(feature = "extension-module")]
fn map_err(err: KaiError) -> PyErr {
    match err {
        KaiError::Indexing(msg) => RustIndexingError::new_err(msg),
        KaiError::Io(msg) => PyOSError::new_err(msg),
        KaiError::UnsupportedCompression(msg) => RustUnsupportedCompressionError::new_err(msg),
        KaiError::Fetch(msg) => RustFetchError::new_err(msg),
        KaiError::Bed(msg) => RustBedError::new_err(msg),
        KaiError::Value(msg) => PyValueError::new_err(msg),
    }
}

#[cfg(feature = "extension-module")]
type FaiTuple = (String, u64, u64, u64, u64, u64, u64);

#[cfg(feature = "extension-module")]
fn record_to_tuple(r: FaiRecord) -> FaiTuple {
    (r.name, r.rlen, r.offset, r.lenc, r.lenb, r.bend, r.prev_bend)
}

#[cfg(feature = "extension-module")]
fn tuple_to_record(t: FaiTuple) -> FaiRecord {
    FaiRecord {
        name: t.0,
        rlen: t.1,
        offset: t.2,
        lenc: t.3,
        lenb: t.4,
        bend: t.5,
        prev_bend: t.6,
    }
}

#[cfg(feature = "extension-module")]
fn parse_default_byte(default_seq: Option<&str>) -> PyResult<Option<u8>> {
    match default_seq {
        None => Ok(None),
        Some(s) => {
            let bytes = s.as_bytes();
            if bytes.len() != 1 {
                return Err(PyValueError::new_err(
                    "default_seq must be a single ASCII character",
                ));
            }
            Ok(Some(bytes[0]))
        }
    }
}

#[cfg(feature = "extension-module")]
#[pyfunction]
#[pyo3(signature = (explicit_budget_bytes=None, for_cli=false))]
fn memory_profile_native<'py>(
    py: Python<'py>,
    explicit_budget_bytes: Option<u64>,
    for_cli: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let pol = resolve_memory_policy(explicit_budget_bytes).map_err(PyValueError::new_err)?;
    let d = PyDict::new(py);
    d.set_item("total_bytes", pol.total_bytes)?;
    d.set_item("available_bytes", pol.available_bytes)?;
    d.set_item("cgroup_limit_bytes", pol.cgroup_limit_bytes)?;
    d.set_item("tier", pol.tier.as_str())?;
    d.set_item(
        "cache_bytes",
        if for_cli {
            pol.cli_cache_bytes
        } else {
            pol.cache_bytes
        },
    )?;
    d.set_item("api_cache_bytes", pol.cache_bytes)?;
    d.set_item("cli_cache_bytes", pol.cli_cache_bytes)?;
    d.set_item("cli_chunk_size", pol.cli_chunk_size)?;
    d.set_item("iter_chunk_size", pol.iter_chunk_size)?;
    d.set_item("bgzf_index_batch_blocks", pol.bgzf_index_batch_blocks)?;
    d.set_item("max_threads", pol.max_threads)?;
    d.set_item("budget_source", pol.budget_source.as_str())?;
    d.set_item("explicit_budget_bytes", pol.explicit_budget_bytes)?;
    Ok(d)
}

#[cfg(feature = "extension-module")]
#[pyfunction]
fn backend_metadata<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let pol = resolve_memory_policy(None).map_err(PyValueError::new_err)?;
    let d = PyDict::new(py);
    d.set_item("engine", "rust-abi3")?;
    d.set_item("abi", "cp311-abi3")?;
    d.set_item("crate_version", env!("CARGO_PKG_VERSION"))?;
    d.set_item("libhts_linked", false)?;
    d.set_item("bgzf_engine", "libdeflater+bounded-rayon")?;
    d.set_item("simd_memchr", true)?;
    d.set_item("mmap", true)?;
    d.set_item("ram_aware", true)?;
    d.set_item("tier", pol.tier.as_str())?;
    d.set_item("default_cache_bytes", pol.cache_bytes)?;
    d.set_item("max_threads", pol.max_threads)?;
    Ok(d)
}

#[cfg(feature = "extension-module")]
#[pyfunction]
fn complement_native<'py>(py: Python<'py>, seq: &str) -> PyResult<Bound<'py, PyString>> {
    let res = complement_bytes(seq.as_bytes()).map_err(|e| PyValueError::new_err(e.message()))?;
    let s = std::str::from_utf8(&res).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(PyString::new(py, s))
}

#[cfg(feature = "extension-module")]
#[pyfunction]
fn reverse_complement_native<'py>(py: Python<'py>, seq: &str) -> PyResult<Bound<'py, PyString>> {
    let res =
        reverse_complement_bytes(seq.as_bytes()).map_err(|e| PyValueError::new_err(e.message()))?;
    let s = std::str::from_utf8(&res).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(PyString::new(py, s))
}

#[cfg(feature = "extension-module")]
#[pyfunction]
#[pyo3(signature = (fasta_path, index_path=None))]
fn build_plain_fai_native(
    py: Python<'_>,
    fasta_path: String,
    index_path: Option<String>,
) -> PyResult<Vec<FaiTuple>> {
    let recs = py
        .detach(|| {
            build_plain_fai(
                Path::new(&fasta_path),
                index_path.as_deref().map(Path::new),
            )
        })
        .map_err(map_err)?;
    Ok(recs.into_iter().map(record_to_tuple).collect())
}

#[cfg(feature = "extension-module")]
#[pyfunction]
#[pyo3(signature = (fasta_path, fai_path=None, gzi_path=None, cache_bytes=None, batch_blocks=None, max_threads=None))]
fn build_bgzf_indices_native(
    py: Python<'_>,
    fasta_path: String,
    fai_path: Option<String>,
    gzi_path: Option<String>,
    cache_bytes: Option<usize>,
    batch_blocks: Option<usize>,
    max_threads: Option<usize>,
) -> PyResult<(Option<Vec<FaiTuple>>, Vec<(u64, u32, u64, u32)>)> {
    let pol = resolve_memory_policy(cache_bytes.map(|b| b as u64)).map_err(PyValueError::new_err)?;
    let eff_cache = cache_bytes.unwrap_or(pol.cache_bytes);
    let eff_batch = batch_blocks.or(Some(pol.bgzf_index_batch_blocks));
    let eff_threads = max_threads.unwrap_or(pol.max_threads);
    let (recs_opt, blocks) = py
        .detach(|| {
            build_bgzf_indices(
                Path::new(&fasta_path),
                fai_path.as_deref().map(Path::new),
                gzi_path.as_deref().map(Path::new),
                eff_cache,
                eff_batch,
                eff_threads,
            )
        })
        .map_err(map_err)?;
    let recs_out = recs_opt.map(|v| v.into_iter().map(record_to_tuple).collect());
    let blks_out = blocks
        .into_iter()
        .map(|b| (b.cstart, b.clen, b.ustart, b.ulen))
        .collect();
    Ok((recs_out, blks_out))
}

#[cfg(feature = "extension-module")]
#[pyfunction]
fn read_fai_native(index_path: String) -> PyResult<Vec<FaiTuple>> {
    let recs = read_fai_file(Path::new(&index_path)).map_err(map_err)?;
    Ok(recs.into_iter().map(record_to_tuple).collect())
}

#[cfg(feature = "extension-module")]
#[pyfunction]
fn read_gzi_native(gzi_path: String) -> PyResult<Vec<(u64, u64)>> {
    let entries = read_gzi_file(Path::new(&gzi_path)).map_err(map_err)?;
    Ok(entries.into_iter().map(|e| (e.cstart, e.ustart)).collect())
}

#[cfg(feature = "extension-module")]
#[pyfunction]
#[pyo3(signature = (fasta_path, gzi_path=None))]
fn scan_bgzf_gzi_native(
    py: Python<'_>,
    fasta_path: String,
    gzi_path: Option<String>,
) -> PyResult<Vec<(u64, u32, u64, u32)>> {
    let blocks = py
        .detach(|| {
            let file = std::fs::File::open(&fasta_path).map_err(|e| {
                KaiError::Io(format!("Cannot read FASTA from file {}: {}", fasta_path, e))
            })?;
            let meta = file.metadata().map_err(|e| KaiError::Io(e.to_string()))?;
            if meta.len() == 0 {
                return Err(KaiError::UnsupportedCompression(
                    "Compressed FASTA is only supported in BGZF format.".to_string(),
                ));
            }
            let mmap = unsafe { memmap2::Mmap::map(&file) }
                .map_err(|e| KaiError::Io(format!("Failed to mmap {}: {}", fasta_path, e)))?;
            let blocks = scan_bgzf_blocks(&mmap, &fasta_path)?;
            if let Some(gp) = gzi_path.as_deref() {
                write_gzi_file(Path::new(gp), &blocks)?;
            }
            Ok(blocks)
        })
        .map_err(map_err)?;
    Ok(blocks
        .into_iter()
        .map(|b| (b.cstart, b.clen, b.ustart, b.ulen))
        .collect())
}

#[cfg(feature = "extension-module")]
#[pyclass(name = "RustFaidx")]
pub struct PyRustFaidx {
    core: IndexedFastaCore,
}

#[cfg(feature = "extension-module")]
#[pymethods]
impl PyRustFaidx {
    #[staticmethod]
    #[pyo3(signature = (fasta_path, records, cache_bytes=None, max_threads=None))]
    fn open_plain(
        fasta_path: String,
        records: Vec<FaiTuple>,
        cache_bytes: Option<usize>,
        max_threads: Option<usize>,
    ) -> PyResult<Self> {
        let pol = resolve_memory_policy(None).map_err(PyValueError::new_err)?;
        let recs: Vec<FaiRecord> = records.into_iter().map(tuple_to_record).collect();
        let core = IndexedFastaCore::open_plain(
            Path::new(&fasta_path),
            recs,
            Some(cache_bytes.unwrap_or(pol.cache_bytes)),
            max_threads.unwrap_or(pol.max_threads),
        )
        .map_err(map_err)?;
        Ok(Self { core })
    }

    #[staticmethod]
    #[pyo3(signature = (fasta_path, records, gzi_entries, cache_bytes=None, max_threads=None))]
    fn open_bgzf(
        fasta_path: String,
        records: Vec<FaiTuple>,
        gzi_entries: Vec<(u64, u64)>,
        cache_bytes: Option<usize>,
        max_threads: Option<usize>,
    ) -> PyResult<Self> {
        let pol = resolve_memory_policy(None).map_err(PyValueError::new_err)?;
        let recs: Vec<FaiRecord> = records.into_iter().map(tuple_to_record).collect();
        let gzi: Vec<GziEntry> = gzi_entries
            .into_iter()
            .map(|(cstart, ustart)| GziEntry { cstart, ustart })
            .collect();
        let core = IndexedFastaCore::open_bgzf(
            Path::new(&fasta_path),
            recs,
            gzi,
            Some(cache_bytes.unwrap_or(pol.cache_bytes)),
            max_threads.unwrap_or(pol.max_threads),
        )
        .map_err(map_err)?;
        Ok(Self { core })
    }

    fn close(&self) {
        self.core.close();
    }

    fn set_index(&self, records: Vec<FaiTuple>) {
        let recs: Vec<FaiRecord> = records.into_iter().map(tuple_to_record).collect();
        self.core.replace_index(recs);
    }

    #[getter]
    fn cache_bytes(&self) -> usize {
        self.core.cache_bytes()
    }

    #[setter]
    fn set_cache_bytes(&self, value: usize) {
        self.core.set_cache_bytes(value);
    }

    #[getter]
    fn max_threads(&self) -> usize {
        self.core.max_threads()
    }

    fn clear_cache(&self) {
        self.core.clear_cache();
    }

    fn cache_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (max_b, cur_b, blocks, hits, misses, evictions) = self.core.cache_stats();
        let d = PyDict::new(py);
        d.set_item("max_bytes", max_b)?;
        d.set_item("current_bytes", cur_b)?;
        d.set_item("cached_blocks", blocks)?;
        d.set_item("hits", hits)?;
        d.set_item("misses", misses)?;
        d.set_item("evictions", evictions)?;
        Ok(d)
    }

    fn detect_newline(&self) -> String {
        self.core.detect_newline()
    }

    fn get_long_name(&self, rname: &str) -> PyResult<String> {
        self.core.get_long_name(rname).map_err(map_err)
    }

    /// Fetch 1-based closed `[start, end]` returning `(seq_str, final_end_1based)`.
    #[pyo3(signature = (rname, start, end, strict_bounds=false, default_seq=None, upper=false, rev=false, comp=false))]
    #[allow(clippy::too_many_arguments)]
    fn fetch_with_end<'py>(
        &self,
        py: Python<'py>,
        rname: &str,
        start: i64,
        end: i64,
        strict_bounds: bool,
        default_seq: Option<&str>,
        upper: bool,
        rev: bool,
        comp: bool,
    ) -> PyResult<(Bound<'py, PyString>, i64)> {
        let pad = parse_default_byte(default_seq)?;
        let (bytes, final_end) = self
            .core
            .fetch_one(rname, start, end, strict_bounds, pad, upper, rev, comp)
            .map_err(map_err)?;
        let s = std::str::from_utf8(&bytes).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((PyString::new(py, s), final_end))
    }

    /// Fast raw string fetch for 1-based closed `[start, end]`.
    #[pyo3(signature = (rname, start, end, strict_bounds=false, default_seq=None, upper=false, rev=false, comp=false))]
    #[allow(clippy::too_many_arguments)]
    fn fetch_raw<'py>(
        &self,
        py: Python<'py>,
        rname: &str,
        start: i64,
        end: i64,
        strict_bounds: bool,
        default_seq: Option<&str>,
        upper: bool,
        rev: bool,
        comp: bool,
    ) -> PyResult<Bound<'py, PyString>> {
        let pad = parse_default_byte(default_seq)?;
        let (bytes, _) = self
            .core
            .fetch_one(rname, start, end, strict_bounds, pad, upper, rev, comp)
            .map_err(map_err)?;
        let s = std::str::from_utf8(&bytes).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(PyString::new(py, s))
    }

    /// Batch-fetch multiple `(name, start, end)` regions (bounded threads, GIL released).
    #[pyo3(signature = (regions, one_based=false, strict_bounds=false, default_seq=None, upper=false, rev=false, comp=false))]
    #[allow(clippy::too_many_arguments)]
    fn fetch_many<'py>(
        &self,
        py: Python<'py>,
        regions: Vec<(String, i64, i64)>,
        one_based: bool,
        strict_bounds: bool,
        default_seq: Option<&str>,
        upper: bool,
        rev: bool,
        comp: bool,
    ) -> PyResult<Bound<'py, PyList>> {
        let pad = parse_default_byte(default_seq)?;
        let results = py
            .detach(|| {
                self.core
                    .fetch_many(&regions, one_based, strict_bounds, pad, upper, rev, comp)
            })
            .map_err(map_err)?;
        let list = PyList::empty(py);
        for s in results.into_iter() {
            list.append(PyString::new(py, &s))?;
            drop(s);
        }
        Ok(list)
    }

    /// Streaming O(1)-RAM Rust CLI extractor for BED files or UCSC region lists.
    #[pyo3(signature = (
        bed_path=None,
        regions=None,
        out_path=None,
        write_to_stdout_fd=false,
        complement=false,
        reverse=false,
        auto_strand=false,
        size_range=None,
        no_names=false,
        long_names=false,
        no_coords=false,
        line_len_override=None,
        strict_bounds=true,
        default_seq=None,
        transform=None,
        newline="\n",
        no_output=false,
        chunk_size=512
    ))]
    #[allow(clippy::too_many_arguments)]
    fn cli_extract<'py>(
        &self,
        py: Python<'py>,
        bed_path: Option<String>,
        regions: Option<Vec<String>>,
        out_path: Option<String>,
        write_to_stdout_fd: bool,
        complement: bool,
        reverse: bool,
        auto_strand: bool,
        size_range: Option<(u64, u64)>,
        no_names: bool,
        long_names: bool,
        no_coords: bool,
        line_len_override: Option<usize>,
        strict_bounds: bool,
        default_seq: Option<&str>,
        transform: Option<String>,
        newline: &str,
        no_output: bool,
        chunk_size: usize,
    ) -> PyResult<(Option<Bound<'py, PyBytes>>, Vec<String>)> {
        let pad = parse_default_byte(default_seq)?;
        let opts = CliExtractOptions {
            complement,
            reverse,
            auto_strand,
            size_range,
            no_names,
            long_names,
            no_coords,
            line_len_override,
            strict_bounds,
            default_seq: pad,
            transform,
            newline: newline.to_string(),
            no_output,
            chunk_size,
        };
        let res = py
            .detach(|| {
                cli_extract(
                    &self.core,
                    bed_path.as_deref().map(Path::new),
                    regions.as_deref(),
                    out_path.as_deref().map(Path::new),
                    write_to_stdout_fd,
                    &opts,
                )
            })
            .map_err(map_err)?;
        let py_bytes = res.output_bytes.map(|b| PyBytes::new(py, &b));
        Ok((py_bytes, res.warnings))
    }
}

#[cfg(feature = "extension-module")]
#[pymodule]
fn _rust_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("RustIndexingError", m.py().get_type::<RustIndexingError>())?;
    m.add("RustFetchError", m.py().get_type::<RustFetchError>())?;
    m.add("RustBedError", m.py().get_type::<RustBedError>())?;
    m.add(
        "RustUnsupportedCompressionError",
        m.py().get_type::<RustUnsupportedCompressionError>(),
    )?;
    m.add_class::<PyRustFaidx>()?;
    m.add_function(wrap_pyfunction!(memory_profile_native, m)?)?;
    m.add_function(wrap_pyfunction!(backend_metadata, m)?)?;
    m.add_function(wrap_pyfunction!(complement_native, m)?)?;
    m.add_function(wrap_pyfunction!(reverse_complement_native, m)?)?;
    m.add_function(wrap_pyfunction!(build_plain_fai_native, m)?)?;
    m.add_function(wrap_pyfunction!(build_bgzf_indices_native, m)?)?;
    m.add_function(wrap_pyfunction!(read_fai_native, m)?)?;
    m.add_function(wrap_pyfunction!(read_gzi_native, m)?)?;
    m.add_function(wrap_pyfunction!(scan_bgzf_gzi_native, m)?)?;
    Ok(())
}
