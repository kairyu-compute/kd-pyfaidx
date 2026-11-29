//! Unified zero-copy `mmap` and windowed LRU-cached BGZF FASTA reader core.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::RwLock;

use memmap2::Mmap;
use rayon::prelude::*;

use crate::bgzf::{
    BgzfReaderCore, GziEntry, BGZF_MAX_BLOCK_SIZE, DEFAULT_CACHE_BYTES,
};
use crate::complement::{
    complement_in_place, reverse_complement_in_place, reverse_in_place, uppercase_in_place,
};
use crate::fai::{defline_from_chunk, FaiRecord, KaiError};
use crate::memory::run_bounded;

enum Backing {
    Plain(Option<Mmap>),
    Bgzf(BgzfReaderCore),
    Closed,
}

#[derive(Default)]
pub struct IndexTable {
    pub records: Vec<FaiRecord>,
    pub by_name: HashMap<String, usize>,
}

impl IndexTable {
    pub fn from_records(records: Vec<FaiRecord>) -> Self {
        let mut by_name = HashMap::with_capacity(records.len());
        for (idx, r) in records.iter().enumerate() {
            by_name.insert(r.name.clone(), idx);
        }
        Self { records, by_name }
    }

    #[inline]
    pub fn get(&self, name: &str) -> Option<&FaiRecord> {
        self.by_name.get(name).map(|&idx| &self.records[idx])
    }
}

/// Core indexed FASTA engine supporting both plain `mmap` FASTA and BGZF `.fa.gz`.
pub struct IndexedFastaCore {
    pub filename: String,
    pub is_bgzf: bool,
    backing: RwLock<Backing>,
    table: RwLock<IndexTable>,
    cache_bytes: AtomicUsize,
    max_threads: AtomicUsize,
}

impl IndexedFastaCore {
    pub fn open_plain(
        fasta_path: &Path,
        records: Vec<FaiRecord>,
        cache_bytes: Option<usize>,
        max_threads: usize,
    ) -> Result<Self, KaiError> {
        let file = File::open(fasta_path).map_err(|e| {
            KaiError::Io(format!(
                "Cannot read FASTA from file {}: {}",
                fasta_path.display(),
                e
            ))
        })?;
        let meta = file.metadata().map_err(|e| KaiError::Io(e.to_string()))?;
        let mmap = if meta.len() > 0 {
            // SAFETY: Read-only mapping of immutable FASTA file. Mutable instances do not use mmap.
            Some(unsafe { Mmap::map(&file) }.map_err(|e| {
                KaiError::Io(format!("Failed to mmap {}: {}", fasta_path.display(), e))
            })?)
        } else {
            None
        };
        let budget = cache_bytes.unwrap_or(DEFAULT_CACHE_BYTES);
        let threads = max_threads.clamp(1, 8);
        Ok(Self {
            filename: fasta_path.display().to_string(),
            is_bgzf: false,
            backing: RwLock::new(Backing::Plain(mmap)),
            table: RwLock::new(IndexTable::from_records(records)),
            cache_bytes: AtomicUsize::new(budget),
            max_threads: AtomicUsize::new(threads),
        })
    }

    pub fn open_bgzf(
        fasta_path: &Path,
        records: Vec<FaiRecord>,
        gzi_entries: Vec<GziEntry>,
        cache_bytes: Option<usize>,
        max_threads: usize,
    ) -> Result<Self, KaiError> {
        let budget = cache_bytes.unwrap_or(DEFAULT_CACHE_BYTES);
        let threads = max_threads.clamp(1, 8);
        let reader = BgzfReaderCore::open(fasta_path, gzi_entries, budget, threads)?;
        Ok(Self {
            filename: fasta_path.display().to_string(),
            is_bgzf: true,
            backing: RwLock::new(Backing::Bgzf(reader)),
            table: RwLock::new(IndexTable::from_records(records)),
            cache_bytes: AtomicUsize::new(budget),
            max_threads: AtomicUsize::new(threads),
        })
    }

    #[inline]
    pub fn max_threads(&self) -> usize {
        self.max_threads.load(Ordering::Relaxed)
    }

    pub fn close(&self) {
        if let Ok(mut guard) = self.backing.write() {
            *guard = Backing::Closed;
        }
    }

    pub fn replace_index(&self, records: Vec<FaiRecord>) {
        if let Ok(mut guard) = self.table.write() {
            *guard = IndexTable::from_records(records);
        }
    }

    #[inline]
    pub fn cache_bytes(&self) -> usize {
        self.cache_bytes.load(Ordering::Relaxed)
    }

    pub fn set_cache_bytes(&self, bytes: usize) {
        let effective = bytes.max(BGZF_MAX_BLOCK_SIZE);
        self.cache_bytes.store(effective, Ordering::Relaxed);
        if let Ok(guard) = self.backing.read() {
            if let Backing::Bgzf(ref bgzf) = *guard {
                bgzf.set_cache_bytes(effective);
            }
        }
    }

    pub fn clear_cache(&self) {
        if let Ok(guard) = self.backing.read() {
            if let Backing::Bgzf(ref bgzf) = *guard {
                bgzf.clear_cache();
            }
        }
    }

    pub fn cache_stats(&self) -> (usize, usize, usize, u64, u64, u64) {
        if let Ok(guard) = self.backing.read() {
            if let Backing::Bgzf(ref bgzf) = *guard {
                return bgzf.cache_stats();
            }
        }
        (self.cache_bytes(), 0, 0, 0, 0, 0)
    }

    pub fn record_snapshot(&self, name: &str) -> Option<FaiRecord> {
        self.table.read().unwrap().get(name).cloned()
    }

    pub fn all_records(&self) -> Vec<FaiRecord> {
        self.table.read().unwrap().records.clone()
    }

    /// Detect line ending (`\r\n`, `\n`, or `\r`) from the first non-header line.
    pub fn detect_newline(&self) -> String {
        let guard = self.backing.read().unwrap();
        let mut probe = Vec::new();
        let bytes: &[u8] = match &*guard {
            Backing::Plain(Some(mmap)) => {
                let n = mmap.len().min(65_536);
                &mmap[..n]
            }
            Backing::Plain(None) | Backing::Closed => return "\n".to_string(),
            Backing::Bgzf(bgzf) => {
                let _ = bgzf.read_uncompressed_into(0, 65_536, &mut probe);
                &probe[..]
            }
        };
        let mut pos = 0usize;
        while pos < bytes.len() {
            let nl = memchr::memchr(b'\n', &bytes[pos..]);
            let end = match nl {
                Some(idx) => pos + idx + 1,
                None => bytes.len(),
            };
            let line = &bytes[pos..end];
            if !line.starts_with(b">") {
                if line.ends_with(b"\r\n") {
                    return "\r\n".to_string();
                } else if line.ends_with(b"\n") {
                    return "\n".to_string();
                } else if line.ends_with(b"\r") {
                    return "\r".to_string();
                }
            }
            pos = end;
        }
        "\n".to_string()
    }

    /// Read full sequence defline (without leading `>`) for `rname`.
    pub fn get_long_name(&self, rname: &str) -> Result<String, KaiError> {
        let rec = {
            let table = self.table.read().unwrap();
            table
                .get(rname)
                .cloned()
                .ok_or_else(|| KaiError::Fetch(format!("Key {} not found in index", rname)))?
        };
        let start = rec.prev_bend;
        let end = rec.offset;
        if end <= start {
            return Ok(rec.name);
        }
        let len = (end - start) as usize;
        let guard = self.backing.read().unwrap();
        match &*guard {
            Backing::Plain(Some(mmap)) => {
                let s = (start as usize).min(mmap.len());
                let e = (end as usize).min(mmap.len());
                Ok(defline_from_chunk(&mmap[s..e]))
            }
            Backing::Plain(None) => Ok(String::new()),
            Backing::Bgzf(bgzf) => {
                let mut buf = Vec::with_capacity(len);
                bgzf.read_uncompressed_into(start, len, &mut buf)?;
                Ok(defline_from_chunk(&buf))
            }
            Backing::Closed => Err(KaiError::Io("I/O operation on closed FASTA reader.".to_string())),
        }
    }

    /// Extract bases `[start0 .. clamped_end)` from a plain `mmap` slice into `out`.
    #[inline]
    fn extract_plain_slice(
        mmap: &[u8],
        rec: &FaiRecord,
        start0: u64,
        clamped_end: u64,
        out: &mut Vec<u8>,
    ) {
        if start0 >= clamped_end || rec.lenc == 0 {
            return;
        }
        let lenc = rec.lenc;
        let lenb = rec.lenb;
        let l0 = start0 / lenc;
        let c0 = start0 % lenc;
        let l1 = (clamped_end - 1) / lenc;
        let c1 = (clamped_end - 1) % lenc;

        let b_first = (rec.offset + l0 * lenb + c0) as usize;
        let b_last_end = (rec.offset + l1 * lenb + c1 + 1) as usize;

        if lenb >= lenc && b_last_end <= mmap.len() {
            if l0 == l1 {
                out.extend_from_slice(&mmap[b_first..b_last_end]);
            } else {
                let lenc_usize = lenc as usize;
                let lenb_usize = lenb as usize;
                let first_line_end = (rec.offset + l0 * lenb + lenc) as usize;
                out.extend_from_slice(&mmap[b_first..first_line_end]);

                let mut base = (rec.offset + (l0 + 1) * lenb) as usize;
                for _ in (l0 + 1)..l1 {
                    out.extend_from_slice(&mmap[base..base + lenc_usize]);
                    base += lenb_usize;
                }

                let last_take = (c1 + 1) as usize;
                out.extend_from_slice(&mmap[base..base + last_take]);
            }
        } else {
            // Safe fallback if file is shorter than index geometry
            let safe_start = b_first.min(mmap.len());
            let safe_end = (rec.bend as usize).min(mmap.len()).min(b_last_end);
            if safe_start < safe_end {
                for &b in &mmap[safe_start..safe_end] {
                    if b != b'\n' && b != b'\r' {
                        out.push(b);
                    }
                }
            }
        }
    }

    /// Extract bases `[start0 .. clamped_end)` from a raw contiguous uncompressed byte slice
    /// starting at `b_first = rec.offset + l0 * rec.lenb + c0`.
    #[inline]
    fn strip_lines_from_raw_chunk(
        raw: &[u8],
        rec: &FaiRecord,
        start0: u64,
        clamped_end: u64,
        out: &mut Vec<u8>,
    ) {
        if start0 >= clamped_end || rec.lenc == 0 {
            return;
        }
        let lenc = rec.lenc;
        let lenb = rec.lenb;
        let l0 = start0 / lenc;
        let c0 = start0 % lenc;
        let l1 = (clamped_end - 1) / lenc;
        let c1 = (clamped_end - 1) % lenc;

        let expected_raw_len = ((l1 - l0) * lenb + c1 + 1 - c0) as usize;
        if lenb >= lenc && raw.len() >= expected_raw_len {
            if l0 == l1 {
                out.extend_from_slice(&raw[..expected_raw_len]);
            } else {
                let first_len = (lenc - c0) as usize;
                out.extend_from_slice(&raw[..first_len]);
                let mut pos = (lenb - c0) as usize;
                let lenc_usize = lenc as usize;
                let lenb_usize = lenb as usize;
                for _ in (l0 + 1)..l1 {
                    out.extend_from_slice(&raw[pos..pos + lenc_usize]);
                    pos += lenb_usize;
                }
                let last_len = (c1 + 1) as usize;
                out.extend_from_slice(&raw[pos..pos + last_len]);
            }
        } else {
            for &b in raw {
                if b != b'\n' && b != b'\r' {
                    out.push(b);
                }
            }
        }
    }

    /// Apply optional right-padding (`default_seq`), uppercase, reverse, and complement.
    #[inline]
    fn finalize_sequence(
        out: &mut Vec<u8>,
        start0: i64,
        end: i64,
        default_seq: Option<u8>,
        upper: bool,
        rev: bool,
        comp: bool,
    ) -> Result<i64, KaiError> {
        let req_len = end - start0;
        if req_len > 0 && (out.len() as i64) < req_len {
            if let Some(pad_byte) = default_seq {
                let pad_len = (req_len as usize) - out.len();
                out.resize(out.len() + pad_len, pad_byte);
            }
        }
        let final_end = start0 + (out.len() as i64);
        if upper {
            uppercase_in_place(out);
        }
        if rev && comp {
            reverse_complement_in_place(out).map_err(|e| KaiError::Value(e.message()))?;
        } else if rev {
            reverse_in_place(out);
        } else if comp {
            complement_in_place(out).map_err(|e| KaiError::Value(e.message()))?;
        }
        Ok(final_end)
    }

    /// Fetch a single 1-based closed `[start, end]` region.
    /// Returns `(sequence_bytes, final_end_1based)`.
    pub fn fetch_one(
        &self,
        rname: &str,
        start: i64,
        end: i64,
        strict_bounds: bool,
        default_seq: Option<u8>,
        upper: bool,
        rev: bool,
        comp: bool,
    ) -> Result<(Vec<u8>, i64), KaiError> {
        let rec = {
            let table = self.table.read().unwrap();
            table.get(rname).cloned().ok_or_else(|| {
                KaiError::Fetch(format!(
                    "Requested rname {} does not exist! Please check your FASTA file.",
                    rname
                ))
            })?
        };
        self.fetch_one_record(
            &rec,
            start,
            end,
            strict_bounds,
            default_seq,
            upper,
            rev,
            comp,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fetch_one_record(
        &self,
        rec: &FaiRecord,
        start: i64,
        end: i64,
        strict_bounds: bool,
        default_seq: Option<u8>,
        upper: bool,
        rev: bool,
        comp: bool,
    ) -> Result<(Vec<u8>, i64), KaiError> {
        let start0 = start - 1;
        if start0 < 0 {
            return Err(KaiError::Fetch(
                "Requested start coordinate must be greater than 1.".to_string(),
            ));
        }
        let seq_len = end - start0;
        let effective_strict = strict_bounds || self.is_bgzf;
        if seq_len < 0 && effective_strict {
            return Err(KaiError::Fetch(format!(
                "Requested coordinates start={} end={} are invalid.\n",
                start, end
            )));
        }
        if end > rec.rlen as i64 && effective_strict {
            if self.is_bgzf {
                return Err(KaiError::Fetch(format!(
                    "Requested end coordinate {} outside of {}. \
                     strict_bounds=False is incompatible with BGZF compressed files.\n",
                    end, rec.name
                )));
            }
            return Err(KaiError::Fetch(format!(
                "Requested end coordinate {} outside of {}.\n",
                end, rec.name
            )));
        }

        let mut out = if seq_len > 0 {
            Vec::with_capacity(seq_len as usize)
        } else {
            Vec::new()
        };

        if seq_len > 0 && (start0 as u64) < rec.rlen && rec.rlen > 0 && rec.lenc > 0 {
            let s0 = start0 as u64;
            let clamped_end = (end as u64).min(rec.rlen);
            let guard = self.backing.read().unwrap();
            match &*guard {
                Backing::Plain(Some(mmap)) => {
                    Self::extract_plain_slice(mmap, rec, s0, clamped_end, &mut out);
                }
                Backing::Plain(None) => {}
                Backing::Bgzf(bgzf) => {
                    let l0 = s0 / rec.lenc;
                    let c0 = s0 % rec.lenc;
                    let l1 = (clamped_end - 1) / rec.lenc;
                    let c1 = (clamped_end - 1) % rec.lenc;
                    let b_first = rec.offset + l0 * rec.lenb + c0;
                    if l0 == l1 {
                        let n = (clamped_end - s0) as usize;
                        bgzf.read_uncompressed_into(b_first, n, &mut out)?;
                    } else {
                        let raw_len = ((l1 - l0) * rec.lenb + c1 + 1 - c0) as usize;
                        let mut raw = Vec::with_capacity(raw_len);
                        bgzf.read_uncompressed_into(b_first, raw_len, &mut raw)?;
                        Self::strip_lines_from_raw_chunk(&raw, rec, s0, clamped_end, &mut out);
                    }
                }
                Backing::Closed => {
                    return Err(KaiError::Io(
                        "I/O operation on closed FASTA reader.".to_string(),
                    ));
                }
            }
        }

        let final_end = Self::finalize_sequence(
            &mut out,
            start0,
            end,
            default_seq,
            upper,
            rev,
            comp,
        )?;
        Ok((out, final_end))
    }

    /// Zero-allocation reusable-buffer single-region fetch (appends into cleared `out`
    /// using reusable `scratch` for multi-line BGZF reads). Ideal for streaming CLI extraction.
    #[allow(clippy::too_many_arguments)]
    pub fn fetch_one_record_into(
        &self,
        rec: &FaiRecord,
        start: i64,
        end: i64,
        strict_bounds: bool,
        default_seq: Option<u8>,
        upper: bool,
        rev: bool,
        comp: bool,
        out: &mut Vec<u8>,
        scratch: &mut Vec<u8>,
    ) -> Result<i64, KaiError> {
        out.clear();
        let start0 = start - 1;
        if start0 < 0 {
            return Err(KaiError::Fetch(
                "Requested start coordinate must be greater than 1.".to_string(),
            ));
        }
        let seq_len = end - start0;
        let effective_strict = strict_bounds || self.is_bgzf;
        if seq_len < 0 && effective_strict {
            return Err(KaiError::Fetch(format!(
                "Requested coordinates start={} end={} are invalid.\n",
                start, end
            )));
        }
        if end > rec.rlen as i64 && effective_strict {
            if self.is_bgzf {
                return Err(KaiError::Fetch(format!(
                    "Requested end coordinate {} outside of {}. \
                     strict_bounds=False is incompatible with BGZF compressed files.\n",
                    end, rec.name
                )));
            }
            return Err(KaiError::Fetch(format!(
                "Requested end coordinate {} outside of {}.\n",
                end, rec.name
            )));
        }

        if seq_len > 0 && (start0 as u64) < rec.rlen && rec.rlen > 0 && rec.lenc > 0 {
            let s0 = start0 as u64;
            let clamped_end = (end as u64).min(rec.rlen);
            let guard = self.backing.read().unwrap();
            match &*guard {
                Backing::Plain(Some(mmap)) => {
                    Self::extract_plain_slice(mmap, rec, s0, clamped_end, out);
                }
                Backing::Plain(None) => {}
                Backing::Bgzf(bgzf) => {
                    let l0 = s0 / rec.lenc;
                    let c0 = s0 % rec.lenc;
                    let l1 = (clamped_end - 1) / rec.lenc;
                    let c1 = (clamped_end - 1) % rec.lenc;
                    let b_first = rec.offset + l0 * rec.lenb + c0;
                    if l0 == l1 {
                        let n = (clamped_end - s0) as usize;
                        bgzf.read_uncompressed_into(b_first, n, out)?;
                    } else {
                        let raw_len = ((l1 - l0) * rec.lenb + c1 + 1 - c0) as usize;
                        scratch.clear();
                        bgzf.read_uncompressed_into(b_first, raw_len, scratch)?;
                        Self::strip_lines_from_raw_chunk(scratch, rec, s0, clamped_end, out);
                    }
                }
                Backing::Closed => {
                    return Err(KaiError::Io(
                        "I/O operation on closed FASTA reader.".to_string(),
                    ));
                }
            }
        }

        Self::finalize_sequence(out, start0, end, default_seq, upper, rev, comp)
    }

    /// Prefetch BGZF blocks needed for a small streaming chunk of `(rec, start0, end0)` items
    /// (no-op on plain `mmap`, bounded strictly by `cache_bytes` and `max_threads`).
    pub fn prefetch_bgzf_chunk(&self, items: &[(FaiRecord, i64, i64)]) -> Result<(), KaiError> {
        if !self.is_bgzf || items.is_empty() {
            return Ok(());
        }
        let guard = self.backing.read().unwrap();
        let Backing::Bgzf(ref bgzf) = *guard else {
            return Ok(());
        };
        let max_blocks = (bgzf.cache_bytes() / BGZF_MAX_BLOCK_SIZE).max(4);
        let mut unique_blocks: Vec<usize> = Vec::new();
        for (rec, start0, end0) in items {
            if *start0 < 0 || *end0 <= *start0 || rec.rlen == 0 || rec.lenc == 0 {
                continue;
            }
            let s0 = (*start0 as u64).min(rec.rlen);
            let e0 = (*end0 as u64).min(rec.rlen);
            if s0 >= e0 {
                continue;
            }
            let l0 = s0 / rec.lenc;
            let c0 = s0 % rec.lenc;
            let l1 = (e0 - 1) / rec.lenc;
            let c1 = (e0 - 1) % rec.lenc;
            let b_first = rec.offset + l0 * rec.lenb + c0;
            let raw_len = ((l1 - l0) * rec.lenb + c1 + 1 - c0) as usize;
            let (fb, lb) = bgzf.block_range(b_first, raw_len);
            for b in fb..=lb {
                unique_blocks.push(b);
            }
        }
        if unique_blocks.is_empty() {
            return Ok(());
        }
        unique_blocks.sort_unstable();
        unique_blocks.dedup();
        if unique_blocks.len() <= max_blocks {
            bgzf.prefetch_blocks_parallel(&unique_blocks)?;
        }
        Ok(())
    }

    /// Batch-fetch multiple regions in original order.
    ///
    /// - If `one_based` is `true`, each `(name, start, end)` is 1-based closed `[start, end]`.
    /// - If `one_based` is `false`, each `(name, start, end)` is 0-based half-open `[start, end)`.
    ///
    /// On plain `mmap`, uses parallel `rayon` slicing for large batches (`>= 512`).
    /// On BGZF, groups queries into bounded block windows respecting `cache_bytes` and
    /// decompresses missing BGZF blocks in parallel via `rayon` + `libdeflater`.
    #[allow(clippy::too_many_arguments)]
    pub fn fetch_many(
        &self,
        regions: &[(String, i64, i64)],
        one_based: bool,
        strict_bounds: bool,
        default_seq: Option<u8>,
        upper: bool,
        rev: bool,
        comp: bool,
    ) -> Result<Vec<String>, KaiError> {
        let n = regions.len();
        if n == 0 {
            return Ok(Vec::new());
        }

        let table = self.table.read().unwrap();
        let guard = self.backing.read().unwrap();
        let effective_strict = strict_bounds || self.is_bgzf;

        // Pre-resolve indices and validate bounds once before touching backing storage.
        struct ResolvedQuery {
            rec_idx: usize,
            start0: i64,
            end: i64,
            clamped_end: u64,
            b_first: u64,
            raw_len: usize,
            single_line: bool,
        }

        let mut resolved = Vec::with_capacity(n);
        for (name, raw_start, raw_end) in regions {
            let &rec_idx = table.by_name.get(name.as_str()).ok_or_else(|| {
                KaiError::Fetch(format!(
                    "Requested rname {} does not exist! Please check your FASTA file.",
                    name
                ))
            })?;
            let rec = &table.records[rec_idx];
            let (start1, end1) = if one_based {
                (*raw_start, *raw_end)
            } else {
                (*raw_start + 1, *raw_end)
            };
            let start0 = start1 - 1;
            if start0 < 0 {
                return Err(KaiError::Fetch(
                    "Requested start coordinate must be greater than 1.".to_string(),
                ));
            }
            let seq_len = end1 - start0;
            if seq_len < 0 && effective_strict {
                return Err(KaiError::Fetch(format!(
                    "Requested coordinates start={} end={} are invalid.\n",
                    start1, end1
                )));
            }
            if end1 > rec.rlen as i64 && effective_strict {
                if self.is_bgzf {
                    return Err(KaiError::Fetch(format!(
                        "Requested end coordinate {} outside of {}. \
                         strict_bounds=False is incompatible with BGZF compressed files.\n",
                        end1, rec.name
                    )));
                }
                return Err(KaiError::Fetch(format!(
                    "Requested end coordinate {} outside of {}.\n",
                    end1, rec.name
                )));
            }

            if seq_len > 0 && (start0 as u64) < rec.rlen && rec.rlen > 0 && rec.lenc > 0 {
                let s0 = start0 as u64;
                let clamped_end = (end1 as u64).min(rec.rlen);
                let l0 = s0 / rec.lenc;
                let c0 = s0 % rec.lenc;
                let l1 = (clamped_end - 1) / rec.lenc;
                let c1 = (clamped_end - 1) % rec.lenc;
                let b_first = rec.offset + l0 * rec.lenb + c0;
                let raw_len = ((l1 - l0) * rec.lenb + c1 + 1 - c0) as usize;
                resolved.push(ResolvedQuery {
                    rec_idx,
                    start0,
                    end: end1,
                    clamped_end,
                    b_first,
                    raw_len,
                    single_line: l0 == l1,
                });
            } else {
                resolved.push(ResolvedQuery {
                    rec_idx,
                    start0,
                    end: end1,
                    clamped_end: 0,
                    b_first: 0,
                    raw_len: 0,
                    single_line: true,
                });
            }
        }

        match &*guard {
            Backing::Closed => Err(KaiError::Io(
                "I/O operation on closed FASTA reader.".to_string(),
            )),
            Backing::Plain(mmap_opt) => {
                let slice: &[u8] = mmap_opt.as_deref().unwrap_or(&[]);
                let extract_one = |q: &ResolvedQuery| -> Result<String, KaiError> {
                    let rec = &table.records[q.rec_idx];
                    let req_len = (q.end - q.start0).max(0) as usize;
                    let mut out = Vec::with_capacity(req_len);
                    if q.raw_len > 0 {
                        Self::extract_plain_slice(
                            slice,
                            rec,
                            q.start0 as u64,
                            q.clamped_end,
                            &mut out,
                        );
                    }
                    let _ = Self::finalize_sequence(
                        &mut out,
                        q.start0,
                        q.end,
                        default_seq,
                        upper,
                        rev,
                        comp,
                    )?;
                    Ok(String::from_utf8(out)
                        .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()))
                };

                let threads = self.max_threads();
                if n >= 512 && threads > 1 {
                    run_bounded(threads, n / 256, || {
                        resolved.par_iter().map(extract_one).collect()
                    })
                } else {
                    resolved.iter().map(extract_one).collect()
                }
            }
            Backing::Bgzf(bgzf) => {
                let mut results: Vec<String> = vec![String::new(); n];
                let mut nonempty_items: Vec<(usize, usize, usize)> = Vec::with_capacity(n);

                for (orig_idx, q) in resolved.iter().enumerate() {
                    if q.raw_len == 0 {
                        let mut out = Vec::new();
                        let _ = Self::finalize_sequence(
                            &mut out,
                            q.start0,
                            q.end,
                            default_seq,
                            upper,
                            rev,
                            comp,
                        )?;
                        results[orig_idx] = String::from_utf8(out)
                            .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned());
                    } else {
                        let (fb, lb) = bgzf.block_range(q.b_first, q.raw_len);
                        nonempty_items.push((fb, lb, orig_idx));
                    }
                }

                if nonempty_items.is_empty() {
                    return Ok(results);
                }

                // Sort by starting block to maximize cache reuse and bound RAM strictly.
                nonempty_items.sort_unstable_by_key(|&(fb, lb, _)| (fb, lb));

                let max_blocks = (bgzf.cache_bytes() / BGZF_MAX_BLOCK_SIZE).max(4);
                let threads = self.max_threads();
                let mut cursor = 0usize;

                while cursor < nonempty_items.len() {
                    let win_start = cursor;
                    let mut unique_blocks: Vec<usize> = Vec::new();
                    let mut block_set: HashMap<usize, ()> = HashMap::new();

                    while cursor < nonempty_items.len() {
                        let (fb, lb, _) = nonempty_items[cursor];
                        let needed_new = (fb..=lb)
                            .filter(|b| !block_set.contains_key(b))
                            .count();
                        if !unique_blocks.is_empty() && unique_blocks.len() + needed_new > max_blocks
                        {
                            break;
                        }
                        for b in fb..=lb {
                            if block_set.insert(b, ()).is_none() {
                                unique_blocks.push(b);
                            }
                        }
                        cursor += 1;
                    }

                    let block_map = bgzf.load_blocks_map(&unique_blocks)?;
                    let window_slice = &nonempty_items[win_start..cursor];

                    let extract_bgzf_item = |&(_, _, orig_idx): &(usize, usize, usize)| -> Result<(usize, String), KaiError> {
                        let q = &resolved[orig_idx];
                        let rec = &table.records[q.rec_idx];
                        let req_len = (q.end - q.start0).max(0) as usize;
                        let mut out = Vec::with_capacity(req_len);
                        if q.single_line {
                            bgzf.read_uncompressed_from_map(
                                q.b_first,
                                q.raw_len,
                                &block_map,
                                &mut out,
                            )?;
                        } else {
                            let mut raw = Vec::with_capacity(q.raw_len);
                            bgzf.read_uncompressed_from_map(
                                q.b_first,
                                q.raw_len,
                                &block_map,
                                &mut raw,
                            )?;
                            Self::strip_lines_from_raw_chunk(
                                &raw,
                                rec,
                                q.start0 as u64,
                                q.clamped_end,
                                &mut out,
                            );
                        }
                        let _ = Self::finalize_sequence(
                            &mut out,
                            q.start0,
                            q.end,
                            default_seq,
                            upper,
                            rev,
                            comp,
                        )?;
                        let s = String::from_utf8(out).unwrap_or_else(|e| {
                            String::from_utf8_lossy(e.as_bytes()).into_owned()
                        });
                        Ok((orig_idx, s))
                    };

                    let extracted: Result<Vec<(usize, String)>, KaiError> =
                        if window_slice.len() >= 256 && threads > 1 {
                            run_bounded(threads, window_slice.len() / 128, || {
                                window_slice.par_iter().map(extract_bgzf_item).collect()
                            })
                        } else {
                            window_slice.iter().map(extract_bgzf_item).collect()
                        };

                    for (orig_idx, seq) in extracted? {
                        results[orig_idx] = seq;
                    }
                }

                Ok(results)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fai::build_plain_fai;

    #[test]
    fn test_plain_mmap_fetch_and_batch() {
        let dir = std::env::temp_dir().join(format!("kaiindex_reader_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let fa = dir.join("sample.fa");
        let fai = dir.join("sample.fa.fai");
        std::fs::write(
            &fa,
            b">chr1 desc one\nACGTACGTAC\nGGTTAACCGG\nTTAA\n>chr2\r\nacgt\r\nNN\r\n",
        )
        .unwrap();
        let recs = build_plain_fai(&fa, Some(&fai)).unwrap();
        let core = IndexedFastaCore::open_plain(&fa, recs, None, 2).unwrap();

        let (s1, e1) = core
            .fetch_one("chr1", 1, 10, false, None, false, false, false)
            .unwrap();
        assert_eq!(s1, b"ACGTACGTAC");
        assert_eq!(e1, 10);

        let (s2, e2) = core
            .fetch_one("chr1", 8, 24, false, None, false, false, false)
            .unwrap();
        assert_eq!(s2, b"TACGGTTAACCGGTTAA");
        assert_eq!(e2, 24);

        let (s3, e3) = core
            .fetch_one("chr1", 22, 28, false, Some(b'N'), false, false, false)
            .unwrap();
        assert_eq!(s3, b"TAANNNN");
        assert_eq!(e3, 28);

        let (s4, _) = core
            .fetch_one("chr2", 1, 6, false, None, false, true, true)
            .unwrap();
        assert_eq!(s4, b"NNacgt");

        assert_eq!(core.get_long_name("chr1").unwrap(), "chr1 desc one");

        let batch = core
            .fetch_many(
                &[
                    ("chr1".to_string(), 0, 10),
                    ("chr1".to_string(), 7, 24),
                    ("chr2".to_string(), 0, 6),
                ],
                false,
                false,
                None,
                false,
                false,
                false,
            )
            .unwrap();
        assert_eq!(batch, vec!["ACGTACGTAC", "TACGGTTAACCGGTTAA", "acgtNN"]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_bgzf_fetch_many_under_tight_cache_budget() {
        use crate::bgzf::{build_bgzf_indices, read_gzi_file};
        use libdeflater::{CompressionLvl, Compressor};

        fn make_bgzf_block(raw: &[u8]) -> Vec<u8> {
            let mut comp = Compressor::new(CompressionLvl::default());
            let mut gz = vec![0u8; comp.gzip_compress_bound(raw.len())];
            let written = comp.gzip_compress(raw, &mut gz).unwrap();
            gz.truncate(written);
            let tail = &gz[10..];
            let bsize = (12 + 6 + tail.len() - 1) as u16;
            let mut block = Vec::with_capacity(bsize as usize + 1);
            block.extend_from_slice(&[0x1f, 0x8b, 0x08, 0x04, 0, 0, 0, 0, 0, 255]);
            block.extend_from_slice(&6u16.to_le_bytes());
            block.extend_from_slice(&[b'B', b'C']);
            block.extend_from_slice(&2u16.to_le_bytes());
            block.extend_from_slice(&bsize.to_le_bytes());
            block.extend_from_slice(tail);
            block
        }

        let dir = std::env::temp_dir().join(format!("kaiindex_bgzf_batch_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let fa_gz = dir.join("multi.fa.gz");
        let fai = dir.join("multi.fa.gz.fai");
        let gzi = dir.join("multi.fa.gz.gzi");

        // Build ~320 KiB uncompressed (~5 BGZF blocks) with distinct lines
        let mut raw = Vec::new();
        raw.extend_from_slice(b">chr1\n");
        let mut full_seq = String::new();
        let alphabet = [b'A', b'C', b'G', b'T', b'N', b'a', b'c', b'g', b't'];
        for line_i in 0..4000usize {
            let mut l = [0u8; 80];
            for j in 0..80 {
                l[j] = alphabet[(line_i * 7 + j * 3) % alphabet.len()];
            }
            raw.extend_from_slice(&l);
            raw.push(b'\n');
            full_seq.push_str(std::str::from_utf8(&l).unwrap());
        }

        let mut bgzf = Vec::new();
        for chunk in raw.chunks(65_000) {
            bgzf.extend_from_slice(&make_bgzf_block(chunk));
        }
        bgzf.extend_from_slice(&make_bgzf_block(b""));
        std::fs::write(&fa_gz, &bgzf).unwrap();

        let (recs, _) =
            build_bgzf_indices(&fa_gz, Some(&fai), Some(&gzi), 128 * 1024, Some(16), 2).unwrap();
        let gzi_entries = read_gzi_file(&gzi).unwrap();
        // Force a tiny 128 KiB cache (only 2 blocks!) so fetch_many must page windows & evict
        let core = IndexedFastaCore::open_bgzf(&fa_gz, recs.unwrap(), gzi_entries, Some(128 * 1024), 2).unwrap();

        let queries = vec![
            ("chr1".to_string(), 300_000, 300_250),
            ("chr1".to_string(), 0, 200),
            ("chr1".to_string(), 64_950, 65_150),
            ("chr1".to_string(), 195_000, 195_500),
            ("chr1".to_string(), 129_980, 130_100),
        ];
        let got = core
            .fetch_many(&queries, false, true, None, false, false, false)
            .unwrap();
        for ((_, s, e), seq) in queries.iter().zip(got.iter()) {
            assert_eq!(seq, &full_seq[*s as usize..*e as usize]);
        }

        // Verify non-BGZF plain gzip is rejected as UnsupportedCompression
        let bad_gz = dir.join("plain.fa.gz");
        let mut comp = Compressor::new(CompressionLvl::default());
        let mut gz = vec![0u8; comp.gzip_compress_bound(16)];
        let w = comp.gzip_compress(b">c\nACGT\n", &mut gz).unwrap();
        gz.truncate(w);
        std::fs::write(&bad_gz, &gz).unwrap();
        let err =
            build_bgzf_indices(&bad_gz, Some(&fai), Some(&gzi), 128 * 1024, Some(16), 2).unwrap_err();
        assert!(matches!(err, KaiError::UnsupportedCompression(_)));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
