//! Zero-`libhts` BGZF block scanner, parallel `libdeflater`+`rayon` `.fai`/`.gzi`
//! indexer, and bounded-RAM windowed LRU-cached BGZF random-access reader.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};

use libdeflater::Decompressor;
use memmap2::Mmap;
use rayon::prelude::*;

use crate::fai::{write_fai_file, FaiRecord, FaiScanner, KaiError};
use crate::memory::{run_bounded, HIGH_TIER_API_CACHE_BYTES};

pub const BGZF_MAX_BLOCK_SIZE: usize = 65_536;
pub const DEFAULT_CACHE_BYTES: usize = HIGH_TIER_API_CACHE_BYTES; // 16 MiB (high-tier API default)

/// Full BGZF block metadata obtained from scanning BGZF headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BgzfBlockMeta {
    pub cstart: u64,
    pub clen: u32,
    pub ustart: u64,
    pub ulen: u32,
}

/// Compact `.gzi` entry (compressed offset + uncompressed offset).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GziEntry {
    pub cstart: u64,
    pub ustart: u64,
}

/// Parse a single BGZF block header + ISIZE footer at `cstart` within `data`.
/// Returns `(clen, ulen)`.
#[inline]
pub fn parse_bgzf_block_at(data: &[u8], cstart: usize) -> Result<(usize, usize), KaiError> {
    let unsupported = || {
        KaiError::UnsupportedCompression(
            "Compressed FASTA is only supported in BGZF format. Use \
             the samtools bgzip utility (instead of gzip) to \
             compress your FASTA. \
             For example: gunzip file.fa.gz; bgzip file.fa"
                .to_string(),
        )
    };

    if cstart + 18 > data.len() {
        return Err(unsupported());
    }
    let h = &data[cstart..];
    // ID1=31, ID2=139, CM=8 (DEFLATE), FLG must have FEXTRA (0x04) set.
    if h[0] != 0x1f || h[1] != 0x8b || h[2] != 0x08 || (h[3] & 0x04) == 0 {
        return Err(unsupported());
    }
    let xlen = u16::from_le_bytes([h[10], h[11]]) as usize;
    let extra_end = 12 + xlen;
    if cstart + extra_end + 8 > data.len() {
        return Err(unsupported());
    }

    // Walk RFC 1952 extra subfields to locate the BGZF `BC` subfield (SI1=66, SI2=67, SLEN=2).
    let mut pos = 12usize;
    let mut bsize_opt: Option<usize> = None;
    while pos + 4 <= extra_end {
        let si1 = h[pos];
        let si2 = h[pos + 1];
        let slen = u16::from_le_bytes([h[pos + 2], h[pos + 3]]) as usize;
        pos += 4;
        if pos + slen > extra_end {
            return Err(unsupported());
        }
        if si1 == b'B' && si2 == b'C' && slen == 2 {
            let bsize = u16::from_le_bytes([h[pos], h[pos + 1]]) as usize;
            bsize_opt = Some(bsize);
            break;
        }
        pos += slen;
    }

    let bsize = bsize_opt.ok_or_else(unsupported)?;
    let clen = bsize + 1;
    if clen < extra_end + 8 || cstart + clen > data.len() {
        return Err(unsupported());
    }

    let isize_off = cstart + clen - 4;
    let ulen = u32::from_le_bytes([
        data[isize_off],
        data[isize_off + 1],
        data[isize_off + 2],
        data[isize_off + 3],
    ]) as usize;

    if ulen > BGZF_MAX_BLOCK_SIZE {
        return Err(unsupported());
    }

    Ok((clen, ulen))
}

/// Scan all BGZF block headers in `data` in O(num_blocks) without decompressing.
/// Verifies the trailing empty BGZF EOF marker block.
/// Returns `(blocks_without_eof, had_eof)`.
pub fn scan_bgzf_blocks(data: &[u8], filename: &str) -> Result<Vec<BgzfBlockMeta>, KaiError> {
    if data.is_empty() {
        return Err(KaiError::UnsupportedCompression(
            "Compressed FASTA is only supported in BGZF format. Use \
             the samtools bgzip utility (instead of gzip) to \
             compress your FASTA. \
             For example: gunzip file.fa.gz; bgzip file.fa"
                .to_string(),
        ));
    }

    let mut blocks = Vec::new();
    let mut cpos: usize = 0;
    let mut upos: u64 = 0;

    while cpos < data.len() {
        let (clen, ulen) = parse_bgzf_block_at(data, cpos)?;
        blocks.push(BgzfBlockMeta {
            cstart: cpos as u64,
            clen: clen as u32,
            ustart: upos,
            ulen: ulen as u32,
        });
        cpos += clen;
        upos += ulen as u64;
    }

    // htslib / pyfaidx requires the final block to be an empty EOF marker (ulen == 0)
    // and discards it from the `.gzi` index.
    let eof = blocks.pop().ok_or_else(|| {
        KaiError::Io(format!(
            "BGZF EOF marker not found. File {} is not a valid BGZF file.",
            filename
        ))
    })?;
    if eof.ulen != 0 {
        return Err(KaiError::Io(format!(
            "BGZF EOF marker not found. File {} is not a valid BGZF file.",
            filename
        )));
    }

    Ok(blocks)
}

/// Validate that a file begins with a valid BGZF block header (without scanning the whole file).
pub fn validate_bgzf_header(data: &[u8]) -> Result<(), KaiError> {
    parse_bgzf_block_at(data, 0).map(|_| ())
}

/// Write htslib-compatible `.gzi` binary index file.
///
/// Matches `htslib` (`samtools faidx`): omits block 0 `(0, 0)` and any empty blocks (`ulen == 0`).
pub fn write_gzi_file(gzi_path: &Path, blocks: &[BgzfBlockMeta]) -> Result<(), KaiError> {
    let file = File::create(gzi_path).map_err(|e| {
        KaiError::Io(format!(
            "Could not write .gzi index {}: {}",
            gzi_path.display(),
            e
        ))
    })?;
    let mut writer = BufWriter::new(file);
    let non_empty_after_first: Vec<&BgzfBlockMeta> = blocks
        .iter()
        .skip(1)
        .filter(|b| b.ulen > 0)
        .collect();
    let count = non_empty_after_first.len() as u64;
    writer
        .write_all(&count.to_le_bytes())
        .map_err(|e| KaiError::Io(e.to_string()))?;
    for blk in non_empty_after_first {
        writer
            .write_all(&blk.cstart.to_le_bytes())
            .map_err(|e| KaiError::Io(e.to_string()))?;
        writer
            .write_all(&blk.ustart.to_le_bytes())
            .map_err(|e| KaiError::Io(e.to_string()))?;
    }
    writer.flush().map_err(|e| KaiError::Io(e.to_string()))?;
    Ok(())
}

/// Read htslib-compatible `.gzi` binary index file.
/// Always prepends block 0 `(cstart=0, ustart=0)` matching `htslib` and `pyfaidx`.
pub fn read_gzi_file(gzi_path: &Path) -> Result<Vec<GziEntry>, KaiError> {
    let bytes = std::fs::read(gzi_path).map_err(|e| {
        KaiError::Io(format!(
            "Could not read .gzi index {}: {}",
            gzi_path.display(),
            e
        ))
    })?;
    if bytes.len() < 8 {
        return Err(KaiError::Indexing(format!(
            "Unexpected end of .gzi file {}",
            gzi_path.display()
        )));
    }
    let count = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    let expected_len = 8usize
        .checked_add(count.checked_mul(16).ok_or_else(|| {
            KaiError::Indexing("Corrupted .gzi block count overflow".to_string())
        })?)
        .ok_or_else(|| KaiError::Indexing("Corrupted .gzi size overflow".to_string()))?;
    if bytes.len() < expected_len {
        return Err(KaiError::Indexing("Unexpected end of .gzi file.".to_string()));
    }

    let mut entries = Vec::with_capacity(count + 1);
    entries.push(GziEntry {
        cstart: 0,
        ustart: 0,
    });
    for i in 0..count {
        let base = 8 + i * 16;
        let cstart = u64::from_le_bytes(bytes[base..base + 8].try_into().unwrap());
        let ustart = u64::from_le_bytes(bytes[base + 8..base + 16].try_into().unwrap());
        entries.push(GziEntry { cstart, ustart });
    }
    Ok(entries)
}

/// Decompress a single BGZF block from `data` using a reusable `libdeflater::Decompressor`.
#[inline]
pub fn decompress_bgzf_block(
    decomp: &mut Decompressor,
    data: &[u8],
    cstart: usize,
    clen: usize,
    ulen: usize,
) -> Result<Vec<u8>, KaiError> {
    let src = &data[cstart..cstart + clen];
    let mut out = vec![0u8; ulen];
    let written = decomp.gzip_decompress(src, &mut out).map_err(|e| {
        KaiError::Io(format!(
            "BGZF decompression failed at compressed offset {}: {:?}",
            cstart, e
        ))
    })?;
    if written != ulen {
        return Err(KaiError::Io(format!(
            "BGZF block uncompressed size mismatch at {}: expected {}, got {}",
            cstart, ulen, written
        )));
    }
    Ok(out)
}

/// Parallel `libdeflater` + bounded `rayon` BGZF `.fai` and `.gzi` builder with bounded RAM.
///
/// Scans block headers once, decompresses blocks in bounded batches (`<= 32` blocks in low-RAM
/// mode, `<= 64` blocks normally) using a bounded worker pool (`max_threads`), feeds
/// decompressed blocks in order into `FaiScanner`, and writes `.fai` and/or `.gzi` atomically.
pub fn build_bgzf_indices(
    fasta_path: &Path,
    fai_path: Option<&Path>,
    gzi_path: Option<&Path>,
    cache_bytes: usize,
    batch_blocks_override: Option<usize>,
    max_threads: usize,
) -> Result<(Option<Vec<FaiRecord>>, Vec<BgzfBlockMeta>), KaiError> {
    let file = File::open(fasta_path).map_err(|e| {
        KaiError::Io(format!(
            "Cannot read FASTA from file {}: {}",
            fasta_path.display(),
            e
        ))
    })?;
    let meta = file.metadata().map_err(|e| KaiError::Io(e.to_string()))?;
    if meta.len() == 0 {
        return Err(KaiError::UnsupportedCompression(
            "Compressed FASTA is only supported in BGZF format.".to_string(),
        ));
    }

    // SAFETY: Read-only mapping of a local file during indexing.
    let mmap = unsafe { Mmap::map(&file) }.map_err(|e| {
        KaiError::Io(format!("Failed to mmap {}: {}", fasta_path.display(), e))
    })?;

    let blocks = scan_bgzf_blocks(&mmap, &fasta_path.display().to_string())?;

    let fai_records = if let Some(out_fai) = fai_path {
        let mut scanner = FaiScanner::new(fasta_path.display().to_string());
        let batch_blocks = batch_blocks_override
            .unwrap_or_else(|| (cache_bytes / BGZF_MAX_BLOCK_SIZE).clamp(4, 64))
            .clamp(4, 64);

        for batch in blocks.chunks(batch_blocks) {
            let decompressed: Result<Vec<Vec<u8>>, KaiError> = if max_threads <= 1 || batch.len() <= 2 {
                let mut decomp = Decompressor::new();
                batch
                    .iter()
                    .map(|blk| {
                        if blk.ulen == 0 {
                            let _ = decompress_bgzf_block(
                                &mut decomp,
                                &mmap,
                                blk.cstart as usize,
                                blk.clen as usize,
                                0,
                            )?;
                            Ok(Vec::new())
                        } else {
                            decompress_bgzf_block(
                                &mut decomp,
                                &mmap,
                                blk.cstart as usize,
                                blk.clen as usize,
                                blk.ulen as usize,
                            )
                        }
                    })
                    .collect()
            } else {
                run_bounded(max_threads, batch.len(), || {
                    batch
                        .par_iter()
                        .map_init(Decompressor::new, |decomp, blk| {
                            if blk.ulen == 0 {
                                let _ = decompress_bgzf_block(
                                    decomp,
                                    &mmap,
                                    blk.cstart as usize,
                                    blk.clen as usize,
                                    0,
                                )?;
                                Ok(Vec::new())
                            } else {
                                decompress_bgzf_block(
                                    decomp,
                                    &mmap,
                                    blk.cstart as usize,
                                    blk.clen as usize,
                                    blk.ulen as usize,
                                )
                            }
                        })
                        .collect()
                })
            };

            for buf in decompressed? {
                if !buf.is_empty() {
                    scanner.feed_slice(&buf)?;
                }
            }
        }

        let records = scanner.finish()?;
        write_fai_file(out_fai, &records)?;
        Some(records)
    } else {
        None
    };

    if let Some(out_gzi) = gzi_path {
        write_gzi_file(out_gzi, &blocks)?;
    }

    Ok((fai_records, blocks))
}

// ---------------------------------------------------------------------------
// Bounded-RAM O(1) LRU cache for decompressed BGZF blocks
// ---------------------------------------------------------------------------

struct LruNode {
    key: usize,
    data: Arc<Vec<u8>>,
    prev: Option<usize>,
    next: Option<usize>,
}

/// Bounded-byte O(1) LRU cache storing decompressed BGZF blocks as `Arc<Vec<u8>>`.
pub struct LruBlockCache {
    max_bytes: usize,
    current_bytes: usize,
    map: HashMap<usize, usize>, // block_idx -> node_idx
    nodes: Vec<Option<LruNode>>,
    free_list: Vec<usize>,
    head: Option<usize>, // Most recently used
    tail: Option<usize>, // Least recently used
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

impl LruBlockCache {
    pub fn new(max_bytes: usize) -> Self {
        let effective = max_bytes.max(BGZF_MAX_BLOCK_SIZE);
        Self {
            max_bytes: effective,
            current_bytes: 0,
            map: HashMap::new(),
            nodes: Vec::new(),
            free_list: Vec::new(),
            head: None,
            tail: None,
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    #[inline]
    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    #[inline]
    pub fn current_bytes(&self) -> usize {
        self.current_bytes
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn clear(&mut self) {
        self.map.clear();
        self.nodes.clear();
        self.free_list.clear();
        self.head = None;
        self.tail = None;
        self.current_bytes = 0;
    }

    pub fn set_max_bytes(&mut self, max_bytes: usize) {
        self.max_bytes = max_bytes.max(BGZF_MAX_BLOCK_SIZE);
        while self.current_bytes > self.max_bytes && self.tail.is_some() {
            self.evict_lru();
        }
    }

    #[inline]
    pub fn get(&mut self, key: usize) -> Option<Arc<Vec<u8>>> {
        if let Some(&node_idx) = self.map.get(&key) {
            self.hits += 1;
            self.move_to_front(node_idx);
            let data = self.nodes[node_idx].as_ref().unwrap().data.clone();
            Some(data)
        } else {
            self.misses += 1;
            None
        }
    }

    #[inline]
    pub fn peek(&self, key: usize) -> Option<Arc<Vec<u8>>> {
        self.map
            .get(&key)
            .and_then(|&idx| self.nodes[idx].as_ref().map(|n| n.data.clone()))
    }

    pub fn insert(&mut self, key: usize, data: Arc<Vec<u8>>) {
        let data_len = data.len();
        if let Some(&existing_idx) = self.map.get(&key) {
            let old_len = self.nodes[existing_idx].as_ref().unwrap().data.len();
            self.current_bytes = self.current_bytes.saturating_sub(old_len) + data_len;
            self.nodes[existing_idx].as_mut().unwrap().data = data;
            self.move_to_front(existing_idx);
            while self.current_bytes > self.max_bytes && self.map.len() > 1 {
                self.evict_lru();
            }
            return;
        }

        while self.current_bytes + data_len > self.max_bytes && !self.map.is_empty() {
            self.evict_lru();
        }

        let node = LruNode {
            key,
            data,
            prev: None,
            next: self.head,
        };

        let node_idx = if let Some(slot) = self.free_list.pop() {
            self.nodes[slot] = Some(node);
            slot
        } else {
            let slot = self.nodes.len();
            self.nodes.push(Some(node));
            slot
        };

        if let Some(old_head) = self.head {
            self.nodes[old_head].as_mut().unwrap().prev = Some(node_idx);
        } else {
            self.tail = Some(node_idx);
        }
        self.head = Some(node_idx);
        self.map.insert(key, node_idx);
        self.current_bytes += data_len;
    }

    #[inline]
    fn move_to_front(&mut self, node_idx: usize) {
        if self.head == Some(node_idx) {
            return;
        }
        let (prev, next) = {
            let n = self.nodes[node_idx].as_ref().unwrap();
            (n.prev, n.next)
        };
        if let Some(p) = prev {
            self.nodes[p].as_mut().unwrap().next = next;
        }
        if let Some(nx) = next {
            self.nodes[nx].as_mut().unwrap().prev = prev;
        } else {
            self.tail = prev;
        }
        let old_head = self.head;
        if let Some(h) = old_head {
            self.nodes[h].as_mut().unwrap().prev = Some(node_idx);
        }
        {
            let n = self.nodes[node_idx].as_mut().unwrap();
            n.prev = None;
            n.next = old_head;
        }
        self.head = Some(node_idx);
        if self.tail.is_none() {
            self.tail = Some(node_idx);
        }
    }

    fn evict_lru(&mut self) {
        let Some(tail_idx) = self.tail else {
            return;
        };
        let evicted = self.nodes[tail_idx].take().unwrap();
        self.tail = evicted.prev;
        if let Some(new_tail) = self.tail {
            self.nodes[new_tail].as_mut().unwrap().next = None;
        } else {
            self.head = None;
        }
        self.map.remove(&evicted.key);
        self.current_bytes = self.current_bytes.saturating_sub(evicted.data.len());
        self.free_list.push(tail_idx);
        self.evictions += 1;
    }
}

thread_local! {
    static TLS_DECOMPRESSOR: RefCell<Decompressor> = RefCell::new(Decompressor::new());
}

/// Windowed LRU-cached random-access BGZF reader backed by `mmap` + `.gzi`.
pub struct BgzfReaderCore {
    mmap: Mmap,
    entries: Vec<GziEntry>,
    cache: Mutex<LruBlockCache>,
    max_threads: usize,
}

impl BgzfReaderCore {
    pub fn open(
        fasta_path: &Path,
        gzi_entries: Vec<GziEntry>,
        cache_bytes: usize,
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
        if meta.len() == 0 {
            return Err(KaiError::UnsupportedCompression(
                "Compressed FASTA is only supported in BGZF format.".to_string(),
            ));
        }
        // SAFETY: Read-only mmap of immutable BGZF file.
        let mmap = unsafe { Mmap::map(&file) }.map_err(|e| {
            KaiError::Io(format!("Failed to mmap {}: {}", fasta_path.display(), e))
        })?;
        validate_bgzf_header(&mmap)?;
        Ok(Self {
            mmap,
            entries: gzi_entries,
            cache: Mutex::new(LruBlockCache::new(cache_bytes)),
            max_threads: max_threads.clamp(1, 8),
        })
    }

    #[inline]
    pub fn max_threads(&self) -> usize {
        self.max_threads
    }

    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn cache_bytes(&self) -> usize {
        self.cache.lock().unwrap().max_bytes()
    }

    pub fn set_cache_bytes(&self, max_bytes: usize) {
        self.cache.lock().unwrap().set_max_bytes(max_bytes);
    }

    pub fn clear_cache(&self) {
        self.cache.lock().unwrap().clear();
    }

    pub fn cache_stats(&self) -> (usize, usize, usize, u64, u64, u64) {
        let c = self.cache.lock().unwrap();
        (c.max_bytes(), c.current_bytes(), c.len(), c.hits, c.misses, c.evictions)
    }

    /// Find the canonical block index for uncompressed offset `uoffset`
    /// using upper-bound (`bisect_right`) minus 1, which skips empty intermediate blocks
    /// sharing the same `ustart`.
    #[inline]
    pub fn block_index_for_offset(&self, uoffset: u64) -> usize {
        let pos = self.entries.partition_point(|e| e.ustart <= uoffset);
        pos.saturating_sub(1)
    }

    /// Fetch (or decompress and cache) decompressed bytes for block `block_idx`.
    pub fn get_block(&self, block_idx: usize) -> Result<Arc<Vec<u8>>, KaiError> {
        {
            let mut guard = self.cache.lock().unwrap();
            if let Some(hit) = guard.get(block_idx) {
                return Ok(hit);
            }
        }
        let cstart = self.entries[block_idx].cstart as usize;
        let (clen, ulen) = parse_bgzf_block_at(&self.mmap, cstart)?;
        let buf = if ulen == 0 {
            Vec::new()
        } else {
            TLS_DECOMPRESSOR.with(|cell| {
                let mut decomp = cell.borrow_mut();
                decompress_bgzf_block(&mut decomp, &self.mmap, cstart, clen, ulen)
            })?
        };
        let arc = Arc::new(buf);
        {
            let mut guard = self.cache.lock().unwrap();
            guard.insert(block_idx, arc.clone());
        }
        Ok(arc)
    }

    /// Prefetch a deduplicated sorted list of block indices using bounded threads
    /// and `libdeflater`, populating the LRU cache (bounded by `max_bytes`).
    pub fn prefetch_blocks_parallel(&self, block_indices: &[usize]) -> Result<(), KaiError> {
        if block_indices.is_empty() {
            return Ok(());
        }
        let missing: Vec<usize> = {
            let guard = self.cache.lock().unwrap();
            block_indices
                .iter()
                .copied()
                .filter(|&idx| idx < self.entries.len() && guard.peek(idx).is_none())
                .collect()
        };
        if missing.is_empty() {
            return Ok(());
        }

        let decompressed: Result<Vec<(usize, Arc<Vec<u8>>)>, KaiError> =
            if self.max_threads <= 1 || missing.len() <= 2 {
                TLS_DECOMPRESSOR.with(|cell| {
                    let mut decomp = cell.borrow_mut();
                    missing
                        .iter()
                        .map(|&idx| {
                            let cstart = self.entries[idx].cstart as usize;
                            let (clen, ulen) = parse_bgzf_block_at(&self.mmap, cstart)?;
                            let buf = if ulen == 0 {
                                Vec::new()
                            } else {
                                decompress_bgzf_block(&mut decomp, &self.mmap, cstart, clen, ulen)?
                            };
                            Ok((idx, Arc::new(buf)))
                        })
                        .collect()
                })
            } else {
                run_bounded(self.max_threads, missing.len(), || {
                    missing
                        .par_iter()
                        .map(|&idx| {
                            let cstart = self.entries[idx].cstart as usize;
                            let (clen, ulen) = parse_bgzf_block_at(&self.mmap, cstart)?;
                            let buf = if ulen == 0 {
                                Vec::new()
                            } else {
                                TLS_DECOMPRESSOR.with(|cell| {
                                    let mut decomp = cell.borrow_mut();
                                    decompress_bgzf_block(&mut decomp, &self.mmap, cstart, clen, ulen)
                                })?
                            };
                            Ok((idx, Arc::new(buf)))
                        })
                        .collect()
                })
            };

        let items = decompressed?;
        let mut guard = self.cache.lock().unwrap();
        for (idx, arc) in items {
            guard.insert(idx, arc);
        }
        Ok(())
    }

    /// Read up to `len` uncompressed bytes starting at `u_start` into `out` (appending).
    pub fn read_uncompressed_into(
        &self,
        u_start: u64,
        len: usize,
        out: &mut Vec<u8>,
    ) -> Result<(), KaiError> {
        if len == 0 || self.entries.is_empty() {
            return Ok(());
        }
        let mut blk_idx = self.block_index_for_offset(u_start);
        let mut within = (u_start - self.entries[blk_idx].ustart) as usize;
        let mut remaining = len;

        while remaining > 0 && blk_idx < self.entries.len() {
            let block = self.get_block(blk_idx)?;
            if block.is_empty() {
                blk_idx += 1;
                within = 0;
                continue;
            }
            if within >= block.len() {
                // Edge case if u_start fell exactly on end of last block
                blk_idx += 1;
                within = 0;
                continue;
            }
            let avail = block.len() - within;
            let take = avail.min(remaining);
            out.extend_from_slice(&block[within..within + take]);
            remaining -= take;
            blk_idx += 1;
            within = 0;
        }
        Ok(())
    }

    /// Read uncompressed bytes using a pre-loaded temporary block map (used for lock-free
    /// parallel batch extraction across windows bounded by `cache_bytes`).
    pub fn read_uncompressed_from_map(
        &self,
        u_start: u64,
        len: usize,
        blocks: &HashMap<usize, Arc<Vec<u8>>>,
        out: &mut Vec<u8>,
    ) -> Result<(), KaiError> {
        if len == 0 || self.entries.is_empty() {
            return Ok(());
        }
        let mut blk_idx = self.block_index_for_offset(u_start);
        let mut within = (u_start - self.entries[blk_idx].ustart) as usize;
        let mut remaining = len;

        while remaining > 0 && blk_idx < self.entries.len() {
            let block = match blocks.get(&blk_idx) {
                Some(b) => b.clone(),
                None => self.get_block(blk_idx)?,
            };
            if block.is_empty() || within >= block.len() {
                blk_idx += 1;
                within = 0;
                continue;
            }
            let avail = block.len() - within;
            let take = avail.min(remaining);
            out.extend_from_slice(&block[within..within + take]);
            remaining -= take;
            blk_idx += 1;
            within = 0;
        }
        Ok(())
    }

    /// Decompress a set of block indices into a `HashMap` (reusing LRU cache hits and
    /// decompressing misses in parallel with `rayon`, updating the LRU cache afterward).
    pub fn load_blocks_map(
        &self,
        block_indices: &[usize],
    ) -> Result<HashMap<usize, Arc<Vec<u8>>>, KaiError> {
        let mut result = HashMap::with_capacity(block_indices.len());
        let mut missing = Vec::new();
        {
            let mut guard = self.cache.lock().unwrap();
            for &idx in block_indices {
                if idx >= self.entries.len() {
                    continue;
                }
                if let Some(hit) = guard.get(idx) {
                    result.insert(idx, hit);
                } else {
                    missing.push(idx);
                }
            }
        }
        if !missing.is_empty() {
            let decompressed: Result<Vec<(usize, Arc<Vec<u8>>)>, KaiError> =
                if self.max_threads <= 1 || missing.len() <= 2 {
                    TLS_DECOMPRESSOR.with(|cell| {
                        let mut decomp = cell.borrow_mut();
                        missing
                            .iter()
                            .map(|&idx| {
                                let cstart = self.entries[idx].cstart as usize;
                                let (clen, ulen) = parse_bgzf_block_at(&self.mmap, cstart)?;
                                let buf = if ulen == 0 {
                                    Vec::new()
                                } else {
                                    decompress_bgzf_block(&mut decomp, &self.mmap, cstart, clen, ulen)?
                                };
                                Ok((idx, Arc::new(buf)))
                            })
                            .collect()
                    })
                } else {
                    run_bounded(self.max_threads, missing.len(), || {
                        missing
                            .par_iter()
                            .map(|&idx| {
                                let cstart = self.entries[idx].cstart as usize;
                                let (clen, ulen) = parse_bgzf_block_at(&self.mmap, cstart)?;
                                let buf = if ulen == 0 {
                                    Vec::new()
                                } else {
                                    TLS_DECOMPRESSOR.with(|cell| {
                                        let mut decomp = cell.borrow_mut();
                                        decompress_bgzf_block(
                                            &mut decomp,
                                            &self.mmap,
                                            cstart,
                                            clen,
                                            ulen,
                                        )
                                    })?
                                };
                                Ok((idx, Arc::new(buf)))
                            })
                            .collect()
                    })
                };
            let items = decompressed?;
            let mut guard = self.cache.lock().unwrap();
            for (idx, arc) in items {
                guard.insert(idx, arc.clone());
                result.insert(idx, arc);
            }
        }
        Ok(result)
    }

    /// Determine inclusive block range `(first_blk, last_blk)` covering `[u_start, u_start + len)`.
    #[inline]
    pub fn block_range(&self, u_start: u64, len: usize) -> (usize, usize) {
        if self.entries.is_empty() || len == 0 {
            return (0, 0);
        }
        let first = self.block_index_for_offset(u_start);
        let u_last = u_start.saturating_add(len as u64 - 1);
        let last = self.block_index_for_offset(u_last);
        (first, last)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use libdeflater::{CompressionLvl, Compressor};

    fn make_bgzf_block(raw: &[u8]) -> Vec<u8> {
        let mut comp = Compressor::new(CompressionLvl::default());
        let max_sz = comp.gzip_compress_bound(raw.len());
        let mut gz = vec![0u8; max_sz];
        let written = comp.gzip_compress(raw, &mut gz).unwrap();
        gz.truncate(written);
        // Standard gzip header is 10 bytes (ID1,ID2,CM,FLG=0,MTIME(4),XFL,OS) + deflate + 8-byte trailer.
        // Convert to BGZF by setting FLG=0x04 and inserting XLEN=6, BC subfield.
        let deflate_and_trailer = &gz[10..];
        let bsize = (12 + 6 + deflate_and_trailer.len() - 1) as u16;
        let mut block = Vec::with_capacity(bsize as usize + 1);
        block.extend_from_slice(&[0x1f, 0x8b, 0x08, 0x04, 0, 0, 0, 0, 0, 255]);
        block.extend_from_slice(&6u16.to_le_bytes()); // XLEN=6
        block.extend_from_slice(&[b'B', b'C']);
        block.extend_from_slice(&2u16.to_le_bytes()); // SLEN=2
        block.extend_from_slice(&bsize.to_le_bytes());
        block.extend_from_slice(deflate_and_trailer);
        block
    }

    #[test]
    fn test_bgzf_scan_index_and_lru_read() {
        let dir = std::env::temp_dir().join(format!("kaiindex_bgzf_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let fa_gz = dir.join("test.fa.gz");
        let fai = dir.join("test.fa.gz.fai");
        let gzi = dir.join("test.fa.gz.gzi");

        // Build multi-block BGZF with an empty intermediate block (canonical virtual offset test)
        let mut raw = Vec::new();
        raw.extend_from_slice(b">chr1 first contig\n");
        let line = b"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT\n";
        for _ in 0..1500 {
            raw.extend_from_slice(line);
        }
        raw.extend_from_slice(b">chr2 second\nTTTTGGGGAAAA\n");

        let mut bgzf_bytes = Vec::new();
        bgzf_bytes.extend_from_slice(&make_bgzf_block(&raw[..65000]));
        bgzf_bytes.extend_from_slice(&make_bgzf_block(b"")); // empty intermediate block
        bgzf_bytes.extend_from_slice(&make_bgzf_block(&raw[65000..]));
        bgzf_bytes.extend_from_slice(&make_bgzf_block(b"")); // EOF marker
        std::fs::write(&fa_gz, &bgzf_bytes).unwrap();

        let (recs, blocks) =
            build_bgzf_indices(&fa_gz, Some(&fai), Some(&gzi), 1024 * 1024, Some(16), 2).unwrap();
        let recs = recs.unwrap();
        assert_eq!(recs.len(), 2);
        assert_eq!(recs[0].name, "chr1");
        assert_eq!(recs[0].rlen, 1500 * 80);
        assert_eq!(recs[1].name, "chr2");
        assert_eq!(recs[1].rlen, 12);
        assert_eq!(blocks.len(), 3); // block0, empty intermediate, block2 (EOF popped)

        // Reload `.gzi` and read across the empty intermediate block boundary
        // (htslib-compatible .gzi omits empty intermediate blocks, so 2 non-empty blocks remain)
        let gzi_entries = read_gzi_file(&gzi).unwrap();
        assert_eq!(gzi_entries.len(), 2);
        let reader = BgzfReaderCore::open(&fa_gz, gzi_entries, 128 * 1024, 2).unwrap();

        let mut buf = Vec::new();
        reader.read_uncompressed_into(64990, 30, &mut buf).unwrap();
        assert_eq!(&buf[..], &raw[64990..65020]);

        // Test LRU cache eviction strictly respects budget
        let mut cache = LruBlockCache::new(BGZF_MAX_BLOCK_SIZE * 2);
        cache.insert(0, Arc::new(vec![1u8; BGZF_MAX_BLOCK_SIZE]));
        cache.insert(1, Arc::new(vec![2u8; BGZF_MAX_BLOCK_SIZE]));
        assert_eq!(cache.len(), 2);
        assert!(cache.get(0).is_some()); // touch 0 -> 1 is now LRU
        cache.insert(2, Arc::new(vec![3u8; BGZF_MAX_BLOCK_SIZE]));
        assert_eq!(cache.len(), 2);
        assert!(cache.peek(0).is_some());
        assert!(cache.peek(1).is_none()); // 1 evicted
        assert!(cache.peek(2).is_some());
        assert_eq!(cache.evictions, 1);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
