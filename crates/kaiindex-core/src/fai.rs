//! SIMD-accelerated FASTA `.fai` indexing and record geometry.
//!
//! Uses `memchr` for newline scanning and implements exact `pyfaidx` / `samtools faidx`
//! `.fai` generation and validation rules for both plain mmap FASTA and streaming BGZF blocks.

use std::fmt::Write as FmtWrite;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use memchr::memchr;
use memmap2::Mmap;

/// Unified error type for `kaiindex-core`.
#[derive(Debug, Clone)]
pub enum KaiError {
    Indexing(String),
    Io(String),
    UnsupportedCompression(String),
    Fetch(String),
    Bed(String),
    Value(String),
}

impl std::fmt::Display for KaiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            KaiError::Indexing(s)
            | KaiError::Io(s)
            | KaiError::UnsupportedCompression(s)
            | KaiError::Fetch(s)
            | KaiError::Bed(s)
            | KaiError::Value(s) => f.write_str(s),
        }
    }
}

impl std::error::Error for KaiError {}

/// Single `.fai` index record plus derived byte-end boundaries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FaiRecord {
    pub name: String,
    pub rlen: u64,
    pub offset: u64,
    pub lenc: u64,
    pub lenb: u64,
    pub bend: u64,
    pub prev_bend: u64,
}

impl FaiRecord {
    #[inline]
    pub fn compute_bend(rlen: u64, offset: u64, lenc: u64, lenb: u64) -> u64 {
        if lenc == 0 {
            offset
        } else {
            let nlines = rlen.div_ceil(lenc);
            let nl = lenb.saturating_sub(lenc);
            offset + nlines * nl + rlen
        }
    }

    pub fn new(
        name: String,
        rlen: u64,
        offset: u64,
        lenc: u64,
        lenb: u64,
        prev_bend: u64,
    ) -> Self {
        let bend = Self::compute_bend(rlen, offset, lenc, lenb);
        Self {
            name,
            rlen,
            offset,
            lenc,
            lenb,
            bend,
            prev_bend,
        }
    }
}

/// Exact `pyfaidx.check_bad_lines` rule: allows at most one short final sequence line,
/// optionally followed by one single-byte blank line (`\n`) before the next entry or EOF.
#[inline]
fn check_bad_lines(bad_lines: &[(u64, u64)], last_line: u64) -> bool {
    match bad_lines.len() {
        0 => true,
        1 => bad_lines[0].0 == last_line,
        2 => {
            if bad_lines[0].0 == last_line {
                false
            } else {
                bad_lines[1].0 == last_line
                    && bad_lines[1].1 == 1
                    && bad_lines[0].0 + 1 == last_line
                    && bad_lines[0].1 > 1
            }
        }
        _ => false,
    }
}

/// Streaming SIMD line scanner that builds `.fai` records from either an mmap slice
/// or a sequence of decompressed BGZF blocks.
pub struct FaiScanner {
    filename: String,
    records: Vec<FaiRecord>,
    rname: Option<String>,
    offset: u64,
    thisoffset: u64,
    rlen: u64,
    clen: u64,
    blen: u64,
    line_idx: u64,
    prev_bend: u64,
    valid_entry: bool,
    has_any_line: bool,
    bad_lines: Vec<(u64, u64)>,
    pending: Vec<u8>,
}

impl FaiScanner {
    pub fn new(filename: impl Into<String>) -> Self {
        Self {
            filename: filename.into(),
            records: Vec::new(),
            rname: None,
            offset: 0,
            thisoffset: 0,
            rlen: 0,
            clen: 0,
            blen: 0,
            line_idx: 0,
            prev_bend: 0,
            valid_entry: false,
            has_any_line: false,
            bad_lines: Vec::with_capacity(4),
            pending: Vec::new(),
        }
    }

    /// Feed a contiguous slice of raw FASTA bytes (mmap or decompressed BGZF block).
    pub fn feed_slice(&mut self, data: &[u8]) -> Result<(), KaiError> {
        if data.is_empty() {
            return Ok(());
        }
        let mut pos = 0usize;

        // If we have a partial line carried over from a previous chunk (BGZF block boundary),
        // complete it first.
        if !self.pending.is_empty() {
            if let Some(nl) = memchr(b'\n', data) {
                let mut line_buf = std::mem::take(&mut self.pending);
                line_buf.extend_from_slice(&data[..=nl]);
                self.process_line(&line_buf)?;
                pos = nl + 1;
            } else {
                self.pending.extend_from_slice(data);
                return Ok(());
            }
        }

        // Fast SIMD memchr loop over complete `\n`-terminated lines in `data`.
        while pos < data.len() {
            let rest = &data[pos..];
            if let Some(nl) = memchr(b'\n', rest) {
                let line = &rest[..=nl];
                self.process_line(line)?;
                pos += nl + 1;
            } else {
                self.pending.extend_from_slice(rest);
                break;
            }
        }
        Ok(())
    }

    #[inline]
    fn process_line(&mut self, line: &[u8]) -> Result<(), KaiError> {
        self.has_any_line = true;
        let line_blen = line.len() as u64;

        // Strip trailing `\n` and `\r` bytes (matching Python `line.rstrip('\n\r')`).
        let mut content_end = line.len();
        while content_end > 0 && (line[content_end - 1] == b'\n' || line[content_end - 1] == b'\r')
        {
            content_end -= 1;
        }
        let line_clen = content_end as u64;

        let first_byte = line[0];

        if self.rname.is_none() && first_byte != b'>' {
            if first_byte == b';' || line[..content_end].iter().all(|b| b.is_ascii_whitespace()) {
                self.offset += line_blen;
                self.line_idx += 1;
                return Ok(());
            }
            return Err(KaiError::Indexing(format!(
                "Unexpected text before the first sequence definition line in {} at line {}. \
                 Check that sequence definition lines start with '>' and comment lines with ';'.",
                self.filename,
                self.line_idx + 1
            )));
        }

        if first_byte == b'>' {
            let prev_line = self.line_idx.saturating_sub(1);
            let valid = check_bad_lines(&self.bad_lines, prev_line);
            self.valid_entry = valid;
            if valid {
                if let Some(prev_name) = self.rname.take() {
                    let rec = FaiRecord::new(
                        prev_name,
                        self.rlen,
                        self.thisoffset,
                        self.clen,
                        self.blen,
                        self.prev_bend,
                    );
                    self.prev_bend = rec.bend;
                    self.records.push(rec);
                }
            } else {
                let prev_name = self.rname.as_deref().unwrap_or("");
                let bad_line_num = self.bad_lines[0].0 + 1;
                return Err(KaiError::Indexing(format!(
                    "Line length of fasta file is not consistent! \
                     Inconsistent line found in >{} at line {}.",
                    prev_name, bad_line_num
                )));
            }

            self.blen = 0;
            self.rlen = 0;
            self.clen = 0;
            self.bad_lines.clear();

            // Extract sequence name: `line.rstrip('\n\r')[1:].split()[0]`
            let header_slice = &line[1..content_end];
            let parsed_name = match std::str::from_utf8(header_slice) {
                Ok(s) => s.split_whitespace().next().map(|tok| tok.to_string()),
                Err(_) => {
                    let trimmed = header_slice
                        .iter()
                        .position(|b| !b.is_ascii_whitespace())
                        .map(|start| {
                            let tail = &header_slice[start..];
                            let len = tail
                                .iter()
                                .position(|b| b.is_ascii_whitespace())
                                .unwrap_or(tail.len());
                            String::from_utf8_lossy(&tail[..len]).into_owned()
                        });
                    trimmed
                }
            };
            match parsed_name {
                Some(name) if !name.is_empty() => {
                    self.rname = Some(name);
                }
                _ => {
                    let raw = String::from_utf8_lossy(&line[..content_end]);
                    return Err(KaiError::Indexing(format!(
                        "Bad sequence name {} at line {}.",
                        raw, self.line_idx
                    )));
                }
            }

            self.offset += line_blen;
            self.thisoffset = self.offset;
            self.line_idx += 1;
        } else {
            if self.blen == 0 {
                self.blen = line_blen;
            }
            if self.clen == 0 {
                self.clen = line_clen;
            }
            if line_blen != self.blen || line_blen == 1 {
                self.bad_lines.push((self.line_idx, line_blen));
            }
            self.offset += line_blen;
            self.rlen += line_clen;
            self.line_idx += 1;
        }

        Ok(())
    }

    /// Finish scanning at EOF and return all `.fai` records.
    pub fn finish(mut self) -> Result<Vec<FaiRecord>, KaiError> {
        if !self.pending.is_empty() {
            let tail = std::mem::take(&mut self.pending);
            self.process_line(&tail)?;
        }

        if !self.valid_entry {
            return Err(KaiError::Indexing(format!(
                "The FASTA file {} does not contain a valid sequence. \
                 Check that sequence definition lines start with '>'.",
                self.filename
            )));
        }

        if self.has_any_line {
            let last_line = self.line_idx - 1;
            if check_bad_lines(&self.bad_lines, last_line) {
                if let Some(name) = self.rname.take() {
                    let rec = FaiRecord::new(
                        name,
                        self.rlen,
                        self.thisoffset,
                        self.clen,
                        self.blen,
                        self.prev_bend,
                    );
                    self.records.push(rec);
                }
            } else {
                let prev_name = self.rname.as_deref().unwrap_or("");
                let bad_line_num = self.bad_lines[0].0 + 1;
                return Err(KaiError::Indexing(format!(
                    "Line length of fasta file is not consistent! \
                     Inconsistent line found in >{} at line {}.",
                    prev_name, bad_line_num
                )));
            }
        }

        Ok(self.records)
    }
}

/// Format `.fai` records to exact `samtools faidx` / `pyfaidx` tab-separated text.
pub fn format_fai_records(records: &[FaiRecord]) -> String {
    let mut out = String::with_capacity(records.len() * 48);
    for r in records {
        let _ = writeln!(
            out,
            "{}\t{}\t{}\t{}\t{}",
            r.name, r.rlen, r.offset, r.lenc, r.lenb
        );
    }
    out
}

/// Write `.fai` records to `index_path`.
pub fn write_fai_file(index_path: &Path, records: &[FaiRecord]) -> Result<(), KaiError> {
    let text = format_fai_records(records);
    let file = File::create(index_path).map_err(|_| {
        KaiError::Io(format!(
            "{} may not be writable. Please use Fasta(rebuild=False), Faidx(rebuild=False) or kaiindex --no-rebuild.",
            index_path.display()
        ))
    })?;
    let mut writer = BufWriter::new(file);
    writer.write_all(text.as_bytes()).map_err(|e| {
        KaiError::Io(format!(
            "Failed writing index {}: {}",
            index_path.display(),
            e
        ))
    })?;
    writer.flush().map_err(|e| {
        KaiError::Io(format!(
            "Failed flushing index {}: {}",
            index_path.display(),
            e
        ))
    })?;
    Ok(())
}

/// Parse an existing `.fai` file into `Vec<FaiRecord>`.
pub fn read_fai_file(index_path: &Path) -> Result<Vec<FaiRecord>, KaiError> {
    let text = std::fs::read_to_string(index_path)
        .map_err(|_| KaiError::Io(format!("Could not read index file {}", index_path.display())))?;
    let mut records = Vec::new();
    let mut prev_bend = 0u64;
    for raw_line in text.lines() {
        let line = raw_line.trim_end();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split('\t');
        let name = parts
            .next()
            .ok_or_else(|| KaiError::Indexing(format!("Malformed .fai line: {}", line)))?;
        let rlen: u64 = parts
            .next()
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| KaiError::Indexing(format!("Malformed .fai rlen: {}", line)))?;
        let offset: u64 = parts
            .next()
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| KaiError::Indexing(format!("Malformed .fai offset: {}", line)))?;
        let lenc: u64 = parts
            .next()
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| KaiError::Indexing(format!("Malformed .fai lenc: {}", line)))?;
        let lenb: u64 = parts
            .next()
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| KaiError::Indexing(format!("Malformed .fai lenb: {}", line)))?;
        let rec = FaiRecord::new(name.to_string(), rlen, offset, lenc, lenb, prev_bend);
        prev_bend = rec.bend;
        records.push(rec);
    }
    Ok(records)
}

/// Build `.fai` for a plain (uncompressed) FASTA file via `mmap` + SIMD `memchr`.
pub fn build_plain_fai(fasta_path: &Path, index_path: Option<&Path>) -> Result<Vec<FaiRecord>, KaiError> {
    let file = File::open(fasta_path).map_err(|e| {
        KaiError::Io(format!(
            "Cannot read FASTA from file {}: {}",
            fasta_path.display(),
            e
        ))
    })?;
    let meta = file.metadata().map_err(|e| KaiError::Io(e.to_string()))?;
    let mut scanner = FaiScanner::new(fasta_path.display().to_string());
    if meta.len() > 0 {
        // SAFETY: Read-only mapping of a local file for indexing; file is not mutated during scan.
        let mmap = unsafe { Mmap::map(&file) }.map_err(|e| {
            KaiError::Io(format!("Failed to mmap {}: {}", fasta_path.display(), e))
        })?;
        scanner.feed_slice(&mmap)?;
    }
    let records = scanner.finish()?;
    if let Some(idx_path) = index_path {
        write_fai_file(idx_path, &records)?;
    }
    Ok(records)
}

/// Extract defline text from the chunk `[prev_bend .. offset)` matching `pyfaidx._defline_from_chunk`.
pub fn defline_from_chunk(chunk: &[u8]) -> String {
    let mut end = chunk.len();
    while end > 0 && (chunk[end - 1] == b'\n' || chunk[end - 1] == b'\r') {
        end -= 1;
    }
    let trimmed = &chunk[..end];
    let last_line = match memchr::memrchr(b'\n', trimmed) {
        Some(pos) => &trimmed[pos + 1..],
        None => trimmed,
    };
    let mut line_end = last_line.len();
    while line_end > 0 && last_line[line_end - 1] == b'\r' {
        line_end -= 1;
    }
    let clean = &last_line[..line_end];
    let without_gt = if clean.starts_with(b">") {
        &clean[1..]
    } else {
        clean
    };
    String::from_utf8_lossy(without_gt).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_scanner_plain_lf_and_crlf() {
        let fasta_lf = b"; leading comment\n\n>chr1 desc here\nACGTACGT\nACGT\n>chr2\nTTGG\n";
        let mut s = FaiScanner::new("test.fa");
        s.feed_slice(fasta_lf).unwrap();
        let recs = s.finish().unwrap();
        assert_eq!(recs.len(), 2);
        assert_eq!(recs[0].name, "chr1");
        assert_eq!((recs[0].rlen, recs[0].offset, recs[0].lenc, recs[0].lenb), (12, 35, 8, 9));
        assert_eq!(recs[1].name, "chr2");
        assert_eq!((recs[1].rlen, recs[1].offset, recs[1].lenc, recs[1].lenb), (4, 55, 4, 5));

        let fasta_crlf = b">chr1\r\nACGT\r\nCG\r\n";
        let mut s2 = FaiScanner::new("crlf.fa");
        s2.feed_slice(fasta_crlf).unwrap();
        let recs2 = s2.finish().unwrap();
        assert_eq!(recs2.len(), 1);
        assert_eq!((recs2[0].rlen, recs2[0].offset, recs2[0].lenc, recs2[0].lenb), (6, 7, 4, 6));
    }

    #[test]
    fn test_scanner_zero_length_and_blank_line() {
        let fasta = b">A\nATCG\n>B\n>C\n\n>D\nGTA\nGC";
        let mut s = FaiScanner::new("zero.fa");
        s.feed_slice(fasta).unwrap();
        let recs = s.finish().unwrap();
        assert_eq!(recs.len(), 4);
        assert_eq!(recs[0].name, "A");
        assert_eq!(recs[0].rlen, 4);
        assert_eq!(recs[1].name, "B");
        assert_eq!((recs[1].rlen, recs[1].lenc, recs[1].lenb), (0, 0, 0));
        assert_eq!(recs[2].name, "C");
        assert_eq!((recs[2].rlen, recs[2].lenc, recs[2].lenb), (0, 0, 1));
        assert_eq!(recs[3].name, "D");
        assert_eq!((recs[3].rlen, recs[3].lenc, recs[3].lenb), (5, 3, 4));
    }

    #[test]
    fn test_scanner_chunked_boundaries_match_whole() {
        let fasta = b">seq1 some description\nACGTACGTAC\nACGTACGTAC\nACG\n>seq2\nTTTTGGGG\nAA\n";
        let mut whole = FaiScanner::new("f.fa");
        whole.feed_slice(fasta).unwrap();
        let r_whole = whole.finish().unwrap();

        for chunk_sz in [1usize, 3, 7, 13, 64] {
            let mut chunked = FaiScanner::new("f.fa");
            for chunk in fasta.chunks(chunk_sz) {
                chunked.feed_slice(chunk).unwrap();
            }
            let r_chunked = chunked.finish().unwrap();
            assert_eq!(r_chunked, r_whole, "mismatch for chunk_sz={}", chunk_sz);
        }
    }

    #[test]
    fn test_scanner_inconsistent_line_length_fails() {
        let bad = b">chr1\nACGT\nACG\nACGT\n";
        let mut s = FaiScanner::new("bad.fa");
        s.feed_slice(bad).unwrap();
        let err = s.finish().unwrap_err();
        assert!(err.to_string().contains("not consistent"));
    }

    #[test]
    fn test_defline_from_chunk() {
        assert_eq!(defline_from_chunk(b"\n; comment\n>chr2 second contig\r\n"), "chr2 second contig");
        assert_eq!(defline_from_chunk(b">chr1\n"), "chr1");
    }
}
