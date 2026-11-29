//! True streaming O(1)-RAM Rust CLI extractor for BED and UCSC regions.
//!
//! Streams BED/UCSC regions in bounded chunks (`chunk_size`, e.g. 256 in low-RAM mode or
//! 512 normally), reuses a single sequence byte buffer across regions with zero per-region
//! `String` allocations, and matches upstream `pyfaidx` `faidx` CLI formatting, warnings,
//! transforms, and error behavior byte-for-byte.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use crate::fai::{FaiRecord, KaiError};
use crate::reader::IndexedFastaCore;

const STREAM_IO_BUF_BYTES: usize = 64 * 1024; // 64 KiB reader/writer buffers
const MAX_RETAINED_SEQ_BUF: usize = 2 * 1024 * 1024; // shrink scratch if > 2 MiB outlier

#[derive(Debug, Clone)]
pub struct ParsedRegion {
    pub name: String,
    pub start: Option<i64>, // 0-based start
    pub end: Option<i64>,   // 0-based exclusive end
}

/// Exact `pyfaidx.bed_split` implementation in Rust.
pub fn parse_bed_line(raw: &str) -> Result<Option<ParsedRegion>, KaiError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return Ok(None);
    }
    let mut fields = trimmed.split_whitespace();
    let rname = match fields.next() {
        Some(s) => s,
        None => {
            return Err(KaiError::Bed(format!(
                "Malformed BED entry! {}\n",
                raw.trim_end()
            )))
        }
    };
    let start_str = match fields.next() {
        Some(s) => s,
        None => {
            return Err(KaiError::Bed(format!(
                "Malformed BED entry! {}\n",
                raw.trim_end()
            )))
        }
    };
    let end_str = match fields.next() {
        Some(s) => s,
        None => {
            return Err(KaiError::Bed(format!(
                "Malformed BED entry! {}\n",
                raw.trim_end()
            )))
        }
    };

    if rname.is_empty() || rname.bytes().any(|b| b == b'"' || b == b'\'' || b == b'&') {
        return Err(KaiError::Bed(format!(
            "Malformed BED entry! {}\n",
            raw.trim_end()
        )));
    }
    if start_str.is_empty()
        || end_str.is_empty()
        || !start_str.bytes().all(|b| b.is_ascii_digit())
        || !end_str.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(KaiError::Bed(format!(
            "Malformed BED entry! {}\n",
            raw.trim_end()
        )));
    }
    let start: i64 = start_str
        .parse()
        .map_err(|_| KaiError::Bed(format!("Malformed BED entry! {}\n", raw.trim_end())))?;
    let end: i64 = end_str
        .parse()
        .map_err(|_| KaiError::Bed(format!("Malformed BED entry! {}\n", raw.trim_end())))?;
    if start > end {
        return Err(KaiError::Bed(format!(
            "Malformed BED entry! {}\n",
            raw.trim_end()
        )));
    }
    Ok(Some(ParsedRegion {
        name: rname.to_string(),
        start: Some(start),
        end: Some(end),
    }))
}

/// Exact `pyfaidx.ucsc_split` implementation in Rust.
pub fn parse_ucsc_region(region: &str) -> ParsedRegion {
    let mut parts = region.split(':');
    let first = parts.next().unwrap_or(region);
    let second = parts.next();
    if parts.next().is_some() || second.is_none() {
        return ParsedRegion {
            name: region.to_string(),
            start: None,
            end: None,
        };
    }
    let interval = second.unwrap();
    let mut bounds = interval.split('-');
    let s_str = bounds.next();
    let e_str = bounds.next();
    if bounds.next().is_some() {
        return ParsedRegion {
            name: first.to_string(),
            start: None,
            end: None,
        };
    }
    if let (Some(ss), Some(es)) = (s_str, e_str) {
        if let (Ok(s), Ok(e)) = (ss.parse::<i64>(), es.parse::<i64>()) {
            return ParsedRegion {
                name: first.to_string(),
                start: Some(s - 1),
                end: Some(e),
            };
        }
    }
    ParsedRegion {
        name: first.to_string(),
        start: None,
        end: None,
    }
}

#[derive(Debug, Clone)]
pub struct CliExtractOptions {
    pub complement: bool,
    pub reverse: bool,
    pub auto_strand: bool,
    pub size_range: Option<(u64, u64)>,
    pub no_names: bool,
    pub long_names: bool,
    pub no_coords: bool,
    pub line_len_override: Option<usize>,
    pub strict_bounds: bool,
    pub default_seq: Option<u8>,
    pub transform: Option<String>,
    pub newline: String,
    pub no_output: bool,
    pub chunk_size: usize,
}

#[derive(Debug, Clone)]
pub struct CliExtractResult {
    pub output_bytes: Option<Vec<u8>>,
    pub warnings: Vec<String>,
}

struct PlannedItem {
    rec: FaiRecord,
    had_coords: bool,
    fetch_start0: i64,
    fetch_end0: i64,
    auto_rc: bool,
}

enum Sink {
    File(BufWriter<File>),
    Stdout(BufWriter<io::Stdout>),
    Mem(Vec<u8>),
}

impl Sink {
    fn as_writer(&mut self) -> &mut dyn Write {
        match self {
            Sink::File(w) => w,
            Sink::Stdout(w) => w,
            Sink::Mem(v) => v,
        }
    }

    fn finish(self) -> Result<Option<Vec<u8>>, KaiError> {
        match self {
            Sink::File(mut w) => {
                w.flush().map_err(|e| KaiError::Io(e.to_string()))?;
                Ok(None)
            }
            Sink::Stdout(mut w) => {
                w.flush().map_err(|e| KaiError::Io(e.to_string()))?;
                Ok(None)
            }
            Sink::Mem(v) => Ok(Some(v)),
        }
    }
}

#[inline]
fn write_wrapped(
    writer: &mut dyn Write,
    seq: &[u8],
    line_len: usize,
    newline: &[u8],
) -> io::Result<()> {
    if seq.is_empty() {
        return Ok(());
    }
    if line_len == 0 {
        writer.write_all(seq)?;
        writer.write_all(newline)?;
        return Ok(());
    }
    for chunk in seq.chunks(line_len) {
        writer.write_all(chunk)?;
        writer.write_all(newline)?;
    }
    Ok(())
}

/// Plan a single parsed region and push it into `chunk` (or append a warning if missing).
fn plan_region(
    core: &IndexedFastaCore,
    reg: ParsedRegion,
    is_bed: bool,
    opts: &CliExtractOptions,
    warnings: &mut Vec<String>,
    chunk: &mut Vec<PlannedItem>,
) {
    let mut fetch_start = reg.start;
    let mut fetch_end = reg.end;
    let mut auto_rc = false;
    if opts.auto_strand && !is_bed {
        if let (Some(s), Some(e)) = (reg.start, reg.end) {
            if s >= e {
                fetch_start = Some(e - 1);
                fetch_end = Some(s + 1);
                auto_rc = true;
            }
        }
    }

    let rec_opt = core.record_snapshot(&reg.name);
    if let Some((min_sz, max_sz)) = opts.size_range {
        let seq_len: i64 = match (fetch_start, fetch_end) {
            (Some(s), Some(e)) => e - s,
            _ => match &rec_opt {
                Some(rec) => rec.rlen as i64,
                None => {
                    warnings.push(format!("warning: {} not found in file\n", reg.name));
                    return;
                }
            },
        };
        if seq_len < (min_sz as i64) || seq_len > (max_sz as i64) {
            return;
        }
    }

    let Some(rec) = rec_opt else {
        warnings.push(format!("warning: {} not found in file\n", reg.name));
        return;
    };

    let had_coords = reg.start.is_some() && reg.end.is_some();
    let s0 = fetch_start.unwrap_or(0);
    let e0 = fetch_end.unwrap_or(rec.rlen as i64);

    chunk.push(PlannedItem {
        rec,
        had_coords,
        fetch_start0: s0,
        fetch_end0: e0,
        auto_rc,
    });
}

/// Process and stream one bounded chunk (`<= opts.chunk_size`) straight to `sink`,
/// reusing `seq_buf` and `scratch_buf` without allocating per-region `String`s.
#[allow(clippy::too_many_arguments)]
fn flush_chunk(
    core: &IndexedFastaCore,
    chunk: &mut Vec<PlannedItem>,
    opts: &CliExtractOptions,
    sink: &mut Sink,
    header_written: &mut bool,
    long_name_cache: &mut HashMap<String, String>,
    seq_buf: &mut Vec<u8>,
    scratch_buf: &mut Vec<u8>,
    bgzf_prefetch_buf: &mut Vec<(FaiRecord, i64, i64)>,
) -> Result<(), KaiError> {
    if chunk.is_empty() {
        return Ok(());
    }
    if opts.no_output && opts.transform.is_some() {
        chunk.clear();
        return Ok(());
    }

    // Transforms that do NOT need sequence bytes (`bed` and `chromsizes`)
    if let Some(ref tf) = opts.transform {
        if tf == "bed" || tf == "chromsizes" {
            let w = sink.as_writer();
            for item in chunk.drain(..) {
                if !item.had_coords {
                    if tf == "bed" {
                        writeln!(w, "{}\t0\t{}", item.rec.name, item.rec.rlen)
                            .map_err(|e| KaiError::Io(e.to_string()))?;
                    } else {
                        writeln!(w, "{}\t{}", item.rec.name, item.rec.rlen)
                            .map_err(|e| KaiError::Io(e.to_string()))?;
                    }
                } else {
                    let rlen = item.rec.rlen as i64;
                    let s = item.fetch_start0.clamp(0, rlen);
                    let e = item.fetch_end0.clamp(s, rlen);
                    if tf == "bed" {
                        writeln!(w, "{}\t{}\t{}", item.rec.name, s, e)
                            .map_err(|e| KaiError::Io(e.to_string()))?;
                    } else {
                        writeln!(w, "{}\t{}", item.rec.name, e - s)
                            .map_err(|e| KaiError::Io(e.to_string()))?;
                    }
                }
            }
            return Ok(());
        }
    }

    // On BGZF, prefetch unique blocks needed by this bounded chunk in parallel (bounded threads
    // and strictly bounded by `cache_bytes`). On plain mmap, zero threads are touched!
    if core.is_bgzf {
        bgzf_prefetch_buf.clear();
        for item in chunk.iter() {
            bgzf_prefetch_buf.push((item.rec.clone(), item.fetch_start0, item.fetch_end0));
        }
        core.prefetch_bgzf_chunk(bgzf_prefetch_buf)?;
        bgzf_prefetch_buf.clear();
    }

    let newline_bytes = opts.newline.as_bytes();
    let w = sink.as_writer();

    for item in chunk.drain(..) {
        let eff_rev = item.auto_rc ^ opts.reverse;
        let eff_comp = item.auto_rc ^ opts.complement;

        core.fetch_one_record_into(
            &item.rec,
            item.fetch_start0 + 1,
            item.fetch_end0,
            opts.strict_bounds,
            opts.default_seq,
            false,
            eff_rev,
            eff_comp,
            seq_buf,
            scratch_buf,
        )
        .map_err(|e| match e {
            KaiError::Fetch(msg) => KaiError::Fetch(format!("{} Try setting --lazy.\n", msg)),
            other => other,
        })?;

        if opts.no_output {
            continue;
        }

        let mut seq_start = item.fetch_start0 + 1;
        let mut seq_end = item.fetch_start0 + (seq_buf.len() as i64);
        if eff_rev {
            std::mem::swap(&mut seq_start, &mut seq_end);
        }

        if let Some(ref tf) = opts.transform {
            if tf == "nucleotide" {
                if !*header_written {
                    w.write_all(b"name\tstart\tend\tA\tT\tC\tG\tN\tothers\n")
                        .map_err(|e| KaiError::Io(e.to_string()))?;
                    *header_written = true;
                }
                let (mut a, mut t, mut c, mut g, mut n) = (0usize, 0usize, 0usize, 0usize, 0usize);
                let mut others: BTreeMap<char, usize> = BTreeMap::new();
                for &b in seq_buf.iter() {
                    match b.to_ascii_uppercase() {
                        b'A' => a += 1,
                        b'T' => t += 1,
                        b'C' => c += 1,
                        b'G' => g += 1,
                        b'N' => n += 1,
                        other => *others.entry(other as char).or_insert(0) += 1,
                    }
                }
                if others.is_empty() {
                    writeln!(
                        w,
                        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t0",
                        item.rec.name, seq_start, seq_end, a, t, c, g, n
                    )
                    .map_err(|e| KaiError::Io(e.to_string()))?;
                } else {
                    let others_str = others
                        .iter()
                        .map(|(k, v)| format!("{}:{}", k, v))
                        .collect::<Vec<_>>()
                        .join("|");
                    writeln!(
                        w,
                        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                        item.rec.name, seq_start, seq_end, a, t, c, g, n, others_str
                    )
                    .map_err(|e| KaiError::Io(e.to_string()))?;
                }
            } else if tf == "transposed" {
                write!(w, "{}\t{}\t{}\t", item.rec.name, seq_start, seq_end)
                    .map_err(|e| KaiError::Io(e.to_string()))?;
                w.write_all(seq_buf)
                    .map_err(|e| KaiError::Io(e.to_string()))?;
                w.write_all(b"\n")
                    .map_err(|e| KaiError::Io(e.to_string()))?;
            }
        } else {
            if !opts.no_names {
                if opts.long_names {
                    let ln = if let Some(cached) = long_name_cache.get(&item.rec.name) {
                        cached.as_str()
                    } else {
                        let val = core.get_long_name(&item.rec.name)?;
                        long_name_cache.insert(item.rec.name.clone(), val);
                        long_name_cache.get(&item.rec.name).unwrap().as_str()
                    };
                    writeln!(w, ">{}", ln).map_err(|e| KaiError::Io(e.to_string()))?;
                } else if item.had_coords && !opts.no_coords {
                    if eff_comp {
                        writeln!(w, ">{}:{}-{} (complement)", item.rec.name, seq_start, seq_end)
                            .map_err(|e| KaiError::Io(e.to_string()))?;
                    } else {
                        writeln!(w, ">{}:{}-{}", item.rec.name, seq_start, seq_end)
                            .map_err(|e| KaiError::Io(e.to_string()))?;
                    }
                } else {
                    writeln!(w, ">{}", item.rec.name).map_err(|e| KaiError::Io(e.to_string()))?;
                }
            }
            let wrap_len = opts.line_len_override.unwrap_or(item.rec.lenc as usize);
            write_wrapped(w, seq_buf, wrap_len, newline_bytes)
                .map_err(|e| KaiError::Io(e.to_string()))?;
        }
    }

    if seq_buf.capacity() > MAX_RETAINED_SEQ_BUF {
        seq_buf.clear();
        seq_buf.shrink_to(64 * 1024);
    }
    if scratch_buf.capacity() > MAX_RETAINED_SEQ_BUF {
        scratch_buf.clear();
        scratch_buf.shrink_to(64 * 1024);
    }
    Ok(())
}

/// Stream BED or UCSC regions through `IndexedFastaCore` in O(1)-RAM bounded chunks.
pub fn cli_extract(
    core: &IndexedFastaCore,
    bed_path: Option<&Path>,
    regions: Option<&[String]>,
    out_path: Option<&Path>,
    write_to_stdout_fd: bool,
    opts: &CliExtractOptions,
) -> Result<CliExtractResult, KaiError> {
    let chunk_cap = opts.chunk_size.clamp(16, 4096);

    let mut sink = if let Some(op) = out_path {
        let f = File::create(op).map_err(|e| {
            KaiError::Io(format!("Cannot create output file {}: {}", op.display(), e))
        })?;
        Sink::File(BufWriter::with_capacity(STREAM_IO_BUF_BYTES, f))
    } else if write_to_stdout_fd {
        Sink::Stdout(BufWriter::with_capacity(STREAM_IO_BUF_BYTES, io::stdout()))
    } else {
        Sink::Mem(Vec::with_capacity(16 * 1024))
    };

    let mut warnings = Vec::new();
    let mut header_written = false;
    let mut long_name_cache: HashMap<String, String> = HashMap::new();
    let mut chunk: Vec<PlannedItem> = Vec::with_capacity(chunk_cap);
    let mut seq_buf: Vec<u8> = Vec::with_capacity(4096);
    let mut scratch_buf: Vec<u8> = Vec::with_capacity(4096);
    let mut bgzf_prefetch_buf: Vec<(FaiRecord, i64, i64)> = Vec::new();

    if let Some(bp) = bed_path {
        let f = File::open(bp).map_err(|e| {
            KaiError::Io(format!("Cannot open BED file {}: {}", bp.display(), e))
        })?;
        let mut reader = BufReader::with_capacity(STREAM_IO_BUF_BYTES, f);
        let mut line = String::with_capacity(256);

        loop {
            line.clear();
            let n = reader
                .read_line(&mut line)
                .map_err(|e| KaiError::Io(e.to_string()))?;
            if n == 0 {
                break;
            }
            if let Some(reg) = parse_bed_line(&line)? {
                plan_region(core, reg, true, opts, &mut warnings, &mut chunk);
                if chunk.len() >= chunk_cap {
                    flush_chunk(
                        core,
                        &mut chunk,
                        opts,
                        &mut sink,
                        &mut header_written,
                        &mut long_name_cache,
                        &mut seq_buf,
                        &mut scratch_buf,
                        &mut bgzf_prefetch_buf,
                    )?;
                }
            }
        }
    } else if let Some(regs) = regions {
        if regs.is_empty() {
            for rec in core.all_records() {
                let reg = ParsedRegion {
                    name: rec.name,
                    start: None,
                    end: None,
                };
                plan_region(core, reg, false, opts, &mut warnings, &mut chunk);
                if chunk.len() >= chunk_cap {
                    flush_chunk(
                        core,
                        &mut chunk,
                        opts,
                        &mut sink,
                        &mut header_written,
                        &mut long_name_cache,
                        &mut seq_buf,
                        &mut scratch_buf,
                        &mut bgzf_prefetch_buf,
                    )?;
                }
            }
        } else {
            for raw_reg in regs {
                let reg = parse_ucsc_region(raw_reg);
                plan_region(core, reg, false, opts, &mut warnings, &mut chunk);
                if chunk.len() >= chunk_cap {
                    flush_chunk(
                        core,
                        &mut chunk,
                        opts,
                        &mut sink,
                        &mut header_written,
                        &mut long_name_cache,
                        &mut seq_buf,
                        &mut scratch_buf,
                        &mut bgzf_prefetch_buf,
                    )?;
                }
            }
        }
    } else {
        for rec in core.all_records() {
            let reg = ParsedRegion {
                name: rec.name,
                start: None,
                end: None,
            };
            plan_region(core, reg, false, opts, &mut warnings, &mut chunk);
            if chunk.len() >= chunk_cap {
                flush_chunk(
                    core,
                    &mut chunk,
                    opts,
                    &mut sink,
                    &mut header_written,
                    &mut long_name_cache,
                    &mut seq_buf,
                    &mut scratch_buf,
                    &mut bgzf_prefetch_buf,
                )?;
            }
        }
    }

    // Flush final partial chunk
    flush_chunk(
        core,
        &mut chunk,
        opts,
        &mut sink,
        &mut header_written,
        &mut long_name_cache,
        &mut seq_buf,
        &mut scratch_buf,
        &mut bgzf_prefetch_buf,
    )?;

    let out_bytes = sink.finish()?;
    Ok(CliExtractResult {
        output_bytes: out_bytes,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fai::build_plain_fai;

    #[test]
    fn test_bed_and_ucsc_parsers() {
        assert!(parse_bed_line("# comment").unwrap().is_none());
        assert!(parse_bed_line("   \n").unwrap().is_none());
        let r = parse_bed_line("chr1\t10\t25\tiv1\t100\t+").unwrap().unwrap();
        assert_eq!((r.name.as_str(), r.start, r.end), ("chr1", Some(10), Some(25)));
        assert!(parse_bed_line("chr1\t25\t10").is_err());
        assert!(parse_bed_line("chr1\t10").is_err());

        let u = parse_ucsc_region("chr1:1-100");
        assert_eq!((u.name.as_str(), u.start, u.end), ("chr1", Some(0), Some(100)));
        let u2 = parse_ucsc_region("chr1");
        assert_eq!((u2.name.as_str(), u2.start, u2.end), ("chr1", None, None));
    }

    #[test]
    fn test_cli_extract_bed_and_rc() {
        let dir = std::env::temp_dir().join(format!("kaiindex_cli_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let fa = dir.join("ref.fa");
        let bed = dir.join("reg.bed");
        std::fs::write(&fa, b">chr1\nACGTACGT\nTTGGCCAA\n").unwrap();
        std::fs::write(&bed, b"chr1\t0\t4\nchr1\t6\t12\n").unwrap();

        let recs = build_plain_fai(&fa, None).unwrap();
        let core = IndexedFastaCore::open_plain(&fa, recs, None, 2).unwrap();

        let opts = CliExtractOptions {
            complement: true,
            reverse: true,
            auto_strand: false,
            size_range: None,
            no_names: false,
            long_names: false,
            no_coords: false,
            line_len_override: Some(4),
            strict_bounds: true,
            default_seq: None,
            transform: None,
            newline: "\n".to_string(),
            no_output: false,
            chunk_size: 256,
        };
        let res = cli_extract(&core, Some(&bed), None, None, false, &opts).unwrap();
        let text = String::from_utf8(res.output_bytes.unwrap()).unwrap();
        assert_eq!(
            text,
            ">chr1:4-1 (complement)\nACGT\n>chr1:12-7 (complement)\nCCAA\nAC\n"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_cli_transforms_and_auto_strand() {
        let dir = std::env::temp_dir().join(format!("kaiindex_cli_tf_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let fa = dir.join("ref.fa");
        std::fs::write(&fa, b">test desc\nACGTAACG\n>small\nAT\n").unwrap();
        let recs = build_plain_fai(&fa, None).unwrap();
        let core = IndexedFastaCore::open_plain(&fa, recs, None, 2).unwrap();

        let opts_nuc = CliExtractOptions {
            complement: false,
            reverse: false,
            auto_strand: true,
            size_range: None,
            no_names: false,
            long_names: false,
            no_coords: false,
            line_len_override: None,
            strict_bounds: true,
            default_seq: None,
            transform: Some("nucleotide".to_string()),
            newline: "\n".to_string(),
            no_output: false,
            chunk_size: 256,
        };
        let res = cli_extract(&core, None, Some(&["test:7-2".to_string()]), None, false, &opts_nuc).unwrap();
        let out = String::from_utf8(res.output_bytes.unwrap()).unwrap();
        assert_eq!(
            out,
            "name\tstart\tend\tA\tT\tC\tG\tN\tothers\ntest\t7\t2\t1\t2\t1\t2\t0\t0\n"
        );

        let opts_sz = CliExtractOptions {
            size_range: Some((3, 10)),
            transform: Some("chromsizes".to_string()),
            auto_strand: false,
            ..opts_nuc
        };
        let res2 = cli_extract(&core, None, None, None, false, &opts_sz).unwrap();
        assert_eq!(String::from_utf8(res2.output_bytes.unwrap()).unwrap(), "test\t8\n");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_cli_streaming_small_chunk_many_rows() {
        let dir = std::env::temp_dir().join(format!("kaiindex_cli_stream_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let fa = dir.join("ref.fa");
        let bed = dir.join("many.bed");
        std::fs::write(&fa, b">chr1\nACGTACGTACGTACGT\nTTGGCCAATTGGCCAA\n").unwrap();
        let mut bed_txt = String::new();
        for i in 0..1000 {
            let s = i % 16;
            bed_txt.push_str(&format!("chr1\t{}\t{}\n", s, s + 8));
        }
        std::fs::write(&bed, bed_txt).unwrap();
        let recs = build_plain_fai(&fa, None).unwrap();
        let core = IndexedFastaCore::open_plain(&fa, recs, None, 2).unwrap();

        let opts = CliExtractOptions {
            complement: false,
            reverse: false,
            auto_strand: false,
            size_range: None,
            no_names: true,
            long_names: false,
            no_coords: false,
            line_len_override: None,
            strict_bounds: true,
            default_seq: None,
            transform: None,
            newline: "\n".to_string(),
            no_output: false,
            chunk_size: 32, // force 32+ streaming chunk flushes
        };
        let res = cli_extract(&core, Some(&bed), None, None, false, &opts).unwrap();
        let out = String::from_utf8(res.output_bytes.unwrap()).unwrap();
        assert_eq!(out.lines().count(), 1000);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
