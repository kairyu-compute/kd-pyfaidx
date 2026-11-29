#!/usr/bin/env python3
"""CI differential parity verifier: KaiIndex vs stock pyfaidx 0.9.3 (and samtools faidx)."""

from __future__ import annotations

import argparse
import os
import random
import shutil
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path

import kaiindex
import pyfaidx


def _make_bgzf_block(data: bytes) -> bytes:
    comp = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=-15)
    cdata = comp.compress(data) + comp.flush()
    crc = zlib.crc32(data) & 0xFFFFFFFF
    isize = len(data) & 0xFFFFFFFF
    bsize = 12 + 6 + len(cdata) + 8 - 1
    header = struct.pack("<BBBBIBBHBBHH", 31, 139, 8, 4, 0, 0, 255, 6, 66, 67, 2, bsize)
    footer = struct.pack("<II", crc, isize)
    return header + cdata + footer


def _write_bgzf(path: Path, raw: bytes, block_size: int = 65280) -> None:
    out = bytearray()
    for i in range(0, len(raw), block_size):
        out.extend(_make_bgzf_block(raw[i : i + block_size]))
    out.extend(_make_bgzf_block(b""))
    path.write_bytes(bytes(out))


def main() -> int:
    parser = argparse.ArgumentParser(description="Differential parity check for KaiIndex vs stock pyfaidx 0.9.3.")
    parser.add_argument("--kaiindex-cli", required=True)
    parser.add_argument("--faidx-cli", required=True)
    parser.add_argument("--regions", type=int, default=10_000)
    args = parser.parse_args()

    info = kaiindex.backend_info()
    print(f"KaiIndex backend: {info['active']} ({info['engine']}), version={kaiindex.__version__}, pyfaidx={pyfaidx.__version__}")

    with tempfile.TemporaryDirectory(prefix="kaiindex_ci_parity_") as td:
        root = Path(td)
        rng = random.Random(20261129)
        alphabet = "ACGTNacgtnACGTacgtRYSWKMBDHV"
        contigs = {
            "chr1": "".join(rng.choice(alphabet) for _ in range(240_000)),
            "chr2": "".join(rng.choice("ACGTacgtN") for _ in range(160_000)),
            "chr3": "".join(rng.choice("ACGTN") for _ in range(80_000)),
        }
        raw_lines = []
        for name, seq in contigs.items():
            raw_lines.append(f">{name} synthetic parity contig\n")
            for pos in range(0, len(seq), 80):
                raw_lines.append(seq[pos : pos + 80] + "\n")
        raw_bytes = "".join(raw_lines).encode("ascii")

        fa_kai = root / "kai.fa"
        fa_py = root / "py.fa"
        fa_bgzf = root / "kai.fa.gz"
        fa_kai.write_bytes(raw_bytes)
        fa_py.write_bytes(raw_bytes)
        _write_bgzf(fa_bgzf, raw_bytes)

        # 1. Exact .fai parity (plain)
        with kaiindex.Faidx(str(fa_kai)):
            pass
        with pyfaidx.Faidx(str(fa_py)):
            pass
        fai_kai = (root / "kai.fa.fai").read_bytes()
        fai_py = (root / "py.fa.fai").read_bytes()
        assert fai_kai == fai_py, "Plain .fai mismatch vs stock pyfaidx!"

        # 2. BGZF .fai and .gzi indexing + parity vs plain and samtools (if installed)
        with kaiindex.Faidx(str(fa_bgzf)):
            pass
        assert (root / "kai.fa.gz.fai").read_bytes() == fai_kai, "BGZF .fai mismatch vs plain!"

        samtools_bin = shutil.which("samtools")
        if samtools_bin:
            fa_sam_plain = root / "sam.fa"
            fa_sam_gz = root / "sam.fa.gz"
            fa_sam_plain.write_bytes(raw_bytes)
            shutil.copy2(fa_bgzf, fa_sam_gz)
            subprocess.run([samtools_bin, "faidx", str(fa_sam_plain)], check=True)
            subprocess.run([samtools_bin, "faidx", str(fa_sam_gz)], check=True)
            assert (root / "sam.fa.fai").read_bytes() == fai_kai, "Plain .fai mismatch vs samtools!"
            assert (root / "sam.fa.gz.fai").read_bytes() == (root / "kai.fa.gz.fai").read_bytes(), "BGZF .fai mismatch vs samtools!"
            assert (root / "sam.fa.gz.gzi").read_bytes() == (root / "kai.fa.gz.gzi").read_bytes(), "BGZF .gzi mismatch vs samtools!"

        # 3. 10,000 BED regions Python API parity (plain + BGZF + RC + ChunkedFasta)
        bed_path = root / "regions.bed"
        names = list(contigs.keys())
        regions = []
        with open(bed_path, "w", encoding="utf-8") as bf:
            for i in range(args.regions):
                c = rng.choice(names)
                clen = len(contigs[c])
                s = rng.randint(0, clen - 2)
                e = min(clen, s + rng.randint(1, 500))
                regions.append((c, s, e))
                bf.write(f"{c}\t{s}\t{e}\tiv_{i}\t100\t+\n")

        with kaiindex.Fasta(str(fa_kai), as_raw=True) as kf_plain, \
             kaiindex.Fasta(str(fa_bgzf), as_raw=True, cache_bytes="256K") as kf_bgzf, \
             pyfaidx.Fasta(str(fa_py), as_raw=True) as pf_plain:
            batch_plain = kf_plain.fetch_many(regions)
            batch_bgzf = kf_bgzf.fetch_many(regions)
            iter_plain = list(kf_plain.iter_fetch_many(regions))
            iter_bgzf = list(kf_bgzf.iter_fetch_many(regions))
            assert batch_plain == batch_bgzf, "Plain vs BGZF fetch_many mismatch!"
            assert iter_plain == batch_plain, "Plain iter_fetch_many mismatch!"
            assert iter_bgzf == batch_bgzf, "BGZF iter_fetch_many mismatch!"
            diffs = 0
            for (c, s, e), got in zip(regions, batch_plain):
                if got != pf_plain[c][s:e]:
                    diffs += 1
            assert diffs == 0, f"Found {diffs} sequence diffs vs stock pyfaidx!"

            # Reverse complement parity on 1,000 regions
            rc_plain = kf_plain.fetch_many(regions[:1000], rc=True)
            rc_bgzf = kf_bgzf.fetch_many(regions[:1000], rc=True)
            assert rc_plain == rc_bgzf, "Plain vs BGZF RC mismatch!"
            for (c, s, e), got_rc in zip(regions[:1000], rc_plain):
                assert got_rc == pf_plain.get_seq(c, s + 1, e, rc=True)

        # Windowed iteration & ChunkedFasta parity
        with kaiindex.ChunkedFasta(str(fa_bgzf), chunk_size=65_536, overlap=256, cache_bytes="256K") as cf:
            rebuilt = "".join(seq for _, _, seq in cf.windowed_iter("chr2", window_size=40_000, overlap=0))
            assert rebuilt == contigs["chr2"]

        # 4. CLI BED extraction byte-for-byte parity vs stock faidx CLI (plain + BGZF)
        cli_bed = root / "cli_2000.bed"
        cli_bed.write_text("".join(f"{c}\t{s}\t{e}\n" for c, s, e in regions[:2000]), encoding="utf-8")

        out_kai_plain = root / "out_kai_plain.fa"
        out_kai_bgzf = root / "out_kai_bgzf.fa"
        out_py_plain = root / "out_py_plain.fa"

        subprocess.run(
            [args.kaiindex_cli, "-b", str(cli_bed), "-o", str(out_kai_plain), str(fa_kai)],
            check=True,
        )
        subprocess.run(
            [args.kaiindex_cli, "-b", str(cli_bed), "--memory-budget", "256K", "-o", str(out_kai_bgzf), str(fa_bgzf)],
            check=True,
        )
        subprocess.run(
            [args.faidx_cli, "-b", str(cli_bed), "-o", str(out_py_plain), str(fa_py)],
            check=True,
        )

        assert out_kai_plain.read_bytes() == out_py_plain.read_bytes(), "CLI plain BED output mismatch vs stock faidx!"
        assert out_kai_bgzf.read_bytes() == out_py_plain.read_bytes(), "CLI BGZF BED output mismatch vs stock faidx!"

        # 5. CLI reverse-complement parity
        out_kai_rc = root / "out_kai_rc.fa"
        out_py_rc = root / "out_py_rc.fa"
        subprocess.run(
            [args.kaiindex_cli, "-i", "-r", "-b", str(cli_bed), "-o", str(out_kai_rc), str(fa_kai)],
            check=True,
        )
        subprocess.run(
            [args.faidx_cli, "-c", "-r", "-b", str(cli_bed), "-o", str(out_py_rc), str(fa_py)],
            check=True,
        )
        assert out_kai_rc.read_bytes() == out_py_rc.read_bytes(), "CLI RC BED output mismatch vs stock faidx!"

        print(
            f"PASS: 0 diffs across plain+BGZF .fai/.gzi, {args.regions} API fetches, "
            f"1000 RC fetches, ChunkedFasta/windowed_iter, and 2000 CLI BED extractions "
            f"(samtools_checked={bool(samtools_bin)}, force_python={os.environ.get('KAIINDEX_FORCE_PYTHON', '0')})."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
