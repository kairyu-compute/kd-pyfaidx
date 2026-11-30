"""Coexistence and differential parity tests: KaiIndex vs stock pyfaidx 0.9.3 and samtools faidx."""

from __future__ import annotations

import os
import random
import shutil
import subprocess
from pathlib import Path

import pytest

import kaiindex
from kaiindex import (
    ChunkedFasta,
    Faidx,
    Fasta,
    FastaIndexingError,
    FastaNotFoundError,
    FetchError,
    Sequence,
    backend_info,
    complement,
    reverse_complement,
)


def _has_samtools() -> bool:
    return shutil.which("samtools") is not None


def _make_mixed_fasta(path: Path, line_width: int = 80, newline: bytes = b"\n") -> dict[str, str]:
    rng = random.Random(20261129)
    alphabet = "ACGTNacgtnACGTacgtRYSWKMBDHVryswkmbdhv"
    contigs = {
        "chr1": "".join(rng.choice(alphabet) for _ in range(25_000)),
        "chr2": "".join(rng.choice("ACGTacgtN") for _ in range(12_345)),
        "chr3": "AcGtNn" * 17,
    }
    parts: list[bytes] = []
    for idx, (name, seq) in enumerate(contigs.items()):
        parts.append(f">{name} synthetic contig {idx} len={len(seq)}".encode("ascii") + newline)
        for pos in range(0, len(seq), line_width):
            parts.append(seq[pos : pos + line_width].encode("ascii") + newline)
    path.write_bytes(b"".join(parts))
    return contigs


def test_side_by_side_coexistence_with_stock_pyfaidx(monkeypatch):
    pyfaidx = pytest.importorskip("pyfaidx")
    assert Path(kaiindex.__file__).resolve() != Path(pyfaidx.__file__).resolve()
    assert "kaiindex" in Path(kaiindex.__file__).parts
    assert "pyfaidx" in Path(pyfaidx.__file__).parts
    assert kaiindex.__version__ == "0.1.0rc3"

    info_rust = backend_info()
    assert info_rust["active"] == "rust"
    assert info_rust["engine"] == "rust-abi3"
    assert info_rust["abi"] == "cp311-abi3"
    assert info_rust["libhts_linked"] is False

    monkeypatch.setenv("KAIINDEX_FORCE_PYTHON", "1")
    info_py = backend_info()
    assert info_py["active"] == "python"
    assert info_py["forced_python"] is True


@pytest.mark.parametrize("line_width", [17, 60, 70, 80, 120])
@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
def test_fai_exact_byte_parity_vs_pyfaidx_and_samtools(tmp_path, line_width, newline):
    pyfaidx = pytest.importorskip("pyfaidx")
    fa_kai = tmp_path / "kai.fa"
    fa_py = tmp_path / "py.fa"
    _make_mixed_fasta(fa_kai, line_width=line_width, newline=newline)
    shutil.copy2(fa_kai, fa_py)

    with Faidx(str(fa_kai)):
        pass
    with pyfaidx.Faidx(str(fa_py)):
        pass

    kai_fai = (tmp_path / "kai.fa.fai").read_bytes()
    py_fai = (tmp_path / "py.fa.fai").read_bytes()
    assert kai_fai == py_fai

    if _has_samtools():
        fa_sam = tmp_path / "sam.fa"
        shutil.copy2(fa_kai, fa_sam)
        subprocess.run(["samtools", "faidx", str(fa_sam)], check=True)
        sam_fai = (tmp_path / "sam.fa.fai").read_bytes()
        assert kai_fai == sam_fai


def test_fai_edge_cases_zero_length_comments_and_inconsistent_lines(tmp_path):
    pyfaidx = pytest.importorskip("pyfaidx")
    fa1 = tmp_path / "edge.fa"
    fa2 = tmp_path / "edge_ref.fa"
    payload = b"; comment before header\n\n>A first\nATCG\n>B\n>C\n\n>D last\nGTA\nGC"
    fa1.write_bytes(payload)
    fa2.write_bytes(payload)

    with Fasta(str(fa1)) as kfa, pyfaidx.Fasta(str(fa2)) as pfa:
        assert (tmp_path / "edge.fa.fai").read_bytes() == (tmp_path / "edge_ref.fa.fai").read_bytes()
        for name in pfa.keys():
            assert str(kfa[name]) == str(pfa[name])
            assert kfa[name].long_name == pfa[name].long_name

    bad_fa = tmp_path / "bad.fa"
    bad_fa.write_bytes(b">chr1\nACGTAC\nACG\nACGTAC\n")
    with pytest.raises(FastaIndexingError):
        Faidx(str(bad_fa))

    no_header = tmp_path / "no_header.fa"
    no_header.write_bytes(b"ACGTACGT\n")
    with pytest.raises(FastaIndexingError):
        Faidx(str(no_header))

    with pytest.raises(FastaNotFoundError):
        Faidx(str(tmp_path / "missing.fa"))


@pytest.mark.parametrize("force_python", ["0", "1"])
def test_random_access_slicing_rc_and_options_parity(tmp_path, monkeypatch, force_python):
    pyfaidx = pytest.importorskip("pyfaidx")
    monkeypatch.setenv("KAIINDEX_FORCE_PYTHON", force_python)

    fa_path = tmp_path / "mixed.fa"
    contigs = _make_mixed_fasta(fa_path, line_width=73, newline=b"\n")
    rng = random.Random(42)

    with Fasta(str(fa_path)) as kfa, pyfaidx.Fasta(str(fa_path), rebuild=False) as pfa:
        assert list(kfa.keys()) == list(pfa.keys())
        assert len(kfa) == len(pfa)
        for name, expected_full in contigs.items():
            assert len(kfa[name]) == len(expected_full)
            assert kfa[name].long_name == pfa[name].long_name
            for _ in range(100):
                s = rng.randint(0, len(expected_full) - 1)
                e = rng.randint(s, min(len(expected_full), s + 600))
                ks = kfa[name][s:e]
                ps = pfa[name][s:e]
                assert ks.seq == ps.seq
                assert (ks.start, ks.end, ks.comp) == (ps.start, ps.end, ps.comp)
                if e > s:
                    kneg = -ks
                    pneg = -ps
                    assert kneg.seq == pneg.seq
                    assert (kneg.start, kneg.end, kneg.comp) == (pneg.start, pneg.end, pneg.comp)
                    assert kfa.get_seq(name, s + 1, e, rc=True).seq == pfa.get_seq(name, s + 1, e, rc=True).seq

        # Strict bounds, padding, upper, 0-based attributes
        with Fasta(str(fa_path), strict_bounds=True) as ks_strict:
            with pytest.raises(FetchError):
                ks_strict.faidx.fetch("chr3", 1, len(contigs["chr3"]) + 50)
            with pytest.raises(FetchError):
                ks_strict.faidx.fetch("chr3", 20, 10)
            with pytest.raises(FetchError):
                ks_strict.faidx.fetch("unknown", 1, 5)

        with Fasta(str(fa_path), default_seq="N", sequence_always_upper=True, one_based_attributes=False) as kpad, \
             pyfaidx.Fasta(str(fa_path), default_seq="N", sequence_always_upper=True, one_based_attributes=False, rebuild=False) as ppad:
            ks = kpad.faidx.fetch("chr3", len(contigs["chr3"]) - 4, len(contigs["chr3"]) + 10)
            ps = ppad.faidx.fetch("chr3", len(contigs["chr3"]) - 4, len(contigs["chr3"]) + 10)
            assert ks.seq == ps.seq
            assert (ks.start, ks.end) == (ps.start, ps.end)

        # complement / reverse_complement error parity
        sample = "ACTGNactgnYRWSKMDVHBXyrwskmdvhbx"
        assert complement(sample) == pyfaidx.complement(sample)
        assert reverse_complement(sample) == pyfaidx.complement(sample[::-1])
        with pytest.raises(ValueError, match="non-DNA character 'Z' at position 3"):
            complement("ACZGT")


def test_batch_fetch_10k_regions_parity(tmp_path):
    pyfaidx = pytest.importorskip("pyfaidx")
    fa_path = tmp_path / "batch.fa"
    contigs = _make_mixed_fasta(fa_path, line_width=80, newline=b"\n")

    rng = random.Random(10001)
    names = list(contigs.keys())
    regions = []
    bed_lines = []
    for i in range(10_500):
        c = rng.choice(names)
        clen = len(contigs[c])
        s = rng.randint(0, clen - 2)
        e = min(clen, s + rng.randint(1, 500))
        regions.append((c, s, e))
        bed_lines.append(f"{c}\t{s}\t{e}\tiv_{i}\t100\t+\n")
    bed_path = tmp_path / "intervals_10k.bed"
    bed_path.write_text("".join(bed_lines), encoding="utf-8")

    with Fasta(str(fa_path), as_raw=True) as kfa, pyfaidx.Fasta(str(fa_path), as_raw=True, rebuild=False) as pfa:
        batch_fwd = kfa.fetch_many(regions)
        batch_bed = kfa.fetch_bed(str(bed_path))
        batch_rc = kfa.fetch_many(regions[:2000], rc=True)
        assert batch_fwd == batch_bed
        assert len(batch_fwd) == 10_500
        for (c, s, e), got in zip(regions, batch_fwd):
            assert got == contigs[c][s:e]
        for (c, s, e), got_rc in zip(regions[:2000], batch_rc):
            assert got_rc == pfa.get_seq(c, s + 1, e, rc=True)


def test_canidae_fixture_10k_intervals_if_provided():
    """Optional deep verification against the 20 Mb genome_4c fixtures when KAIINDEX_FIXTURES_DIR is set."""
    fixture_dir_env = os.environ.get("KAIINDEX_FIXTURES_DIR")
    if not fixture_dir_env:
        pytest.skip("KAIINDEX_FIXTURES_DIR not set")
    pyfaidx = pytest.importorskip("pyfaidx")
    fixture_dir = Path(fixture_dir_env)
    fa_plain = fixture_dir / "genome_4c.fa"
    fa_bgzf = fixture_dir / "genome_4c.fa.gz"
    bed_path = fixture_dir / "intervals_a.bed"
    assert fa_plain.is_file() and fa_bgzf.is_file() and bed_path.is_file()

    regions = []
    with open(bed_path, "r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if idx >= 12_000:
                break
            c, s, e = line.split("\t")[:3]
            regions.append((c, int(s), int(e)))

    with Fasta(str(fa_plain), as_raw=True, rebuild=False) as k_plain, \
         Fasta(str(fa_bgzf), as_raw=True, rebuild=False) as k_bgzf, \
         pyfaidx.Fasta(str(fa_plain), as_raw=True, rebuild=False) as p_plain:
        res_plain = k_plain.fetch_many(regions)
        res_bgzf = k_bgzf.fetch_many(regions)
        assert res_plain == res_bgzf
        # Spot-check 2,000 exact matches against stock pyfaidx
        for (c, s, e), got in zip(regions[::6], res_plain[::6]):
            assert got == p_plain[c][s:e]

        # Bounded-RAM ChunkedFasta parity on genome_4c.fa.gz
        with ChunkedFasta(str(fa_bgzf), chunk_size=262_144, cache_bytes="2M", rebuild=False) as cf:
            for (c, s, e), expected in zip(regions[:500], res_plain[:500]):
                assert cf.fetch(c, s, e) == expected
            assert cf.cache_stats()["current_bytes"] <= 2 * 1024 * 1024
