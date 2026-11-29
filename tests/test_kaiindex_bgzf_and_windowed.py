"""BGZF indexing, LRU cache budget, ChunkedFasta, and windowed_iter tests."""

from __future__ import annotations

import random
import shutil
import struct
import subprocess
import zlib
from pathlib import Path

import pytest

from kaiindex import (
    ChunkedFasta,
    Faidx,
    Fasta,
    FetchError,
    UnsupportedCompressionFormat,
    parse_memory_budget,
)


def _make_bgzf_block(data: bytes) -> bytes:
    comp = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=-15)
    cdata = comp.compress(data) + comp.flush()
    crc = zlib.crc32(data) & 0xFFFFFFFF
    isize = len(data) & 0xFFFFFFFF
    bsize = 12 + 6 + len(cdata) + 8 - 1
    header = struct.pack("<BBBBIBBHBBHH", 31, 139, 8, 4, 0, 0, 255, 6, 66, 67, 2, bsize)
    footer = struct.pack("<II", crc, isize)
    return header + cdata + footer


def _write_bgzf(path: Path, raw: bytes, block_size: int = 65280, insert_empty_mid: bool = False) -> None:
    chunks = [raw[i : i + block_size] for i in range(0, len(raw), block_size)]
    out = bytearray()
    for idx, ch in enumerate(chunks):
        out.extend(_make_bgzf_block(ch))
        if insert_empty_mid and idx == 0:
            out.extend(_make_bgzf_block(b""))
    out.extend(_make_bgzf_block(b""))  # EOF marker
    path.write_bytes(bytes(out))


def _build_multi_block_fixture(tmp_path: Path, insert_empty_mid: bool = False):
    rng = random.Random(777)
    alphabet = "ACGTacgtN"
    seqs = {
        "chr1": "".join(rng.choice(alphabet) for _ in range(300_000)),
        "chr2": "".join(rng.choice(alphabet) for _ in range(120_000)),
        "chr3": "acgtACGTNN" * 50,
    }
    raw_lines = []
    for name, seq in seqs.items():
        raw_lines.append(f">{name} full description for {name}\n")
        for i in range(0, len(seq), 80):
            raw_lines.append(seq[i : i + 80] + "\n")
    raw_bytes = "".join(raw_lines).encode("ascii")

    fa_plain = tmp_path / "multi.fa"
    fa_bgzf = tmp_path / "multi.fa.gz"
    fa_plain.write_bytes(raw_bytes)
    _write_bgzf(fa_bgzf, raw_bytes, block_size=65280, insert_empty_mid=insert_empty_mid)
    return fa_plain, fa_bgzf, seqs


@pytest.mark.parametrize("force_python", ["0", "1"])
def test_bgzf_indexing_and_slicing_without_biopython(tmp_path, monkeypatch, force_python):
    monkeypatch.setenv("KAIINDEX_FORCE_PYTHON", force_python)
    fa_plain, fa_bgzf, seqs = _build_multi_block_fixture(tmp_path, insert_empty_mid=True)

    # First open builds both .fai and .gzi; second open reloads from disk.
    for _ in range(2):
        with Fasta(str(fa_bgzf), cache_bytes="256K") as fa:
            assert list(fa.keys()) == ["chr1", "chr2", "chr3"]
            assert fa["chr2"].long_name == "chr2 full description for chr2"
            # Boundary reads across 65280-byte BGZF blocks + empty intermediate block
            for pos in (0, 64_000, 64_400, 65_200, 130_000, 299_900):
                end = min(len(seqs["chr1"]), pos + 350)
                assert str(fa["chr1"][pos:end]) == seqs["chr1"][pos:end]
                assert str(-fa["chr1"][pos:end]) == str(fa.get_seq("chr1", pos + 1, end, rc=True))
            # Empty slice at EOF
            n = len(seqs["chr3"])
            assert str(fa["chr3"][n:n]) == ""
            # Strict bounds enforced on BGZF
            with pytest.raises(FetchError):
                fa.faidx.fetch("chr3", 1, n + 10)

    # Verify .fai and .gzi match samtools faidx byte-for-byte when samtools is available
    if shutil.which("samtools") is not None and force_python == "0":
        fa_sam = tmp_path / "sam_ref.fa.gz"
        shutil.copy2(fa_bgzf, fa_sam)
        subprocess.run(["samtools", "faidx", str(fa_sam)], check=True)
        assert (tmp_path / "multi.fa.gz.fai").read_bytes() == (tmp_path / "sam_ref.fa.gz.fai").read_bytes()
        assert (tmp_path / "multi.fa.gz.gzi").read_bytes() == (tmp_path / "sam_ref.fa.gz.gzi").read_bytes()


def test_bgzf_batch_10k_and_lru_cache_budget(tmp_path):
    _, fa_bgzf, seqs = _build_multi_block_fixture(tmp_path)
    rng = random.Random(999)
    names = list(seqs.keys())
    regions = []
    for _ in range(10_200):
        c = rng.choice(names)
        clen = len(seqs[c])
        s = rng.randint(0, clen - 2)
        e = min(clen, s + rng.randint(1, 400))
        regions.append((c, s, e))

    # Strict 128 KiB cache (only 2 blocks!) across ~7 BGZF blocks forces evictions while keeping exact results
    with Fasta(str(fa_bgzf), as_raw=True, cache_bytes="128K") as fa:
        got = fa.fetch_many(regions)
        assert len(got) == len(regions)
        for (c, s, e), seq in zip(regions, got):
            assert seq == seqs[c][s:e]
        stats = fa.cache_stats()
        assert stats["max_bytes"] == 128 * 1024
        assert stats["current_bytes"] <= 128 * 1024
        assert stats["evictions"] > 0

        fa.clear_cache()
        assert fa.cache_stats()["current_bytes"] == 0


def test_bgzf_errors_and_read_long_names(tmp_path):
    _, fa_bgzf, seqs = _build_multi_block_fixture(tmp_path)

    with Fasta(str(fa_bgzf), read_long_names=True) as fa:
        assert list(fa.keys()) == [
            "chr1 full description for chr1",
            "chr2 full description for chr2",
            "chr3 full description for chr3",
        ]
        assert str(fa["chr3 full description for chr3"][:]) == seqs["chr3"]

    with pytest.raises(UnsupportedCompressionFormat):
        Fasta(str(fa_bgzf), mutable=True)

    # Plain gzip (non-BGZF) must raise UnsupportedCompressionFormat
    plain_gz = tmp_path / "plain.fa.gz"
    plain_gz.write_bytes(zlib.compress(b">chr1\nACGT\n"))
    with pytest.raises(UnsupportedCompressionFormat):
        Faidx(str(plain_gz))

    # BGZF missing empty EOF marker must raise IOError
    no_eof = tmp_path / "no_eof.fa.gz"
    no_eof.write_bytes(_make_bgzf_block(b">chr1\nACGT\n"))
    with pytest.raises(IOError, match="BGZF EOF marker not found"):
        Faidx(str(no_eof))


@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("force_python", ["0", "1"])
def test_windowed_iter_and_chunked_fasta(tmp_path, monkeypatch, compressed, force_python):
    monkeypatch.setenv("KAIINDEX_FORCE_PYTHON", force_python)
    fa_plain, fa_bgzf, seqs = _build_multi_block_fixture(tmp_path)
    target = fa_bgzf if compressed else fa_plain

    with Fasta(str(target), as_raw=True) as fa:
        # Non-overlapping windows reconstruct entire chromosome exactly
        tiles = list(fa.windowed_iter("chr2", window_size=30_000, overlap=0))
        assert tiles[0][0] == 0
        assert tiles[-1][1] == len(seqs["chr2"])
        assert "".join(chunk for _, _, chunk in tiles) == seqs["chr2"]

        # Overlapping windows verify exact coordinates and overlap identity
        ov_tiles = list(fa.windowed_iter("chr2", window_size=25_000, overlap=500, start=10_000, end=80_000))
        assert ov_tiles[0][0] == 10_000
        assert ov_tiles[-1][1] == 80_000
        for (s1, e1, seq1), (s2, e2, seq2) in zip(ov_tiles, ov_tiles[1:]):
            assert s2 == e1 - 500
            assert seq1[-500:] == seq2[:500]
            assert seq1 == seqs["chr2"][s1:e1]
            assert seq2 == seqs["chr2"][s2:e2]

        with pytest.raises(ValueError):
            list(fa.windowed_iter("chr2", window_size=100, overlap=100))

    with ChunkedFasta(str(target), chunk_size=32_768, overlap=256, cache_bytes="256K") as cf:
        assert "chr1" in cf
        assert len(cf["chr1"]) == len(seqs["chr1"])
        # Sequential and random slices through ChunkedFasta
        for pos in (0, 500, 32_700, 32_768, 120_000, 299_500):
            end = min(len(seqs["chr1"]), pos + 400)
            assert cf.fetch("chr1", pos, end) == seqs["chr1"][pos:end]
            assert cf["chr1"][pos:end] == seqs["chr1"][pos:end]
        # Span larger than chunk_size still works without storing oversized buffer
        big = cf.fetch("chr1", 10_000, 70_000)
        assert big == seqs["chr1"][10_000:70_000]
        assert cf.cache_stats()["active_chunk_bytes"] <= 32_768
        # Windowed iteration through ChunkedFasta
        reconstructed = "".join(seq for _, _, seq in cf.windowed_iter("chr3", window_size=120, overlap=0))
        assert reconstructed == seqs["chr3"]


def test_parse_memory_budget():
    assert parse_memory_budget("64M") == 64 * 1024 * 1024
    assert parse_memory_budget("128MiB") == 128 * 1024 * 1024
    assert parse_memory_budget("512K") == 512 * 1024
    assert parse_memory_budget(1_048_576) == 1_048_576
    with pytest.raises(ValueError):
        parse_memory_budget("not-a-size")
    with pytest.raises(ValueError):
        parse_memory_budget(0)
