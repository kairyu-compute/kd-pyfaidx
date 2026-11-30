"""Tests for KaiIndex 0.1.0rc2 RAM-aware policy, streaming CLI, and iter_fetch_many()."""

from __future__ import annotations

import random
import struct
import zlib
from pathlib import Path

import pytest

import kaiindex
from kaiindex import Fasta, memory_profile
from kaiindex.cli import main as kai_main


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


def _build_fixture(tmp_path: Path):
    rng = random.Random(202611292)
    seqs = {
        "chr1": "".join(rng.choice("ACGTacgtN") for _ in range(180_000)),
        "chr2": "".join(rng.choice("ACGTacgtN") for _ in range(120_000)),
    }
    lines = []
    for name, seq in seqs.items():
        lines.append(f">{name}\n")
        for i in range(0, len(seq), 80):
            lines.append(seq[i : i + 80] + "\n")
    raw = "".join(lines).encode("ascii")
    fa_plain = tmp_path / "ram_test.fa"
    fa_bgzf = tmp_path / "ram_test.fa.gz"
    fa_plain.write_bytes(raw)
    _write_bgzf(fa_bgzf, raw)
    return fa_plain, fa_bgzf, seqs


@pytest.mark.parametrize("force_python", ["0", "1"])
def test_memory_profile_env_and_explicit_priority(monkeypatch, force_python):
    monkeypatch.setenv("KAIINDEX_FORCE_PYTHON", force_python)
    monkeypatch.delenv("KAIINDEX_MEMORY_BUDGET", raising=False)

    auto_prof = memory_profile()
    assert auto_prof["budget_source"] == "auto"
    assert auto_prof["tier"] in ("low", "moderate", "high")
    assert auto_prof["total_bytes"] > 0
    assert 0 <= auto_prof["available_bytes"] <= auto_prof["total_bytes"]
    assert auto_prof["cli_cache_bytes"] <= 4 * 1024 * 1024
    assert auto_prof["max_threads"] <= 8

    # Env var budgets: 512K, 4M, 16M -> all low-RAM tier with strict caps
    for env_spec, expected_max_cache in [
        ("512K", 256 * 1024),
        ("4M", 1 * 1024 * 1024),
        ("16M", 4 * 1024 * 1024),
    ]:
        monkeypatch.setenv("KAIINDEX_MEMORY_BUDGET", env_spec)
        p = memory_profile()
        assert p["budget_source"] == "env"
        assert p["tier"] == "low"
        assert p["cache_bytes"] == expected_max_cache
        assert p["cache_bytes"] <= 4 * 1024 * 1024
        assert p["cli_chunk_size"] == 256
        assert p["iter_chunk_size"] == 256
        assert p["bgzf_index_batch_blocks"] <= 32
        assert p["max_threads"] <= 4

    # Large budget (8G) still respects host tier and CLI 4 MiB cache cap
    monkeypatch.setenv("KAIINDEX_MEMORY_BUDGET", "8G")
    p_8g = memory_profile()
    assert p_8g["budget_source"] == "env"
    assert p_8g["cli_cache_bytes"] <= 4 * 1024 * 1024
    assert p_8g["max_threads"] <= 8

    # Explicit override always beats KAIINDEX_MEMORY_BUDGET env var
    monkeypatch.setenv("KAIINDEX_MEMORY_BUDGET", "8G")
    p_exp = memory_profile(memory_budget="8M")
    assert p_exp["budget_source"] == "explicit"
    assert p_exp["tier"] == "low"
    assert p_exp["cache_bytes"] == 2 * 1024 * 1024
    assert p_exp["cli_chunk_size"] == 256
    assert p_exp["max_threads"] <= 4


@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("force_python", ["0", "1"])
def test_iter_fetch_many_parity_and_low_ram_mode(tmp_path, monkeypatch, compressed, force_python):
    monkeypatch.setenv("KAIINDEX_FORCE_PYTHON", force_python)
    monkeypatch.setenv("KAIINDEX_MEMORY_BUDGET", "8M")
    fa_plain, fa_bgzf, seqs = _build_fixture(tmp_path)
    target = fa_bgzf if compressed else fa_plain

    rng = random.Random(31415)
    names = list(seqs.keys())
    regions = []
    for _ in range(1_500):
        c = rng.choice(names)
        clen = len(seqs[c])
        s = rng.randint(0, clen - 2)
        e = min(clen, s + rng.randint(1, 300))
        regions.append((c, s, e))

    with Fasta(str(target), as_raw=True) as fa:
        assert fa.faidx._memory_policy["tier"] == "low"
        assert fa.cache_bytes <= 2 * 1024 * 1024
        assert fa.faidx._iter_chunk_size == 256

        expected_batch = fa.fetch_many(regions)
        # Generator input verifies streaming consumption without pre-materialized list
        streamed = list(fa.iter_fetch_many((r for r in regions)))
        assert streamed == expected_batch

        # Explicit custom chunk size + reverse complement
        streamed_rc = list(fa.iter_fetch_many(regions[:300], chunk_size=73, rc=True))
        expected_rc = fa.fetch_many(regions[:300], rc=True)
        assert streamed_rc == expected_rc

        # Sequence objects mode (as_raw=False)
        streamed_objs = list(fa.iter_fetch_many(regions[:100], chunk_size=32, as_raw=False))
        for (c, s, e), obj in zip(regions[:100], streamed_objs):
            assert obj.seq == seqs[c][s:e]
            assert (obj.start, obj.end) == (s + 1, e)

        # Loop parity
        for (c, s, e), got in zip(regions[::5], streamed[::5]):
            assert got == fa[c][s:e]

        with pytest.raises(ValueError):
            list(fa.iter_fetch_many(regions[:5], chunk_size=0))


def test_streaming_cli_extract_20k_bed_parity_default_and_low_ram(tmp_path, monkeypatch):
    pyfaidx_cli = pytest.importorskip("pyfaidx.cli")
    fa_plain, fa_bgzf, seqs = _build_fixture(tmp_path)

    rng = random.Random(20_000)
    names = list(seqs.keys())
    bed = tmp_path / "regions_20k.bed"
    with open(bed, "w", encoding="utf-8") as fh:
        for i in range(20_000):
            c = rng.choice(names)
            clen = len(seqs[c])
            s = rng.randint(0, clen - 2)
            e = min(clen, s + rng.randint(1, 200))
            fh.write(f"{c}\t{s}\t{e}\tiv_{i}\t100\t+\n")

    out_py = tmp_path / "py_20k.fa"
    out_kai_default = tmp_path / "kai_default_20k.fa"
    out_kai_low_plain = tmp_path / "kai_low_plain_20k.fa"
    out_kai_low_bgzf = tmp_path / "kai_low_bgzf_20k.fa"

    pyfaidx_cli.main(["-b", str(bed), "-o", str(out_py), str(fa_plain)])

    monkeypatch.delenv("KAIINDEX_MEMORY_BUDGET", raising=False)
    kai_main(["-b", str(bed), "-o", str(out_kai_default), str(fa_plain)])

    monkeypatch.setenv("KAIINDEX_MEMORY_BUDGET", "8M")
    kai_main(["-b", str(bed), "-o", str(out_kai_low_plain), str(fa_plain)])
    kai_main(["--memory-budget", "4M", "-b", str(bed), "-o", str(out_kai_low_bgzf), str(fa_bgzf)])

    expected_bytes = out_py.read_bytes()
    assert out_kai_default.read_bytes() == expected_bytes
    assert out_kai_low_plain.read_bytes() == expected_bytes
    assert out_kai_low_bgzf.read_bytes() == expected_bytes


def test_cli_invalid_memory_budget_exits_cleanly(capsys):
    from kaiindex.cli import main as kai_main

    with pytest.raises(SystemExit) as excinfo:
        kai_main(["--memory-budget", "bogus_xyz", "/nonexistent.fa"])
    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert "invalid --memory-budget" in err
