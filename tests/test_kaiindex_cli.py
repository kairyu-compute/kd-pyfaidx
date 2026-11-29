"""CLI tests and differential parity against stock pyfaidx (faidx) and samtools faidx."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from kaiindex import BedError, FastaNotFoundError, FetchError, __version__
from kaiindex.cli import main as kai_main


def _write_test_fasta(path: Path) -> None:
    seq1 = ("ACGTAACCGGTTNNacgt" * 15)[:250]
    seq2 = ("TTGGCCAANNGGTTAAccgg" * 8)[:140]
    lines = [">chr1 first test contig\n"]
    for i in range(0, len(seq1), 80):
        lines.append(seq1[i : i + 80] + "\n")
    lines.append(">chr2 second test contig\n")
    for i in range(0, len(seq2), 80):
        lines.append(seq2[i : i + 80] + "\n")
    path.write_text("".join(lines), encoding="utf-8")


@pytest.mark.parametrize("force_python", ["0", "1"])
def test_cli_flags_build_index_rc_line_len_and_transforms(tmp_path, capsys, monkeypatch, force_python):
    monkeypatch.setenv("KAIINDEX_FORCE_PYTHON", force_python)
    fa = tmp_path / "ref.fa"
    _write_test_fasta(fa)

    # --build-index creates .fai and produces zero stdout
    kai_main(["--build-index", str(fa)])
    assert capsys.readouterr().out == ""
    assert (tmp_path / "ref.fa.fai").is_file()

    # Region extraction + -n <length> (samtools style line length)
    kai_main(["-n", "50", str(fa), "chr1:1-120"])
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert lines[0] == ">chr1:1-120"
    assert [len(l) for l in lines[1:]] == [50, 50, 20]

    # Standalone -n omits headers (pyfaidx style)
    kai_main(["-n", str(fa), "chr1:1-10"])
    assert capsys.readouterr().out == "ACGTAACCGG\n"

    # Standalone -i acts as --complement; -i -r acts as reverse complement
    kai_main(["-i", "-r", "--no-names", str(fa), "chr1:1-10"])
    rc_out = capsys.readouterr().out
    kai_main(["--auto-strand", "--no-names", str(fa), "chr1:10-1"])
    auto_out = capsys.readouterr().out
    assert rc_out == auto_out == "CCGGTTACGT\n"

    # -i <transform> preserves pyfaidx transform behavior
    kai_main(["-i", "chromsizes", str(fa)])
    assert capsys.readouterr().out == "chr1\t250\nchr2\t140\n"

    kai_main(["-i", "bed", str(fa)])
    assert capsys.readouterr().out == "chr1\t0\t250\nchr2\t0\t140\n"

    kai_main(["-i", "nucleotide", str(fa), "chr1:1-18"])
    assert capsys.readouterr().out == (
        "name\tstart\tend\tA\tT\tC\tG\tN\tothers\n"
        "chr1\t1\t18\t4\t4\t4\t4\t2\t0\n"
    )

    kai_main(["--reverse", "--transform", "transposed", str(fa), "chr1:1-6"])
    assert capsys.readouterr().out == "chr1\t6\t1\tAATGCA\n"

    # --size-range filtering
    kai_main(["--size-range", "200,300", "--transform", "chromsizes", str(fa)])
    assert capsys.readouterr().out == "chr1\t250\n"

    # --long-names
    kai_main(["--long-names", str(fa), "chr1:1-4"])
    assert capsys.readouterr().out == ">chr1 first test contig\nACGT\n"

    # --memory-budget + BED extraction to -o file
    bed = tmp_path / "regions.bed"
    bed.write_text("# comment\nchr1\t0\t20\nchr2\t10\t45\n", encoding="utf-8")
    out_fa = tmp_path / "out.fa"
    kai_main(["--memory-budget", "16M", "-b", str(bed), "-o", str(out_fa), str(fa)])
    assert out_fa.read_text(encoding="utf-8").startswith(">chr1:1-20\n")

    # Malformed BED raises BedError
    bad_bed = tmp_path / "bad.bed"
    bad_bed.write_text("chr1\t50\t10\n", encoding="utf-8")
    with pytest.raises(BedError):
        kai_main(["-b", str(bad_bed), str(fa)])

    # Bounds error raises FetchError unless --lazy
    with pytest.raises(FetchError):
        kai_main([str(fa), "chr2:1-999"])
    kai_main(["--lazy", "--default-seq", "N", "--no-names", str(fa), "chr2:135-145"])
    assert len(capsys.readouterr().out.strip()) == 11

    # Missing file
    with pytest.raises(FastaNotFoundError):
        kai_main([str(tmp_path / "nope.fa")])


def test_cli_version_and_masking_and_split_files(tmp_path, capsys, monkeypatch):
    with pytest.raises(SystemExit) as exc:
        kai_main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out

    fa = tmp_path / "mask.fa"
    fa.write_bytes(b">test\nATCG\n")
    kai_main(["--mask-by-case", str(fa), "test:1-2"])
    assert fa.read_text() == ">test\natCG\n"

    kai_main(["--mask-with-default-seq", "--default-seq", "N", str(fa), "test:3-4"])
    assert fa.read_text() == ">test\natNN\n"

    monkeypatch.chdir(tmp_path)
    fa2 = tmp_path / "split.fa"
    fa2.write_bytes(b">s1\nACGT\n>s2\nTTGG\n")
    kai_main(["--split-files", str(fa2), "s1", "s2"])
    assert (tmp_path / "s1.fa").read_text() == ">s1\nACGT\n"
    assert (tmp_path / "s2.fa").read_text() == ">s2\nTTGG\n"


@pytest.mark.parametrize("force_python", ["0", "1"])
def test_cli_differential_parity_vs_pyfaidx_and_samtools(tmp_path, monkeypatch, force_python):
    pyfaidx_cli = pytest.importorskip("pyfaidx.cli")
    monkeypatch.setenv("KAIINDEX_FORCE_PYTHON", force_python)

    fa = tmp_path / "parity.fa"
    _write_test_fasta(fa)
    bed = tmp_path / "parity.bed"
    bed.write_text(
        "chr1\t0\t100\nchr1\t75\t195\nchr2\t0\t140\nchr2\t5\t88\n",
        encoding="utf-8",
    )

    for extra_flags in [
        [],
        ["--complement", "--reverse"],
        ["--no-names"],
        ["--no-coords"],
        ["--transform", "transposed"],
        ["--transform", "nucleotide"],
        ["--transform", "bed"],
        ["--transform", "chromsizes"],
    ]:
        out_kai = tmp_path / "kai.out"
        out_py = tmp_path / "py.out"
        kai_main(["-b", str(bed), "-o", str(out_kai), *extra_flags, str(fa)])
        pyfaidx_cli.main(["-b", str(bed), "-o", str(out_py), *extra_flags, str(fa)])
        assert out_kai.read_bytes() == out_py.read_bytes(), f"CLI diff for {extra_flags}"

    # Verify samtools faidx exact byte parity when samtools is installed
    if shutil.which("samtools") is not None:
        sam_out = subprocess.check_output(
            ["samtools", "faidx", "-n", "60", str(fa), "chr1:1-180", "chr2:10-120"]
        )
        kai_out_file = tmp_path / "kai_sam.out"
        kai_main(["-n", "60", "-o", str(kai_out_file), str(fa), "chr1:1-180", "chr2:10-120"])
        assert kai_out_file.read_bytes() == sam_out

        # Reverse-complement comparison vs samtools faidx -i (sequence lines match exactly)
        sam_rc = subprocess.check_output(
            ["samtools", "faidx", "-i", "-n", "60", str(fa), "chr1:15-175"]
        ).decode()
        kai_rc_file = tmp_path / "kai_rc.out"
        kai_main(["-i", "-r", "-n", "60", "-o", str(kai_rc_file), str(fa), "chr1:15-175"])
        kai_rc = kai_rc_file.read_text()
        assert sam_rc.splitlines()[1:] == kai_rc.splitlines()[1:]
