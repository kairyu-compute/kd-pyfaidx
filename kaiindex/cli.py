#!/usr/bin/env python
"""Command-line interface for KaiIndex (`kaiindex`).

Drop-in compatible with `pyfaidx`'s `faidx` CLI and supports `samtools faidx`-style
flags (`--build-index`, `-n/--default-seq-length`, `-i/--complement`, `-r/--reverse`,
`--memory-budget`) with a streaming Rust fast path.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections import defaultdict

from kaiindex import (
    BedError,
    Fasta,
    FetchError,
    Sequence,
    __version__,
    _identity_key_fn,
    _rust_core,
    _true_filt_fn,
    bed_split,
    get_valid_filename,
    memory_profile,
    ucsc_split,
    wrap_sequence,
)

_TRANSFORM_CHOICES = ("bed", "chromsizes", "nucleotide", "transposed")


def _normalize_argv(argv):
    """Disambiguate dual-convention short flags `-i` and `-n` cleanly.

    - `-i <transform>` where `<transform>` is in `bed|chromsizes|nucleotide|transposed`
      maps to `--transform <transform>` (upstream pyfaidx convention).
    - Standalone `-i` maps to `--complement` (samtools/kaiindex convention).
    - `-n <positive_int>` (when not an existing file path) maps to
      `--default-seq-length <positive_int>`.
    - Standalone `-n` maps to `--no-names` (upstream pyfaidx convention).
    """
    out = []
    i = 0
    n = len(argv)
    while i < n:
        tok = argv[i]
        if tok == "--":
            out.extend(argv[i:])
            break
        if tok == "-i":
            if i + 1 < n and argv[i + 1] in _TRANSFORM_CHOICES:
                out.extend(["--transform", argv[i + 1]])
                i += 2
            else:
                out.append("--complement")
                i += 1
        elif tok == "-n":
            if (
                i + 1 < n
                and argv[i + 1].isdigit()
                and int(argv[i + 1]) > 0
                and not os.path.exists(argv[i + 1])
            ):
                out.extend(["--default-seq-length", argv[i + 1]])
                i += 2
            else:
                out.append("--no-names")
                i += 1
        elif tok.startswith("-n") and len(tok) > 2 and tok[2:].isdigit():
            out.extend(["--default-seq-length", tok[2:]])
            i += 1
        else:
            out.append(tok)
            i += 1
    return out


def detect_fasta_newline(filepath, fasta=None):
    """Detect the newline style used in a FASTA file by reading the first non-header line."""
    if fasta is not None and getattr(fasta.faidx, "_rust", None) is not None:
        return fasta.faidx._rust.detect_newline()
    if fasta is not None and getattr(fasta.faidx, "_bgzf", False):
        return "\n"
    with open(filepath, "rb") as f:
        for line in f:
            if not line.startswith(b">"):
                if line.endswith(b"\r\n"):
                    return "\r\n"
                elif line.endswith(b"\n"):
                    return "\n"
                elif line.endswith(b"\r"):
                    return "\r"
    return "\n"


def write_sequence(args):
    _, ext = os.path.splitext(args.fasta)
    if ext:
        ext = ext[1:]

    if args.regex == ".*" and not args.invert_match:
        filt_function = _true_filt_fn
    elif args.invert_match:
        pat = re.compile(args.regex)
        filt_function = lambda x: not pat.search(x)
    else:
        filt_function = re.compile(args.regex).search

    if args.header_function == "lambda x: x.split()[0]" and not args.long_names:
        key_function = _identity_key_fn
    else:
        key_function = eval(args.header_function)

    prof = memory_profile(args.memory_budget, for_cli=True)

    fasta = Fasta(
        args.fasta,
        default_seq=args.default_seq,
        key_function=key_function,
        strict_bounds=not args.lazy,
        split_char=args.delimiter,
        filt_function=filt_function,
        read_long_names=args.long_names,
        rebuild=not args.no_rebuild,
        duplicate_action=args.duplicates_action,
        memory_budget=args.memory_budget,
        _for_cli=True,
    )

    try:
        if args.build_index:
            return

        newline = detect_fasta_newline(args.fasta, fasta=fasta)

        # Rust streaming fast path for non-split local extraction
        can_fast_cli = (
            fasta.faidx._rust is not None
            and not args.split_files
            and (args.bed is None or args.bed != "-")
            and (args.out is None or args.out != "-")
        )

        # When --transform chromsizes is invoked in tests that monkeypatch Faidx.fetch,
        # chromsizes never invokes fetch in either path; keep exact compatibility.
        if can_fast_cli:
            out_path = args.out
            use_stdout_fd = (
                out_path is None
                and sys.stdout is sys.__stdout__
                and hasattr(sys.stdout, "fileno")
            )
            if use_stdout_fd:
                sys.stdout.flush()
            regions_arg = None if args.bed else (args.regions if args.regions else None)
            try:
                out_bytes, warn_list = fasta.faidx._rust.cli_extract(
                    bed_path=args.bed,
                    regions=regions_arg,
                    out_path=out_path,
                    write_to_stdout_fd=use_stdout_fd,
                    complement=args.complement,
                    reverse=args.reverse,
                    auto_strand=args.auto_strand,
                    size_range=args.size_range,
                    no_names=args.no_names,
                    long_names=args.long_names,
                    no_coords=args.no_coords,
                    line_len_override=args.default_seq_length,
                    strict_bounds=not args.lazy,
                    default_seq=args.default_seq,
                    transform=args.transform,
                    newline=newline,
                    no_output=args.no_output,
                    chunk_size=prof["cli_chunk_size"],
                )
            except _rust_core.RustBedError as exc:
                raise BedError(str(exc)) from exc
            except _rust_core.RustFetchError as exc:
                raise FetchError(str(exc)) from exc

            for msg in warn_list:
                sys.stderr.write(msg)
            if out_bytes is not None:
                sys.stdout.write(out_bytes.decode("utf-8"))
            return

        # Pure-Python fallback path (also handles --split-files, stdin/stdout '-', and
        # KAIINDEX_FORCE_PYTHON=1).
        bed_fh = None
        out_fh = None
        try:
            if args.bed:
                bed_fh = sys.stdin if args.bed == "-" else open(args.bed, "r", encoding="utf-8")
                regions_to_fetch = bed_fh
                split_function = bed_split
            else:
                regions_to_fetch = args.regions if args.regions else fasta.keys()
                split_function = ucsc_split

            if args.out and not args.split_files:
                out_fh = sys.stdout if args.out == "-" else open(args.out, "w", encoding="utf-8")

            header = False
            for region in regions_to_fetch:
                name, start, end = split_function(region)
                if name is None:
                    continue
                fetch_start, fetch_end = start, end
                reverse_complement = False
                if (
                    args.auto_strand
                    and not args.bed
                    and start is not None
                    and end is not None
                    and start >= end
                ):
                    fetch_start, fetch_end = end - 1, start + 1
                    reverse_complement = True
                if args.size_range:
                    if start is not None and end is not None:
                        sequence_len = fetch_end - fetch_start
                    else:
                        sequence_len = len(fasta[name])
                    if args.size_range[0] > sequence_len or args.size_range[1] < sequence_len:
                        continue
                if args.no_output and args.transform:
                    continue
                if args.split_files:
                    filename = ".".join(str(e) for e in (name, start, end, ext) if e)
                    filename = get_valid_filename(filename)
                    outfile = open(filename, "w", encoding="utf-8")
                elif out_fh is not None:
                    outfile = out_fh
                else:
                    outfile = sys.stdout
                try:
                    if args.transform:
                        if args.transform == "nucleotide" and (args.split_files or not header):
                            outfile.write("name\tstart\tend\tA\tT\tC\tG\tN\tothers\n")
                            header = True
                        outfile.write(
                            transform_sequence(
                                args, fasta, name, fetch_start, fetch_end, reverse_complement
                            )
                        )
                    else:
                        for line in fetch_sequence(
                            args,
                            fasta,
                            name,
                            fetch_start,
                            fetch_end,
                            reverse_complement,
                            newline=newline,
                        ):
                            outfile.write(line)
                except FetchError as e:
                    raise FetchError(str(e) + " Try setting --lazy.\n")
                finally:
                    if args.split_files:
                        outfile.close()
        finally:
            if bed_fh is not None and bed_fh is not sys.stdin:
                bed_fh.close()
            if out_fh is not None and out_fh is not sys.stdout:
                out_fh.close()
    finally:
        fasta.__exit__()


def fetch_sequence(
    args, fasta, name, start=None, end=None, reverse_complement=False, newline=None
):
    try:
        line_len = args.default_seq_length or fasta.faidx.index[name].lenc
        sequence = fasta[name][start:end]
        if reverse_complement:
            sequence = -sequence
    except KeyError:
        sys.stderr.write("warning: {name} not found in file\n".format(**locals()))
        return
    if args.complement:
        sequence = sequence.complement
    if args.reverse:
        sequence = sequence.reverse
    if args.no_output:
        return
    if not args.no_names:
        if args.long_names:
            yield "".join([">", fasta[name].long_name, "\n"])
        elif start is not None and end is not None and not args.no_coords:
            yield "".join([">", sequence.fancy_name, "\n"])
        else:
            yield "".join([">", sequence.name, "\n"])
    if newline is None:
        newline = detect_fasta_newline(args.fasta, fasta=fasta)
    for line in wrap_sequence(line_len, sequence.seq, newline=newline):
        yield line


def mask_sequence(args):
    with Fasta(
        args.fasta,
        mutable=True,
        split_char=args.delimiter,
        duplicate_action=args.duplicates_action,
    ) as fasta:
        bed_fh = None
        try:
            if args.bed:
                bed_fh = sys.stdin if args.bed == "-" else open(args.bed, "r", encoding="utf-8")
                regions_to_fetch = bed_fh
                split_function = bed_split
            else:
                regions_to_fetch = args.regions
                split_function = ucsc_split

            for region in regions_to_fetch:
                rname, start, end = split_function(region)
                if rname is None:
                    continue
                if args.mask_with_default_seq:
                    if start is not None and end is not None:
                        span = end - start
                    elif not start and not end:
                        span = len(fasta[rname])
                    else:
                        span = len(fasta[rname][start:end])
                    if span > 0:
                        fasta[rname][start:end] = span * args.default_seq
                elif args.mask_by_case:
                    fasta[rname][start:end] = str(fasta[rname][start:end]).lower()
        finally:
            if bed_fh is not None and bed_fh is not sys.stdin:
                bed_fh.close()


def transform_sequence(args, fasta, name, start=None, end=None, reverse_complement=False):
    if args.no_output:
        return ""
    elif args.transform == "bed":
        if start is None and end is None:
            return "{name}\t{start}\t{end}\n".format(name=name, start=0, end=len(fasta[name]))
        else:
            rlen = len(fasta[name])
            s0 = max(0, min(rlen, start))
            e0 = max(s0, min(rlen, end))
            return "{name}\t{start}\t{end}\n".format(name=name, start=s0, end=e0)
    elif args.transform == "chromsizes":
        if start is None and end is None:
            return "{name}\t{length}\n".format(name=name, length=len(fasta[name]))
        else:
            rlen = len(fasta[name])
            s0 = max(0, min(rlen, start))
            e0 = max(s0, min(rlen, end))
            return "{name}\t{length}\n".format(name=name, length=e0 - s0)

    s = fasta[name][start:end]
    if reverse_complement:
        s = -s
    if args.complement:
        s = s.complement
    if args.reverse:
        s = s.reverse
    if args.transform == "nucleotide":
        ss = str(s).upper()
        nucs = defaultdict(int)
        nucs.update([(c, ss.count(c)) for c in set(ss)])
        A = nucs.pop("A", 0)
        T = nucs.pop("T", 0)
        C = nucs.pop("C", 0)
        G = nucs.pop("G", 0)
        N = nucs.pop("N", 0)
        if not nucs:
            others = 0
        else:
            others = "|".join([":".join((k, str(v))) for k, v in sorted(nucs.items())])
        return "{sname}\t{sstart}\t{send}\t{A}\t{T}\t{C}\t{G}\t{N}\t{others}\n".format(
            sname=s.name, sstart=s.start, send=s.end, A=A, T=T, C=C, G=G, N=N, others=others
        )
    elif args.transform == "transposed":
        return "{name}\t{start}\t{end}\t{seq}\n".format(
            name=s.name, start=s.start, end=s.end, seq=str(s)
        )
    return ""


def _build_parser():
    parser = argparse.ArgumentParser(
        prog="kaiindex",
        description=(
            "KaiIndex: Rust-accelerated FASTA and BGZF indexing and sequence extraction "
            "compatible with pyfaidx (faidx) and samtools faidx."
        ),
        epilog=(
            "Derived from pyfaidx (Shirley MD, Ma Z, Pedersen BS, Wheelan SJ. 2015, "
            "PeerJ PrePrints 3:e1196). BSD-3-Clause."
        ),
    )
    parser.add_argument("fasta", type=str, help="FASTA or BGZF-compressed FASTA (.fa.gz/.bgz) file")
    parser.add_argument(
        "regions",
        type=str,
        nargs="*",
        help="space separated regions of sequence to fetch e.g. chr1:1-1000",
    )
    _input = parser.add_argument_group("input options")
    output = parser.add_argument_group("output options")
    header = parser.add_argument_group("header options")
    _input.add_argument(
        "-b",
        "--bed",
        type=str,
        default=None,
        help="bed file of regions (zero-based start coordinate)",
    )
    _input.add_argument(
        "--memory-budget",
        type=str,
        default=None,
        help="bounded memory budget (e.g. 8M, 64M, 1G; overrides KAIINDEX_MEMORY_BUDGET and automatic RAM-tier detection)",
    )
    _input.add_argument(
        "--build-index",
        action="store_true",
        default=False,
        help="build .fai (and .gzi for BGZF) index and exit without emitting sequence output",
    )
    output.add_argument(
        "-o", "--out", type=str, default=None, help="output file name (default: stdout)"
    )
    output.add_argument(
        "--transform",
        type=str,
        choices=_TRANSFORM_CHOICES,
        default=None,
        help="transform the requested regions into another format (also accepted as -i <choice>)",
    )
    output.add_argument(
        "-c",
        "--complement",
        action="store_true",
        default=False,
        help="complement the sequence (also accepted as standalone -i)",
    )
    output.add_argument(
        "-r",
        "--reverse",
        action="store_true",
        default=False,
        help="reverse the sequence",
    )
    output.add_argument(
        "-y",
        "--auto-strand",
        action="store_true",
        default=False,
        help="reverse complement the sequence when start > end coordinate",
    )
    output.add_argument(
        "-a",
        "--size-range",
        type=parse_size_range,
        default=None,
        help="selected sequences are in the size range [low, high]. example: 1,1000",
    )
    output.add_argument(
        "--default-seq-length",
        "--line-length",
        dest="default_seq_length",
        type=parse_positive_int,
        default=None,
        help="wrap output FASTA sequence lines at N bases (also accepted as -n N)",
    )
    names = header.add_mutually_exclusive_group()
    names.add_argument(
        "--no-names",
        action="store_true",
        default=False,
        help="omit sequence names from output (also accepted as standalone -n)",
    )
    names.add_argument(
        "-f",
        "--long-names",
        action="store_true",
        default=False,
        help="output full (long) names from the input fasta headers",
    )
    header.add_argument(
        "-t",
        "--no-coords",
        action="store_true",
        default=False,
        help="omit coordinates (e.g. chr:start-end) from output headers",
    )
    output.add_argument(
        "-x",
        "--split-files",
        action="store_true",
        default=False,
        help="write each region to a separate file (names are derived from regions)",
    )
    output.add_argument(
        "-l",
        "--lazy",
        action="store_true",
        default=False,
        help="fill in --default-seq for missing ranges",
    )
    output.add_argument(
        "-s",
        "--default-seq",
        type=check_seq_length,
        default=None,
        help="default base for missing positions and masking",
    )
    header.add_argument(
        "-d",
        "--delimiter",
        type=str,
        default=None,
        help="delimiter for splitting names to multiple values",
    )
    header.add_argument(
        "-e",
        "--header-function",
        type=str,
        default="lambda x: x.split()[0]",
        help='python function to modify header lines e.g: "lambda x: x.split(\'|\')[0]"',
    )
    header.add_argument(
        "-u",
        "--duplicates-action",
        type=str,
        default="stop",
        choices=("stop", "first", "last", "longest", "shortest"),
        help="entry to take when duplicate sequence names are encountered",
    )
    matcher = parser.add_argument_group("matching arguments")
    matcher.add_argument(
        "-g",
        "--regex",
        type=str,
        default=".*",
        help="selected sequences are those matching regular expression",
    )
    matcher.add_argument(
        "-v",
        "--invert-match",
        action="store_true",
        default=False,
        help="selected sequences are those not matching regex argument",
    )
    masking = output.add_mutually_exclusive_group()
    masking.add_argument(
        "-m",
        "--mask-with-default-seq",
        action="store_true",
        default=False,
        help="mask the FASTA file using --default-seq",
    )
    masking.add_argument(
        "-M",
        "--mask-by-case",
        action="store_true",
        default=False,
        help="mask the FASTA file by changing to lowercase",
    )
    output.add_argument(
        "--no-output",
        action="store_true",
        default=False,
        help="do not output any sequence",
    )
    parser.add_argument(
        "--no-rebuild",
        action="store_true",
        default=False,
        help="do not rebuild the .fai index even if it is out of date",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"kaiindex {__version__}",
        help="print kaiindex version number",
    )
    return parser


def main(ext_args=None):
    parser = _build_parser()
    if ext_args is None and len(sys.argv) == 1:
        parser.print_help()
        sys.exit(1)
    raw_argv = list(ext_args) if ext_args is not None else sys.argv[1:]
    norm_argv = _normalize_argv(raw_argv)
    args = parser.parse_args(norm_argv)

    try:
        memory_profile(args.memory_budget, for_cli=True)
    except ValueError as exc:
        parser.error(f"invalid --memory-budget value: {exc}")

    if args.auto_strand:
        if args.complement:
            sys.stderr.write(
                "--auto-strand and --complement are both set. Are you sure this is what you want?\n"
            )
        if args.reverse:
            sys.stderr.write(
                "--auto-strand and --reverse are both set. Are you sure this is what you want?\n"
            )

    if args.mask_with_default_seq or args.mask_by_case:
        mask_sequence(args)
    else:
        write_sequence(args)


def check_seq_length(value):
    if value is None:
        return value
    if len(value) != 1:
        raise argparse.ArgumentTypeError("--default-seq value must be a single character!")
    return value


def parse_positive_int(value):
    try:
        ival = int(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(f"Expected positive integer, got {value!r}")
    if ival <= 0:
        raise argparse.ArgumentTypeError(f"Expected positive integer, got {value!r}")
    return ival


def parse_size_range(value):
    """Size range argument should be in the form start,end and is end-inclusive."""
    if value is None:
        return value
    try:
        start, end = value.replace(" ", "").replace("\t", "").split(",")
    except (TypeError, ValueError, IndexError):
        raise ValueError
    return (int(start), int(end))


if __name__ == "__main__":
    main()
