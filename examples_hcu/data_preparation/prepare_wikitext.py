# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Convert parquet text shards into a Megatron indexed dataset.

Example::

    python examples_hcu/data_preparation/prepare_wikitext.py \
        --parquet-dir /data/wikitext-2-raw-v1 \
        --output-dir /data/wikitext2 \
        --tokenizer-model /models/Qwen3.8-Flash-Next \
        --dataset-name wikitext2 \
        --model-tag qwen38 \
        --split-name train
"""

from __future__ import annotations

import argparse
import json
import shlex
import struct
import subprocess
import sys
import time
from pathlib import Path


try:  # imported eagerly when available, checked lazily so --help works on a bare interpreter
    import numpy
    import pyarrow.parquet as pq
except ImportError:  # pragma: no cover - exercised only without dependencies
    numpy = None
    pq = None


def require_data_libs() -> None:
    """Fail with an actionable message when numpy/pyarrow are unavailable."""
    if numpy is None or pq is None:
        raise SystemExit("This program requires numpy and pyarrow. Install them with: pip install numpy pyarrow")


EXPECTED_TRAIN_SHARD = "train-*.parquet"
TEXT_COLUMN = "text"
STAGES = ("jsonl", "preprocess")


def log(message: str) -> None:
    """Write a preprocessing progress message."""
    print(f"[prepare-wikitext] {message}", flush=True)


def human(size: float) -> str:
    """Format a byte count using binary units."""
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            return f"{size:.1f} {unit}"
        size /= 1024
    raise AssertionError("unreachable")


def _shell_quote(value: str) -> str:
    """Quote one argv element for the ``bash -lc`` wrapper."""
    return shlex.quote(str(value))


def _missing_tokenizer_files(model: str) -> list[str]:
    """Return the tokenizer files a HuggingFaceTokenizer directory is missing."""
    directory = Path(model).expanduser()
    if not directory.is_dir():
        return []
    expected = ("tokenizer.json", "tokenizer_config.json", "tokenizer.model", "vocab.json", "vocab.txt")
    present = [name for name in expected if (directory / name).is_file()]
    return [] if present else list(expected)


def resolve_preprocess_script(explicit: str | None) -> Path:
    """Locate ``tools/preprocess_data.py`` inside the Megatron-LM checkout."""
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_file():
            raise SystemExit(f"--preprocess-script does not exist: {path}")
        return path

    repo_root = Path(__file__).resolve().parents[2]
    candidates = [
        repo_root / "3rdparty" / "Megatron-LM" / "tools" / "preprocess_data.py",
        Path("/data1/Megatron-LM/tools/preprocess_data.py"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise SystemExit(
        "Could not find tools/preprocess_data.py. Pass --preprocess-script <path>, "
        "or initialize the Megatron-LM submodule (git submodule update --init)."
    )


def check_parquet_input(parquet_dir: Path) -> list[Path]:
    """Return the training shards, or explain what the caller has to download."""
    if not parquet_dir.is_dir():
        raise SystemExit(
            f"--parquet-dir does not exist: {parquet_dir}\nPlace {EXPECTED_TRAIN_SHARD} files in that directory."
        )
    shards = sorted(parquet_dir.glob("train-*.parquet"))
    if not shards:
        raise SystemExit(f"No {EXPECTED_TRAIN_SHARD} under {parquet_dir}.")
    return shards


def stage_jsonl(args: argparse.Namespace) -> Path:
    """Convert every non-blank parquet row into one JSONL document."""
    output = Path(args.jsonl_path)
    if output.is_file() and output.stat().st_size > 0 and not args.overwrite:
        log(f"jsonl: present ({human(output.stat().st_size)}), skipped")
        return output

    shards = check_parquet_input(Path(args.parquet_dir))
    require_data_libs()
    log(f"jsonl: reading {len(shards)} shard(s) from {args.parquet_dir}")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    documents = 0
    characters = 0
    started = time.time()

    with temporary.open("w", encoding="utf-8") as handle:
        for shard in shards:
            parquet = pq.ParquetFile(shard)
            if TEXT_COLUMN not in parquet.schema_arrow.names:
                raise SystemExit(f"{shard} has no '{TEXT_COLUMN}' column; found {parquet.schema_arrow.names}")
            for batch in parquet.iter_batches(batch_size=8192, columns=[TEXT_COLUMN]):
                for value in batch.column(0).to_pylist():
                    text = (value or "").strip()
                    if not text:
                        continue
                    handle.write(json.dumps({"text": text}, ensure_ascii=False))
                    handle.write("\n")
                    documents += 1
                    characters += len(text)
                    if args.max_documents and documents >= args.max_documents:
                        break
                if args.max_documents and documents >= args.max_documents:
                    break
            if args.max_documents and documents >= args.max_documents:
                break

    temporary.replace(output)
    elapsed = time.time() - started
    log(
        f"jsonl: {documents} documents, {characters} characters, "
        f"{human(output.stat().st_size)} on disk in {elapsed:.1f}s"
    )
    return output


def stage_preprocess(args: argparse.Namespace) -> Path:
    """Tokenize the JSONL input and build the Megatron indexed dataset."""
    prefix = Path(args.prefix)
    bin_path = prefix.with_name(prefix.name + ".bin")
    idx_path = prefix.with_name(prefix.name + ".idx")

    if bin_path.is_file() and idx_path.is_file() and not args.overwrite:
        log(f"indexed dataset: present ({bin_path.name}, {idx_path.name}), skipped")
        return prefix

    jsonl_path = Path(args.jsonl_path)
    if not jsonl_path.is_file():
        raise SystemExit(f"{jsonl_path} is missing; run --stage jsonl first.")

    script = resolve_preprocess_script(args.preprocess_script)
    prefix.parent.mkdir(parents=True, exist_ok=True)

    # preprocess_data.py names its output "{prefix}_{json_key}_{level}.{bin,idx}",
    # so strip the "_text_document" suffix from the prefix we hand to the tool.
    tool_prefix = str(prefix)
    if tool_prefix.endswith("_text_document"):
        tool_prefix = tool_prefix[: -len("_text_document")]
    else:
        log("warning: prefix does not end with '_text_document'; the tool will append it")

    command = [
        str(args.python),
        str(script),
        "--input",
        str(jsonl_path),
        "--json-keys",
        TEXT_COLUMN,
        "--tokenizer-type",
        args.tokenizer_type,
        "--tokenizer-model",
        str(args.tokenizer_model),
        "--output-prefix",
        tool_prefix,
        "--workers",
        str(args.workers),
    ]
    if args.append_eod:
        command.append("--append-eod")
    if args.split_sentences:
        command.append("--split-sentences")

    env_script = Path(args.env_script) if args.env_script else None
    if env_script is not None and env_script.is_file():
        # preprocess_data.py initialises the GPU stack (torch.cuda) at startup, which on
        # this cluster only works after the DTK environment script has been sourced.
        shell_command = "source {} >/dev/null 2>&1; exec {}".format(
            env_script, " ".join(_shell_quote(part) for part in command)
        )
        command = ["bash", "-lc", shell_command]

    log(f"preprocessing: {' '.join(command)}")
    started = time.time()
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        raise SystemExit(f"preprocess_data.py failed with exit code {completed.returncode}")
    if not (bin_path.is_file() and idx_path.is_file()):
        raise SystemExit(f"preprocess_data.py did not produce {bin_path} / {idx_path}")
    log(f"preprocessing finished in {time.time() - started:.1f}s")
    return prefix


def report_indexed_dataset(prefix: Path) -> int:
    """Print the document/token counts stored in the ``.idx`` file.

    The index layout written by ``megatron.core.datasets.indexed_dataset`` is::

        b"MMIDIDX\\x00\\x00"  magic                     (9 bytes)
        <Q version                                (1)
        <B token dtype code                        (1)
        <Q sequence count                          (1)
        <Q document count                          (1)
        int32 x sequence_count   sequence lengths
        int64 x sequence_count   sequence pointers
        int64 x document_count   document end indices
    """
    require_data_libs()

    bin_path = prefix.with_name(prefix.name + ".bin")
    idx_path = prefix.with_name(prefix.name + ".idx")

    with idx_path.open("rb") as handle:
        header = handle.read(34)
    if len(header) < 34 or not header.startswith(b"MMIDIDX"):
        raise SystemExit(f"{idx_path} is not a Megatron indexed dataset index file")

    version = struct.unpack_from("<Q", header, 9)[0]
    dtype_code = struct.unpack_from("<B", header, 17)[0]
    sequences = struct.unpack_from("<Q", header, 18)[0]
    documents = struct.unpack_from("<Q", header, 26)[0]

    lengths = numpy.fromfile(idx_path, dtype=numpy.int32, count=sequences, offset=34)
    tokens = int(lengths.sum())
    bin_bytes = bin_path.stat().st_size
    element = bin_bytes // tokens if tokens else 0
    dtype = {2: "uint16", 4: "int32", 8: "int64"}.get(dtype_code, f"code {dtype_code}")
    log(
        f"indexed dataset: {sequences} documents, {tokens} tokens, "
        f"bin {human(bin_bytes)} ({dtype}, {element} B/token), idx {human(idx_path.stat().st_size)}"
    )
    log(f"  header: version {version}, dtype code {dtype_code}, {sequences}/{documents} seq/doc")
    log(f"  prefix: {prefix}")
    if sequences:
        log(
            f"  document length: min {int(lengths.min())} / mean {tokens / sequences:.1f} / "
            f"max {int(lengths.max())} tokens"
        )
    return tokens


def derive_model_tag(tokenizer_model: str, explicit: str | None) -> str:
    """Derive a safe model name for the output prefix."""
    if explicit:
        return explicit
    name = Path(tokenizer_model).name.strip("/") or "model"
    return "".join(char if char.isalnum() else "_" for char in name.lower()).strip("_")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse preprocessing options and resolve the output paths."""
    parser = argparse.ArgumentParser(
        description="Convert parquet text shards into a Megatron indexed dataset (.bin/.idx).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--stage",
        choices=(*STAGES, "all"),
        default="all",
        help="Run one stage, or both in order.",
    )
    parser.add_argument(
        "--parquet-dir",
        required=True,
        help="Directory holding the train-*.parquet shards that you downloaded.",
    )
    parser.add_argument(
        "--output-dir",
        default="/data1/datasets/wikitext",
        help="Directory that receives the intermediate JSONL and indexed dataset.",
    )
    parser.add_argument(
        "--tokenizer-model",
        default=None,
        help="Local tokenizer directory or hub id used to tokenize the text.",
    )
    parser.add_argument(
        "--tokenizer-type",
        default="HuggingFaceTokenizer",
        help="Tokenizer backend understood by preprocess_data.py.",
    )
    parser.add_argument(
        "--dataset-name",
        default="wikitext103",
        help="Dataset name used in the output prefix.",
    )
    parser.add_argument(
        "--model-tag",
        "--tag",
        dest="model_tag",
        default=None,
        help="Model name used in the output prefix; defaults to the tokenizer directory name.",
    )
    parser.add_argument(
        "--split-name",
        default=None,
        help="Optional split name appended to the generated filenames.",
    )
    parser.add_argument(
        "--prefix",
        default=None,
        help="Full indexed dataset prefix without .bin/.idx; overrides the generated prefix.",
    )
    parser.add_argument("--workers", type=int, default=32, help="preprocess_data.py worker count.")
    parser.add_argument(
        "--append-eod",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Append the end-of-document token after each document.",
    )
    parser.add_argument(
        "--split-sentences",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Let preprocess_data.py split documents into sentences (usually off).",
    )
    parser.add_argument(
        "--max-documents",
        type=int,
        default=0,
        help="Stop after this many documents (0 = all); useful for smoke tests.",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Interpreter used to run preprocess_data.py (needs numpy/pyarrow).",
    )
    parser.add_argument(
        "--env-script",
        default="/opt/dtk/env.sh",
        help="Shell script sourced before preprocess_data.py runs (GPU stack init); '' disables.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Rebuild outputs that already exist.")
    parser.add_argument(
        "--preprocess-script",
        default=None,
        help="Path to Megatron-LM tools/preprocess_data.py (auto-detected by default).",
    )
    args = parser.parse_args(argv)

    output_dir = Path(args.output_dir).expanduser().resolve()
    if args.stage in ("all", "preprocess") and not args.tokenizer_model:
        raise SystemExit("--tokenizer-model is required for the preprocess stage")
    model_tag = derive_model_tag(args.tokenizer_model or "model", args.model_tag)
    args.parquet_dir = str(Path(args.parquet_dir).expanduser().resolve())
    args.output_dir = str(output_dir)
    output_stem = f"{args.dataset_name}_{model_tag}"
    if args.split_name:
        output_stem += f"_{args.split_name}"
    args.jsonl_path = str(output_dir / f"{output_stem}.jsonl")
    args.prefix = str(
        Path(args.prefix).expanduser().resolve() if args.prefix else output_dir / f"{output_stem}_text_document"
    )

    if args.stage in ("all", "preprocess"):
        missing = _missing_tokenizer_files(str(args.tokenizer_model))
        if missing:
            log(f"warning: {args.tokenizer_model} has no tokenizer files (missing {', '.join(missing)})")
            log("         HuggingFaceTokenizer will fail; fetch tokenizer.json/tokenizer_config.json first")
    return args


def main(argv: list[str] | None = None) -> int:
    """Run the requested preprocessing stages."""
    args = parse_args(argv)
    log(f"stage: {args.stage}   parquet: {args.parquet_dir}")

    if args.stage in ("all", "jsonl"):
        stage_jsonl(args)
    if args.stage in ("all", "preprocess"):
        prefix = stage_preprocess(args)
        report_indexed_dataset(prefix)

    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
