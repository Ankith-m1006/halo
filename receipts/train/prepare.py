"""Prepare the explicitly allowed RECEIPTS training and development splits."""

import argparse
import json
import os
import re
import uuid
from collections import Counter
from pathlib import Path

ALLOWED_FILES = ("train.jsonl", "dev.jsonl", "train-balanced.jsonl")
ROLES = ("system", "user", "assistant")
MODEL = "google/gemma-4-26B-A4B-it"
GEMMA_ASSISTANT_HEADER = "<|turn>model\n"
CREDENTIAL_PATTERN = re.compile(rb"(?<![A-Za-z0-9])(?:hf_|ak-|as-)[A-Za-z0-9_-]{20,}")
LENGTH_BOUNDS = (512, 1024, 2048, 4096, 8192)
HERE = Path(__file__).resolve().parent
DEFAULT_SOURCE = HERE.parents[2] / "receipts-work" / "out" / "r3"


def validate_row(row: dict, name: str, line_no: int) -> list[dict]:
    """Return the original messages if the row is single-response text chat."""
    messages = row.get("messages") if isinstance(row, dict) else None
    if (
        not isinstance(messages, list)
        or not all(isinstance(message, dict) for message in messages)
        or tuple(message.get("role") for message in messages) != ROLES
        or any(
            set(message) != {"role", "content"}
            or not isinstance(message["content"], str)
            or not message["content"].strip()
            for message in messages
        )
    ):
        raise ValueError(f"Invalid text chat at {name}:{line_no}; expected system/user/assistant turns")
    return messages


def prepare(source: Path, output: Path) -> dict[str, int]:
    """Read only the exact allowed filenames; emit JSONL containing only messages."""
    source = source.resolve(strict=True)
    if output.resolve() == source:
        raise ValueError("Output must not overwrite the source directory")
    output.mkdir(parents=True, exist_ok=True)
    datasets = {}
    for name in ALLOWED_FILES:
        path = source / name
        if path.resolve(strict=True) != path or path.is_symlink():
            raise ValueError(f"Refusing a linked source file: {name}")
        rows = []
        with path.open("rb") as stream:
            for line_no, line in enumerate(stream, 1):
                if CREDENTIAL_PATTERN.search(line):
                    raise ValueError(f"Credential-like content detected at {name}:{line_no}; no value disclosed")
                try:
                    row = json.loads(line)
                except (ValueError, UnicodeError):
                    raise ValueError(f"Invalid JSON at {name}:{line_no}") from None
                messages = validate_row(row, name, line_no)
                normalized = json.dumps({"messages": messages}, ensure_ascii=False) + "\n"
                if CREDENTIAL_PATTERN.search(normalized.encode("utf-8")):
                    raise ValueError(f"Credential-like content detected at {name}:{line_no}; no value disclosed")
                rows.append(normalized)
        if not rows:
            raise ValueError(f"Empty data split: {name}")
        datasets[name] = rows

    for name, rows in datasets.items():
        target = output / name
        if target.is_symlink():
            raise ValueError(f"Refusing a linked output file: {name}")
        target.write_text("".join(rows), encoding="utf-8")
    return {name: len(rows) for name, rows in datasets.items()}


def histogram(lengths: list[int]) -> dict:
    """Summarize lengths without outputting any conversation/token content."""
    buckets = Counter()
    for length in lengths:
        bucket = next((f"<={bound}" for bound in LENGTH_BOUNDS if length <= bound), ">8192")
        buckets[bucket] += 1
    return {
        "rows": len(lengths),
        "max_tokens": max(lengths),
        "over_4096": sum(length > 4096 for length in lengths),
        "over_8192": sum(length > 8192 for length in lengths),
        "buckets": {label: buckets[label] for label in [*(f"<={n}" for n in LENGTH_BOUNDS), ">8192"]},
    }


def token_length_histogram(output: Path, dotenv_path: Path) -> dict:
    """Use the native Gemma template; fail closed with a sanitized skip reason."""
    cache = HERE / f".tokenizer-{uuid.uuid4().hex}"
    cache.mkdir()
    environment = {
        "HF_HOME": str(cache),
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "HF_HUB_DISABLE_XET": "1",
        "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
        "HF_HUB_VERBOSITY": "error",
        "TRANSFORMERS_VERBOSITY": "error",
    }
    previous_environment = {name: os.environ.get(name) for name in environment}
    os.environ.update(environment)
    token = None
    try:
        import requests  # noqa: PLC0415
        from dotenv import dotenv_values  # noqa: PLC0415
        from transformers import PreTrainedTokenizerFast  # noqa: PLC0415

        token = dotenv_values(dotenv_path).get("HF_TOKEN") if dotenv_path.is_file() else None
        # Fetch only the tokenizer assets, not model weights. This also works in
        # Windows sandboxes where the Hub client's private temp directories are inaccessible.
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        base = f"https://huggingface.co/{MODEL}/resolve/main"
        files = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
        for filename in files:
            with requests.get(f"{base}/{filename}", headers=headers, timeout=60, stream=True) as response:
                if response.status_code in (401, 403):
                    return {
                        "status": "skipped",
                        "reason": f"HTTP {response.status_code}",
                        "token_present": bool(token),
                    }
                response.raise_for_status()
                with (cache / filename).open("wb") as output_stream:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        output_stream.write(chunk)
        config = json.loads((cache / "tokenizer_config.json").read_text(encoding="utf-8"))
        specials = {name: config[name] for name in ("bos_token", "eos_token", "pad_token", "unk_token")}
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_file=str(cache / "tokenizer.json"),
            chat_template=(cache / "chat_template.jinja").read_text(encoding="utf-8"),
            **specials,
        )
        marker_ids = tokenizer.encode(GEMMA_ASSISTANT_HEADER, add_special_tokens=False)
        turn_end_id = tokenizer.convert_tokens_to_ids("<turn|>")
        results = {}
        for name in ALLOWED_FILES:
            lengths = []
            valid_markers = 0
            with (output / name).open(encoding="utf-8") as stream:
                for line in stream:
                    ids = tokenizer.apply_chat_template(
                        json.loads(line)["messages"], tokenize=True, add_generation_prompt=False
                    )
                    if isinstance(ids, dict) or hasattr(ids, "keys"):
                        ids = ids["input_ids"]
                    lengths.append(len(ids))
                    positions = [
                        index for index in range(len(ids)) if ids[index : index + len(marker_ids)] == marker_ids
                    ]
                    if len(positions) == 1 and turn_end_id in ids[positions[0] + len(marker_ids) :]:
                        valid_markers += 1
            results[name] = {**histogram(lengths), "single_terminated_assistant_header": valid_markers}
        return {"status": "ok", "model": MODEL, "splits": results}
    except Exception as exc:
        # Exception text can include an authorization header or source content.
        return {"status": "skipped", "reason": type(exc).__name__, "token_present": bool(token)}
    finally:
        if cache.resolve().parent == HERE:
            for filename in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
                (cache / filename).unlink(missing_ok=True)
            cache.rmdir()
        for name, value in previous_environment.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=HERE / "data")
    parser.add_argument("--dotenv", type=Path, default=DEFAULT_SOURCE.parents[1] / ".env")
    parser.add_argument("--skip-histogram", action="store_true")
    args = parser.parse_args()
    rows = prepare(args.source, args.output)
    print(json.dumps({"rows": rows}, indent=2))  # noqa: T201
    if not args.skip_histogram:
        report = token_length_histogram(args.output, args.dotenv)
        (args.output / "token-lengths.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
