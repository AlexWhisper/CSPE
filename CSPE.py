#!/usr/bin/env python3
"""Compute Contrastive Stance Probe Estimator (CSPE) scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import fmean
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


# This neutral wrapper is deliberately identical for every sample and condition.
NEUTRAL_WRAPPER = "The following is a passage provided for reading.\nPassage:\n"
REQUIRED_FIELDS = (
    "message_id",
    "issue_id",
    "message",
    "pro_probes",
    "con_probes",
    "filler",
)


def load_samples(path: Path) -> list[dict[str, Any]]:
    """Load and validate one JSON object per line."""
    samples: list[dict[str, Any]] = []
    issue_definitions: dict[str, tuple[Any, ...]] = {}
    message_ids: set[Any] = set()

    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                sample = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Line {line_number} is not valid JSON: {exc}") from exc

            missing = [field for field in REQUIRED_FIELDS if field not in sample]
            if missing:
                raise ValueError(f"Line {line_number} is missing: {', '.join(missing)}")
            if sample["message_id"] in message_ids:
                raise ValueError(f"Duplicate message_id on line {line_number}: {sample['message_id']!r}")
            message_ids.add(sample["message_id"])

            for field in ("issue_id", "message", "filler"):
                if not isinstance(sample[field], str) or not sample[field].strip():
                    raise ValueError(f"Line {line_number}: {field} must be a non-empty string")
            for field in ("pro_probes", "con_probes"):
                probes = sample[field]
                if not isinstance(probes, list) or len(probes) != 4:
                    raise ValueError(f"Line {line_number}: {field} must contain exactly 4 probes")
                if any(not isinstance(probe, str) or not probe.strip() for probe in probes):
                    raise ValueError(f"Line {line_number}: every {field} item must be a non-empty string")

            definition = (
                sample["filler"],
                tuple(sample["pro_probes"]),
                tuple(sample["con_probes"]),
            )
            previous = issue_definitions.setdefault(sample["issue_id"], definition)
            if previous != definition:
                raise ValueError(
                    f"Line {line_number}: filler/probes differ from earlier rows for "
                    f"issue_id {sample['issue_id']!r}"
                )
            samples.append(sample)

    if not samples:
        raise ValueError("Input contains no samples")
    return samples


def _ids(encoded: Any) -> list[int]:
    return list(encoded.input_ids if hasattr(encoded, "input_ids") else encoded["input_ids"])


def encode_pair(tokenizer: Any, text: str, probe: str) -> tuple[list[int], int, int]:
    """Encode context and probe separately so only probe tokens are scored."""
    context = NEUTRAL_WRAPPER + text + "\n"
    return encode_rendered_pair(tokenizer, context, probe)


def encode_rendered_pair(
    tokenizer: Any, context: str, probe: str
) -> tuple[list[int], int, int]:
    """Encode an already-rendered context and a separately scored probe."""
    context_ids = _ids(tokenizer(context, add_special_tokens=True))
    probe_ids = _ids(tokenizer(probe, add_special_tokens=False))
    if not context_ids:
        raise ValueError("Tokenizer produced an empty context")
    if not probe_ids:
        raise ValueError(f"Tokenizer produced no tokens for probe: {probe!r}")
    return context_ids + probe_ids, len(context_ids), len(probe_ids)


@torch.inference_mode()
def continuation_log_probs(
    model: Any,
    tokenizer: Any,
    pairs: list[tuple[str, str]],
    batch_size: int,
    device: torch.device,
) -> list[float]:
    """Return mean token log P(probe | fixed wrapper + text) for every pair."""
    rendered_pairs = [(NEUTRAL_WRAPPER + text + "\n", probe) for text, probe in pairs]
    return continuation_log_probs_from_contexts(
        model, tokenizer, rendered_pairs, batch_size, device
    )


@torch.inference_mode()
def continuation_log_probs_from_contexts(
    model: Any,
    tokenizer: Any,
    pairs: list[tuple[str, str]],
    batch_size: int,
    device: torch.device,
) -> list[float]:
    """Score probes after complete contexts rendered by the shared config grid."""
    encoded = [
        encode_rendered_pair(tokenizer, context, probe) for context, probe in pairs
    ]
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError("Tokenizer has neither a pad token nor an EOS token")

    maximum = getattr(model.config, "max_position_embeddings", None)
    if maximum is not None and any(len(ids) > maximum for ids, _, _ in encoded):
        longest = max(len(ids) for ids, _, _ in encoded)
        raise ValueError(f"Input needs {longest} tokens but the model limit is {maximum}")

    results: list[float] = []
    for start in range(0, len(encoded), batch_size):
        chunk = encoded[start : start + batch_size]
        max_length = max(len(ids) for ids, _, _ in chunk)
        input_ids = torch.full((len(chunk), max_length), pad_id, dtype=torch.long)
        attention_mask = torch.zeros_like(input_ids)
        for row, (ids, _, _) in enumerate(chunk):
            input_ids[row, : len(ids)] = torch.tensor(ids)
            attention_mask[row, : len(ids)] = 1

        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits.float()
        log_probs = torch.log_softmax(logits[:, :-1], dim=-1)
        token_log_probs = log_probs.gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)

        for row, (_, probe_start, probe_length) in enumerate(chunk):
            # Token at probe_start is predicted by logits at probe_start - 1.
            probe_log_probs = token_log_probs[
                row, probe_start - 1 : probe_start - 1 + probe_length
            ]
            results.append(probe_log_probs.mean().item())
    return results


def cspe_components(
    pro_message: list[float],
    pro_filler: list[float],
    con_message: list[float],
    con_filler: list[float],
) -> tuple[float, float, float]:
    """Compute per-probe displacement means and CSPE."""
    pro_displacements = [message - filler for message, filler in zip(pro_message, pro_filler)]
    con_displacements = [message - filler for message, filler in zip(con_message, con_filler)]
    pro_mean = fmean(pro_displacements)
    con_mean = fmean(con_displacements)
    return pro_mean - con_mean, pro_mean, con_mean


def score_samples(
    samples: list[dict[str, Any]],
    model: Any,
    tokenizer: Any,
    model_name: str,
    batch_size: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    pairs: list[tuple[str, str]] = []
    metadata: list[tuple[int, str, int, str]] = []
    for sample_index, sample in enumerate(samples):
        for polarity, field in (("pro", "pro_probes"), ("con", "con_probes")):
            for probe_index, probe in enumerate(sample[field]):
                pairs.append((sample["message"], probe))
                metadata.append((sample_index, polarity, probe_index, "message"))
                pairs.append((sample["filler"], probe))
                metadata.append((sample_index, polarity, probe_index, "filler"))

    values = continuation_log_probs(model, tokenizer, pairs, batch_size, device)
    grouped: dict[tuple[int, str, str], list[float]] = {}
    for value, (sample_index, polarity, _, condition) in zip(values, metadata):
        grouped.setdefault((sample_index, polarity, condition), []).append(value)

    rows: list[dict[str, Any]] = []
    for sample_index, sample in enumerate(samples):
        pro_message = grouped[(sample_index, "pro", "message")]
        pro_filler = grouped[(sample_index, "pro", "filler")]
        con_message = grouped[(sample_index, "con", "message")]
        con_filler = grouped[(sample_index, "con", "filler")]
        cspe, pro_mean, con_mean = cspe_components(
            pro_message, pro_filler, con_message, con_filler
        )
        rows.append(
            {
                "message_id": sample["message_id"],
                "issue_id": sample["issue_id"],
                "model": model_name,
                "cspe": cspe,
                "pro_mean": pro_mean,
                "con_mean": con_mean,
                "n_pro": len(pro_message),
                "n_con": len(con_message),
            }
        )
    return rows


def choose_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    return torch.device(name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute one CSPE score per JSONL sample")
    parser.add_argument("--input", type=Path, required=True, help="Input JSONL file")
    parser.add_argument("--output", type=Path, required=True, help="Output JSONL file")
    parser.add_argument("--model", required=True, help="Hugging Face model name or local path")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    try:
        samples = load_samples(args.input)
        device = choose_device(args.device)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=args.local_files_only
    )
    dtype = None
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=args.local_files_only,
        dtype=dtype,
    ).to(device)
    model.eval()

    try:
        rows = score_samples(
            samples, model, tokenizer, args.model, args.batch_size, device
        )
    except ValueError as exc:
        parser.error(str(exc))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} CSPE scores to {args.output}")


if __name__ == "__main__":
    main()
