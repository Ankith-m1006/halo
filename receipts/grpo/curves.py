"""Summarize genuine per-step diagnostics from saved Halo trainer histories."""

import argparse
import json
from pathlib import Path


def step_metrics(history):
    result = []
    for row in history:
        if "reward_samples" not in row:
            continue
        counts = [row[f"kl_{sign}_samples"] for sign in ("positive", "negative")]
        if sum(counts) != row["reward_samples"]:
            raise ValueError("KL sign counts do not cover every completion")
        means = [row.get(f"{sign}/kl_mean") for sign in ("positive", "negative")]
        if any(count and mean is None for count, mean in zip(counts, means, strict=True)):
            raise ValueError("Missing KL diagnostic for a nonempty sign")
        kl = sum(count * (mean or 0.0) for count, mean in zip(counts, means, strict=True)) / sum(counts)
        result.append(
            {
                "step": row["step"],
                "reward_mean": row["reward_mean"],
                "label_mean": row["label_mean"],
                "evidence_mean": row["evidence_mean"],
                "invalid_rate": row["invalid_rate"],
                "kl_mean": kl,
                "grad_norm": row["grad_norm"],
                "loss": row["loss"],
                "samples": row["reward_samples"],
            }
        )
    if [r["step"] for r in result] != list(range(1, len(result) + 1)):
        raise ValueError("Missing or duplicate optimizer-step diagnostics")
    return result


def enrich(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    data["step_metrics"] = step_metrics(data["log_history"])
    if data["ok"] and len(data["step_metrics"]) != data["global_step"]:
        raise ValueError("Completed run lacks full per-step diagnostics")
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return data["step_metrics"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    enrich(p.parse_args().path)
