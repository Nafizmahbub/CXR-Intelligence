"""Read audited test scores; never turn report diversity into an overall rank."""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = "evaluation/common_results_20261115"
METRICS = ("BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR",
           "ROUGE-1-F1", "ROUGE-2-F1", "ROUGE-L-F1", "CIDEr")


def load_comparison(models, root=ROOT):
    """Fail closed if the audited scores or any source prediction export changes."""
    root = Path(root).resolve()
    folder = root / RESULTS_DIR
    try:
        validation = json.loads((folder / "validation.json").read_text(encoding="utf-8"))
        blobs = {}
        for name in ("results.json", "protocol.json"):
            raw = (folder / name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != validation["artifact_sha256"][name]:
                raise ValueError("Evaluation artifact changed")
            blobs[name] = json.loads(raw)
        protocol = blobs["protocol.json"]
        sources = protocol["input_sha256"]
        if len(sources) != 8:
            raise ValueError("Incomplete evaluation sources")
        for relative, expected in sources.items():
            source = (root / relative.replace("\\", "/")).resolve()
            if not source.is_relative_to(root / "data"):
                raise ValueError("Unexpected source location")
            if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
                raise ValueError("Prediction export changed")
        rows = blobs["results.json"]["comparison"]
        expected_models = {name for name in models if "Original Baseline" not in name}
        if len(rows) != 8 or {r["model"] for r in rows} != expected_models:
            raise ValueError("Incomplete model comparison")
        for row in rows:
            if row["reports"] != 765 or row["empty_reports"] != 0:
                raise ValueError("Unexpected test set")
            if type(row["unique_reports"]) is not int or not 1 <= row["unique_reports"] <= 765:
                raise ValueError("Invalid report count")
            for metric in METRICS:
                score = row[metric]
                if type(score) not in (int, float) or not math.isfinite(score) or score < 0:
                    raise ValueError("Invalid metric")
        by_name = {row["model"]: row for row in rows}
        return [by_name[name] for name in models if name in by_name], None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return [], "Comparison unavailable: the saved evaluation or its source files need rechecking."


def metric_labels(rows):
    """Display observed metric leaders, including ties, without an overall winner."""
    labels = {}
    if not rows:
        return labels
    for metric in ("BLEU-4", "CIDEr"):
        maximum = max(row[metric] for row in rows)
        winners = [row["model"] for row in rows
                   if math.isclose(row[metric], maximum, rel_tol=1e-12, abs_tol=1e-12)]
        suffix = " (tie)" if len(winners) > 1 else ""
        for name in winners:
            labels.setdefault(name, []).append(f"Highest {metric}{suffix}")
    return {name: " / ".join(values) for name, values in labels.items()}


def top_three_labels(rows, basis):
    """Top three competition ranks for an explicitly chosen evaluation measure."""
    if basis not in (*METRICS, "unique_reports"):
        raise ValueError("Unknown ranking measure")
    labels = {}
    names = ("Best Model", "2nd Best Model", "3rd Best Model")
    for row in rows:
        score = row[basis]
        tied = lambda other: math.isclose(other[basis], score, rel_tol=1e-12, abs_tol=1e-12)
        rank = 1 + sum(other[basis] > score and not tied(other) for other in rows)
        if rank <= 3:
            suffix = " (tie)" if sum(tied(other) for other in rows) > 1 else ""
            labels[row["model"]] = names[rank - 1] + suffix
    return labels
