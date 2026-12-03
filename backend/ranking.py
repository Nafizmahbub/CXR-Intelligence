"""Rank report diversity on matching prediction exports; preserve ties."""
import json
import csv
from pathlib import Path
from evaluation.audit_predictions import inspect

LABELS = ('Best Model', '2nd Best', '3rd Best')


def load_ranking(models, path=None):
    path = path or Path(__file__).resolve().parents[1] / 'data' / 'model_ranking.json'
    try:
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        files = data['prediction_files']
        if data['status'] != 'verified' or data.get('basis') != 'report_diversity':
            return {}
        if not isinstance(files, dict) or len(files) < 3:
            return {}
        if any(name not in models or 'Original Baseline' in name for name in files):
            return {}
        results = {name: inspect(Path(path).parent / filename) for name, filename in files.items()}
        if len({r['reference_manifest_sha256'] for r in results.values()}) != 1:
            return {}
        if any(r['empty_fraction'] > 0 for r in results.values()):
            return {}
        counts = {name: result['unique_reports'] for name, result in results.items()}
        labels = {}
        for name, count in counts.items():
            rank = 1 + sum(other > count for other in counts.values())
            if rank <= 3:
                shared = ' (tie)' if list(counts.values()).count(count) > 1 else ''
                labels[name] = LABELS[rank-1] + shared
        return labels
    except (OSError, ValueError, KeyError, TypeError, csv.Error):
        return {}


def model_label(name, ranking):
    return f'{name} — {ranking[name]}' if name in ranking else name
