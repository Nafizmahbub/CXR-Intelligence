"""Compare prediction exports without loading models or inventing a ranking.

Usage: python evaluation/audit_predictions.py model_a.csv model_b.csv
Required columns: report_id, reference_report, generated_report.
Optional paired probes: shuffled_report, zero_report, donor_report_id.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


def normalize(text):
    return ' '.join(text.casefold().split())


def inspect(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        required = {'report_id', 'reference_report', 'generated_report'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f'{path}: missing columns: {sorted(required - set(reader.fieldnames or []))}')
        rows = list(reader)
    if not rows or any(any(not isinstance(r.get(k), str) for k in required) or None in r for r in rows):
        raise ValueError(f'{path}: empty export or malformed row')
    if any(not r['report_id'].strip() or not r['reference_report'].strip() for r in rows):
        raise ValueError(f'{path}: empty export, IDs or references')
    ids = [r['report_id'].strip() for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f'{path}: duplicate report IDs; evaluate once per report')
    predictions = [normalize(r['generated_report']) for r in rows]
    counts = Counter(predictions)
    references = sorted((r['report_id'].strip(), normalize(r['reference_report'])) for r in rows)
    result = dict(file=str(path), rows=len(rows), unique_reports=len(counts),
                  duplicate_fraction=1-len(counts)/len(rows),
                  dominant_report_fraction=max(counts.values())/len(rows),
                  empty_fraction=sum(not p for p in predictions)/len(rows),
                  top_report_counts=[n for _, n in counts.most_common(5)],
                  reference_manifest_sha256=hashlib.sha256(json.dumps(references, ensure_ascii=False).encode()).hexdigest(),
                  image_sensitivity='not supplied', ranking_eligible=False)
    probes = {}
    for field in ('shuffled_report', 'zero_report'):
        if field in rows[0]:
            if any(not (r.get(field) or '').strip() for r in rows):
                raise ValueError(f'{path}: missing probe outputs in {field}')
            if field == 'shuffled_report':
                donors = [r.get('donor_report_id', '').strip() for r in rows]
                if set(donors) != set(ids) or len(donors) != len(set(donors)) or any(a == b for a,b in zip(ids,donors)):
                    raise ValueError(f'{path}: shuffled probes must use a complete non-self donor permutation')
            probes[field] = sum(p == normalize(r[field]) for p,r in zip(predictions,rows))/len(rows)
    if probes:
        result['unchanged_fraction'] = probes
        result['image_sensitivity'] = 'paired outputs supplied; inference provenance still requires review'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', nargs='+', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    results = [inspect(path) for path in args.files]
    report = {'models': results,
              'same_report_ids_and_references': len({r['reference_manifest_sha256'] for r in results}) == 1 if len(results)>1 else None,
              'ranking_status': 'pending; this diagnostic does not establish held-out provenance, clinical accuracy or a Top-3'}
    rendered = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(rendered, encoding='utf-8')
    print(rendered)


if __name__ == '__main__':
    main()
