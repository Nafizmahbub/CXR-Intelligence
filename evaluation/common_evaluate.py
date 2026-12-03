"""Reproducible CPU-only scoring of existing CXR report exports. No model inference."""
import argparse, collections, csv, hashlib, importlib.metadata as metadata, itertools, json, math, platform, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import nltk
from nltk.corpus import wordnet
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from rouge_score.rouge_scorer import RougeScorer
from pycocoevalcap.cider.cider import Cider

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    'BioMedCLIP + DistilGPT2': 'biomedclip_distilgpt2/test_predictions (1).csv',
    'BioMedCLIP + Qwen-3B': 'biomedclip_qwen3b/test_predictions.csv',
    'ConvNeXtV2 + Qwen-3B': 'convnextv2_qwen3b/test_predictions.csv',
    'ConvNeXtV2 + MaxViT + Qwen-3B': 'model3_final_test_predictions.csv',
    'ResNet50 + Qwen-3B': 'resnet50_qwen3b/test_predictions.csv',
    'DenseNet121 + Qwen-3B': 'densenet121_qwen3b/test_predictions.csv',
    'Swin-Tiny + Qwen-3B': 'swintiny_qwen3b/test_predictions.csv',
    'BioViL-T + Qwen-3B': 'biovilt_qwen3b/test_predictions.csv',
}
MEAN_METRICS = ['METEOR', 'ROUGE-1-F1', 'ROUGE-2-F1', 'ROUGE-L-F1', 'CIDEr']
ALL_METRICS = ['BLEU-1', 'BLEU-2', 'BLEU-3', 'BLEU-4'] + MEAN_METRICS
PINS = {'nltk':'3.9.2','rouge-score':'0.1.2','pycocoevalcap':'1.2','numpy':'2.2.6'}
SOURCES = {
 'BLEU':'https://www.nltk.org/api/nltk.translate.bleu_score.html',
 'METEOR':'https://www.nltk.org/api/nltk.translate.meteor_score.html',
 'ROUGE':'https://github.com/google-research/google-research/tree/master/rouge',
 'CIDEr':'https://github.com/salaniz/pycocoevalcap/tree/master/pycocoevalcap/cider',
}

def normalize(value):
    return ' '.join(value.lower().split())

def sha256(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def read_rows(path):
    required={'report_id','reference_report','generated_report'}
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        if not required.issubset(reader.fieldnames or []) or len(reader.fieldnames)!=len(set(reader.fieldnames)):
            raise ValueError(f'{path}: invalid/missing column headers')
        rows=list(reader)
    if not rows: raise ValueError(f'{path}: empty input')
    by_id={}
    for r in rows:
        if None in r or any(not isinstance(r.get(k),str) for k in required): raise ValueError('Malformed row')
        rid=r['report_id'].strip()
        if not rid or rid in by_id: raise ValueError(f'Empty/duplicate report ID: {rid}')
        if not normalize(r['reference_report']): raise ValueError(f'Empty reference: {rid}')
        if r.get('error','').strip(): raise ValueError(f'Generation error at report {rid}')
        by_id[rid]={'report_id':rid,'reference_report':r['reference_report'],'generated_report':r['generated_report']}
    return by_id

def aligned_exports(files,expected_count):
    loaded={name:read_rows(path) for name,path in files.items()}
    first=next(iter(loaded.values()));ids=sorted(first)
    if len(ids)!=expected_count: raise ValueError(f'Expected {expected_count} reports, got {len(ids)}')
    refs=[normalize(first[i]['reference_report']) for i in ids]
    for name,rows in loaded.items():
        if set(rows)!=set(ids): raise ValueError(f'{name}: test IDs differ')
        if [normalize(rows[i]['reference_report']) for i in ids]!=refs: raise ValueError(f'{name}: reference text differs')
    return ids,refs,{name:[normalize(rows[i]['generated_report']) for i in ids] for name,rows in loaded.items()}

def bleu_scores(refs,preds):
    values=corpus_bleu([[r.split()] for r in refs],[p.split() for p in preds],
        weights=[(1.,),(0.5,0.5),(1/3,1/3,1/3),(0.25,)*4],smoothing_function=SmoothingFunction().method1)
    return {f'BLEU-{i+1}':float(v) for i,v in enumerate(values)}

def score_reports(refs,preds):
    rouge=RougeScorer(['rouge1','rouge2','rougeL'],use_stemmer=True)
    values={k:[] for k in MEAN_METRICS}
    for r,p in zip(refs,preds):
        values['METEOR'].append(meteor_score([r.split()],p.split()) if p else 0.)
        rs=rouge.score(r,p)
        for key,label in [('rouge1','ROUGE-1-F1'),('rouge2','ROUGE-2-F1'),('rougeL','ROUGE-L-F1')]:
            values[label].append(rs[key].fmeasure)
    score,per_case=Cider(n=4,sigma=6.0).compute_score({i:[r] for i,r in enumerate(refs)},{i:[p] for i,p in enumerate(preds)})
    values['CIDEr']=[float(v) for v in per_case]
    arrays={k:np.asarray(v,dtype=float) for k,v in values.items()}
    if not all(np.isfinite(v).all() for v in arrays.values()): raise ValueError('Nonfinite score')
    assert math.isclose(float(score),float(arrays['CIDEr'].mean()),abs_tol=1e-12)
    aggregate={**bleu_scores(refs,preds),**{k:float(v.mean()) for k,v in arrays.items()}}
    counts=collections.Counter(preds)
    aggregate.update(reports=len(preds),unique_reports=sum(bool(t) for t in counts),empty_reports=counts.get('',0),
        unique_ratio=sum(bool(t) for t in counts)/len(preds),duplicate_fraction=1-len(counts)/len(preds),
        dominant_report_fraction=max(counts.values())/len(preds))
    return aggregate,arrays

def write_csv(path,rows):
    if not rows: return
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def probe_audit(data):
    result=[]
    for slug in ['densenet121_qwen3b','swintiny_qwen3b','biovilt_qwen3b']:
        p=data/slug/'dev_image_use_diagnostics.csv'
        with p.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
        ids=[r['report_id'] for r in rows];donors=[r['donor_report_id'] for r in rows]
        assert len(set(ids))==len(ids) and set(ids)==set(donors) and len(set(donors))==len(ids)
        assert all(a!=b for a,b in zip(ids,donors))
        item={'model_folder':slug,'split':'dev','cases':len(rows),'unique_correct_reports':len({normalize(r['correct']) for r in rows})}
        for field in ['repeat','shuffled','zero']:
            item['unchanged_'+field]=sum(normalize(r['correct'])==normalize(r[field]) for r in rows)/len(rows)
        item['empty_outputs']=sum(not normalize(r[k]) for r in rows for k in ['correct','repeat','shuffled','zero'])
        result.append(item)
    return result

def run(args):
    versions={k:metadata.version(k) for k in PINS}
    if versions!=PINS: raise RuntimeError(f'Use pinned evaluation environment: {versions}')
    nltk.data.path.insert(0,str(ROOT/'evaluation/nltk_data'))
    wordnet.ensure_loaded()  # fail rather than silently disable synonym matching
    data=ROOT/'data';files={n:data/p for n,p in MODELS.items()}
    before={str(p.relative_to(ROOT)):sha256(p) for p in files.values()}
    ids,refs,predictions=aligned_exports(files,765)
    if any(not p for ps in predictions.values() for p in ps): raise ValueError('Empty prediction: investigate before ranking')
    out=Path(args.output).resolve()
    out.mkdir(parents=True,exist_ok=False)
    source_digest=sha256(__file__)
    protocol={'status':'scoring protocol fixed before this evaluator run; existing results already known',
      'normalization':'lowercase and collapse whitespace; full reference, no truncation',
      'BLEU':'NLTK corpus BLEU, cumulative uniform 1..4-gram weights, method1 smoothing; whitespace tokens',
      'METEOR':'NLTK per-report mean; whitespace tokens, default Porter stemming and English WordNet synonyms',
      'ROUGE':'rouge-score default alphanumeric tokenizer, Porter stemming; macro mean F1 for ROUGE-1/2/L',
      'CIDEr':'pycocoevalcap Cider(n=4,sigma=6), clipped TF-IDF cosine and length penalty; library scale, no x100; whitespace tokens, no PTB/Java tokenizer. Implementation includes CIDEr-D-style clipping/penalty.',
      'bootstrap':f'{args.bootstrap} paired report-level resamples; seed {args.seed}; percentile 95% CI for mean METEOR/ROUGE/CIDEr and pairwise differences. CIDEr IDF fixed to full 765-reference corpus. No BLEU CI calculated. No multiple-comparison correction; exploratory.',
      'ranking':'No composite overall rank or website badges assigned. Per-metric order only; no primary metric chosen after inspecting scores.',
      'sources':SOURCES,'versions':versions,'python':platform.python_version(),'evaluator_sha256':source_digest,
      'input_sha256':before,'reference_manifest_sha256':hashlib.sha256(json.dumps(list(zip(ids,refs)),ensure_ascii=False).encode()).hexdigest(),
      'created_utc':datetime.now(timezone.utc).isoformat()}
    protocol['wordnet_resources']={str(p.relative_to(ROOT)):sha256(p) for p in (ROOT/'evaluation/nltk_data/corpora').glob('*.zip')}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    summaries=[];arrays={};per_rows=[]
    for name,preds in predictions.items():
        print('Scoring:',name,flush=True)
        stats,values=score_reports(refs,preds);summaries.append({'model':name,**stats});arrays[name]=values
        for i,rid in enumerate(ids):per_rows.append({'model':name,'report_id':rid,**{k:float(v[i]) for k,v in values.items()}})
        print('  '+json.dumps({k:stats[k] for k in ['BLEU-4','METEOR','ROUGE-L-F1','CIDEr','unique_reports']}),flush=True)
    write_csv(out/'comparison.csv',summaries);write_csv(out/'per_report_scores.csv',per_rows)
    rng=np.random.default_rng(args.seed);indices=rng.integers(0,len(ids),size=(args.bootstrap,len(ids)))
    confidence=[];paired=[];boot={}
    for name,vals in arrays.items():
        boot[name]={}
        for metric,v in vals.items():
            samples=v[indices].mean(axis=1);boot[name][metric]=samples
            lo,hi=np.quantile(samples,[.025,.975]);confidence.append({'model':name,'metric':metric,'mean':float(v.mean()),'ci95_low':float(lo),'ci95_high':float(hi)})
    for a,b in itertools.combinations(arrays,2):
        for metric in MEAN_METRICS:
            lo,hi=np.quantile(boot[a][metric]-boot[b][metric],[.025,.975])
            paired.append({'model_A':a,'model_B':b,'metric':metric,'difference_A_minus_B':float(arrays[a][metric].mean()-arrays[b][metric].mean()),'ci95_low':float(lo),'ci95_high':float(hi),'excludes_zero':bool(lo>0 or hi<0)})
    write_csv(out/'confidence_intervals.csv',confidence);write_csv(out/'paired_differences.csv',paired)
    with (data/'densenet121_qwen3b/test_manifest.csv').open(encoding='utf-8-sig',newline='') as f:manifest=list(csv.DictReader(f))
    assert len(manifest)==len(ids) and len({r['report_id'] for r in manifest})==len(ids)
    assert {r['report_id']:normalize(r['text']) for r in manifest}==dict(zip(ids,refs))
    labels={r['report_id']:r['status'] for r in manifest};subgroups=[]
    for group in sorted(set(labels.values())):
        idx=[i for i,r in enumerate(ids) if labels[r]==group]
        for name,preds in predictions.items():
            subgroups.append({'model':name,'group':group,'reports':len(idx),**bleu_scores([refs[i] for i in idx],[preds[i] for i in idx]),**{m:float(v[idx].mean()) for m,v in arrays[name].items()}})
    write_csv(out/'subgroup_scores.csv',subgroups)
    probes=probe_audit(data);write_csv(out/'image_sensitivity.csv',probes)
    orders={m:sorted([{'model':r['model'],'score':r[m]} for r in summaries],key=lambda r:-r['score']) for m in ALL_METRICS}
    equal_groups=[];seen=set()
    for name in predictions:
        if name in seen:continue
        group=[other for other in predictions if predictions[other]==predictions[name]];seen.update(group)
        if len(group)>1:equal_groups.append(group)
    # Compatibility checks against previously exported metrics: descriptive deltas, never overwrite.
    historical=[]
    for name,rel in MODELS.items():
        folder=(data/rel).parent
        for filename in ['test_metrics.json','generation_metrics.json']:
            p=folder/filename
            if not p.exists():continue
            old=json.loads(p.read_text(encoding='utf-8-sig'));new=next(r for r in summaries if r['model']==name)
            for metric in ALL_METRICS:
                if metric in old:historical.append({'model':name,'metric':metric,'historical':old[metric],'recomputed':new[metric],'delta':new[metric]-old[metric]})
    write_csv(out/'historical_metric_deltas.csv',historical)
    assert before=={str(p.relative_to(ROOT)):sha256(p) for p in files.values()}, 'Source file changed during evaluation'
    result={'comparison':summaries,'per_metric_order':orders,'identical_prediction_groups':equal_groups,'image_sensitivity':probes,'protocol':protocol,'final_all_model_rank':None}
    (out/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    lines=['# Common evaluation of eight CXR report exports','',
      'All eight files contain the same 765 report IDs and normalized references. No inference or training was performed. Source files were not changed.',
      '', '| Model | BLEU-4 | METEOR | ROUGE-L F1 | CIDEr | Unique / 765 |', '|---|---:|---:|---:|---:|---:|']
    for r in sorted(summaries,key=lambda x:-x['CIDEr']):lines.append(f"| {r['model']} | {r['BLEU-4']:.4f} | {r['METEOR']:.4f} | {r['ROUGE-L-F1']:.4f} | {r['CIDEr']:.4f} | {r['unique_reports']} |")
    lines+=['','Table is displayed in CIDEr order for navigation; this is not an overall or clinical ranking. Exact values and other metrics are in comparison.csv.','',
      '## Interpretation limits','',
      '- These are reference-text similarity scores, not diagnostic accuracy or proof of clinical usefulness.',
      '- Historical generation settings differ. DistilGPT2 uses one selected image and manual greedy decoding. BioMedCLIP/Qwen and ConvNeXtV2/Qwen use up to two views and repetition penalty 1.05. Hybrid notebook supports up to five views and uses repetition penalty 1.05. New DenseNet/Swin/BioViL runs use up to two views and no repetition penalty. All inspected generation loops cap at 120 new tokens, but decoder tokenizers differ.',
      '- Common scoring standardizes evaluation of existing outputs; it does not isolate encoder effects or erase generation/preprocessing differences. Notebook settings for older exports are evidence, not cryptographic provenance.',
      '- Normal/abnormal/unknown subgroups use the supplied test_manifest status field, not new clinical adjudication. Subgroup CIDEr averages the full-corpus per-case scores with fixed IDF.',
      '- Paired bootstrap intervals cover mean METEOR/ROUGE/CIDEr. CIDEr reference IDF is held fixed. No BLEU interval, multiple-testing correction or patient-cluster interval is claimed.',
      '- Swin/BioViL/DenseNet probes cover 16 development cases only. Other model probes are not supplied. Report-group IDs do not prove patient independence.',
      '- Model loss/perplexity are not recomputed from text exports and are not used to rank different language-model tokenizers.',
      '- No overall Best/2nd/3rd labels were assigned and data/model_ranking.json was not changed. A thesis ranking needs an explicit scoring rule and disclosure of repetition and grounding failures.',
      '', '## Identical outputs across models','']
    for group in equal_groups:lines.append('- Same normalized prediction for every matched ID: '+', '.join(group))
    lines+=['','## Reproduce','', 'Run with the project .evalvenv Python: `evaluation/common_evaluate.py --output evaluation/common_results_<new_name>`. Use a fresh output folder. Packages are pinned in evaluation/requirements_common_eval.txt. English WordNet is stored in evaluation/nltk_data.','', '## Metric implementation references','']
    lines += [f'- [{name}]({url})' for name,url in SOURCES.items()]
    (out/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('COMPLETE:',out,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True)
    parser.add_argument('--bootstrap',type=int,default=1000)
    parser.add_argument('--seed',type=int,default=20261115)
    args=parser.parse_args()
    if args.bootstrap<100:parser.error('Use at least 100 bootstrap replicates')
    run(args)
