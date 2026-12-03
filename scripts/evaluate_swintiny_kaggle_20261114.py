# CELL 1
import sys, subprocess, importlib.metadata
PINS={'transformers':'4.57.1','peft':'0.17.1','accelerate':'1.10.1',
      'bitsandbytes':'0.48.1','huggingface-hub':'0.35.3','safetensors':'0.6.2','tokenizers':'0.22.2'}
MODULES={'huggingface-hub':'huggingface_hub'}
def version_of(name):
    try: return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError: return None
changes={p:version_of(p) for p,v in PINS.items() if version_of(p)!=v}
stale=[]
for p,v in PINS.items():
    module=sys.modules.get(MODULES.get(p,p))
    if module is not None and (p in changes or getattr(module,'__version__',v)!=v): stale.append(p)
if stale:
    raise RuntimeError('Restart the kernel once before Run All. Already imported incompatible packages: '+str(stale))
if changes:
    print('Installing HF packages before model imports...',flush=True)
    subprocess.check_call([sys.executable,'-m','pip','install','--disable-pip-version-check',
                           *[f'{p}=={v}' for p,v in PINS.items()]])
assert all(version_of(p)==v for p,v in PINS.items()), 'Package installation did not match requested versions.'
print('Package setup complete. Continuing in this notebook.',flush=True)


# CELL 2
from pathlib import Path
import ast, collections, gc, hashlib, json, math, random, time, shutil, html
from contextlib import contextmanager
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision.models import swin_t, Swin_T_Weights
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, set_peft_model_state_dict
from safetensors.torch import load_file
from IPython.display import display, HTML
from tqdm.auto import tqdm

# Optional: set these only if automatic discovery reports multiple candidates.
CHECKPOINT_DIR = None
DATA_ROOT = None
# To resume, paste the prior output folder printed by this notebook here.
RESUME_OUTPUT = None
EXPECTED_TEST_REPORTS = 765
PROBE_REPORTS = 16
assert torch.cuda.is_available(), 'Enable a Kaggle GPU first.'

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def write_json(path,value):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2),encoding='utf-8'); tmp.replace(path)

def save_csv(path,rows):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp')
    pd.DataFrame(rows).to_csv(tmp,index=False); tmp.replace(path)

def normalized(text): return ' '.join(str(text).casefold().split())

if CHECKPOINT_DIR is None:
    found=[]
    for p in Path('/kaggle/input').rglob('checkpoint_identity.json'):
        c=p.parent
        if (c/'visual_adapter.pt').is_file() and (c/'qwen_lora/adapter_model.safetensors').is_file() and (c/'config.json').is_file():
            candidate_config=json.loads((c/'config.json').read_text())
            if candidate_config.get('encoder')=='swin_t': found.append(c)
    assert len(found)==1, f'Attach Swin-Tiny test checkpoint ZIP as a Kaggle dataset; found {len(found)} bundles. Or set CHECKPOINT_DIR explicitly.'
    CHECKPOINT_DIR=found[0]
CHECKPOINT_DIR=Path(CHECKPOINT_DIR)
C=json.loads((CHECKPOINT_DIR/'config.json').read_text())
identity=json.loads((CHECKPOINT_DIR/'checkpoint_identity.json').read_text())
assert C['encoder']=='swin_t'
for name,expected in identity['sha256'].items():
    assert digest(CHECKPOINT_DIR/name)==expected, f'Checkpoint file mismatch: {name}'
SEED=int(C['seed']); QWEN_ID=C['qwen_id']; QWEN_REVISION=C['qwen_revision']
MAX_REPORT_TOKENS=int(C['max_report_tokens']); NUM_VISUAL_TOKENS=int(C['tokens'])
MAX_NEW_TOKENS=int(C['max_new_tokens']); PROMPT=C['prompt']; ENCODER_DIM=int(C['encoder_dim'])
MICROBATCH=1; EPOCH_PREVIEW_REPORTS=3
LANG_DEVICE=torch.device('cuda:0')
VISION_DEVICE=torch.device('cuda:1' if torch.cuda.device_count()>1 else 'cuda:0')
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark=False
if RESUME_OUTPUT:
    OUT=Path(RESUME_OUTPUT)
    assert OUT.is_dir() and (OUT/'evaluation_identity.json').is_file(), 'Resume folder is missing its evaluation identity.'
else:
    OUT=Path('/kaggle/working')/('swintiny_test_only_'+time.strftime('%Y%m%d_%H%M%S'))
    OUT.mkdir(parents=True,exist_ok=False)
VERSIONS={p:version_of(p) for p in ['torch','torchvision',*PINS]}
print('OUTPUT:',OUT,flush=True)
print('Checkpoint:',CHECKPOINT_DIR,'| no training or optimizer steps')
tokenizer=AutoTokenizer.from_pretrained(CHECKPOINT_DIR/'tokenizer',local_files_only=True)
if tokenizer.pad_token_id is None: tokenizer.pad_token=tokenizer.eos_token
tokenizer.padding_side='right'
prompt_ids=tokenizer(PROMPT,add_special_tokens=False).input_ids


# CELL 3
if DATA_ROOT is None:
    candidates = list(Path('/kaggle/input').glob('**/data/processed/model_ready/train.csv'))
    assert len(candidates) == 1, f'Set DATA_ROOT explicitly: found {len(candidates)} candidates.'
    DATA_ROOT = candidates[0].parents[3]
DATA_ROOT = Path(DATA_ROOT)
raw = {s: pd.read_csv(DATA_ROOT / 'data/processed/model_ready' / f'{s}.csv',
                     dtype={'report_id':str, 'image_id':str, 'split_group_id':str})
       for s in ['train','dev','test']}
image_index = collections.defaultdict(list)
for p in sorted((DATA_ROOT / 'images').rglob('*')):
    if p.suffix.lower() in {'.png','.jpg','.jpeg'}:
        image_index[p.name.lower()].append(p)

def resolve_final(value):
    assert pd.notna(value) and str(value).strip(), 'Missing final_image_path'
    portable = str(value).replace('\\', '/')
    if '/images/' in portable:
        exact = DATA_ROOT / 'images' / portable.split('/images/', 1)[1]
        if exact.is_file():
            return str(exact)
    matches = image_index[portable.split('/')[-1].lower()]
    assert len(matches) == 1, f'Missing/ambiguous final image: {value}: {matches}'
    return str(matches[0])

def label_status(value):
    if pd.isna(value): return 'unknown'
    try: labels = ast.literal_eval(str(value))
    except (ValueError, SyntaxError): return 'unknown'
    if not isinstance(labels, (list, tuple, set)) or not labels: return 'unknown'
    labels = {str(x).lower().strip() for x in labels}
    return 'normal' if labels <= {'normal', 'no finding', 'no findings'} else 'abnormal'

def view_rank(value):
    v = str(value).strip().lower()
    if v in {'pa','ap','frontal'}: return 0
    if v in {'lateral','lat','ll','rl'}: return 1
    return 2


label_conflicts=[]
def report_label_status(group):
    if 'target_labels_v1' not in group: return 'unknown'
    label_sets=[]
    for value in group.target_labels_v1:
        try: values=ast.literal_eval(str(value))
        except (ValueError,SyntaxError): return 'unknown'
        if not isinstance(values,(list,tuple,set)) or not values: return 'unknown'
        label_sets.append(frozenset(str(x).lower().strip() for x in values))
    if len(set(label_sets))!=1:
        label_conflicts.append(str(group.report_id.iloc[0]))
        return 'unknown'
    return 'normal' if label_sets[0]<={'normal','no finding','no findings'} else 'abnormal'

reports, audit_rows = {}, []
for split, frame in raw.items():
    assert {'report_id','final_image_path','clean_clinical_report'} <= set(frame.columns)
    assert frame.report_id.notna().all()
    assert frame.clean_clinical_report.notna().all(), f'{split}: missing reports'
    frame['text'] = frame.clean_clinical_report.astype(str).str.strip()
    assert frame.text.str.len().gt(0).all(), f'{split}: empty reports'
    frame['path'] = frame.final_image_path.map(resolve_final)
    frame['view_rank'] = frame.get('view_position', pd.Series('', index=frame.index)).map(view_rank)
    rows = []
    for rid, group in frame.groupby('report_id', sort=True):
        assert group.text.nunique() == 1, f'Conflicting report text: {rid}'
        original_group = group
        group = group.sort_values(['view_rank','path']).drop_duplicates('path')
        paths = group.path.tolist()
        status = report_label_status(original_group)
        rows.append(dict(report_id=rid, path1=paths[0], path2=paths[min(1,len(paths)-1)],
                         second=int(len(paths)>1), text=group.text.iloc[0], status=status))
        audit_rows.append(dict(split=split, report_id=rid, available_views=len(paths),
                               unused_views=max(0,len(paths)-2), unknown_views=int((group.view_rank==2).sum())))
    reports[split] = pd.DataFrame(rows)
    print(split, len(frame), 'images;', len(rows), 'reports;', reports[split].status.value_counts().to_dict())

splits = list(raw)
checked_ids = []
for col in ['report_id','split_group_id','patient_id','subject_id']:
    if all(col in f.columns for f in raw.values()):
        checked_ids.append(col)
        for i, a in enumerate(splits):
            for b in splits[i+1:]:
                overlap = set(raw[a][col].dropna().astype(str)) & set(raw[b][col].dropna().astype(str))
                assert not overlap, f'{col} leakage {a}/{b}: {list(overlap)[:5]}'
print('Audited ID columns:', checked_ids)
if not {'patient_id','subject_id'} & set(checked_ids):
    print('Patient-level independence is UNVERIFIED: only report/group IDs are available.')

def image_digest(path):
    with Image.open(path) as im:
        im = im.convert('RGB')
        return hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm.auto import tqdm

audit_paths = sorted(set().union(*(set(f.path) for f in raw.values())))
print(f'Checking {len(audit_paths)} unique images for cross-split duplicates (CPU / disk work)...', flush=True)
audit_start = time.perf_counter()
digests = {}
with ThreadPoolExecutor(max_workers=4) as pool:
    pending = {pool.submit(image_digest, p): p for p in audit_paths}
    for future in tqdm(as_completed(pending), total=len(pending), desc='Image duplicate audit', unit='image'):
        path = pending[future]
        try:
            digests[path] = future.result()
        except Exception as error:
            raise RuntimeError(f'Image audit failed while reading {path}') from error
print(f'Image hashing completed in {(time.perf_counter()-audit_start)/60:.1f} minutes.', flush=True)
for i, a in enumerate(splits):
    for b in splits[i+1:]:
        common = {digests[p] for p in raw[a].path} & {digests[p] for p in raw[b].path}
        assert not common, f'Identical decoded image leakage: {a}/{b}: {len(common)}'
pd.DataFrame(audit_rows).to_csv(OUT / 'view_audit.csv', index=False)

def subset(frame, n):
    # Balanced round-robin across available label groups; unknown remains a separate group.
    groups = [g.sample(frac=1, random_state=SEED).to_dict('records')
              for _,g in frame.groupby('status', sort=True)]
    selected = []
    while len(selected) < min(n,len(frame)):
        for g in groups:
            if g and len(selected) < n: selected.append(g.pop())
    return pd.DataFrame(selected).reset_index(drop=True)


train_df=reports['train']; dev_df=reports['dev']
assert len(train_df)>0 and len(dev_df)>0
def stable_manifest(frame):
    rows=frame[['report_id','path1','path2','second','text','status']].to_dict('records')
    for row in rows:
        for k in ['path1','path2']: row[k]=Path(row[k]).relative_to(DATA_ROOT).as_posix()
    return rows
manifest={s:stable_manifest(f) for s,f in reports.items()}
stable_digests={Path(p).relative_to(DATA_ROOT).as_posix():d for p,d in digests.items()}
manifest_hash=hashlib.sha256(json.dumps({'splits':manifest,'images':stable_digests},sort_keys=True).encode()).hexdigest()
for name,frame in reports.items(): frame.to_csv(OUT/f'{name}_manifest.csv',index=False)
(OUT/'label_conflicts.json').write_text(json.dumps(label_conflicts,indent=2))
print('Conflicting report label lists:',len(label_conflicts),'| marked unknown for previews')
preview_df=subset(dev_df,EPOCH_PREVIEW_REPORTS)
preview_df.to_csv(OUT/'epoch_preview_manifest.csv',index=False)
display(pd.DataFrame([dict(split=s,reports=len(f),**f.status.value_counts().to_dict()) for s,f in reports.items()]))
length_rows=[]
for split,frame in [('train',train_df),('dev',dev_df)]:
    lengths=[len(tokenizer(text,add_special_tokens=False).input_ids) for text in frame.text]
    length_rows.append(dict(split=split,reports=len(lengths),
        targets_truncated_at_159_tokens=sum(n>MAX_REPORT_TOKENS-1 for n in lengths),
        references_longer_than_generation_budget=sum(n>MAX_NEW_TOKENS for n in lengths)))
display(pd.DataFrame(length_rows))
(OUT/'token_length_audit.json').write_text(json.dumps(length_rows,indent=2))
assert manifest_hash==C['manifest_hash'], 'Dataset/image/split fingerprint differs from the training configuration. Stop; do not bypass.'
test_df=reports['test']
assert len(test_df)==EXPECTED_TEST_REPORTS
expected=pd.read_csv(CHECKPOINT_DIR/'test_manifest.csv',dtype={'report_id':str},keep_default_na=False)
assert {str(r.report_id):normalized(r.text) for r in expected.itertuples()}=={str(r.report_id):normalized(r.text) for r in test_df.itertuples()}, 'Test IDs/references differ.'
eval_identity=dict(checkpoint_sha256=identity['sha256'],manifest_hash=manifest_hash,
    max_new_tokens=MAX_NEW_TOKENS,prompt=PROMPT,generation='greedy; one beam; no sampling',
    view_policy='Original training policy: up to two views, frontal first, gated pooled prefix',
    versions=VERSIONS,probe_reports=PROBE_REPORTS,seed=SEED)
identity_path=OUT/'evaluation_identity.json'
if identity_path.exists():
    assert json.loads(identity_path.read_text())==eval_identity, 'Resume settings, environment or checkpoint differ.'
else: write_json(identity_path,eval_identity)
write_json(OUT/'environment.json',VERSIONS)


# CELL 4
weights=Swin_T_Weights.IMAGENET1K_V1
transform=weights.transforms()
assert str(weights)==C['weights'] and str(transform)==C['transform']
encoder=swin_t(weights=weights)
assert encoder.head.in_features==ENCODER_DIM
encoder.head=nn.Identity()
encoder.requires_grad_(False).eval().to(VISION_DEVICE)
class ImageDataset(Dataset):
    def __init__(self,paths): self.paths=paths
    def __len__(self): return len(self.paths)
    def __getitem__(self,index):
        with Image.open(self.paths[index]) as im: return transform(im.convert('RGB'))

@torch.no_grad()
def encode_paths(paths):
    chunks=[]
    batches=DataLoader(ImageDataset(paths),batch_size=32,shuffle=False,num_workers=0)
    for images in tqdm(batches,desc='Swin-Tiny feature extraction',unit='batch'):
        with torch.autocast('cuda',dtype=torch.float16): f=encoder(images.to(VISION_DEVICE))
        assert f.ndim==2 and f.shape[-1]==ENCODER_DIM and torch.isfinite(f).all()
        chunks.append(f.float().cpu())
    return torch.cat(chunks)
probe_df=subset(dev_df,PROBE_REPORTS)
selected_paths=sorted(set(test_df.path1)|set(test_df.path2)|set(probe_df.path1)|set(probe_df.path2))
features=encode_paths(selected_paths)
path_index={p:i for i,p in enumerate(selected_paths)}
del encoder
gc.collect(); torch.cuda.empty_cache()
print('Test and dev-probe features ready:',features.shape)


# CELL 5
def build_qwen():
    base = AutoModelForCausalLM.from_pretrained(QWEN_ID, revision=QWEN_REVISION, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16), device_map={'': 0}, torch_dtype=torch.float16, attn_implementation='sdpa')
    base.config.use_cache = False
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False})
    return get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias='none', task_type='CAUSAL_LM', target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']))

class VisualAdapter(nn.Module):

    def __init__(self, dim=ENCODER_DIM, hidden=2048, tokens=16):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.gate = nn.Sequential(nn.Linear(2 * dim + 1, dim), nn.GELU(), nn.Linear(dim, 1), nn.Sigmoid())
        self.project = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden, hidden))
        self.token_weights = nn.Linear(dim, tokens)
        self.offsets = nn.Parameter(torch.randn(1, tokens, hidden) * 0.02)
        self.output_norm = nn.LayerNorm(hidden)

    def forward(self, f1, f2, second):
        f1, f2 = (self.norm(f1), self.norm(f2))
        m = second.reshape(-1, 1).to(f1.dtype)
        gate = self.gate(torch.cat([f1, f2, m], dim=-1))
        fused = m * (gate * f1 + (1 - gate) * f2) + (1 - m) * f1
        tokens = self.project(fused)[:, None, :] + torch.sigmoid(self.token_weights(fused))[:, :, None] * self.offsets
        return self.output_norm(tokens)
# Match the original loading/casting pipeline; then freeze everything for inference.
qwen=build_qwen()
result=set_peft_model_state_dict(qwen,load_file(str(CHECKPOINT_DIR/'qwen_lora/adapter_model.safetensors'),device='cpu'))
assert not [k for k in result.missing_keys if 'lora_' in k], str(result)
assert not result.unexpected_keys, str(result)
qwen.gradient_checkpointing_disable()
qwen.requires_grad_(False).eval()
adapter=VisualAdapter(dim=ENCODER_DIM,hidden=qwen.config.hidden_size,tokens=NUM_VISUAL_TOKENS).to(LANG_DEVICE)
adapter.load_state_dict(torch.load(CHECKPOINT_DIR/'visual_adapter.pt',map_location='cpu',weights_only=True),strict=True)
adapter.requires_grad_(False).eval()
assert not any(p.requires_grad for p in qwen.parameters())
assert not any(p.requires_grad for p in adapter.parameters())
print('Saved Swin-Tiny visual adapter and trained Qwen LoRA loaded. Inference only.')
def collate(rows):
    sequences, labels = ([], [])
    for r in rows:
        target = tokenizer(r['text'], add_special_tokens=False, truncation=True, max_length=MAX_REPORT_TOKENS - 1).input_ids + [tokenizer.eos_token_id]
        sequences.append(prompt_ids + target)
        labels.append([-100] * len(prompt_ids) + target)
    length = max(map(len, sequences))
    ids = torch.tensor([s + [tokenizer.pad_token_id] * (length - len(s)) for s in sequences])
    mask = torch.tensor([[1] * len(s) + [0] * (length - len(s)) for s in sequences])
    lab = torch.tensor([s + [-100] * (length - len(s)) for s in labels])
    return dict(f1=features[[path_index[r['path1']] for r in rows]], f2=features[[path_index[r['path2']] for r in rows]], second=torch.tensor([r['second'] for r in rows], dtype=torch.float32), ids=ids, mask=mask, labels=lab)

def loader(frame, shuffle=False):
    return DataLoader(frame.to_dict('records'), batch_size=MICROBATCH, shuffle=shuffle, num_workers=0, collate_fn=collate)

def forward_loss(batch):
    b = {k: v.to(LANG_DEVICE) for k, v in batch.items()}
    visual = adapter(b['f1'], b['f2'], b['second'])
    text = qwen.get_input_embeddings()(b['ids'])
    emb = torch.cat([visual.to(text.dtype), text], dim=1)
    mask = torch.cat([torch.ones(visual.shape[:2], device=LANG_DEVICE, dtype=torch.long), b['mask']], dim=1)
    labels = torch.cat([torch.full(visual.shape[:2], -100, device=LANG_DEVICE, dtype=torch.long), b['labels']], dim=1)
    return qwen(inputs_embeds=emb, attention_mask=mask, labels=labels, use_cache=False).loss

@torch.no_grad()
def evaluate(frame, desc="Dev loss"):
    qwen.eval()
    adapter.eval()
    numerator, denominator = (0.0, 0)
    for b in tqdm(loader(frame),desc=desc,unit='report',leave=False):
        with torch.autocast('cuda', dtype=torch.float16):
            loss = forward_loss(b)
        count = int((b['labels'] != -100).sum())
        numerator += float(loss) * count
        denominator += count
    return numerator / denominator

@torch.no_grad()
def generate(row, condition='correct', donor=None):
    qwen.eval()
    adapter.eval()
    source = donor if condition == 'shuffled' else row
    f1 = features[path_index[source['path1']]][None].to(LANG_DEVICE)
    f2 = features[path_index[source['path2']]][None].to(LANG_DEVICE)
    second = torch.tensor([source['second']], device=LANG_DEVICE, dtype=torch.float32)
    if condition == 'zero':
        f1 = torch.zeros_like(f1)
        f2 = torch.zeros_like(f2)
    with torch.autocast('cuda', dtype=torch.float16):
        vis = adapter(f1, f2, second)
        ids = torch.tensor([prompt_ids], device=LANG_DEVICE)
        text = qwen.get_input_embeddings()(ids)
        emb = torch.cat([vis.to(text.dtype), text], dim=1)
        out = qwen.generate(inputs_embeds=emb, attention_mask=torch.ones(emb.shape[:2], device=LANG_DEVICE, dtype=torch.long), max_new_tokens=MAX_NEW_TOKENS, do_sample=False, num_beams=1, use_cache=True, pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0], skip_special_tokens=True).strip()

@contextmanager
def preserve_rng():
    python_state=random.getstate(); numpy_state=np.random.get_state()
    try:
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))): yield
    finally:
        random.setstate(python_state); np.random.set_state(numpy_state)

def show_report(row,prediction,heading,shuffled=None,zero=None):
    def escaped(value): return html.escape(str(value)).replace('\n','<br>')
    pieces=[f'<h4>{escaped(heading)} — report {escaped(row["report_id"])} ({escaped(row["status"])})</h4>']
    for title,text in [('Reference',row['text']),('Generated report',prediction),
                       ('Shuffled image',shuffled),('Zero features',zero)]:
        if text is not None: pieces.append(f'<b>{title}</b><p style="white-space:pre-wrap;overflow-wrap:anywhere">{escaped(text)}</p>')
    display(HTML('<div style="padding:12px;border:1px solid #bbb;margin:10px 0">'+''.join(pieces)+'</div>'))


# CELL 6
records=test_df.to_dict('records')
prediction_path=OUT/'test_predictions.csv'
predictions=[]
if prediction_path.exists():
    predictions=pd.read_csv(prediction_path,dtype=str,keep_default_na=False).to_dict('records')
    assert len(predictions)<=len(records)
    for previous,row in zip(predictions,records):
        assert previous['report_id']==str(row['report_id']) and previous['reference_report']==row['text'], 'Resume rows do not match test manifest.'
loss_path=OUT/'test_loss.json'
if loss_path.exists(): test_loss=json.loads(loss_path.read_text())['test_loss']
else:
    with preserve_rng(): test_loss=evaluate(test_df,desc='Test loss')
    assert math.isfinite(test_loss)
    write_json(loss_path,{'test_loss':test_loss})
with preserve_rng():
    try:
        for i in tqdm(range(len(predictions),len(records)),desc='TEST reports (no training)'):
            row=records[i]; prediction=generate(row)
            predictions.append(dict(report_id=str(row['report_id']),reference_report=row['text'],generated_report=prediction))
            if i<3: show_report(row,prediction,f'TEST {i+1}')
            if len(predictions)%25==0: save_csv(prediction_path,predictions)
    finally:
        if predictions: save_csv(prediction_path,predictions)
assert len(predictions)==EXPECTED_TEST_REPORTS
counts=collections.Counter(normalized(r['generated_report']) for r in predictions)
summary=dict(model='Swin-Tiny + Qwen2.5-3B',split='test',test_reports=len(predictions),
    unique_generated_reports=sum(bool(t) for t in counts),empty_generated_reports=counts.get('',0),
    dominant_report_fraction=max(counts.values())/len(predictions),
    test_loss=test_loss,perplexity=math.exp(test_loss) if test_loss<700 else None,
    manifest_hash=manifest_hash,checkpoint_identity=identity,
    predictions_sha256=digest(prediction_path),generation=eval_identity)
write_json(OUT/'test_summary.json',summary)
print('Full test generation complete:',len(predictions),'reports;',summary['unique_generated_reports'],'unique;',summary['empty_generated_reports'],'empty.')


# CELL 7
# Fixed DEV cohort, separate from test; replace all views with a non-self donor.
rows=probe_df.to_dict('records')
assert len(rows)==PROBE_REPORTS and len(rows)>1
probe_path=OUT/'dev_image_use_diagnostics.csv'
diagnostics=[]
if probe_path.exists():
    diagnostics=pd.read_csv(probe_path,dtype=str,keep_default_na=False).to_dict('records')
    assert len(diagnostics)<=len(rows)
    for i,item in enumerate(diagnostics):
        assert item['report_id']==str(rows[i]['report_id'])
        assert item['donor_report_id']==str(rows[(i+1)%len(rows)]['report_id'])
with preserve_rng():
    for i in tqdm(range(len(diagnostics),len(rows)),desc='DEV image sensitivity'):
        row=rows[i]; donor=rows[(i+1)%len(rows)]
        item=dict(report_id=str(row['report_id']),reference_report=row['text'],donor_report_id=str(donor['report_id']))
        item['correct']=generate(row)
        item['repeat']=generate(row)
        item['shuffled']=generate(row,'shuffled',donor)
        item['zero']=generate(row,'zero')
        diagnostics.append(item);save_csv(probe_path,diagnostics)
probe_summary=dict(split='dev',diagnostic_reports=len(diagnostics),
    unique_generated_reports=len({normalized(r['correct']) for r in diagnostics if normalized(r['correct'])}),
    unchanged_on_repeat_fraction=sum(normalized(r['correct'])==normalized(r['repeat']) for r in diagnostics)/len(diagnostics),
    same_after_shuffle_fraction=sum(normalized(r['correct'])==normalized(r['shuffled']) for r in diagnostics)/len(diagnostics),
    same_with_zero_fraction=sum(normalized(r['correct'])==normalized(r['zero']) for r in diagnostics)/len(diagnostics),
    empty_outputs=sum(not normalized(r[k]) for r in diagnostics for k in ['correct','repeat','shuffled','zero']),
    zero_condition='Zero encoder feature tensors, not black images',
    checkpoint_identity=identity,manifest_hash=manifest_hash,
    interpretation='Output diversity and image sensitivity; not a clinical-quality score.')
write_json(OUT/'dev_summary.json',probe_summary)
print(json.dumps(probe_summary,indent=2))
# Small result-only ZIP: no model weights or original images.
import zipfile
result_zip=OUT.with_suffix('.zip')
with zipfile.ZipFile(result_zip,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for name in ['test_predictions.csv','test_summary.json','test_loss.json','dev_image_use_diagnostics.csv','dev_summary.json','evaluation_identity.json','environment.json','test_manifest.csv','dev_manifest.csv','view_audit.csv']:
        z.write(OUT/name,arcname=name)
print('DONE. Download:',result_zip)
print('Copy/extract the results into E:/CXR-Intelligence/data/swintiny_qwen3b after backing up earlier dev files.')
