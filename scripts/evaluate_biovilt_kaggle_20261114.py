# CELL 1
import sys, subprocess, importlib.metadata
PINS={'transformers':'4.57.1','peft':'0.17.1','accelerate':'1.10.1',
      'bitsandbytes':'0.48.1','huggingface-hub':'0.35.3','safetensors':'0.6.2','tokenizers':'0.22.2','timm':'1.0.22'}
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
import torch.nn.functional as F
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
            if candidate_config.get('encoder')=='biovil_t': found.append(c)
    assert len(found)==1, f'Attach BioViL-T test checkpoint ZIP as a Kaggle dataset; found {len(found)} bundles. Or set CHECKPOINT_DIR explicitly.'
    CHECKPOINT_DIR=found[0]
CHECKPOINT_DIR=Path(CHECKPOINT_DIR)
C=json.loads((CHECKPOINT_DIR/'config.json').read_text())
identity=json.loads((CHECKPOINT_DIR/'checkpoint_identity.json').read_text())
assert C['encoder']=='biovil_t'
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
    OUT=Path('/kaggle/working')/('biovilt_test_only_'+time.strftime('%Y%m%d_%H%M%S'))
    OUT.mkdir(parents=True,exist_ok=False)
VERSIONS={p:version_of(p) for p in ['torch','torchvision',*PINS]}
print('OUTPUT:',OUT,flush=True)
print('Checkpoint:',CHECKPOINT_DIR,'| no training or optimizer steps')
tokenizer=AutoTokenizer.from_pretrained(CHECKPOINT_DIR/'tokenizer',local_files_only=True)
if tokenizer.pad_token_id is None: tokenizer.pad_token=tokenizer.eos_token
tokenizer.padding_side='right'
prompt_ids=tokenizer(PROMPT,add_special_tokens=False).input_ids

GRID_SIZE=int(C['grid_size']); PATCHES_PER_VIEW=GRID_SIZE**2; FEATURE_BATCH=8
assert NUM_VISUAL_TOKENS==2*PATCHES_PER_VIEW and C['adapter']=='spatial_patch_mlp_v1'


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
    view_policy='Original training policy: up to two views; independent spatial features; missing view masked; no temporal prior',
    versions=VERSIONS,probe_reports=PROBE_REPORTS,seed=SEED)
identity_path=OUT/'evaluation_identity.json'
if identity_path.exists():
    assert json.loads(identity_path.read_text())==eval_identity, 'Resume settings, environment or checkpoint differ.'
else: write_json(identity_path,eval_identity)
write_json(OUT/'environment.json',VERSIONS)


# CELL 4
# Bundled Microsoft MIT-licensed image code; no training runs in this setup block.
import sys
BUNDLED_IMAGE_CODE={'capstone_biovil_image/common/device.py': '#  -------------------------------------------------------------------------------------------\n#  Copyright (c) Microsoft Corporation. All rights reserved.\n#  Licensed under the MIT License (MIT). See LICENSE in the repo root for license information.\n#  -------------------------------------------------------------------------------------------\n\n\nimport torch\n\n\ndef get_module_device(module: torch.nn.Module) -> torch.device:\n    """\n    Returns the device of the module\n    """\n    device = next(module.parameters()).device  # type: ignore\n    assert isinstance(device, torch.device)\n\n    return device\n', 'capstone_biovil_image/image/data/transforms.py': '#  -------------------------------------------------------------------------------------------\n#  Copyright (c) Microsoft Corporation. All rights reserved.\n#  Licensed under the MIT License (MIT). See LICENSE in the repo root for license information.\n#  -------------------------------------------------------------------------------------------\n\nfrom typing import Callable, Sequence, Optional, Tuple\n\nimport torch\nfrom torchvision.transforms import Compose, Resize, ToTensor, CenterCrop\n\n\nclass ExpandChannels:\n    """\n    Transforms an image with one channel to an image with three channels by copying\n    pixel intensities of the image along the 1st dimension.\n    """\n\n    def __call__(self, data: torch.Tensor) -> torch.Tensor:\n        """\n        :param data: Tensor of shape [1, H, W].\n        :return: Tensor with channel copied three times, shape [3, H, W].\n        """\n        if data.shape[0] != 1:\n            raise ValueError(f"Expected input of shape [1, H, W], found {data.shape}")\n        return torch.repeat_interleave(data, 3, dim=0)\n\n\ndef create_chest_xray_transform_for_inference(resize: int, center_crop_size: int) -> Compose:\n    """\n    Defines the image transformation pipeline for Chest-Xray datasets.\n\n    :param resize: The size to resize the image to. Linear resampling is used.\n                   Resizing is applied on the axis with smaller shape.\n    :param center_crop_size: The size to center crop the image to. Square crop is applied.\n    """\n\n    transforms = [Resize(resize), CenterCrop(center_crop_size), ToTensor(), ExpandChannels()]\n    return Compose(transforms)\n\n\ndef infer_resize_params(val_img_transforms: Sequence[Callable]) -> Tuple[Optional[int], Optional[int]]:\n    """\n    Given the validation transforms pipeline, extract the sizes to which the image was resized and cropped, if any.\n    """\n    resize_size_from_transforms = None\n    crop_size_from_transforms = None\n    supported_types = Resize, CenterCrop, ToTensor, ExpandChannels\n    for transform in val_img_transforms:\n        trsf_type = type(transform)\n        if trsf_type not in supported_types:\n            raise ValueError(f"Unsupported transform type {trsf_type}. Supported types are {supported_types}")\n        if isinstance(transform, Resize):\n            if resize_size_from_transforms is None and crop_size_from_transforms is None:\n                assert transform.max_size is None\n                assert isinstance(transform.size, int), f"Expected int, got {transform.size}"\n                resize_size_from_transforms = transform.size\n            else:\n                raise ValueError("Expected Resize to be the first transform if present in val_img_transforms")\n        elif isinstance(transform, CenterCrop):\n            if crop_size_from_transforms is None:\n                two_dims = len(transform.size) == 2\n                same_sizes = transform.size[0] == transform.size[1]\n                is_square = two_dims and same_sizes\n                assert is_square, "Only square center crop supported"\n                crop_size_from_transforms = transform.size[0]\n            else:\n                raise ValueError(\n                    f"Crop size has already been set to {crop_size_from_transforms} in a previous transform"\n                )\n\n    return resize_size_from_transforms, crop_size_from_transforms\n', 'capstone_biovil_image/image/model/__init__.py': '#  -------------------------------------------------------------------------------------------\n#  Copyright (c) Microsoft Corporation. All rights reserved.\n#  Licensed under the MIT License (MIT). See LICENSE in the repo root for license information.\n#  -------------------------------------------------------------------------------------------\n\nfrom .types import ImageEncoderType\nfrom .model import BaseImageModel\nfrom .model import ImageModel\n\n__all__ = [\n    "BaseImageModel",\n    "ImageEncoderType",\n    "ImageModel",\n]\n', 'capstone_biovil_image/image/model/encoder.py': '#  -------------------------------------------------------------------------------------------\n#  Copyright (c) Microsoft Corporation. All rights reserved.\n#  Licensed under the MIT License (MIT). See LICENSE in the repo root for license information.\n#  -------------------------------------------------------------------------------------------\n\nfrom __future__ import annotations\n\nfrom contextlib import contextmanager\nfrom typing import Any, Generator, Optional, Sequence, Tuple, Union\n\nimport torch\nimport torch.nn as nn\nfrom capstone_biovil_image.common.device import get_module_device\nfrom timm.layers import trunc_normal_\n\nfrom .resnet import resnet18, resnet50\nfrom .transformer import VisionTransformerPooler\nfrom .types import ImageEncoderType\n\nDEFAULT_DILATION_VALUES_FOR_RESNET = (False, False, True)\nImageEncoderOutputType = Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]\n\n\nclass ImageEncoder(nn.Module):\n    """Image encoder trunk module for the ``ImageModel`` class.\n\n    :param img_encoder_type : Type of image encoder model to use, either ``"resnet18_multi_image"`` or\n                              ``"resnet50_multi_image"``.\n    """\n\n    def __init__(self, img_encoder_type: str):\n        super().__init__()\n        self.img_encoder_type = img_encoder_type\n        self.encoder = self._create_encoder()\n\n    def _create_encoder(self, **kwargs: Any) -> nn.Module:\n        if self.img_encoder_type in [ImageEncoderType.RESNET18, ImageEncoderType.RESNET18_MULTI_IMAGE]:\n            encoder_class = resnet18\n        elif self.img_encoder_type in [ImageEncoderType.RESNET50, ImageEncoderType.RESNET50_MULTI_IMAGE]:\n            encoder_class = resnet50\n        else:\n            supported = ImageEncoderType.get_members(multi_image_encoders_only=False)\n            raise NotImplementedError(f"Image encoder type \\"{self.img_encoder_type}\\" must be in {supported}")\n\n        encoder = encoder_class(pretrained=False, **kwargs)\n\n        return encoder\n\n    def forward(self, current_image: torch.Tensor, return_patch_embeddings: bool = False) -> ImageEncoderOutputType:\n        """Get image global and patch embeddings"""\n\n        patch_emb = self.encoder(current_image)\n        avg_pooled_emb = torch.flatten(torch.nn.functional.adaptive_avg_pool2d(patch_emb, (1, 1)), 1)\n        if return_patch_embeddings:\n            return patch_emb, avg_pooled_emb\n\n        return avg_pooled_emb\n\n    def reload_encoder_with_dilation(self, replace_stride_with_dilation: Optional[Sequence[bool]] = None) -> None:\n        """Workaround for enabling dilated convolutions after model initialization.\n\n        :param replace_stride_with_dilation: Replace the 2x2 standard convolution stride with a dilated convolution\n                                             in each layer in the last three blocks of ResNet architecture.\n        """\n        if self.img_encoder_type == ImageEncoderType.RESNET18:\n            # resnet18 uses BasicBlock implementation, which does not support dilated convolutions.\n            raise NotImplementedError("resnet18 does not support dilated convolutions")\n\n        if replace_stride_with_dilation is None:\n            replace_stride_with_dilation = DEFAULT_DILATION_VALUES_FOR_RESNET\n\n        device = next(self.encoder.parameters()).device\n        new_encoder = self._create_encoder(replace_stride_with_dilation=replace_stride_with_dilation).to(device)\n\n        if self.encoder.training:\n            new_encoder.train()\n        else:\n            new_encoder.eval()\n\n        new_encoder.load_state_dict(self.encoder.state_dict())\n        self.encoder = new_encoder\n\n\nclass MultiImageEncoder(ImageEncoder):\n    """Multi-image encoder trunk module for the ``ImageModel`` class.\n    It can be used to encode multiple images into combined latent representation.\n    Currently it only supports two input images but can be extended to support more in future.\n\n    :param img_encoder_type: Type of image encoder model to use: either ``"resnet18"`` or ``"resnet50"``.\n    """\n\n    def __init__(self, img_encoder_type: str):\n        super().__init__(img_encoder_type)\n\n        output_dim = 256  # The aggregate feature dim of the encoder is `2 * output_dim` i.e. [f_static, f_diff]\n        grid_shape = (14, 14)  # Spatial dimensions of patch grid.\n\n        backbone_output_feature_dim = get_encoder_output_dim(self.encoder, device=get_module_device(self))\n\n        self.backbone_to_vit = nn.Conv2d(\n            in_channels=backbone_output_feature_dim,\n            out_channels=output_dim,\n            kernel_size=1,\n            stride=1,\n            padding=0,\n            bias=False,\n        )\n        self.vit_pooler = VisionTransformerPooler(input_dim=output_dim, grid_shape=grid_shape)\n\n        # Missing image embedding\n        self.missing_previous_emb = nn.Parameter(torch.zeros(1, output_dim, 1, 1))\n        trunc_normal_(self.missing_previous_emb, std=0.02)\n\n    def forward(  # type: ignore[override]\n        self,\n        current_image: torch.Tensor,\n        previous_image: Optional[torch.Tensor] = None,\n        return_patch_embeddings: bool = False,\n    ) -> ImageEncoderOutputType:\n        batch_size = current_image.shape[0]\n\n        if previous_image is not None:\n            assert current_image.shape == previous_image.shape\n            x = torch.cat([current_image, previous_image], dim=0)\n            x = super().forward(x, return_patch_embeddings=True)[0]\n            x = self.backbone_to_vit(x)\n            patch_x, patch_x_previous = x[:batch_size], x[batch_size:]\n            diff_x = self.vit_pooler(current_image=patch_x, previous_image=patch_x_previous)\n        else:\n            x = super().forward(current_image, return_patch_embeddings=True)[0]\n            patch_x = self.backbone_to_vit(x)\n            B, _, W, H = patch_x.shape\n            diff_x = self.missing_previous_emb.repeat(B, 1, W, H)\n\n        patch_fused = torch.cat([patch_x, diff_x], dim=1)\n        avg_pooled_emb = torch.flatten(torch.nn.functional.adaptive_avg_pool2d(patch_fused, (1, 1)), 1)\n\n        if return_patch_embeddings:\n            return patch_fused, avg_pooled_emb\n\n        return avg_pooled_emb\n\n    def reload_encoder_with_dilation(self, replace_stride_with_dilation: Optional[Sequence[bool]] = None) -> None:\n        raise NotImplementedError\n\n\n@torch.no_grad()\ndef get_encoder_output_dim(module: torch.nn.Module, device: torch.device) -> int:\n    """Calculate the output dimension of an encoder by making a single forward pass.\n\n    :param module: Encoder module.\n    :param device: Compute device to use.\n    """\n    # Target device\n    assert isinstance(device, torch.device)\n\n    x = torch.rand((1, 3, 448, 448)).to(device)\n\n    # Extract the number of output feature dimensions\n    with restore_training_mode(module):\n        module.eval()\n        representations = module(x)\n    return representations.shape[1]\n\n\n@contextmanager\ndef restore_training_mode(module: nn.Module) -> Generator[None, None, None]:\n    """Restore the training mode of a module after some operation.\n\n    :param module: PyTorch module.\n    """\n    training_mode = module.training\n    yield\n    module.train(mode=training_mode)\n\n\ndef get_encoder_from_type(img_encoder_type: str) -> ImageEncoder:\n    """Returns the encoder class for the given encoder type.\n\n    :param img_encoder_type: Encoder type. {RESNET18, RESNET50, RESNET18_MULTI_IMAGE, RESNET50_MULTI_IMAGE}\n    """\n    if img_encoder_type in ImageEncoderType.get_members(multi_image_encoders_only=True):\n        return MultiImageEncoder(img_encoder_type=img_encoder_type)\n    else:\n        return ImageEncoder(img_encoder_type=img_encoder_type)\n', 'capstone_biovil_image/image/model/model.py': '#  -------------------------------------------------------------------------------------------\n#  Copyright (c) Microsoft Corporation. All rights reserved.\n#  Licensed under the MIT License (MIT). See LICENSE in the repo root for license information.\n#  -------------------------------------------------------------------------------------------\n\nfrom __future__ import annotations\n\nfrom abc import ABC, abstractmethod\nfrom pathlib import Path\nfrom typing import Any, Optional, Union\n\nimport torch\nimport torch.nn as nn\nimport torch.nn.functional as F\nfrom capstone_biovil_image.common.device import get_module_device\n\nfrom .encoder import get_encoder_from_type, get_encoder_output_dim, MultiImageEncoder\nfrom .modules import MLP, MultiTaskModel\nfrom .types import ImageModelOutput\n\n\nclass BaseImageModel(nn.Module, ABC):\n    """Abstract class for image models."""\n\n    @abstractmethod\n    def forward(self, *args: Any, **kwargs: Any) -> ImageModelOutput:\n        raise NotImplementedError\n\n    @abstractmethod\n    def get_patchwise_projected_embeddings(self, input_img: torch.Tensor, normalize: bool) -> torch.Tensor:\n        raise NotImplementedError\n\n\nclass ImageModel(BaseImageModel):\n    """Image encoder module"""\n\n    def __init__(\n        self,\n        img_encoder_type: str,\n        joint_feature_size: int,\n        freeze_encoder: bool = False,\n        pretrained_model_path: Optional[Union[str, Path]] = None,\n        **downstream_classifier_kwargs: Any,\n    ):\n        super().__init__()\n\n        # Initiate encoder, projector, and classifier\n        self.encoder = get_encoder_from_type(img_encoder_type)\n        self.feature_size = get_encoder_output_dim(self.encoder, device=get_module_device(self.encoder))\n        self.projector = MLP(\n            input_dim=self.feature_size,\n            output_dim=joint_feature_size,\n            hidden_dim=joint_feature_size,\n            use_1x1_convs=True,\n        )\n        self.downstream_classifier_kwargs = downstream_classifier_kwargs\n        self.classifier = self.create_downstream_classifier() if downstream_classifier_kwargs else None\n\n        # Initialise the mode of modules\n        self.freeze_encoder = freeze_encoder\n        self.train()\n\n        if pretrained_model_path is not None:\n            if not isinstance(pretrained_model_path, (str, Path)):\n                raise TypeError(f"Expected a string or Path, got {type(pretrained_model_path)}")\n            state_dict = torch.load(pretrained_model_path, map_location="cpu", weights_only=True)\n            self.load_state_dict(state_dict)\n\n    def train(self, mode: bool = True) -> Any:\n        """Switch the model between training and evaluation modes."""\n        super().train(mode=mode)\n        if self.freeze_encoder:\n            self.encoder.train(mode=False)\n            self.projector.train(mode=False)\n        return self\n\n    def forward(self, x: torch.Tensor) -> ImageModelOutput:  # type: ignore[override]\n        with torch.set_grad_enabled(not self.freeze_encoder):\n            patch_x, pooled_x = self.encoder(x, return_patch_embeddings=True)\n        return self.forward_post_encoder(patch_x, pooled_x)\n\n    def forward_post_encoder(self, patch_x: torch.Tensor, pooled_x: torch.Tensor) -> ImageModelOutput:\n        with torch.set_grad_enabled(not self.freeze_encoder):\n            projected_patch_embeddings = self.projector(patch_x)\n            projected_global_embedding = torch.mean(projected_patch_embeddings, dim=(2, 3))\n\n        logits = self.classifier(pooled_x) if self.classifier else None\n        return ImageModelOutput(\n            img_embedding=pooled_x,\n            patch_embeddings=patch_x,\n            class_logits=logits,\n            projected_patch_embeddings=projected_patch_embeddings,\n            projected_global_embedding=projected_global_embedding,\n        )\n\n    def create_downstream_classifier(self, **kwargs: Any) -> MultiTaskModel:\n        """Create the classification module for the downstream task."""\n        downstream_classifier_kwargs = kwargs if kwargs else self.downstream_classifier_kwargs\n        return MultiTaskModel(self.feature_size, **downstream_classifier_kwargs)\n\n    @torch.no_grad()\n    def get_patchwise_projected_embeddings(self, input_img: torch.Tensor, normalize: bool) -> torch.Tensor:\n        """Get patch-wise projected embeddings from the CNN model.\n\n        :param input_img: input tensor image [B, C, H, W].\n        :param normalize: If ``True``, the embeddings are L2-normalized.\n        :returns projected_embeddings: tensor of embeddings in shape [batch, n_patches_h, n_patches_w, feature_size].\n        """\n        assert not self.training, "This function is only implemented for evaluation mode"\n        outputs = self.forward(input_img)\n        projected_embeddings = outputs.projected_patch_embeddings.detach()  # type: ignore\n        if normalize:\n            projected_embeddings = F.normalize(projected_embeddings, dim=1)\n        projected_embeddings = projected_embeddings.permute([0, 2, 3, 1])  # B D H W -> B H W D (D: Features)\n        return projected_embeddings\n\n\nclass MultiImageModel(ImageModel):\n    def __init__(self, **kwargs: Any) -> None:\n        super().__init__(**kwargs)\n        assert isinstance(self.encoder, MultiImageEncoder), "MultiImageModel only supports MultiImageEncoder"\n\n    def forward(  # type: ignore[override]\n        self, current_image: torch.Tensor, previous_image: Optional[torch.Tensor] = None\n    ) -> ImageModelOutput:\n        with torch.set_grad_enabled(not self.freeze_encoder):\n            patch_x, pooled_x = self.encoder(\n                current_image=current_image, previous_image=previous_image, return_patch_embeddings=True\n            )\n        return self.forward_post_encoder(patch_x, pooled_x)\n', 'capstone_biovil_image/image/model/modules.py': '#  -------------------------------------------------------------------------------------------\n#  Copyright (c) Microsoft Corporation. All rights reserved.\n#  Licensed under the MIT License (MIT). See LICENSE in the repo root for license information.\n#  -------------------------------------------------------------------------------------------\n\nfrom typing import Callable, Optional\n\nimport torch\nimport torch.nn as nn\n\n\nclass MLP(nn.Module):\n    """\n    Fully connected layers to map between image embeddings and projection space where pairs of images are compared.\n\n    :param input_dim: Input embedding feature size\n    :param hidden_dim: Hidden layer size in MLP\n    :param output_dim: Output projection size\n    :param use_1x1_convs: Use 1x1 conv kernels instead of 2D linear transformations for speed and memory efficiency.\n    """\n\n    def __init__(\n        self, input_dim: int, output_dim: int, hidden_dim: Optional[int] = None, use_1x1_convs: bool = False\n    ) -> None:\n        super().__init__()\n\n        if use_1x1_convs:\n            linear_proj_1_args = {\'in_channels\': input_dim, \'out_channels\': hidden_dim, \'kernel_size\': 1, \'bias\': False}\n            linear_proj_2_args = {\'in_channels\': hidden_dim, \'out_channels\': output_dim, \'kernel_size\': 1, \'bias\': True}\n            normalisation_layer: Callable = nn.BatchNorm2d\n            projection_layer: Callable = nn.Conv2d\n        else:\n            linear_proj_1_args = {\'in_features\': input_dim, \'out_features\': hidden_dim, \'bias\': False}\n            linear_proj_2_args = {\'in_features\': hidden_dim, \'out_features\': output_dim, \'bias\': True}\n            normalisation_layer = nn.BatchNorm1d\n            projection_layer = nn.Linear\n\n        self.output_dim = output_dim\n        self.input_dim = input_dim\n        if hidden_dim is not None:\n            self.model = nn.Sequential(\n                projection_layer(**linear_proj_1_args),\n                normalisation_layer(hidden_dim),\n                nn.ReLU(inplace=True),\n                projection_layer(**linear_proj_2_args),\n            )\n        else:\n            self.model = nn.Linear(input_dim, output_dim)  # type: ignore\n\n    def forward(self, x: torch.Tensor) -> torch.Tensor:\n        """forward pass of the multi-layer perceptron"""\n        x = self.model(x)\n        return x\n\n\nclass MultiTaskModel(nn.Module):\n    """Torch module for multi-task classification heads. We create a separate classification head\n    for each task and perform a forward pass on each head independently in forward(). Classification\n    heads are instances of `MLP`.\n\n    :param input_dim: Number of dimensions of the input feature map.\n    :param classifier_hidden_dim: Number of dimensions of hidden features in the MLP.\n    :param num_classes: Number of output classes per task.\n    :param num_tasks: Number of classification tasks or heads required.\n    """\n\n    def __init__(self, input_dim: int, classifier_hidden_dim: Optional[int], num_classes: int, num_tasks: int):\n        super().__init__()\n\n        self.num_classes = num_classes\n        self.num_tasks = num_tasks\n\n        for task in range(num_tasks):\n            # TODO check if softmax not needed here.\n            setattr(self, "fc_" + str(task), MLP(input_dim, output_dim=num_classes, hidden_dim=classifier_hidden_dim))\n\n    def forward(self, x: torch.Tensor) -> torch.Tensor:\n        """Returns [batch_size, num_tasks, num_classes] tensor of logits."""\n        batch_size = x.shape[0]\n        out = torch.zeros((batch_size, self.num_classes, self.num_tasks), dtype=x.dtype, device=x.device)\n        for task in range(self.num_tasks):\n            classifier = getattr(self, "fc_" + str(task))\n            out[:, :, task] = classifier(x)\n        return out\n', 'capstone_biovil_image/image/model/resnet.py': '#  -------------------------------------------------------------------------------------------\n#  Copyright (c) Microsoft Corporation. All rights reserved.\n#  Licensed under the MIT License (MIT). See LICENSE in the repo root for license information.\n#  -------------------------------------------------------------------------------------------\n\nfrom typing import Any, List, Tuple, Type, Union\n\nimport torch\nfrom torch.hub import load_state_dict_from_url\nfrom torchvision.models.resnet import ResNet, BasicBlock, Bottleneck\nfrom torchvision.models.resnet import ResNet18_Weights\nfrom torchvision.models.resnet import ResNet50_Weights\n\nTypeSkipConnections = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]\n\n\nclass ResNetHIML(ResNet):\n    """Wrapper class of the original torchvision ResNet model.\n\n    The forward function is updated to return the penultimate layer\n    activations, which are required to obtain image patch embeddings.\n    """\n\n    def __init__(self, **kwargs: Any) -> None:\n        super().__init__(**kwargs)\n\n    def forward(\n        self, x: torch.Tensor, return_intermediate_layers: bool = False\n    ) -> Union[torch.Tensor, TypeSkipConnections]:\n        """ResNetHIML forward pass. Optionally returns intermediate layers using the\n        ``return_intermediate_layers`` argument.\n\n        :param return_intermediate_layers: If ``True``, return layers x0-x4 as a tuple,\n            otherwise return x4 only.\n        """\n\n        x0 = self.conv1(x)\n        x0 = self.bn1(x0)\n        x0 = self.relu(x0)\n        x0 = self.maxpool(x0)\n\n        x1 = self.layer1(x0)\n        x2 = self.layer2(x1)\n        x3 = self.layer3(x2)\n        x4 = self.layer4(x3)\n\n        if return_intermediate_layers:\n            return x0, x1, x2, x3, x4\n        else:\n            return x4\n\n\ndef _resnet(\n    url: str,\n    block: Type[Union[BasicBlock, Bottleneck]],\n    layers: List[int],\n    pretrained: bool,\n    progress: bool,\n    **kwargs: Any\n) -> ResNetHIML:\n    """Instantiate a custom :class:`ResNet` model.\n\n    Adapted from :mod:`torchvision.models.resnet`.\n    """\n    model = ResNetHIML(block=block, layers=layers, **kwargs)\n    if pretrained:\n        state_dict = load_state_dict_from_url(url, progress=progress)\n        model.load_state_dict(state_dict)\n    return model\n\n\ndef resnet18(pretrained: bool = False, progress: bool = True, **kwargs: Any) -> ResNetHIML:\n    r"""ResNet-18 model from\n    `"Deep Residual Learning for Image Recognition" <https://arxiv.org/pdf/1512.03385.pdf>`_.\n\n    :param pretrained: If ``True``, returns a model pre-trained on ImageNet.\n    :param progress: If ``True``, displays a progress bar of the download to ``stderr``.\n    """\n    url = ResNet18_Weights.IMAGENET1K_V1.url\n    return _resnet(url, BasicBlock, [2, 2, 2, 2], pretrained, progress, **kwargs)\n\n\ndef resnet50(pretrained: bool = False, progress: bool = True, **kwargs: Any) -> ResNetHIML:\n    r"""ResNet-50 model from\n    `"Deep Residual Learning for Image Recognition" <https://arxiv.org/pdf/1512.03385.pdf>`_.\n\n    :param pretrained: If ``True``, returns a model pre-trained on ImageNet\n    :param progress: If ``True``, displays a progress bar of the download to ``stderr``.\n    """\n    url = ResNet50_Weights.IMAGENET1K_V1.url\n    return _resnet(url, Bottleneck, [3, 4, 6, 3], pretrained, progress, **kwargs)\n', 'capstone_biovil_image/image/model/transformer.py': '#  -------------------------------------------------------------------------------------------\n#  Copyright (c) Microsoft Corporation. All rights reserved.\n#  Licensed under the MIT License (MIT). See LICENSE in the repo root for license information.\n#  -------------------------------------------------------------------------------------------\n\nimport math\nfrom dataclasses import dataclass\nfrom functools import partial\nfrom typing import Any, Callable, Optional, Set, Tuple\n\nimport torch\nimport torch.nn as nn\nfrom timm.layers import DropPath, Mlp, trunc_normal_\n\n\n@dataclass\nclass MultiHeadAttentionOutput:\n    mha_output: torch.Tensor\n    attention: Optional[torch.Tensor] = None\n\n\nclass VisionTransformerPooler(nn.Module):\n    """\n    :param input_dim: Input feature dimension (i.e., channels in old CNN terminology)\n    :param grid_shape: Shape of the grid of patches per image\n    :param num_heads: Number of self-attention heads within the MHA block\n    :param num_blocks: Number of blocks per attention layer\n    :param norm_layer: Normalisation layer\n\n    `self.type_embed`: Is used to characterise prior and current scans, and\n                       create permutation variance across modalities/series.\n    """\n\n    def __init__(\n        self,\n        input_dim: int,\n        grid_shape: Tuple[int, int],\n        num_heads: int = 8,\n        num_blocks: int = 3,\n        norm_layer: Any = partial(nn.LayerNorm, eps=1e-6),\n    ):\n        super().__init__()\n\n        block_kwargs = dict(\n            dim=input_dim,\n            num_heads=num_heads,\n            mlp_ratio=1.0,\n            drop=0.10,\n            attn_drop=0.10,\n            drop_path=0.25,\n            act_layer=nn.GELU,\n            norm_layer=norm_layer,\n        )\n        self.blocks = nn.ModuleList([Block(**block_kwargs) for _ in range(num_blocks)])\n        self.norm_post = norm_layer(input_dim)\n        self.grid_shape = grid_shape\n        self.num_patches = grid_shape[0] * grid_shape[1]\n        self.num_blocks = num_blocks\n\n        # Temporal positional embeddings\n        num_series: int = 2\n        self.type_embed = nn.Parameter(torch.zeros(num_series, 1, input_dim))\n        trunc_normal_(self.type_embed, std=0.02)\n\n        # Positional embeddings 1 x L x C (L: Sequence length, C: Feature dimension)\n        self.pos_drop = nn.Dropout(p=0.10)\n        pos_embed_class = SinePositionEmbedding(embedding_dim=input_dim // 2, normalize=True)\n        pos_embed = pos_embed_class(mask=torch.ones([1, grid_shape[0], grid_shape[1]]))  # 1 x L x C\n        self.register_buffer("pos_embed", pos_embed, persistent=False)\n\n        # Initialisation\n        self.apply(self._init_weights)\n\n    def no_weight_decay(self) -> Set[str]:\n        return {\'type_embed\'}\n\n    def forward(self, current_image: torch.Tensor, previous_image: Optional[torch.Tensor] = None) -> torch.Tensor:\n        B, C, H, W = current_image.shape\n        assert H == self.grid_shape[0] and W == self.grid_shape[1], "Input and grid shapes do not match"\n\n        # Flatten patch embeddings to have shape (B x L x C), L = H * W\n        if previous_image is not None:\n            assert previous_image.shape == current_image.shape, "current_image and previous_image shapes do not match"\n            previous_image = previous_image.view(B, C, H * W).transpose(1, 2)\n        current_image = current_image.view(B, C, H * W).transpose(1, 2)\n        pos_embed = self.pos_embed.repeat(B, 1, 1)  # type: ignore\n\n        # Final token activations (B x 2L x C)\n        token_features = self.forward_after_reshape(x=current_image, pos_embed=pos_embed, x_previous=previous_image)\n\n        # Extract the patch features of current image\n        cur_img_token_id = 0\n        current_token_features = token_features[:, cur_img_token_id : self.num_patches + cur_img_token_id]\n        current_patch_features = current_token_features.transpose(1, 2).view(B, C, H, W)\n\n        return current_patch_features\n\n    def forward_after_reshape(\n        self, x: torch.Tensor, pos_embed: torch.Tensor, x_previous: Optional[torch.Tensor] = None\n    ) -> torch.Tensor:\n        B, L, _ = x.shape  # Batch, Sequence length, Feature dimension\n\n        # Positional and type embeddings\n        type_embed = self.type_embed[0].expand(B, L, -1)\n        if x_previous is not None:\n            x = torch.cat((x, x_previous), dim=1)\n            pos_embed = torch.cat((pos_embed, pos_embed), dim=1)\n            prev_type_embed = self.type_embed[1].expand(B, L, -1)\n            type_embed = torch.cat((type_embed, prev_type_embed), dim=1)\n\n        # Add positional and type embeddings (used in query and key matching)\n        pos_and_type_embed = pos_embed + type_embed\n\n        # Positional dropout\n        x = self.pos_drop(x)\n\n        # Multihead attention followed by MLP\n        for block in self.blocks:\n            x = block(x=x, pos_and_type_embed=pos_and_type_embed)\n        x = self.norm_post(x)\n\n        return x\n\n    def _init_weights(self, m: nn.Module) -> None:\n        if isinstance(m, nn.Linear):\n            trunc_normal_(m.weight, std=0.02)\n            if isinstance(m, nn.Linear) and m.bias is not None:\n                nn.init.constant_(m.bias, 0)\n        elif isinstance(m, nn.LayerNorm):\n            nn.init.constant_(m.bias, 0)\n            nn.init.constant_(m.weight, 1.0)\n\n\nclass MultiHeadAttentionLayer(nn.Module):\n    """\n    Multi-head self attention module\n\n    The content builds on top of the TIMM library (vision_transformer.py) and differs by the following:\n        - Defines a custom `MultiHeadAttentionLayer` which does not only apply `self-attention` but it can be\n            generalised to arbitrary (query, key, value) input tuples. This feature can be valuable to process\n            more than 2 scans at a time.\n        - `Self-attention` specific use-case can still be invoked by calling the `forward_as_mhsa` method.\n    """\n\n    def __init__(\n        self, dim: int, num_heads: int = 8, qkv_bias: bool = False, attn_drop: float = 0.0, proj_drop: float = 0.0\n    ) -> None:\n        super().__init__()\n        self.num_heads = num_heads\n        assert dim % num_heads == 0, f"The embedding dim ({dim}) must be divisible by the number of heads ({num_heads})"\n        head_dim = dim // num_heads\n        self.scale = head_dim**-0.5\n        self.return_attention = False\n\n        self.proj_q = nn.Linear(dim, dim, bias=qkv_bias)\n        self.proj_k = nn.Linear(dim, dim, bias=qkv_bias)\n        self.proj_v = nn.Linear(dim, dim, bias=qkv_bias)\n\n        self.attn_drop = nn.Dropout(attn_drop)\n        self.proj = nn.Linear(dim, dim)\n        self.proj_drop = nn.Dropout(proj_drop)\n\n    def forward(self, k: torch.Tensor, q: torch.Tensor, v: torch.Tensor) -> MultiHeadAttentionOutput:\n        B, N, C = v.shape\n        assert (\n            C % self.num_heads == 0\n        ), f"The embedding dim ({C}) must be divisible by the number of heads ({self.num_heads})"\n\n        w_q = self.proj_q(q).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)\n        w_k = self.proj_k(k).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)\n        w_v = self.proj_v(v).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)\n\n        attn = (w_q @ w_k.transpose(-2, -1)) * self.scale\n        attn = attn.softmax(dim=-1)\n        attn = self.attn_drop(attn)\n\n        o = (attn @ w_v).transpose(1, 2).reshape(B, N, C)\n        o = self.proj(o)\n        o = self.proj_drop(o)\n\n        attention_output = attn if self.return_attention else None\n\n        return MultiHeadAttentionOutput(mha_output=o, attention=attention_output)\n\n    def forward_as_mhsa(self, input: torch.Tensor) -> MultiHeadAttentionOutput:\n        return self(k=input, q=input, v=input)\n\n\nclass Block(nn.Module):\n    """\n    Encapsulates multi-layer perceptron and multi-head self attention modules into a block.\n\n    The content builds on top of the TIMM library (vision_transformer.py) and differs by the following:\n        - This implementation uses spatio-temporal positional embeddings instead of 2D positional embeddings only,\n            and they are taken into account within the forward pass of each ViT block.\n        - Utilises the custom defined `MultiHeadAttentionLayer` which does not apply `self-attention` only but can be\n            generalised to arbitrary (query, key, value) tuples. This can be valuable to process more than 2 scans.\n\n    Positional and type embeddings are handled in a similar fashion as DETR object localisation paper\n    https://alcinos.github.io/detr_page/, where a fixed set of sine/cos positional embeddings are used\n    in an additive manner to Q and K tensors.\n    """\n\n    def __init__(\n        self,\n        dim: int,\n        num_heads: int,\n        mlp_ratio: float = 1.0,\n        qkv_bias: bool = False,\n        drop: float = 0.0,\n        attn_drop: float = 0.0,\n        drop_path: float = 0.0,\n        act_layer: Callable = nn.GELU,\n        norm_layer: Callable = nn.LayerNorm,\n    ) -> None:\n        super().__init__()\n        self.norm1 = norm_layer(dim)\n        self.attn = MultiHeadAttentionLayer(\n            dim=dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop\n        )\n        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()\n        self.norm2 = norm_layer(dim)\n        mlp_hidden_dim = int(dim * mlp_ratio)\n        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)\n\n    def with_pos_and_type_embed(self, tensor: torch.Tensor, emb: Optional[torch.Tensor]) -> torch.Tensor:\n        # Add positional embeddings to key and query tensors\n        return tensor if emb is None else tensor + emb\n\n    def forward(self, x: torch.Tensor, pos_and_type_embed: Optional[torch.Tensor]) -> torch.Tensor:\n        x_with_emb = self.with_pos_and_type_embed(self.norm1(x), emb=pos_and_type_embed)\n        x = x + self.drop_path(self.attn.forward_as_mhsa(x_with_emb).mha_output)\n        x = x + self.drop_path(self.mlp(self.norm2(x)))\n\n        return x\n\n\nclass SinePositionEmbedding:\n    """\n    This is a more standard version of the position embedding, very similar to the one used by the Attention is all you\n    need paper, generalized to work on images.\n    """\n\n    def __init__(\n        self, embedding_dim: int = 64, temperature: int = 10000, normalize: bool = False, scale: Optional[float] = None\n    ) -> None:\n        super().__init__()\n        self.embedding_dim = embedding_dim\n        self.temperature = temperature\n        self.normalize = normalize\n        if scale is not None and normalize is False:\n            raise ValueError("normalize should be True if scale is passed")\n        if scale is None:\n            scale = 2 * math.pi\n        self.scale = scale\n\n    def __call__(self, mask: torch.Tensor) -> torch.Tensor:\n        assert mask is not None, "No pixel mask provided"\n        B, H, W = mask.shape\n        y_embed = mask.cumsum(1, dtype=torch.float32)\n        x_embed = mask.cumsum(2, dtype=torch.float32)\n        if self.normalize:\n            y_embed = y_embed / (y_embed[:, -1:, :] + 1e-6) * self.scale\n            x_embed = x_embed / (x_embed[:, :, -1:] + 1e-6) * self.scale\n\n        dim_t = torch.arange(self.embedding_dim, dtype=torch.float32)\n        dim_t = self.temperature ** (2 * torch.div(dim_t, 2, rounding_mode="floor") / self.embedding_dim)\n\n        pos_x = x_embed[:, :, :, None] / dim_t\n        pos_y = y_embed[:, :, :, None] / dim_t\n        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)\n        pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)\n        pos = torch.cat((pos_y, pos_x), dim=3).view(B, H * W, self.embedding_dim * 2)\n\n        return pos\n', 'capstone_biovil_image/image/model/types.py': '#  -------------------------------------------------------------------------------------------\n#  Copyright (c) Microsoft Corporation. All rights reserved.\n#  Licensed under the MIT License (MIT). See LICENSE in the repo root for license information.\n#  -------------------------------------------------------------------------------------------\n\n\nfrom __future__ import annotations\n\nfrom dataclasses import dataclass\nfrom enum import Enum, unique\nfrom typing import List\n\nimport torch\n\n\n@dataclass\nclass ImageModelOutput:\n    img_embedding: torch.Tensor\n    patch_embeddings: torch.Tensor\n    projected_global_embedding: torch.Tensor\n    class_logits: torch.Tensor\n    projected_patch_embeddings: torch.Tensor\n\n\n@unique\nclass ImageEncoderType(str, Enum):\n    RESNET18 = "resnet18"\n    RESNET50 = "resnet50"\n    RESNET18_MULTI_IMAGE = "resnet18_multi_image"\n    RESNET50_MULTI_IMAGE = "resnet50_multi_image"\n\n    @classmethod\n    def get_members(cls, multi_image_encoders_only: bool) -> List[ImageEncoderType]:\n        if multi_image_encoders_only:\n            return [cls.RESNET18_MULTI_IMAGE, cls.RESNET50_MULTI_IMAGE]\n        else:\n            return [member for member in cls]\n\n\n@unique\nclass ImageEncoderWeightTypes(str, Enum):\n    RANDOM = "random"\n    IMAGENET = "imagenet"\n    BIOVIL = "biovil"\n    BIOVIL_T = "biovil_t"\n', 'capstone_biovil_image/__init__.py': '# Minimal image-only namespace. Original source copyright Microsoft; see LICENSE.\n', 'capstone_biovil_image/common/__init__.py': '# Minimal image-only namespace. Original source copyright Microsoft; see LICENSE.\n', 'capstone_biovil_image/image/__init__.py': '# Minimal image-only namespace. Original source copyright Microsoft; see LICENSE.\n', 'capstone_biovil_image/image/data/__init__.py': '# Minimal image-only namespace. Original source copyright Microsoft; see LICENSE.\n', 'LICENSE': '    MIT License\n\n    Copyright (c) Microsoft Corporation.\n\n    Permission is hereby granted, free of charge, to any person obtaining a copy\n    of this software and associated documentation files (the "Software"), to deal\n    in the Software without restriction, including without limitation the rights\n    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell\n    copies of the Software, and to permit persons to whom the Software is\n    furnished to do so, subject to the following conditions:\n\n    The above copyright notice and this permission notice shall be included in all\n    copies or substantial portions of the Software.\n\n    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR\n    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,\n    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE\n    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER\n    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,\n    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE\n    SOFTWARE\n'}
BIOVIL_PROVENANCE={'repository': 'https://github.com/microsoft/hi-ml', 'source_commit': 'b67c1d27c6b17d8e8ff01f8c507f3cabdb307388', 'weights_repo': 'microsoft/BiomedVLP-BioViL-T', 'weights_revision': '301f526e823b805d3fe712d0cf06a66f042789c5', 'weights_filename': 'biovil_t_image_model_proj_size_128.pt', 'weights_md5': 'a83080e2f23aa584a4f2b24c39b1bb64', 'source_files': {'capstone_biovil_image/common/device.py': {'upstream_path': 'hi-ml-multimodal/src/health_multimodal/common/device.py', 'upstream_sha256': 'ebefd23c51b8929e7a04869ea82e960e71ee2b9e947f6236ced4da69413bc248', 'bundled_sha256': 'ebefd23c51b8929e7a04869ea82e960e71ee2b9e947f6236ced4da69413bc248'}, 'capstone_biovil_image/image/data/transforms.py': {'upstream_path': 'hi-ml-multimodal/src/health_multimodal/image/data/transforms.py', 'upstream_sha256': '0be6fd628bd9ac0bc64656314dc358fd9def7599fee1aa0a5a9bf288194bc76d', 'bundled_sha256': '0be6fd628bd9ac0bc64656314dc358fd9def7599fee1aa0a5a9bf288194bc76d'}, 'capstone_biovil_image/image/model/__init__.py': {'upstream_path': 'hi-ml-multimodal/src/health_multimodal/image/model/__init__.py', 'upstream_sha256': '4f27cf5f331168b71a9f30cbbfca23277ae9953422c7af95721b6c2370e5a754', 'bundled_sha256': '4f27cf5f331168b71a9f30cbbfca23277ae9953422c7af95721b6c2370e5a754'}, 'capstone_biovil_image/image/model/encoder.py': {'upstream_path': 'hi-ml-multimodal/src/health_multimodal/image/model/encoder.py', 'upstream_sha256': 'c094e56097d6addb6c61fb987ea4c60a0e359ebe6c5e2112eb1860e54034b351', 'bundled_sha256': 'c1b42f28b5523bbce0aadb66c99acfd9d5512dc98e577a96ef795b75dbcd9192'}, 'capstone_biovil_image/image/model/model.py': {'upstream_path': 'hi-ml-multimodal/src/health_multimodal/image/model/model.py', 'upstream_sha256': '44b91fce7783057532eace456e8592eaea8c75cd05ae92b3e7333f16e6c357fc', 'bundled_sha256': '7fcb9c7cfec98198565caf634abd65f41e1478aafe87a6ea5036c7947772d0f5'}, 'capstone_biovil_image/image/model/modules.py': {'upstream_path': 'hi-ml-multimodal/src/health_multimodal/image/model/modules.py', 'upstream_sha256': 'c6dc024995633f83af525436af59babb7330838e4acb668919e2965c1368ff99', 'bundled_sha256': 'c6dc024995633f83af525436af59babb7330838e4acb668919e2965c1368ff99'}, 'capstone_biovil_image/image/model/resnet.py': {'upstream_path': 'hi-ml-multimodal/src/health_multimodal/image/model/resnet.py', 'upstream_sha256': 'd7e7d9418ddc5e20614f3eb3ec3c08a98c836bb9bcf26aa9a41798233986c151', 'bundled_sha256': 'd7e7d9418ddc5e20614f3eb3ec3c08a98c836bb9bcf26aa9a41798233986c151'}, 'capstone_biovil_image/image/model/transformer.py': {'upstream_path': 'hi-ml-multimodal/src/health_multimodal/image/model/transformer.py', 'upstream_sha256': '9b404c8399a290ed248214da5b9838564f70948870e0a18f5110e57db66cf5cb', 'bundled_sha256': 'c42f65bcc44a633fc1011a8630976951a3d58395577ed38373d8dba1ea26fdc6'}, 'capstone_biovil_image/image/model/types.py': {'upstream_path': 'hi-ml-multimodal/src/health_multimodal/image/model/types.py', 'upstream_sha256': '7515c35376491a8d05883b34b51f740c4d007e878fb8d84d5b6952ae178f7d71', 'bundled_sha256': '7515c35376491a8d05883b34b51f740c4d007e878fb8d84d5b6952ae178f7d71'}}, 'license': 'MIT', 'timm_version': '1.0.22', 'modifications': ['Rename package namespace to capstone_biovil_image to prevent import collisions.', 'Use public timm.layers imports instead of deprecated timm.models.layers.', 'Explicit weights_only=True for the optional constructor checkpoint load.', 'Use image-only package initializers; omit text/inference/DICOM/NIfTI dependencies.', 'PNG/JPEG loader uses Pillow, the same per-image min/max scaling and grayscale conversion; rejects constant/nonfinite images.'], 'temporal_use': 'Single current image. Official missing_previous_emb branch; temporal ViT is loaded but bypassed without a prior image.', 'output_shapes_at_448': {'raw_patch': [512, 14, 14], 'projected_patch': [128, 14, 14], 'projected_global': [128]}}
source_dir=OUT/'encoder_source'
for relative,text in BUNDLED_IMAGE_CODE.items():
    destination=source_dir/relative
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(text,encoding='utf-8')
for relative,record in BIOVIL_PROVENANCE['source_files'].items():
    actual=hashlib.sha256((source_dir/relative).read_text(encoding='utf-8').encode()).hexdigest()
    assert actual==record['bundled_sha256'], f'Bundled source checksum mismatch: {relative}'
if 'capstone_biovil_image' in sys.modules:
    imported=Path(sys.modules['capstone_biovil_image'].__file__).resolve()
    assert imported.parent==(source_dir/'capstone_biovil_image').resolve(), 'Restart kernel before using a different BioViL output folder.'
sys.path.insert(0,str(source_dir))
(OUT/'biovil_provenance.json').write_text(json.dumps(BIOVIL_PROVENANCE,indent=2))
del BUNDLED_IMAGE_CODE
# Image-only official source, fixed commit; no complete HI-ML pip installation.
from huggingface_hub import hf_hub_download

def load_biovil_image(path):
    # PNG/JPEG adaptation of upstream image/data/io.py::load_image/remap_to_uint8.
    path=Path(path)
    assert path.suffix.lower() in {'.png','.jpg','.jpeg'}, 'This dataset loader supports PNG/JPEG only.'
    with Image.open(path) as im:
        if im.mode=='P': im=im.convert('RGB')
        if im.mode not in {'L','I','I;16','I;16B','I;16L','F','RGB','RGBA'}:
            raise ValueError(f'Unsupported image mode {im.mode}: {path}')
        values=np.asarray(im).astype(np.float64)
    if not np.isfinite(values).all(): raise ValueError(f'Nonfinite image pixels: {path}')
    values-=values.min()
    peak=float(values.max())
    if peak<=0: raise ValueError(f'Constant image, cannot scale: {path}')
    values/=peak
    values*=255
    return Image.fromarray(values.astype(np.uint8)).convert('L')

PREPROCESSING_DESCRIPTION='PNG/JPEG per-image min-max to uint8 then L; bilinear Resize(512); CenterCrop(448); ToTensor; repeat 1 channel to 3; no ImageNet normalization'
from capstone_biovil_image.image.data.transforms import create_chest_xray_transform_for_inference
from capstone_biovil_image.image.model.model import ImageModel
from capstone_biovil_image.image.model.types import ImageEncoderType
transform=create_chest_xray_transform_for_inference(resize=512,center_crop_size=448)

def create_biovil_encoder(device, checkpoint_path=None):
    path=Path(checkpoint_path) if checkpoint_path is not None else Path(hf_hub_download(
        repo_id=BIOVIL_PROVENANCE['weights_repo'],filename=BIOVIL_PROVENANCE['weights_filename'],
        revision=BIOVIL_PROVENANCE['weights_revision']))
    with path.open('rb') as f:
        md5=hashlib.file_digest(f,'md5').hexdigest()
    assert md5==BIOVIL_PROVENANCE['weights_md5'], 'BioViL-T visual checkpoint checksum mismatch.'
    # Same ImageModel constructor/type/joint dimension as the official pretrained loader.
    model=ImageModel(img_encoder_type=ImageEncoderType.RESNET50_MULTI_IMAGE,
        joint_feature_size=128,freeze_encoder=True,pretrained_model_path=None)
    state=torch.load(path,map_location='cpu',weights_only=True)
    model.load_state_dict(state,strict=True)
    model.requires_grad_(False).eval().to(device)
    del state
    return model

print('BioViL-T image code ready. Source commit:',BIOVIL_PROVENANCE['source_commit'],flush=True)
print('Single-image mode: learned missing-prior branch; temporal Transformer not used as frontal/lateral fusion.',flush=True)


# The preceding bundled support code defines create_biovil_encoder,
# load_biovil_image, transform, BIOVIL_PROVENANCE and PREPROCESSING_DESCRIPTION.
print('Loading BioViL-T visual checkpoint (not its text encoder)...',flush=True)
assert BIOVIL_PROVENANCE==C['visual_source']
assert PREPROCESSING_DESCRIPTION==C['transform']
encoder=create_biovil_encoder(VISION_DEVICE,CHECKPOINT_DIR/'biovil_t_image_model_proj_size_128.pt')
encoder.requires_grad_(False).eval()

class ImageDataset(Dataset):
    def __init__(self,paths): self.paths=paths
    def __len__(self): return len(self.paths)
    def __getitem__(self,index): return transform(load_biovil_image(self.paths[index]))

@torch.no_grad()
def encode_paths(paths):
    chunks=[]
    batches=DataLoader(ImageDataset(paths),batch_size=FEATURE_BATCH,shuffle=False,num_workers=0)
    for images in tqdm(batches,desc='BioViL-T spatial feature extraction',unit='batch'):
        # Frozen FP32 extraction, performed once per image. Encoder is never fine-tuned.
        output=encoder(images.to(VISION_DEVICE,dtype=torch.float32))
        patches=output.projected_patch_embeddings
        assert patches.ndim==4 and patches.shape[1]==ENCODER_DIM, f'Unexpected projected map shape: {patches.shape}'
        assert min(patches.shape[-2:])>=GRID_SIZE
        spatial=F.adaptive_avg_pool2d(patches,(GRID_SIZE,GRID_SIZE)).flatten(2).transpose(1,2).contiguous()
        assert spatial.shape[1:]==(PATCHES_PER_VIEW,ENCODER_DIM) and torch.isfinite(spatial).all()
        chunks.append(spatial.float().cpu())
    assert chunks, 'No images selected for feature extraction.'
    return torch.cat(chunks)

probe_df=subset(dev_df,PROBE_REPORTS)
selected_paths=sorted(set(test_df.path1)|set(test_df.path2)|set(probe_df.path1)|set(probe_df.path2))
with torch.no_grad(): features=encode_paths(selected_paths)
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

class SpatialVisualAdapter(nn.Module):
    """Shared per-region projection; independent spatial tokens for each image."""
    def __init__(self,dim=128,hidden=2048,grid_size=4):
        super().__init__()
        self.dim=dim
        self.patches=grid_size**2
        self.norm=nn.LayerNorm(dim)
        self.project=nn.Sequential(nn.Linear(dim,512),nn.GELU(),nn.Dropout(.1),nn.Linear(512,hidden))
        self.spatial=nn.Parameter(torch.randn(1,self.patches,hidden)*.02)
        self.view=nn.Parameter(torch.randn(2,1,hidden)*.02)
        self.output_norm=nn.LayerNorm(hidden)

    def forward(self,f1,f2,second):
        assert f1.ndim==3 and f1.shape[1:]==(self.patches,self.dim)
        assert f2.shape==f1.shape
        assert second.numel()==len(f1)
        first=self.output_norm(self.project(self.norm(f1))+self.spatial+self.view[0])
        second_tokens=self.output_norm(self.project(self.norm(f2))+self.spatial+self.view[1])
        second_mask=second.reshape(-1,1).to(device=f1.device,dtype=torch.long).expand(-1,self.patches)
        visual_mask=torch.cat([torch.ones_like(second_mask),second_mask],dim=1)
        visual=torch.cat([first,second_tokens],dim=1)
        # Explicitly zero missing-view embeddings as well as masking their attention.
        return visual*visual_mask.unsqueeze(-1).to(visual.dtype),visual_mask

def positions_from_mask(mask):
    positions=mask.long().cumsum(-1)-1
    return positions.masked_fill(mask==0,0).clamp_min(0)
# Match the original loading/casting pipeline; then freeze everything for inference.
qwen=build_qwen()
result=set_peft_model_state_dict(qwen,load_file(str(CHECKPOINT_DIR/'qwen_lora/adapter_model.safetensors'),device='cpu'))
assert not [k for k in result.missing_keys if 'lora_' in k], str(result)
assert not result.unexpected_keys, str(result)
qwen.gradient_checkpointing_disable()
qwen.requires_grad_(False).eval()
adapter=SpatialVisualAdapter(dim=ENCODER_DIM,hidden=qwen.config.hidden_size,grid_size=GRID_SIZE).to(LANG_DEVICE)
adapter.load_state_dict(torch.load(CHECKPOINT_DIR/'visual_adapter.pt',map_location='cpu',weights_only=True),strict=True)
adapter.requires_grad_(False).eval()
assert not any(p.requires_grad for p in qwen.parameters())
assert not any(p.requires_grad for p in adapter.parameters())
print('Saved BioViL-T visual adapter and trained Qwen LoRA loaded. Inference only.')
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

def prepare_multimodal_inputs(f1, f2, second, ids, text_mask):
    visual, visual_mask = adapter(f1, f2, second)
    text = qwen.get_input_embeddings()(ids)
    embeddings = torch.cat([visual.to(text.dtype), text], dim=1)
    mask = torch.cat([visual_mask.to(dtype=torch.long), text_mask.to(dtype=torch.long)], dim=1)
    return embeddings, mask, positions_from_mask(mask)

def forward_loss(batch):
    b = {k: v.to(LANG_DEVICE) for k, v in batch.items()}
    emb, mask, positions = prepare_multimodal_inputs(b['f1'], b['f2'], b['second'], b['ids'], b['mask'])
    labels = torch.cat([torch.full((len(b['ids']),NUM_VISUAL_TOKENS), -100, device=LANG_DEVICE, dtype=torch.long), b['labels']], dim=1)
    return qwen(inputs_embeds=emb, attention_mask=mask, position_ids=positions, labels=labels, use_cache=False).loss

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
    assert condition in {'correct','shuffled','zero'}
    assert condition!='shuffled' or donor is not None
    qwen.eval(); adapter.eval()
    source = donor if condition == 'shuffled' else row
    f1 = features[path_index[source['path1']]][None].to(LANG_DEVICE)
    f2 = features[path_index[source['path2']]][None].to(LANG_DEVICE)
    second = torch.tensor([source['second']], device=LANG_DEVICE, dtype=torch.float32)
    if condition == 'zero': f1 = torch.zeros_like(f1); f2 = torch.zeros_like(f2)
    with torch.autocast('cuda', dtype=torch.float16):
        ids = torch.tensor([prompt_ids], device=LANG_DEVICE)
        emb, mask, _ = prepare_multimodal_inputs(f1, f2, second, ids, torch.ones_like(ids))
        # Generation derives growing position IDs from attention_mask on every step.
        # Do not supply a fixed prefix-only position_ids tensor here.
        out = qwen.generate(inputs_embeds=emb, attention_mask=mask, max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False, num_beams=1, use_cache=True,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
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
summary=dict(model='BioViL-T + Qwen2.5-3B',split='test',test_reports=len(predictions),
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
    for name in ['test_predictions.csv','test_summary.json','test_loss.json','dev_image_use_diagnostics.csv','dev_summary.json','evaluation_identity.json','environment.json','test_manifest.csv','dev_manifest.csv','view_audit.csv','biovil_provenance.json']:
        z.write(OUT/name,arcname=name)
print('DONE. Download:',result_zip)
print('Copy/extract the results into E:/CXR-Intelligence/data/biovilt_qwen3b after backing up earlier dev files.')
