"""Lightweight catalog: inspecting availability must never load model weights."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = [
    'BioMedCLIP + PubMedBERT (Original Baseline)',
    'BioMedCLIP + DistilGPT2', 'BioMedCLIP + Qwen-3B',
    'ConvNeXtV2 + Qwen-3B', 'ConvNeXtV2 + MaxViT + Qwen-3B',
    'ResNet50 + Qwen-3B', 'DenseNet121 + Qwen-3B',
    'Swin-Tiny + Qwen-3B', 'BioViL-T + Qwen-3B',
]
HYBRID = MODELS[4]
FOLDERS = {
    MODELS[2]: ('BioMedCLIP_Qwen3B/best', 'visual_adapter_only.pt'),
    MODELS[3]: ('ConvNeXtV2_Qwen3B/best', 'visual_adapter_only.pt'),
    MODELS[4]: ('ConvNeXtV2_MaxViT_Qwen3B/best_checkpoint', 'vision_adapter.pt'),
    MODELS[5]: ('ResNet50_Qwen3B/best', 'visual_adapter.pt'),
    MODELS[6]: ('DenseNet121_Best_Inferenc', 'visual_adapter.pt'),
    MODELS[7]: ('SwinTiny_Qwen3B/best', 'visual_adapter.pt'),
    MODELS[8]: ('BioViLT_Qwen3B/best', 'visual_adapter.pt'),
}


def checkpoint_status(model):
    if model not in MODELS:
        raise ValueError('Unknown model.')
    if model == MODELS[0]:
        return 'Pretrained model; loaded on demand'
    if model == HYBRID:
        return 'Remote checkpoint; verify in Kaggle'
    if model == MODELS[1]:
        paths = [ROOT / 'models/BioMedCLIP_DistilGPT2/best_model.pt']
    else:
        folder, adapter = FOLDERS[model]
        base = ROOT / 'models' / folder
        paths = [base / adapter, base / 'qwen_lora/adapter_config.json',
                 base / 'qwen_lora/adapter_model.safetensors',
                 base / 'tokenizer/tokenizer.json', base / 'tokenizer/tokenizer_config.json']
        if model in MODELS[5:]:
            paths.append(base / 'config.json')
    missing = sum(not p.is_file() or p.stat().st_size == 0 for p in paths)
    return f'{missing} required file(s) missing' if missing else 'Checkpoint files present'
