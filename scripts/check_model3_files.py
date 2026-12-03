"""Checkpoint preflight; does not load weights or run training."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
folder = ROOT / 'models' / 'ConvNeXtV2_MaxViT_Qwen3B' / 'best_checkpoint'
required = [
    'vision_adapter.pt',
    'qwen_lora/adapter_config.json',
    'qwen_lora/adapter_model.safetensors',
    'tokenizer/tokenizer.json',
    'tokenizer/tokenizer_config.json',
]
print('Model 3:', folder)
for rel in required:
    p = folder / rel
    print(('OK     ' if p.is_file() else 'MISSING'), rel, f'({p.stat().st_size/1024**2:.1f} MB)' if p.is_file() else '')
