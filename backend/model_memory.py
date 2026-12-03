"""Keep only the requested backend cached; serialize app inference across sessions."""
from contextlib import contextmanager
import gc
import sys
from threading import Lock

_INFERENCE_LOCK = Lock()
_ACTIVE_MODEL = None
BACKENDS = {
    "BioMedCLIP + PubMedBERT (Original Baseline)": ("backend.biomedclip_pubmedbert_baseline", "_load"),
    "BioMedCLIP + DistilGPT2": ("backend.biomedclip_distilgpt2", "load_biomedclip_distilgpt2"),
    "BioMedCLIP + Qwen-3B": ("backend.biomedclip_qwen3b", "load_biomedclip_qwen3b"),
    "ConvNeXtV2 + Qwen-3B": ("backend.convnextv2_qwen3b", "load_convnextv2_qwen3b"),
    "ConvNeXtV2 + MaxViT + Qwen-3B": ("backend.convnextv2_maxvit_qwen3b", "load_convnext_maxvit_qwen3b"),
    "ResNet50 + Qwen-3B": ("backend.resnet50_qwen3b", "load_resnet50_qwen3b"),
    "Swin-Tiny + Qwen-3B": ("backend.swin_tiny_qwen3b", "load_swin_tiny_qwen3b"),
    "BioViL-T + Qwen-3B": ("backend.biovilt_qwen3b", "load_biovilt_qwen3b"),
    "DenseNet121 + Qwen-3B": ("backend.report_generator", None),
}


def _release_except(keep):
    # Never import another backend just to clear it: imports can themselves be large.
    for name, (module_name, loader_name) in BACKENDS.items():
        if name == keep:
            continue
        module = sys.modules.get(module_name)
        if module is None:
            continue
        if loader_name is None:
            setattr(module, '_VISION_CACHE', None)
            setattr(module, '_TEXT_CACHE', None)
        else:
            loader = getattr(module, loader_name, None)
            clear = getattr(loader, "cache_clear", None)
            if callable(clear):
                clear()
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        torch.cuda.empty_cache()


@contextmanager
def inference_session(model_name):
    global _ACTIVE_MODEL
    if model_name not in BACKENDS:
        raise ValueError("Unknown model")
    if not _INFERENCE_LOCK.acquire(blocking=False):
        raise RuntimeError("Another report is being generated. Wait for it to finish, then retry.")
    try:
        _ACTIVE_MODEL = model_name
        # Hybrid runs remotely in the app, so it does not need any local model cache.
        keep = None if model_name == "ConvNeXtV2 + MaxViT + Qwen-3B" else model_name
        _release_except(keep)
        try:
            yield
        except BaseException:
            _release_except(None)
            raise
    finally:
        _ACTIVE_MODEL = None
        _INFERENCE_LOCK.release()


def runtime_status():
    return {'busy': _INFERENCE_LOCK.locked(), 'model': _ACTIVE_MODEL}
