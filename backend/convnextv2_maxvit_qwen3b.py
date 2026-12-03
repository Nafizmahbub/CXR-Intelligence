"""ConvNeXtV2 + MaxViT + Qwen2.5-3B inference, from user's completed Kaggle notebook.

Research demonstration only. Uses the exact DualVisionResampler training architecture,
pretrained image backbones, and SAVED best-checkpoint vision+LoRA weights.
No training or dataset cache required.

Checkpoint folder:
    models/ConvNeXtV2_MaxViT_Qwen3B/best_checkpoint/
        vision_adapter.pt
        qwen_lora/{adapter_config.json,adapter_model.safetensors}
        tokenizer/{tokenizer.json,...}
"""
from functools import lru_cache
from pathlib import Path
import os
import torch
from torch import nn
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models" / "ConvNeXtV2_MaxViT_Qwen3B" / "best_checkpoint"
ADAPTER_PATH = MODEL_DIR / "vision_adapter.pt"
LORA_DIR = MODEL_DIR / "qwen_lora"
TOKENIZER_DIR = MODEL_DIR / "tokenizer"

# Notebook cells 13, 14, 23, 24, 45, 48: final *trained* versions.
CONVNEXT_MODEL_NAME = "facebook/convnextv2-base-22k-224"
MAXVIT_MODEL_NAME = "maxvit_base_tf_224"
QWEN_MODEL_NAME = "Qwen/Qwen2.5-3B"
PROMPT = "Generate a concise chest radiology report from the provided X-ray images.\nReport:"
IMAGE_SIZE = 224
NUM_VIEWS = 5
NUM_VISUAL_TOKENS = 32
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")



# ============================================
# CPU-only local computer safety (does not modify weights)
# ============================================
def _available_physical_ram_gb():
    """Use the native Windows API; avoid installing a memory-monitor package."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        status = MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        return status.ullAvailPhys / (1024 ** 3)
    except (AttributeError, OSError):
        return None


def _ensure_free_ram(min_gb, stage="before model loading"):
    gb = _available_physical_ram_gb()
    if gb is not None and gb < min_gb:
        raise RuntimeError(
            f"Model 3 safely stopped {stage}: only {gb:.1f} GB physical RAM "
            f"available (minimum {min_gb:.1f} GB for this step). "
            "Close other programs or restart the PC, then retry. "
            "No model was retrained or modified."
        )


def _ensure_cache_is_on_e():
    """Prevent accidental multi-GB Hugging Face cache downloads on C:."""
    if os.name == "nt":
        from huggingface_hub import constants
        cache = Path(constants.HF_HUB_CACHE)
        if cache.drive.upper() != "E:":
            raise RuntimeError(
                f"Model 3 safely stopped: Hugging Face cache is {cache}, not E:. "
                "Close all VS Code windows, reopen, and check HF_HUB_CACHE. "
                "No model weights were loaded or downloaded."
            )


def check_third_model_files():
    """Return human-readable list of required files that have not yet been copied."""
    required = [
        ADAPTER_PATH,
        LORA_DIR / "adapter_config.json",
        LORA_DIR / "adapter_model.safetensors",
        TOKENIZER_DIR / "tokenizer.json",
        TOKENIZER_DIR / "tokenizer_config.json",
    ]
    return [str(p) for p in required if not p.is_file()]


class DualVisionResampler(nn.Module):

    def __init__(
        self,
        convnext_dim=1024,
        maxvit_dim=768,
        fusion_dim=768,
        qwen_hidden_dim=2048,
        num_views=5,
        num_spatial_tokens=49,
        num_visual_tokens=32,
        num_labels=79,
        num_heads=8,
        num_transformer_layers=2,
        dropout=0.10
    ):
        super().__init__()

        self.fusion_dim = fusion_dim
        self.num_views = num_views
        self.num_spatial_tokens = num_spatial_tokens
        self.num_visual_tokens = num_visual_tokens

        # ------------------------------------------
        # Backbone projections
        # ------------------------------------------
        self.convnext_projection = nn.Sequential(
            nn.LayerNorm(convnext_dim),
            nn.Linear(
                convnext_dim,
                fusion_dim
            ),
            nn.GELU()
        )

        self.maxvit_projection = nn.Sequential(
            nn.LayerNorm(maxvit_dim),
            nn.Linear(
                maxvit_dim,
                fusion_dim
            ),
            nn.GELU()
        )

        # ------------------------------------------
        # Gated fusion
        # ------------------------------------------
        self.fusion_gate = nn.Sequential(
            nn.Linear(
                fusion_dim * 2,
                fusion_dim
            ),
            nn.GELU(),
            nn.Linear(
                fusion_dim,
                fusion_dim
            ),
            nn.Sigmoid()
        )

        self.fusion_norm = nn.LayerNorm(
            fusion_dim
        )

        # ------------------------------------------
        # Position embeddings
        # ------------------------------------------
        self.spatial_position_embedding = (
            nn.Parameter(
                torch.zeros(
                    1,
                    1,
                    num_spatial_tokens,
                    fusion_dim
                )
            )
        )

        self.view_position_embedding = (
            nn.Parameter(
                torch.zeros(
                    1,
                    num_views,
                    1,
                    fusion_dim
                )
            )
        )

        # ------------------------------------------
        # Visual queries
        # ------------------------------------------
        self.visual_queries = nn.Parameter(
            torch.randn(
                1,
                num_visual_tokens,
                fusion_dim
            ) * 0.02
        )

        self.cross_attention = (
            nn.MultiheadAttention(
                embed_dim=fusion_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True
            )
        )

        self.cross_attention_norm = (
            nn.LayerNorm(
                fusion_dim
            )
        )

        # ------------------------------------------
        # Visual transformer
        # ------------------------------------------
        transformer_layer = (
            nn.TransformerEncoderLayer(
                d_model=fusion_dim,
                nhead=num_heads,
                dim_feedforward=(
                    fusion_dim * 4
                ),
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True
            )
        )

        self.visual_transformer = (
            nn.TransformerEncoder(
                transformer_layer,
                num_layers=(
                    num_transformer_layers
                ),
                norm=nn.LayerNorm(
                    fusion_dim
                )
            )
        )

        # ------------------------------------------
        # Qwen projection
        # ------------------------------------------
        self.qwen_projection = nn.Sequential(
            nn.LayerNorm(
                fusion_dim
            ),
            nn.Linear(
                fusion_dim,
                qwen_hidden_dim
            )
        )

        # ------------------------------------------
        # Auxiliary classifier
        # ------------------------------------------
        self.auxiliary_classifier = (
            nn.Sequential(
                nn.LayerNorm(
                    fusion_dim
                ),
                nn.Dropout(
                    dropout
                ),
                nn.Linear(
                    fusion_dim,
                    num_labels
                )
            )
        )

        self.dropout = nn.Dropout(
            dropout
        )

        nn.init.trunc_normal_(
            self.spatial_position_embedding,
            std=0.02
        )

        nn.init.trunc_normal_(
            self.view_position_embedding,
            std=0.02
        )


    def forward(
        self,
        convnext_features,
        maxvit_features,
        view_mask
    ):

        batch_size = (
            convnext_features.shape[0]
        )

        # ------------------------------------------
        # Project both backbones
        # ------------------------------------------
        convnext_projected = (
            self.convnext_projection(
                convnext_features
            )
        )

        maxvit_projected = (
            self.maxvit_projection(
                maxvit_features
            )
        )

        # ------------------------------------------
        # Fusion
        # ------------------------------------------
        combined_features = torch.cat(
            [
                convnext_projected,
                maxvit_projected
            ],
            dim=-1
        )

        fusion_gate = (
            self.fusion_gate(
                combined_features
            )
        )

        fused_features = (
            fusion_gate
            * convnext_projected
            +
            (1.0 - fusion_gate)
            * maxvit_projected
        )

        fused_features = (
            self.fusion_norm(
                fused_features
            )
        )

        fused_features = (
            fused_features
            +
            self.spatial_position_embedding
            +
            self.view_position_embedding
        )

        # ------------------------------------------
        # Mask invalid views
        # ------------------------------------------
        valid_view_mask = (
            view_mask
            .unsqueeze(-1)
            .unsqueeze(-1)
            .to(
                fused_features.dtype
            )
        )

        fused_features = (
            fused_features
            * valid_view_mask
        )

        fused_features = (
            self.dropout(
                fused_features
            )
        )

        # ------------------------------------------
        # Flatten view × spatial
        # ------------------------------------------
        flattened_features = (
            fused_features.reshape(
                batch_size,
                self.num_views
                * self.num_spatial_tokens,
                self.fusion_dim
            )
        )

        key_padding_mask = (
            ~view_mask.bool()
        )

        key_padding_mask = (
            key_padding_mask
            .unsqueeze(-1)
            .expand(
                -1,
                -1,
                self.num_spatial_tokens
            )
            .reshape(
                batch_size,
                -1
            )
        )

        # ------------------------------------------
        # 32 visual tokens
        # ------------------------------------------
        visual_queries = (
            self.visual_queries.expand(
                batch_size,
                -1,
                -1
            )
        )

        attended_tokens, _ = (
            self.cross_attention(
                query=visual_queries,
                key=flattened_features,
                value=flattened_features,
                key_padding_mask=(
                    key_padding_mask
                ),
                need_weights=False
            )
        )

        visual_tokens = (
            self.cross_attention_norm(
                visual_queries
                +
                attended_tokens
            )
        )

        visual_tokens = (
            self.visual_transformer(
                visual_tokens
            )
        )

        # ------------------------------------------
        # Auxiliary prediction
        # ------------------------------------------
        pooled_visual_feature = (
            visual_tokens.mean(
                dim=1
            )
        )

        auxiliary_logits = (
            self.auxiliary_classifier(
                pooled_visual_feature
            )
        )

        # ------------------------------------------
        # Qwen visual embeddings
        # ------------------------------------------
        qwen_visual_tokens = (
            self.qwen_projection(
                visual_tokens
            )
        )

        return {
            "qwen_visual_tokens":
                qwen_visual_tokens,

            "visual_tokens":
                visual_tokens,

            "auxiliary_logits":
                auxiliary_logits,

            "fusion_gate_mean":
                fusion_gate.mean()
        }

@lru_cache(maxsize=1)
def load_convnext_maxvit_qwen3b():
    """Lazy-load trained components once; first run may download pretrained base weights."""
    if DEVICE.type == "cpu":
        _ensure_cache_is_on_e()
        _ensure_free_ram(7.0, stage="before model loading")
        torch.set_num_threads(min(4, max(1, os.cpu_count() or 1)))
    missing = check_third_model_files()
    if missing:
        raise FileNotFoundError(
            "Model 3 best_checkpoint files missing: " + "; ".join(missing)
        )
    try:
        import timm
        from timm.data import resolve_data_config
        from transformers import (
            AutoImageProcessor, AutoModel, AutoModelForCausalLM, AutoTokenizer,
            BitsAndBytesConfig,
        )
        from torchvision import transforms
        from torchvision.transforms import InterpolationMode
        from peft import PeftModel
    except ImportError as exc:
        raise ImportError(
            "Install model 3 dependencies into .venv: "
            "python -m pip install timm peft accelerate safetensors"
        ) from exc

    # Separate frozen, pretrained vision backbones exactly as training notebook.
    vision_dtype = torch.float16 if DEVICE.type == "cuda" else torch.float32
    convnext_processor = AutoImageProcessor.from_pretrained(CONVNEXT_MODEL_NAME)
    convnext = AutoModel.from_pretrained(CONVNEXT_MODEL_NAME, low_cpu_mem_usage=True)
    convnext = convnext.to(device=DEVICE, dtype=vision_dtype).eval()
    convnext.requires_grad_(False)

    maxvit = timm.create_model(
        MAXVIT_MODEL_NAME, pretrained=True, num_classes=0, global_pool=""
    ).to(device=DEVICE, dtype=vision_dtype).eval()
    maxvit.requires_grad_(False)
    maxvit_data_config = resolve_data_config({}, model=maxvit)

    # Notebook's evaluation transform: bilinear 224x224, ToTensor, per-encoder normalize.
    geometry = transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=InterpolationMode.BILINEAR,
        antialias=True,
    )
    to_tensor = transforms.ToTensor()
    convnext_normalize = transforms.Normalize(
        mean=convnext_processor.image_mean,
        std=convnext_processor.image_std,
    )
    maxvit_normalize = transforms.Normalize(
        mean=maxvit_data_config["mean"], std=maxvit_data_config["std"],
    )

    # Adapter: exact checkpoint architecture from cell 48 of the provided notebook.
    adapter_state = torch.load(ADAPTER_PATH, map_location="cpu", weights_only=True)
    classifier_weight = adapter_state.get("auxiliary_classifier.2.weight")
    if classifier_weight is None:
        raise ValueError("Unexpected vision_adapter.pt: missing classifier weights")
    adapter = DualVisionResampler(
        convnext_dim=1024,
        maxvit_dim=768,
        fusion_dim=768,
        qwen_hidden_dim=2048,
        num_views=NUM_VIEWS,
        num_spatial_tokens=49,
        num_visual_tokens=NUM_VISUAL_TOKENS,
        num_labels=int(classifier_weight.shape[0]),
        num_heads=8,
        num_transformer_layers=2,
        dropout=0.10,
    )
    adapter.load_state_dict(adapter_state, strict=True)
    del adapter_state
    adapter = adapter.to(device=DEVICE, dtype=torch.float32).eval()

    tokenizer = AutoTokenizer.from_pretrained(
        str(TOKENIZER_DIR), use_fast=True, local_files_only=True
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 4-bit supported on CUDA; CPU fallback is float32 and may require substantial RAM.
    if DEVICE.type == "cuda":
        try:
            quant = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
            qwen_base = AutoModelForCausalLM.from_pretrained(
                QWEN_MODEL_NAME, quantization_config=quant,
                device_map={"": 0}, torch_dtype=torch.float16,
                low_cpu_mem_usage=True,
            )
        except Exception as exc:
            raise RuntimeError(
                "CUDA 4-bit Qwen base loading failed. Verify bitsandbytes/GPU support; "
                "no CPU fallback while a CUDA device is present to avoid unexpected RAM use."
            ) from exc
    else:
        # Windows/CPU only: use the installed bitsandbytes NF4 backend.
        # Never fall back to 32-bit Qwen: 16-GB local computers can run out of commit.
        _ensure_free_ram(3.0, stage="before Qwen loading")
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float32,
        )
        try:
            qwen_base = AutoModelForCausalLM.from_pretrained(
                QWEN_MODEL_NAME,
                quantization_config=quant,
                device_map={"": "cpu"},
                torch_dtype=torch.float32,
                low_cpu_mem_usage=True,
                attn_implementation="eager",
            )
        except Exception as exc:
            raise RuntimeError(
                "Qwen 3B 4-bit CPU loading failed. For PC safety the app will "
                "NOT retry using float32. Do not start another generation; "
                "send the terminal error for a compatible fix."
            ) from exc

    qwen = PeftModel.from_pretrained(
        qwen_base, str(LORA_DIR), is_trainable=False
    )
    qwen.eval()
    qwen.config.use_cache = True

    return {
        "convnext": convnext,
        "maxvit": maxvit,
        "adapter": adapter,
        "tokenizer": tokenizer,
        "qwen": qwen,
        "geometry": geometry,
        "to_tensor": to_tensor,
        "convnext_normalize": convnext_normalize,
        "maxvit_normalize": maxvit_normalize,
        "vision_dtype": vision_dtype,
    }


@torch.inference_mode()
def generate_convnext_maxvit_report(image, max_new_tokens=120):
    """Generate a genuine model-3 report using the single uploaded view.

    Trained with up to five views; an upload is used as view 1, other four are
    padded/masked exactly like training dataset missing views.
    """
    b = load_convnext_maxvit_qwen3b()
    if not isinstance(image, Image.Image):
        with Image.open(image) as opened:
            image = opened.convert("RGB")
    else:
        image = image.convert("RGB")
    x = b["to_tensor"](b["geometry"](image))
    x_convnext = b["convnext_normalize"](x.clone()).unsqueeze(0)
    x_maxvit = b["maxvit_normalize"](x.clone()).unsqueeze(0)
    x_convnext = x_convnext.to(device=DEVICE, dtype=b["vision_dtype"])
    x_maxvit = x_maxvit.to(device=DEVICE, dtype=b["vision_dtype"])

    convnext_out = b["convnext"](pixel_values=x_convnext)
    convnext_map = convnext_out.last_hidden_state
    maxvit_map = b["maxvit"].forward_features(x_maxvit)
    if tuple(convnext_map.shape[1:]) != (1024, 7, 7):
        raise ValueError(f"Unexpected ConvNeXtV2 feature map: {tuple(convnext_map.shape)}")
    if tuple(maxvit_map.shape[1:]) != (768, 7, 7):
        raise ValueError(f"Unexpected MaxViT feature map: {tuple(maxvit_map.shape)}")

    # 5 views, first real, remaining zero filled in feature space.
    convnext_feat = torch.zeros(
        1, NUM_VIEWS, 49, 1024, device=DEVICE, dtype=torch.float32
    )
    maxvit_feat = torch.zeros(
        1, NUM_VIEWS, 49, 768, device=DEVICE, dtype=torch.float32
    )
    convnext_feat[:, 0] = (
        convnext_map.permute(0, 2, 3, 1).reshape(1, 49, 1024).float()
    )
    maxvit_feat[:, 0] = (
        maxvit_map.permute(0, 2, 3, 1).reshape(1, 49, 768).float()
    )
    view_mask = torch.tensor(
        [[True] + [False] * (NUM_VIEWS - 1)], device=DEVICE
    )
    adapter_out = b["adapter"](convnext_feat, maxvit_feat, view_mask)
    visual_embeds = adapter_out["qwen_visual_tokens"]

    tokenizer, qwen = b["tokenizer"], b["qwen"]
    prompt_ids = tokenizer(
        PROMPT, return_tensors="pt", add_special_tokens=True
    )["input_ids"].to(DEVICE)
    prompt_embeds = qwen.get_input_embeddings()(prompt_ids)
    input_embeds = torch.cat(
        [visual_embeds.to(dtype=prompt_embeds.dtype), prompt_embeds], dim=1
    )
    attention_mask = torch.ones(
        input_embeds.shape[:2], dtype=torch.long, device=DEVICE
    )
    output_ids = qwen.generate(
        inputs_embeds=input_embeds,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        num_beams=1,
        do_sample=False,
        repetition_penalty=1.05,
        no_repeat_ngram_size=2,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        use_cache=True,
    )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
