"""Official bidirectional NV-Embed backbone, with independent experiment LoRA."""
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

TARGETS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


class LowRankResidual(nn.Module):
    """The same rank/alpha/dropout and zero-output initialization as PEFT LoRA."""
    def __init__(self, base, rank=16, alpha=32, dropout=0.05):
        super().__init__()
        self.base = base
        self.lora_A = nn.Linear(base.in_features, rank, bias=False,
                                device=base.weight.device, dtype=base.weight.dtype)
        self.lora_B = nn.Linear(rank, base.out_features, bias=False,
                                device=base.weight.device, dtype=base.weight.dtype)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        self.dropout = nn.Dropout(dropout)
        self.scaling = alpha / rank

    def forward(self, x, *args, **kwargs):
        result = self.base(x, *args, **kwargs)
        update = self.lora_B(self.lora_A(self.dropout(x.to(self.lora_A.weight.dtype))))
        return result + (update * self.scaling).to(result.dtype)


class LlamaEncoder(nn.Module):
    def __init__(self, args):
        super().__init__()
        from transformers import AutoModel
        dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[args.dtype]
        self.backbone = AutoModel.from_pretrained(
            args.model_name_or_path, trust_remote_code=True, local_files_only=True, dtype=dtype,
            revision=args.revision, attn_implementation="sdpa", low_cpu_mem_usage=True)
        if self.backbone.config.model_type != "llama_bidirec":
            raise ValueError("Expected nvidia/llama-nv-embed-reasoning-3b with its bidirectional implementation")
        self.backbone.requires_grad_(False)
        self.hidden_size = self.backbone.config.hidden_size
        self.model_revision = getattr(self.backbone.config, "_commit_hash", None)
        manifest = Path(args.model_name_or_path) / "download_manifest.json"
        if manifest.is_file():
            self.model_revision = json.loads(manifest.read_text())["revision"]
        selected = [(name, module) for name, module in self.backbone.named_modules()
                    if (name.startswith("layers.") or ".layers." in name)
                    and name.split(".")[-1] in TARGETS and isinstance(module, nn.Linear)]
        if not selected:
            raise ValueError("No Llama language projection modules were found")
        self.targets = [name for name, _ in selected]
        for name, module in selected:
            parent, leaf = name.rsplit(".", 1)
            setattr(self.backbone.get_submodule(parent), leaf,
                    LowRankResidual(module, args.lora_r, args.lora_alpha, args.lora_dropout))

    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask,
                                use_cache=False, return_dict=True)
        hidden = outputs.last_hidden_state.float()
        # EOS and PAD share an ID; boundary EOS stays active in the explicit mask.
        hidden = hidden.masked_fill(~attention_mask[..., None].bool(), 0.0)
        pooled = hidden.sum(1) / attention_mask.sum(1, keepdim=True).clamp_min(1)
        return F.normalize(pooled, dim=-1)


class ExperimentModel(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.encoder = LlamaEncoder(args)
        self.task = args.task
        hidden = self.encoder.hidden_size
        if self.task == "defect":
            self.classifier = nn.Sequential(nn.Dropout(0.1), nn.Linear(hidden, 1))
        else:
            self.classifier = nn.Sequential(nn.Dropout(0.1), nn.Linear(hidden, hidden),
                                             nn.Tanh(), nn.Dropout(0.1), nn.Linear(hidden, 2))

    def forward(self, input_ids, attention_mask, labels=None):
        logits = self.classifier(self.encoder(input_ids, attention_mask))
        if self.task == "defect":
            logits = logits[:, 0]
            if labels is not None:
                return F.binary_cross_entropy_with_logits(logits, labels.float()), logits
        elif labels is not None:
            return F.cross_entropy(logits, labels), logits
        return logits
