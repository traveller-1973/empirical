"""Differentiable Jina v4 code embeddings with experiment LoRA."""
import math

import torch
from torch import nn
from torch.nn import functional as F


TARGETS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


class LowRankResidual(nn.Module):
    def __init__(self, base, rank=16, alpha=32, dropout=0.05):
        super().__init__()
        self.base = base
        linear = base.get_base_layer() if hasattr(base, "get_base_layer") else base
        self.lora_A = nn.Linear(linear.in_features, rank, bias=False,
                                device=linear.weight.device, dtype=linear.weight.dtype)
        self.lora_B = nn.Linear(rank, linear.out_features, bias=False,
                                device=linear.weight.device, dtype=linear.weight.dtype)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        self.dropout = nn.Dropout(dropout)
        self.scaling = alpha / rank

    def forward(self, x, *args, **kwargs):
        result = self.base(x, *args, **kwargs)
        update = self.lora_B(self.lora_A(self.dropout(x.to(self.lora_A.weight.dtype))))
        return result + (update * self.scaling).to(result.dtype)


def add_experiment_lora(backbone, rank=16, alpha=32, dropout=0.05):
    backbone.requires_grad_(False)
    selected = [(name, module) for name, module in backbone.named_modules()
                if ".layers." in name and name.split(".")[-1] in TARGETS
                and "visual" not in name]
    if not selected:
        raise ValueError("No Jina language-model projections found; check the v4 model revision.")
    for name, module in selected:
        parent_name, leaf = name.rsplit(".", 1)
        setattr(backbone.get_submodule(parent_name), leaf,
                LowRankResidual(module, rank, alpha, dropout))
    return [name for name, _ in selected]


class JinaEncoder(nn.Module):
    def __init__(self, args):
        super().__init__()
        from transformers import AutoModel

        dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16,
                 "float16": torch.float16}[args.dtype]
        loaded = AutoModel.from_pretrained(
            args.model_name_or_path, trust_remote_code=True, local_files_only=True, dtype=dtype,
            revision=args.revision, attn_implementation="sdpa", low_cpu_mem_usage=True)
        jina = loaded.get_base_model() if hasattr(loaded, "get_base_model") else loaded
        if not hasattr(jina, "get_single_vector_embeddings"):
            raise ValueError("Expected the Jina v4 backbone with single-vector pooling.")
        if args.jina_task not in jina.config.task_names:
            raise ValueError(f"Unknown Jina task: {args.jina_task}")
        # This is the official multimodal backbone, with the pretrained task LoRA
        # already loaded. Direct forward avoids allocating vocabulary-sized LM logits.
        self.backbone = jina.model
        # Both tasks use the text backbone.
        if hasattr(self.backbone, "visual"):
            self.backbone.visual = nn.Identity()
        self.hidden_size = jina.config.text_config.hidden_size
        self.model_revision = getattr(jina.config, "_commit_hash", None)
        self.task = args.jina_task
        self.targets = add_experiment_lora(
            self.backbone, args.lora_r, args.lora_alpha, args.lora_dropout)

    def forward(self, input_ids, attention_mask):
        output = self.backbone(
            task_label=self.task, input_ids=input_ids, attention_mask=attention_mask,
            use_cache=False, return_dict=True)
        hidden = output.last_hidden_state.float()
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
        return F.normalize(pooled, dim=-1)


class ExperimentModel(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.encoder = JinaEncoder(args)
        self.task = args.task
        hidden = self.encoder.hidden_size
        if self.task == "defect":
            self.classifier = nn.Sequential(nn.Dropout(0.1), nn.Linear(hidden, 1))
        else:
            self.classifier = nn.Sequential(
                nn.Dropout(0.1), nn.Linear(hidden, hidden), nn.Tanh(),
                nn.Dropout(0.1), nn.Linear(hidden, 2))

    def forward(self, input_ids, attention_mask, labels=None):
        logits = self.classifier(self.encoder(input_ids, attention_mask))
        if self.task == "defect":
            logits = logits[:, 0]
            if labels is not None:
                # Same binary objective as Qwen, evaluated stably in logit space.
                return F.binary_cross_entropy_with_logits(logits, labels.float()), logits
        elif labels is not None:
            return F.cross_entropy(logits, labels), logits
        return logits
