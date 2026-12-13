import torch
import torch.nn as nn
import numpy as np
from peft import LoraConfig, TaskType, get_peft_model, PeftModel
import logging

logger = logging.getLogger(__name__)


def get_model_size(model):
    model_parameters = filter(lambda p: p.requires_grad, model.parameters())
    model_size = sum([np.prod(p.size()) for p in model_parameters])
    return "{}M".format(round(model_size / 1e+6))


def last_token_pool(last_hidden_states, attention_mask):
    """Pool using last non-padding token (Qwen embedding style)."""
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]


class SearchClassificationHead(nn.Module):
    """Head for code search binary classification tasks."""

    def __init__(self, hidden_size):
        super().__init__()
        self.dense = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(0.1)
        self.out_proj = nn.Linear(hidden_size, 2)

    def forward(self, x):
        x = self.dropout(x)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        x = self.out_proj(x)
        return x


class SearchModel(nn.Module):
    """Code search model using Qwen embedding with optional LoRA fine-tuning."""

    def __init__(self, encoder, config, tokenizer, args):
        super(SearchModel, self).__init__()
        self.config = config
        self.tokenizer = tokenizer
        self.args = args

        # Apply LoRA if enabled; otherwise freeze encoder
        self.lora_checkpoint = getattr(args, "lora_weights_path", None)
        if getattr(args, "use_lora", False):
            target_modules = [m.strip() for m in getattr(args, "lora_target_modules", "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj").split(',') if m.strip()]
            if self.lora_checkpoint:
                is_trainable = bool(getattr(args, "do_train", False))
                self.encoder = PeftModel.from_pretrained(
                    encoder,
                    self.lora_checkpoint,
                    is_trainable=is_trainable,
                )
                if not is_trainable:
                    for param in self.encoder.parameters():
                        param.requires_grad = False
                logger.info(f"Loaded LoRA weights from {self.lora_checkpoint}, trainable={is_trainable}")
            else:
                for param in encoder.parameters():
                    param.requires_grad = False
                lora_cfg = LoraConfig(
                    task_type=TaskType.FEATURE_EXTRACTION,
                    r=getattr(args, "lora_r", 16),
                    lora_alpha=getattr(args, "lora_alpha", 32),
                    lora_dropout=getattr(args, "lora_dropout", 0.05),
                    target_modules=target_modules,
                    bias="none",
                )
                self.encoder = get_peft_model(encoder, lora_cfg)
                logger.info(f"Initialized LoRA with r={lora_cfg.r}, alpha={lora_cfg.lora_alpha}")
        else:
            self.encoder = encoder
            # Freeze encoder parameters - use as fixed feature extractor
            for param in self.encoder.parameters():
                param.requires_grad = False
            logger.info("Encoder frozen (no LoRA)")

        hidden_size = getattr(config, "hidden_size", None)
        if hidden_size is None and hasattr(encoder, "config"):
            hidden_size = getattr(encoder.config, "hidden_size", None)
        if hidden_size is None:
            raise ValueError("Cannot determine hidden_size from encoder config")

        self.classifier = SearchClassificationHead(hidden_size)

        logger.info(f"Initialized SearchModel with hidden_size={hidden_size}")
        logger.info(f"Trainable parameters: {get_model_size(self)}")

    def _get_pad_id(self):
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = 0
        return pad_id

    def get_qwen_vec(self, source_ids, return_hidden_states=False, attention_mask=None):
        """Extract embeddings using Qwen encoder."""
        if attention_mask is None:
            attention_mask = source_ids.ne(self._get_pad_id())

        outputs = self.encoder(
            input_ids=source_ids,
            attention_mask=attention_mask,
            output_hidden_states=return_hidden_states,
            return_dict=True,
        )

        last_hidden_state = outputs.last_hidden_state
        # Use last token pooling (Qwen embedding style)
        vec = last_token_pool(last_hidden_state, attention_mask)

        hidden_states = outputs.hidden_states if return_hidden_states else None
        return vec, hidden_states

    def forward(self, source_ids=None, labels=None, attention_mask=None):
        """
        Forward pass for binary classification (NL-code pair matching).

        Args:
            source_ids: Input token IDs [batch_size, seq_len]
            labels: Binary labels [batch_size] (0 or 1)

        Returns:
            If labels provided: (loss, logits)
            Else: logits
        """
        vec, _ = self.get_qwen_vec(source_ids, attention_mask=attention_mask)
        logits = self.classifier(vec.to(self.classifier.dense.weight.dtype))

        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits, labels)
            return loss, logits
        else:
            return logits

    def output_qwen_vec(self, source_ids=None):
        """Output embeddings for retrieval."""
        vec, _ = self.get_qwen_vec(source_ids, attention_mask=attention_mask)
        return vec

    def output_hidden_states(self, source_ids=None):
        """Output all hidden states for analysis."""
        _, hidden_states = self.get_qwen_vec(source_ids, return_hidden_states=True)
        return hidden_states
