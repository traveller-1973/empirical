import torch
import torch.nn as nn
from torch import Tensor
from transformers import AutoModel
from peft import LoraConfig, TaskType, get_peft_model, PeftModel


def last_token_pool(last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]


class Model(nn.Module):
    """Binary classifier that uses Qwen embedding as encoder."""

    def __init__(self, encoder: AutoModel, config, tokenizer, args):
        super().__init__()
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
        else:
            self.encoder = encoder
            for param in self.encoder.parameters():
                param.requires_grad = False

        dropout_prob = getattr(args, "dropout_probability", 0.1)
        self.dropout = nn.Dropout(dropout_prob)

        hidden_size = getattr(config, "hidden_size", None)
        if hidden_size is None and hasattr(encoder, "config"):
            hidden_size = getattr(encoder.config, "hidden_size", None)
        if hidden_size is None:
            raise ValueError("Cannot determine hidden_size from encoder config")

        self.classifier = nn.Linear(hidden_size, 1)

    def _get_pad_id(self) -> int:
        pad_id = getattr(self.tokenizer, "pad_token_id", None) if self.tokenizer is not None else None
        if pad_id is None:
            pad_id = getattr(self.config, "pad_token_id", None)
        if pad_id is None:
            pad_id = 0
        return pad_id

    def forward(self, input_ids: Tensor = None, labels: Tensor = None, return_attentions: bool = False,
                attention_mask: Tensor = None):
        if attention_mask is None:
            attention_mask = input_ids.ne(self._get_pad_id())

        encoder_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "output_attentions": return_attentions,
            "return_dict": True,
        }

        encoder_outputs = self.encoder(**encoder_kwargs)
        last_hidden_state = encoder_outputs.last_hidden_state
        pooled = last_token_pool(last_hidden_state, attention_mask)
        logits = self.classifier(self.dropout(pooled).to(self.classifier.weight.dtype))
        prob = torch.sigmoid(logits)

        if labels is not None:
            labels = labels.float()
            loss = torch.log(prob[:, 0] + 1e-10) * labels + torch.log((1 - prob)[:, 0] + 1e-10) * (1 - labels)
            loss = -loss.mean()
            if return_attentions:
                return loss, prob, encoder_outputs.attentions, attention_mask
            return loss, prob

        if return_attentions:
            return prob, encoder_outputs.attentions, attention_mask
        return prob
