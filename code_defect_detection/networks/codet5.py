# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
import torch
import torch.nn as nn

class Model(nn.Module):
    """
    CodeT5-based binary classifier for defect detection.
    Mirrors the CodeBERT Model interface used in defect_detection/CodeBert/model.py
    - forward(input_ids, labels=None) -> (loss, prob) or prob
    - Applies sigmoid on a single-logit output (num_labels=1)
    """
    def __init__(self, encoder, config, tokenizer, args):
        super(Model, self).__init__()
        self.encoder = encoder
        self.config = config
        self.tokenizer = tokenizer
        self.args = args
        # classification head: take decoder last hidden state pooled vector and map to 1 logit
        hidden = config.d_model
        self.dropout = nn.Dropout(args.dropout_probability) if hasattr(args, 'dropout_probability') else nn.Dropout(0.0)
        self.classifier = nn.Linear(hidden, 1)

    def _get_pad_id(self):
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(self.config, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(self.config, "eos_token_id", None)
        return pad_id

    def _encode(self, input_ids, output_attentions=False):
        pad_id = self._get_pad_id()
        if pad_id is None:
            raise ValueError("Tokenizer or config must define a pad/eos token id for attention masking.")

        attention_mask = input_ids.ne(pad_id)
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=input_ids,
            decoder_attention_mask=attention_mask,
            output_hidden_states=True,
            output_attentions=output_attentions,
            return_dict=True,
        )

        hidden_states = outputs.decoder_hidden_states[-1]
        positions = torch.arange(input_ids.size(1), device=input_ids.device)
        last_eos = torch.where(input_ids.eq(self.config.eos_token_id) & attention_mask, positions, -1).amax(dim=1)
        last_token = attention_mask.long().sum(dim=1).sub(1).clamp_min(0)
        last = torch.where(last_eos >= 0, last_eos, last_token)
        vec = hidden_states[torch.arange(hidden_states.size(0), device=hidden_states.device), last]
        return vec, attention_mask, outputs

    def forward(self, input_ids=None, labels=None, return_attentions=False):
        vec, attention_mask, outputs = self._encode(input_ids, output_attentions=return_attentions)
        vec = self.dropout(vec)
        logits = self.classifier(vec).squeeze(-1)  # (bsz)
        prob = torch.sigmoid(logits).unsqueeze(-1)  # (bsz,1) to be consistent with CodeBERT prob[:,0]
        if labels is not None:
            labels = labels.float()
            # match CodeBERT's custom BCE on prob[:,0]
            pos = torch.log(prob[:, 0] + 1e-10) * labels
            neg = torch.log(1 - prob[:, 0] + 1e-10) * (1 - labels)
            loss = -(pos + neg).mean()
            if return_attentions:
                return loss, prob, outputs.encoder_attentions, attention_mask
            return loss, prob
        else:
            if return_attentions:
                return prob, outputs.encoder_attentions, attention_mask
            return prob
