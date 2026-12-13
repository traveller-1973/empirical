import torch
import torch.nn as nn


class RobertaClassificationHead(nn.Module):
    """Head for sentence-level classification tasks."""

    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.out_proj = nn.Linear(config.hidden_size, 2)

    def forward(self, x, **kwargs):
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.out_proj(x)
        return x


class SearchModel(nn.Module):
    def __init__(self, encoder, config, tokenizer, args):
        super(SearchModel, self).__init__()
        self.encoder = encoder
        self.config = config
        self.tokenizer = tokenizer
        self.classifier = RobertaClassificationHead(config)
        self.args = args

    def get_t5_vec(self, source_ids):
        attention_mask = source_ids.ne(self.tokenizer.pad_token_id)
        outputs = self.encoder(input_ids=source_ids, attention_mask=attention_mask,
                               labels=source_ids, decoder_attention_mask=attention_mask, output_hidden_states=True)
        hidden_states = outputs['decoder_hidden_states'][-1]
        positions = torch.arange(source_ids.size(1), device=source_ids.device)
        last_eos = torch.where(source_ids.eq(self.config.eos_token_id) & attention_mask, positions, -1).amax(dim=1)
        last_token = attention_mask.long().sum(dim=1).sub(1).clamp_min(0)
        last = torch.where(last_eos >= 0, last_eos, last_token)
        vec = hidden_states[torch.arange(hidden_states.size(0), device=hidden_states.device), last]
        return vec, hidden_states

    def forward(self, source_ids=None, labels=None):

        vec, _ = self.get_t5_vec(source_ids)

        logits = self.classifier(vec)  #nl和code配对的可能性

        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits, labels)
            return loss, logits
        else:
            return logits

    def output_t5_vec(self, source_ids=None):
        vec, _ = self.get_t5_vec(source_ids)
        return vec

    def output_hidden_states(self, source_ids=None):
        _, hidden_states = self.get_t5_vec(source_ids)
        return hidden_states
