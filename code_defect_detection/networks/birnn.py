# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
import torch
import torch.nn as nn


class BiRNNEncoder(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_size=128, num_layers=2, dropout=0.1, pad_idx=1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=True,
        )
        self.out_dim = hidden_size * 2
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids, attention_mask=None):
        x = self.embedding(input_ids)
        if attention_mask is not None:
            lengths = attention_mask.sum(dim=1).detach().cpu()
            packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
            packed_output, _ = self.lstm(packed)
            x, _ = nn.utils.rnn.pad_packed_sequence(packed_output, batch_first=True)

            mask = attention_mask[:, : x.size(1)].unsqueeze(-1).type_as(x)
            summed = (x * mask).sum(dim=1)
            denom = mask.sum(dim=1).clamp_min(1e-9)
            last = summed / denom
        else:
            x, _ = self.lstm(x)
            last = torch.mean(x, 1)

        last = self.dropout(last)
        return (last.unsqueeze(1),)


class Model(nn.Module):
    """包装与 CodeBert/Model 相同接口：
    - forward(input_ids, labels=None) -> (loss, prob) 或 prob
    - 内部使用 BiLSTM 编码，然后线性层得到二分类 logits
    """

    def __init__(self, encoder_config, tokenizer, args):
        super().__init__()
        self.tokenizer = tokenizer
        self.args = args

        vocab_size = len(tokenizer)
        pad_idx = tokenizer.pad_token_id if getattr(tokenizer, 'pad_token_id', None) is not None else 1
        embed_dim = getattr(args, 'embed_dim', 128)
        hidden_size = getattr(args, 'hidden_size', 128)
        num_layers = getattr(args, 'num_layers', 2)
        dropout = getattr(args, 'dropout_probability', 0.2)

        self.encoder = BiRNNEncoder(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            pad_idx=pad_idx,
        )
        self.classifier = nn.Linear(self.encoder.out_dim, 1)
        self.dropout = nn.Dropout(dropout)
        self.apply(self._init_weights)

    def forward(self, input_ids=None, labels=None):
        # 与 CodeBert 的 Model 对齐：encoder 返回 tuple，第一个为特征
        outputs = self.encoder(input_ids, attention_mask=input_ids.ne(self.encoder.embedding.padding_idx))
        features = outputs[0].squeeze(1)  # [B, hidden*2]
        features = self.dropout(features)
        logits = self.classifier(features)  # [B, 1]
        prob = torch.sigmoid(logits)

        if labels is not None:
            labels = labels.float()
            # 使用与 CodeBert 一致的 logloss 写法
            loss = torch.log(prob[:, 0] + 1e-10) * labels + torch.log((1 - prob)[:, 0] + 1e-10) * (1 - labels)
            loss = -loss.mean()
            return loss, prob
        else:
            return prob

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.xavier_uniform_(module.weight)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.LSTM):
            for name, param in module.named_parameters():
                if 'weight' in name:
                    nn.init.xavier_uniform_(param)
                elif 'bias' in name:
                    nn.init.zeros_(param)
