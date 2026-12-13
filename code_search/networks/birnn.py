from types import SimpleNamespace
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

class RNNEncoder(nn.Module):
    """Lightweight BiRNN encoder tailored for code retrieval."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        pad_token_id: int,
        bidirectional: bool = True,
        pooling: str = "mean",
    ):
        super().__init__()
        self.pad_token_id = pad_token_id
        self.pooling = (pooling or "mean").lower()
        self.weighted_pooling = "weighted" in self.pooling

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
            padding_idx=self.pad_token_id,
        )
        self.dropout = dropout
        self.bidirectional = bidirectional
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.rnn = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
            batch_first=True,
        )

        self.output_dim = hidden_size * (2 if bidirectional else 1)
        if self.weighted_pooling:
            weight_input_dim = embed_dim if self.pooling == "weighted_input" else self.output_dim
            self.weight_layer = nn.Linear(weight_input_dim, 1, bias=False)
        else:
            self.weight_layer = None

        self._init_parameters()

    def _init_parameters(self):
        nn.init.xavier_uniform_(self.embedding.weight)
        if self.embedding.padding_idx is not None:
            with torch.no_grad():
                self.embedding.weight[self.embedding.padding_idx].zero_()

        for name, param in self.rnn.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.constant_(param, 0)

        if self.weight_layer is not None:
            nn.init.xavier_uniform_(self.weight_layer.weight)

    def forward(
        self,
        tokens: torch.Tensor,
        tokens_mask: Optional[torch.Tensor] = None,
        tokens_len: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if tokens_mask is None:
            tokens_mask = tokens.ne(self.pad_token_id)
        if tokens_len is None:
            tokens_len = tokens_mask.long().sum(dim=-1)

        valid_lengths = torch.clamp(tokens_len, min=1)

        embeddings = self.embedding(tokens)
        if self.dropout:
            embeddings = F.dropout(embeddings, p=self.dropout, training=self.training)

        packed = pack_padded_sequence(
            embeddings,
            valid_lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_outputs, _ = self.rnn(packed)
        outputs, _ = pad_packed_sequence(packed_outputs, batch_first=True, total_length=tokens.size(1))

        if self.pooling == "mean":
            outputs = outputs * tokens_mask.unsqueeze(-1)
            representation = outputs.sum(dim=1) / tokens_len.clamp(min=1).unsqueeze(-1)
        elif self.pooling == "max":
            mask = tokens_mask.unsqueeze(-1)
            outputs = outputs.masked_fill(~mask, float("-inf"))
            representation = outputs.max(dim=1).values
        elif self.pooling == "last":
            gather_index = (tokens_len - 1).clamp(min=0)
            representation = outputs[torch.arange(outputs.size(0), device=outputs.device), gather_index]
        elif self.pooling == "cls":
            representation = outputs[:, 0, :]
        elif self.weight_layer is not None:
            if self.pooling == "weighted_input":
                weights = self.weight_layer(embeddings).squeeze(-1)
            else:
                weights = self.weight_layer(outputs).squeeze(-1)
            weights = weights.masked_fill(~tokens_mask, float("-inf"))
            weights = torch.softmax(weights, dim=-1)
            representation = torch.bmm(weights.unsqueeze(1), outputs).squeeze(1)
        else:
            raise ValueError(f"Unsupported pooling strategy: {self.pooling}")

        # Zero-out representations for zero-length sequences to avoid spurious values.
        zero_length_mask = tokens_len.eq(0).unsqueeze(-1)
        if zero_length_mask.any():
            representation = representation.masked_fill(zero_length_mask, 0.0)

        return representation


class SearchModel(nn.Module):
    """BiRNN-based classifier that embeds concatenated query/code sequences."""

    def __init__(self, tokenizer, args):
        super().__init__()
        self.args = args
        self.tokenizer = tokenizer

        self.embedding_dim = getattr(args, "embedding_dim", 128)
        self.hidden_size = getattr(args, "rnn_hidden_size", 128)
        self.num_layers = getattr(args, "rnn_layers", 2)
        self.dropout = getattr(args, "rnn_dropout", 0.2)
        self.pooling = getattr(args, "rnn_pooling", "mean")

        self.pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        self.langs = getattr(args, "langs", ["python"])
        if not isinstance(self.langs, (list, tuple)) or len(self.langs) == 0:
            self.langs = ["python"]
        self.primary_lang = self.langs[0]

        self.src_encoders = nn.ModuleDict()
        for lang in self.langs:
            self.src_encoders[lang] = RNNEncoder(
                vocab_size=tokenizer.vocab_size,
                embed_dim=self.embedding_dim,
                hidden_size=self.hidden_size,
                num_layers=self.num_layers,
                dropout=self.dropout,
                pad_token_id=self.pad_token_id,
                bidirectional=True,
                pooling=self.pooling,
            )

        self.representation_dim = self.src_encoders[self.primary_lang].output_dim
        self.classifier = nn.Sequential(
            nn.Linear(self.representation_dim, self.representation_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.representation_dim, 2),
        )

        self.config = SimpleNamespace(hidden_size=self.representation_dim)

    def forward(
        self,
        source_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        lang: Optional[str] = None,
    ):
        if lang is None:
            lang = self.primary_lang
        if lang not in self.src_encoders:
            raise ValueError(f"Unsupported language '{lang}'. Available: {list(self.src_encoders.keys())}")

        tokens_mask = source_ids.ne(self.pad_token_id)
        tokens_len = tokens_mask.long().sum(dim=-1)

        sequence_vec = self.src_encoders[lang](source_ids, tokens_mask, tokens_len)

        features = F.dropout(sequence_vec, p=self.dropout, training=self.training)
        logits = self.classifier(features)

        if labels is not None:
            loss = F.cross_entropy(logits, labels)
            return loss, logits
        return logits
