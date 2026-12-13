"""JSONL input and the sequence layouts used by the two tasks."""

import json

import torch


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def binary_label(value):
    if value in (0, 1, "0", "1"):
        return int(value)
    raise ValueError(f"Expected a binary label, got {value!r}")


def collator(tokenizer, max_length, query_limit=None):
    start = tokenizer.cls_token_id
    if start is None:
        start = tokenizer.bos_token_id
    if start is None:
        start = tokenizer.eos_token_id
    end = tokenizer.sep_token_id
    if end is None:
        end = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = end
    if start is None or end is None:
        raise ValueError("The tokenizer must define beginning and end tokens.")

    if not tokenizer.is_fast:
        def tokenize(texts):
            return [
                tokenizer.encode(text, add_special_tokens=False, verbose=False)
                for text in texts
            ]
    else:
        def tokenize(texts):
            return tokenizer(
                texts, add_special_tokens=False, verbose=False,
                return_attention_mask=False, return_token_type_ids=False,
            )["input_ids"]

    def collate(records):
        codes = tokenize([row["code"] for row in records])
        if "query" in records[0]:
            queries = tokenize([row["query"] for row in records])
            sequences = []
            for query, code in zip(queries, codes):
                if query_limit is not None:
                    query = query[:query_limit]
                while len(query) + len(code) > max_length - 3:
                    (query if len(query) > len(code) else code).pop()
                sequences.append([start, *query, end, *code, end])
        else:
            sequences = [[start, *code[:max_length - 2], end] for code in codes]
        width = max(map(len, sequences))
        ids = [seq + [pad] * (width - len(seq)) for seq in sequences]
        mask = [[True] * len(seq) + [False] * (width - len(seq)) for seq in sequences]
        labels = [row["label"] for row in records]
        return torch.tensor(ids), torch.tensor(mask), torch.tensor(labels)

    return collate
