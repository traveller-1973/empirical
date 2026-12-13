"""Shared training, evaluation and representation export."""

import argparse
import csv
from itertools import islice
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from .data import collator
from .models import (
    EMBEDDING_MODELS, MODELS, forward, load_checkpoint, load_model, output_scores,
    representations, save_checkpoint,
)


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return value


def arguments(task, task_root, action=None):
    parser = argparse.ArgumentParser()
    if action is None:
        parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--pretrained", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--input", type=Path, help="Training or evaluation split")
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-length", type=positive_int, default=512 if task == "defect" else 200)
    parser.add_argument("--batch-size", type=positive_int, default=32)
    parser.add_argument("--gradient-accumulation", type=positive_int, default=4)
    parser.add_argument("--epochs", type=positive_int, default=10)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--lora-r", type=positive_int, default=16)
    parser.add_argument("--lora-alpha", type=positive_int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--no-pretrain", action="store_true")
    if task == "defect":
        parser.add_argument("--lex-c", action=argparse.BooleanOptionalAction, default=True)
    else:
        parser.add_argument("--pool-size", type=positive_int)
        parser.add_argument("--positive-at", choices=("first", "diagonal"))
    if action == "attention":
        parser.add_argument("--index", type=int, default=0)
        parser.add_argument("--layer", type=int, default=-1)
        parser.add_argument("--head", type=int)
    args = parser.parse_args()
    args.task = task
    args.task_root = task_root
    if action is not None:
        args.action = action

    minimum = 2 if task == "defect" else 3
    if args.max_length < minimum:
        parser.error(f"--max-length must be at least {minimum}")
    if not 0 <= args.warmup_ratio < 1 or not 0 <= args.lora_dropout < 1 or args.learning_rate <= 0:
        parser.error("Learning rate must be positive and ratios must be in [0, 1)")
    if task == "search" and args.positive_at and not args.pool_size:
        parser.error("--positive-at requires --pool-size")
    if args.no_pretrain and args.model not in ("codebert", "codet5"):
        parser.error("--no-pretrain applies to CodeBERT and CodeT5")
    if args.action == "attention" and args.model not in ("codebert", "codet5"):
        parser.error("Attention export supports CodeBERT and CodeT5")

    suffix = ".jsonl" if task == "defect" else ".txt"
    if args.action == "train":
        args.input = args.input or task_root / "data" / f"train{suffix}"
        args.validation = args.validation or task_root / "data" / f"valid{suffix}"
    else:
        args.input = args.input or task_root / "data" / f"test{suffix}"
    if args.checkpoint is None:
        filename = "trainable.pt" if args.model in EMBEDDING_MODELS else "model.bin"
        args.checkpoint = task_root / "models" / "checkpoints" / args.model / filename
    elif args.action == "train" and args.checkpoint.is_dir():
        filename = "trainable.pt" if args.model in EMBEDDING_MODELS else "model.bin"
        args.checkpoint /= filename
    if args.action == "train" and args.model in EMBEDDING_MODELS and args.checkpoint.name != "trainable.pt":
        parser.error("Use trainable.pt as the checkpoint filename for embedding models.")
    return args


def dataset(args, read_records, path, training=False):
    if args.task == "defect":
        rows = read_records(path, lex_c=args.lex_c and not training)
    else:
        options = {} if training else {"pool_size": args.pool_size, "positive_at": args.positive_at}
        rows = read_records(path, **options)
    if not rows:
        raise ValueError(f"No examples in {path}")
    return rows


def make_loader(args, tokenizer, records, shuffle=False):
    return DataLoader(
        records, batch_size=args.batch_size, shuffle=shuffle,
        collate_fn=collator(tokenizer, args.max_length, query_limit=50),
    )


@torch.inference_mode()
def predict(args, model, loader):
    model.eval()
    scores, predictions = [], []
    for ids, mask, _ in loader:
        output = forward(args, model, ids.to(args.device), mask.to(args.device))
        batch_scores, batch_predictions = output_scores(args, output)
        scores.extend(batch_scores.float().tolist())
        predictions.extend(batch_predictions.tolist())
    return scores, predictions


def train(args, model, train_loader, valid_loader, valid_records, metrics):
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate)
    total_steps = math.ceil(len(train_loader) / args.gradient_accumulation) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(total_steps * args.warmup_ratio), total_steps,
    )
    best = -math.inf
    for epoch in range(1, args.epochs + 1):
        model.train()
        batches = iter(train_loader)
        loss_sum = 0.0
        while window := list(islice(batches, args.gradient_accumulation)):
            examples = sum(len(ids) for ids, _, _ in window)
            optimizer.zero_grad(set_to_none=True)
            for ids, mask, labels in window:
                loss, _ = forward(
                    args, model, ids.to(args.device), mask.to(args.device), labels.to(args.device),
                )
                scaled_loss = loss * (len(ids) / examples)
                scaled_loss.backward()
                loss_sum += float(loss.detach()) * len(ids)
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            scheduler.step()

        scores, predictions = predict(args, model, valid_loader)
        result = metrics(valid_records, scores, predictions)
        print(json.dumps({
            "epoch": epoch,
            "training_loss": loss_sum / len(train_loader.dataset),
            **result,
        }), flush=True)
        score = result.get("mrr")
        if score is None:
            score = result["accuracy"]
        if score > best:
            save_checkpoint(args, model)
            best = score


def write_predictions(path, records, scores, predictions):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["id", "label", "score", "prediction"]
    if "query_id" in records[0]:
        fields.insert(1, "query_id")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row, score, prediction in zip(records, scores, predictions):
            values = {key: row[key] for key in fields if key in row}
            writer.writerow(dict(values, score=score, prediction=prediction))


def load_for_inference(args):
    model, tokenizer = load_model(args)
    load_checkpoint(args, model)
    return model.to(args.device).eval(), tokenizer


def run(task, task_root, read_records, metrics):
    args = arguments(task, task_root)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    records = dataset(args, read_records, args.input, training=args.action == "train")
    if args.action == "train":
        model, tokenizer = load_model(args)
        valid = dataset(args, read_records, args.validation)
        train(
            args, model.to(args.device), make_loader(args, tokenizer, records, shuffle=True),
            make_loader(args, tokenizer, valid), valid, metrics,
        )
    else:
        model, tokenizer = load_for_inference(args)
        scores, predictions = predict(args, model, make_loader(args, tokenizer, records))
        print(json.dumps(metrics(records, scores, predictions)))
        if args.output:
            write_predictions(args.output, records, scores, predictions)


@torch.inference_mode()
def export_embeddings(args, read_records):
    records = dataset(args, read_records, args.input)
    model, tokenizer = load_for_inference(args)
    batches = []
    for ids, mask, _ in make_loader(args, tokenizer, records):
        vectors = representations(args, model, ids.to(args.device), mask.to(args.device))
        batches.append(vectors.float().cpu().numpy())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output, embeddings=np.concatenate(batches),
        ids=[record["id"] for record in records],
        labels=[record["label"] for record in records],
    )
