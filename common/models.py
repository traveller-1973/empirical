"""Load local backbones and adapt the original task model interfaces."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from transformers import AutoModel, AutoTokenizer, RobertaForSequenceClassification
from transformers import T5Config, T5ForConditionalGeneration

MODELS = ("birnn", "codebert", "codet5", "qwen", "jina", "llama")
EMBEDDING_MODELS = ("qwen", "jina", "llama")


def load_model(args):
    name = args.model
    task = args.task
    default_source = "codebert" if name == "birnn" else name
    base = args.pretrained or args.task_root / "models" / "pretrained" / default_source
    args.model_name_or_path = str(base.resolve())
    args.jina_task = "code"
    args.dropout_probability = 0.2 if name == "birnn" else 0.1
    args.use_lora = True
    args.do_train = args.action == "train"
    args.lora_weights_path = None

    tokenizer = AutoTokenizer.from_pretrained(
        str((args.tokenizer or base).resolve()), local_files_only=True,
        trust_remote_code=name in ("jina", "llama"), revision=args.revision,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if name == "jina":
        from .jina import ExperimentModel

        return ExperimentModel(args), tokenizer

    if name == "llama":
        from .llama import ExperimentModel

        return ExperimentModel(args), tokenizer

    if task == "defect":
        from code_defect_detection.networks import birnn, codebert, codet5
    else:
        from code_search.networks import birnn, codet5

    if name == "birnn":
        model = birnn.Model(None, tokenizer, args) if task == "defect" else birnn.SearchModel(tokenizer, args)
        return model, tokenizer

    if name == "qwen":
        if task == "defect":
            from code_defect_detection.networks.qwen import Model
        else:
            from code_search.networks.qwen import SearchModel as Model

        if args.checkpoint and (args.checkpoint / "lora_adapter").is_dir():
            args.lora_weights_path = str(args.checkpoint / "lora_adapter")
        encoder = AutoModel.from_pretrained(
            args.model_name_or_path, local_files_only=True, revision=args.revision,
            dtype=getattr(torch, args.dtype),
        )
        return Model(encoder, encoder.config, tokenizer, args), tokenizer

    backend = {"attn_implementation": "eager"} if args.action == "attention" else {}
    if name == "codebert":
        source = args.model_name_or_path
        native_checkpoint = task == "search" and is_pretrained_directory(args.checkpoint)
        if native_checkpoint:
            source = str(args.checkpoint.resolve())
        config = RobertaForSequenceClassification.config_class.from_pretrained(
            source, local_files_only=True, num_labels=1 if task == "defect" else 2,
        )
        if args.no_pretrain and not native_checkpoint:
            for key, value in backend.items():
                setattr(config, f"_{key}", value)
            encoder = RobertaForSequenceClassification(config)
        else:
            encoder = RobertaForSequenceClassification.from_pretrained(
                source, config=config, local_files_only=True, **backend,
            )
        model = codebert.Model(encoder, config, tokenizer, args) if task == "defect" else encoder
        return model, tokenizer

    config = T5Config.from_pretrained(args.model_name_or_path, local_files_only=True)
    if args.no_pretrain:
        for key, value in backend.items():
            setattr(config, f"_{key}", value)
        encoder = T5ForConditionalGeneration(config)
    else:
        encoder = T5ForConditionalGeneration.from_pretrained(
            args.model_name_or_path, config=config, local_files_only=True, **backend,
        )
    model = codet5.Model(encoder, config, tokenizer, args) if task == "defect" else codet5.SearchModel(
        encoder, config, tokenizer, args,
    )
    return model, tokenizer


def is_pretrained_directory(path):
    return path is not None and (path / "config.json").is_file() and any(
        (path / name).is_file() for name in (
            "model.safetensors", "pytorch_model.bin",
            "model.safetensors.index.json", "pytorch_model.bin.index.json",
        )
    )


def forward(args, model, ids, mask, labels=None):
    if args.model in ("jina", "llama", "qwen"):
        return model(ids, attention_mask=mask, labels=labels)
    if args.task == "search" and args.model == "codebert":
        result = model(input_ids=ids, attention_mask=mask, labels=labels, return_dict=True)
        return result.logits if labels is None else (result.loss, result.logits)
    return model(ids, labels=labels)


def representations(args, model, ids, mask):
    if args.model in ("jina", "llama"):
        return model.encoder(ids, mask)
    if args.model == "birnn":
        if args.task == "defect":
            return model.encoder(ids, mask)[0].squeeze(1)
        return model.src_encoders[model.primary_lang](ids, mask)
    if args.model == "codebert":
        encoder = model.encoder if args.task == "defect" else model
        return encoder.roberta(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0]
    if args.model == "codet5":
        if args.task == "defect":
            return model._encode(ids)[0]
        return model.get_t5_vec(ids)[0]
    if args.task == "search":
        return model.get_qwen_vec(ids, attention_mask=mask)[0]
    from code_defect_detection.networks.qwen import last_token_pool

    hidden = model.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
    return last_token_pool(hidden, mask)


def output_scores(args, scores):
    if args.task == "search":
        return scores[:, 1], scores.argmax(dim=-1)
    scores = scores.reshape(-1)
    if args.model in ("jina", "llama"):
        scores = scores.sigmoid()
    return scores, scores.gt(0.5).long()


def save_checkpoint(args, model):
    path = args.checkpoint
    path.parent.mkdir(parents=True, exist_ok=True)
    if args.model in EMBEDDING_MODELS:
        parameters = model.state_dict(keep_vars=True)
        state = {name: value.detach().cpu() for name, value in parameters.items() if value.requires_grad}
    else:
        state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            torch.save(state, stream)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def load_checkpoint(args, model):
    path = args.checkpoint
    if path.is_dir():
        if args.model == "qwen" and args.lora_weights_path:
            state = torch.load(path / "classifier.bin", map_location="cpu", weights_only=True)
            model.classifier.load_state_dict(state)
            return
        if args.task == "search" and args.model == "codebert" and is_pretrained_directory(path):
            return
        for filename in ("trainable.pt", "model.bin", "pytorch_model.bin"):
            candidate = path / filename
            if candidate.is_file():
                path = candidate
                break
    state = torch.load(path, map_location="cpu", weights_only=True)
    if path.name == "trainable.pt":
        expected = {name for name, value in model.named_parameters() if value.requires_grad}
        if set(state) != expected:
            raise ValueError("Checkpoint parameter names do not match the model and LoRA configuration.")
        model.load_state_dict(state, strict=False)
    else:
        model.load_state_dict(state)
