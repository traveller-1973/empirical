"""Export encoder self-attention for a selected example."""

import numpy as np
import torch

from .runner import dataset, load_for_inference, make_loader
from .visualization import plot_attention


@torch.inference_mode()
def export_attention(args, read_records):
    records = dataset(args, read_records, args.input)
    if not 0 <= args.index < len(records):
        raise IndexError("The requested example is outside the input split.")
    model, tokenizer = load_for_inference(args)
    ids, mask, _ = next(iter(make_loader(args, tokenizer, [records[args.index]])))
    ids = ids.to(args.device)
    mask = mask.to(args.device)

    if args.model == "codebert":
        backbone = model.encoder if args.task == "defect" else model
        outputs = backbone.roberta(
            input_ids=ids, attention_mask=mask, output_attentions=True, return_dict=True,
        )
    else:
        outputs = model.encoder.get_encoder()(
            input_ids=ids, attention_mask=mask, output_attentions=True, return_dict=True,
        )

    heads = outputs.attentions[args.layer][0].float()
    matrix = (heads.mean(dim=0) if args.head is None else heads[args.head]).cpu().numpy()
    tokens = tokenizer.convert_ids_to_tokens(ids[0].tolist())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output.with_suffix(".npz"), attention=matrix, tokens=tokens)
    plot_attention(matrix, tokens, args.output)
