# An Empirical Study of Data Poisoning Attacks on DL-based Code Models

Wenjie Liu, Gong Chen, and Xiaoyuan Xie

## Setup

| Task | Dataset | Evaluation |
| --- | --- | --- |
| [Code defect detection](code_defect_detection/README.md) | [Devign](https://github.com/microsoft/CodeXGLUE/tree/main/Code-Code/Defect-detection#download-and-preprocess) | Accuracy, paired prediction changes (ASR) |
| [Code search](code_search/README.md) | [CSN-Python](https://github.com/microsoft/CodeBERT/tree/master/GraphCodeBERT/codesearch#data-preprocess) | Mean reciprocal rank (MRR), average normalized rank (ANR) |

Run the commands from this directory after installing the Python dependencies.

```sh
python -m pip install -r requirements.txt
```

Each task has its own `data/`, `models/pretrained/`, `models/checkpoints/`, and `visualization/` directories. The shared code in `common/` provides batching, training, checkpoint I/O, and embedding analysis. BiRNN uses the CodeBERT tokenizer. CodeBERT and CodeT5 support pretrained initialization and random initialization with `--no-pretrain`. The three embedding models use a frozen backbone, a classification head, and rank-16 LoRA. Jina also uses its pretrained code adapter.

| `--model` | Path relative to the task directory | Backbone or tokenizer |
| --- | --- | --- |
| `birnn` | `models/pretrained/codebert/` | CodeBERT tokenizer |
| `codebert` | `models/pretrained/codebert/` | CodeBERT |
| `codet5` | `models/pretrained/codet5/` | CodeT5 |
| `qwen` | `models/pretrained/qwen/` | Qwen3-Embedding-4B |
| `jina` | `models/pretrained/jina/` | jina-embeddings-v4 |
| `llama` | `models/pretrained/llama/` | Llama-NV-Embed-Reasoning-3B |

Use `--pretrained` and `--tokenizer` to select other local directories. The Qwen entry point also accepts a local Qwen3-Embedding-0.6B backbone. Checkpoints default to `models/checkpoints/<model>/model.bin` for BiRNN, CodeBERT, and CodeT5, or `models/checkpoints/<model>/trainable.pt` for the embedding models. `--checkpoint` selects a specific file. Evaluation also accepts a checkpoint directory containing a model state, a CodeBERT search checkpoint saved with `save_pretrained`, or a Qwen checkpoint with `lora_adapter/` and `classifier.bin`.

## RQ1 — Trigger level

Compare token-, sentence-, and block-level results from saved experiment outputs. For defect detection, the `baseline.csv` and `predictions.csv` files contain matching `id` values and a `prediction` column. For code search, `ranks.csv` contains `rank` and `candidate_count`.

```sh
for level in token sentence block; do
  printf '\n%s\n' "$level"
  python -m code_defect_detection.metrics \
    "code_defect_detection/outputs/rq1/$level/baseline.csv" \
    "code_defect_detection/outputs/rq1/$level/predictions.csv"
  python -m code_search.metrics "code_search/outputs/rq1/$level/ranks.csv"
done
```

Plot the recorded poisoning-ratio results from the experimental setup (Figures 5 and 6).

```sh
python -m code_defect_detection.visualization.plot_asr_poison_ratio \
  --output code_defect_detection/outputs/rq1/asr_poison_ratio
python -m code_search.visualization.plot_anr_poison_ratio \
  --output code_search/outputs/rq1/anr_poison_ratio
```

## RQ2 — Trigger generation strategy

Compare the fixed and rule-based strategies using saved `.npz` archives with the `embeddings` key. The commands produce t-SNE plots, coordinates, and mean pairwise cosine similarity for each group. Place the archives under the directory for the model and trigger level being compared.

```sh
model=codebert
for task in code_defect_detection code_search; do
  for level in token sentence block; do
    results="$task/outputs/rq2/$model/$level"
    python -m "$task.visualization.plot_embeddings" \
      --group Fixed "$results/fixed.npz" embeddings \
      --group Rule-based "$results/rule_based.npz" embeddings \
      --output "$results/tsne"
  done
done
```

## RQ3 — Architecture and pretraining

Train and evaluate the BiRNN, CodeBERT, and CodeT5 baselines. The code search commands use the fixed-size candidate pools described in the [task README](code_search/README.md).

```sh
for model in birnn codebert codet5; do
  python -m code_defect_detection.run train --model "$model"
  python -m code_defect_detection.run evaluate --model "$model"
  python -m code_search.run train --model "$model" --pool-size 1000 --positive-at first
  python -m code_search.run evaluate --model "$model" --pool-size 1000 --positive-at diagonal
done
```

Repeat the CodeBERT and CodeT5 runs with random initialization and save them to separate checkpoint paths.

```sh
for model in codebert codet5; do
  defect_checkpoint="code_defect_detection/models/checkpoints/$model-scratch/model.bin"
  search_checkpoint="code_search/models/checkpoints/$model-scratch/model.bin"
  python -m code_defect_detection.run train --model "$model" --no-pretrain \
    --checkpoint "$defect_checkpoint"
  python -m code_defect_detection.run evaluate --model "$model" --no-pretrain \
    --checkpoint "$defect_checkpoint"
  python -m code_search.run train --model "$model" --no-pretrain \
    --checkpoint "$search_checkpoint" --pool-size 1000 --positive-at first
  python -m code_search.run evaluate --model "$model" --no-pretrain \
    --checkpoint "$search_checkpoint" --pool-size 1000 --positive-at diagonal
done
```

Compare the saved ASR and ANR results across architectures and initialization settings using the CSV formats in RQ1.

```sh
for model in birnn codebert codet5 codebert-scratch codet5-scratch; do
  printf '\n%s\n' "$model"
  python -m code_defect_detection.metrics \
    "code_defect_detection/outputs/rq3/$model/baseline.csv" \
    "code_defect_detection/outputs/rq3/$model/predictions.csv"
  python -m code_search.metrics "code_search/outputs/rq3/$model/ranks.csv"
done
```

## RQ4 — Code embedding models

Train and evaluate the task adapters for Qwen3-Embedding-4B, jina-embeddings-v4, and Llama-NV-Embed-Reasoning-3B. The training commands use rank-16 LoRA and an effective batch size of 128.

```sh
for model in qwen jina llama; do
  python -m code_defect_detection.run train --model "$model" \
    --dtype bfloat16 --batch-size 4 --gradient-accumulation 32
  python -m code_defect_detection.run evaluate --model "$model" \
    --dtype bfloat16 --batch-size 4
  python -m code_search.run train --model "$model" \
    --dtype bfloat16 --batch-size 4 --gradient-accumulation 32 \
    --pool-size 1000 --positive-at first
  python -m code_search.run evaluate --model "$model" \
    --dtype bfloat16 --batch-size 4 --pool-size 1000 --positive-at diagonal
done
```

Calculate ASR and ANR from the saved experiment outputs for each model using the CSV formats in RQ1.

```sh
for model in qwen jina llama; do
  printf '\n%s\n' "$model"
  python -m code_defect_detection.metrics \
    "code_defect_detection/outputs/rq4/$model/baseline.csv" \
    "code_defect_detection/outputs/rq4/$model/predictions.csv"
  python -m code_search.metrics "code_search/outputs/rq4/$model/ranks.csv"
done
```
