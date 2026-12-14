# An Empirical Study of Data Poisoning Attacks on DL-based Code Models

Wenjie Liu, Gong Chen, and Xiaoyuan Xie

This repository contains model training, evaluation, and analysis code for code defect detection and code search.

## Quick start

From the repository root, redraw Figures 5 and 6 using the results recorded in the plotting scripts.

```sh
python -m pip install 'matplotlib>=3.7'
python run_rq.py rq1 --stage plots
```

| Figure | Generated PDF |
| --- | --- |
| Figure 5 · Code defect detection | `code_defect_detection/outputs/rq1/asr_poison_ratio.pdf` |
| Figure 6 · Code search | `code_search/outputs/rq1/anr_poison_ratio.pdf` |

## Data and model setup

Install the full dependencies for training, evaluation, and embedding analysis.

```sh
python -m pip install -r requirements.txt
```

| Task | Dataset | Default training, validation, and test files |
| --- | --- | --- |
| [Code defect detection](code_defect_detection/README.md) | [Devign](https://github.com/microsoft/CodeXGLUE/tree/main/Code-Code/Defect-detection#download-and-preprocess) | `code_defect_detection/data/{train,valid,test}.jsonl` |
| [Code search](code_search/README.md) | [CSN-Python](https://github.com/microsoft/CodeBERT/tree/master/GraphCodeBERT/codesearch#data-preprocess) | `code_search/data/{train,valid,test}.txt` |

The task READMEs describe the expected input formats. In the paths below, `<task>` is either `code_defect_detection` or `code_search`. Pass `--task defect` or `--task search` to run a single task.

For training and evaluation, place the local model files under `<task>/models/pretrained/`.

| Model | Directory inside `pretrained/` |
| --- | --- |
| BiRNN | `codebert/` (tokenizer) |
| CodeBERT | `codebert/` |
| CodeT5 | `codet5/` |
| Qwen3-Embedding-4B | `qwen/` |
| jina-embeddings-v4 | `jina/` |
| Llama-NV-Embed-Reasoning-3B | `llama/` |

## RQ1: How do different levels of triggers affect attack effectiveness?

Place saved results for each level (`token`, `sentence`, and `block`) in the following locations.

| Task | Input files for each `<level>` | Required columns |
| --- | --- | --- |
| Code defect detection | `code_defect_detection/outputs/rq1/<level>/baseline.csv` and `predictions.csv` in the same directory | `id` and `prediction` in both files. The files must contain the same sample IDs. |
| Code search | `code_search/outputs/rq1/<level>/ranks.csv` | `rank` and `candidate_count` |

```sh
python run_rq.py rq1 --stage metrics
```

The command prints attack success rate (ASR) for defect detection and average normalized rank (ANR) for code search. Run `python run_rq.py rq1` to calculate the metrics and draw the poisoning-ratio plots together.

## RQ2: How do different trigger generation strategies affect attack effectiveness?

Place the two saved embedding files, `fixed.npz` and `rule_based.npz`, in `<task>/outputs/rq2/codebert/<level>/` for each level. Each file contains an array named `embeddings`.

```sh
python run_rq.py rq2
```

The command writes t-SNE plots (`tsne.pdf`, `tsne.png`), point coordinates (`tsne.tsv`), and cosine similarity statistics (`tsne.json`) beside the input files. To use BiRNN or CodeT5, pass `--model birnn` or `--model codet5` and substitute that model name in the input path.

## RQ3: How do different trigger designs perform on different code model architectures?

Use the dataset splits and model directories from [Data and model setup](#data-and-model-setup). The baseline run covers BiRNN, CodeBERT, CodeT5, and the randomly initialized CodeBERT and CodeT5 variants.

| Run | Command | Output |
| --- | --- | --- |
| Train and evaluate the baselines | `python run_rq.py rq3` | Accuracy, MRR, and `models/checkpoints/<model>/model.bin` in each task directory |
| Summarize saved results from `<task>/outputs/rq3/<model>/` using the [RQ1 CSV formats](#rq1-how-do-different-levels-of-triggers-affect-attack-effectiveness) | `python run_rq.py rq3 --stage metrics` | ASR and ANR by model |

Use `codebert-scratch` and `codet5-scratch` as the model names for the randomly initialized variants. To start with one model on one task, run `python run_rq.py rq3 --task defect --model codebert`.

## RQ4: How do different trigger designs perform on code LLMs?

Use the same task data and the Qwen3-Embedding-4B, jina-embeddings-v4, and Llama-NV-Embed-Reasoning-3B model directories. The baseline run trains a classification head and rank-16 LoRA adapters for each model.

| Run | Command | Output |
| --- | --- | --- |
| Train and evaluate the baselines | `python run_rq.py rq4` | Accuracy, MRR, and `models/checkpoints/<model>/trainable.pt` in each task directory |
| Summarize saved results from `<task>/outputs/rq4/<model>/` using the [RQ1 CSV formats](#rq1-how-do-different-levels-of-triggers-affect-attack-effectiveness) | `python run_rq.py rq4 --stage metrics` | ASR and ANR by model |

The model names are `qwen`, `jina`, and `llama`. RQ3 and RQ4 also accept `--stage train` or `--stage evaluate`. The task-specific commands support custom paths through `--input`, `--pretrained`, and `--checkpoint`. See the [defect detection guide](code_defect_detection/README.md) and the [code search guide](code_search/README.md).
