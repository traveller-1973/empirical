# An Empirical Study of Data Poisoning Attacks on DL-based Code Models

Wenjie Liu, Gong Chen, and Xiaoyuan Xie

This repository contains model training, evaluation, and analysis code for code defect detection and code search.

## Quick start

The plotting scripts supply the values for Figures 5 and 6. Run the following commands from the repository root to generate both figures as PDFs and PNGs.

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

Download the datasets and prepare the splits before running model training or evaluation. The task guides describe the expected input formats.

| Task | Dataset | Prepared input files |
| --- | --- | --- |
| [Code defect detection](code_defect_detection/README.md) | [Devign](https://github.com/microsoft/CodeXGLUE/tree/main/Code-Code/Defect-detection#download-and-preprocess) | `code_defect_detection/data/{train,valid,test}.jsonl` |
| [Code search](code_search/README.md) | [CSN-Python](https://github.com/microsoft/CodeBERT/tree/master/GraphCodeBERT/codesearch#data-preprocess) | `code_search/data/{train,valid,test}.txt` |

In the paths below, `<task>` is either `code_defect_detection` or `code_search`. Pass `--task defect` or `--task search` to run a single task.

Supply the pretrained model files or tokenizer from a local snapshot before training or evaluation. Save them under `<task>/models/pretrained/`.

| Model | Directory inside `pretrained/` |
| --- | --- |
| BiRNN | `codebert/` (tokenizer) |
| CodeBERT | `codebert/` |
| CodeT5 | `codet5/` |
| Qwen3-Embedding-4B | `qwen/` |
| jina-embeddings-v4 | `jina/` |
| Llama-NV-Embed-Reasoning-3B | `llama/` |

## RQ1: How do different levels of triggers affect attack effectiveness?

The metrics command reads CSVs from earlier evaluations. Supply those files for each level (`token`, `sentence`, and `block`) before running it.

| Task | Input files for each `<level>` | Required columns |
| --- | --- | --- |
| Code defect detection | `code_defect_detection/outputs/rq1/<level>/baseline.csv` and `predictions.csv` in the same directory | `id` and `prediction` in both files. The files must contain the same sample IDs. |
| Code search | `code_search/outputs/rq1/<level>/ranks.csv` | `rank` and `candidate_count` |

The defect evaluation command can export prediction CSVs with `--output`. For code search, supply the ranks recorded for the candidate pools. [Defect evaluation command](code_defect_detection/README.md#train-and-evaluate)

```sh
python run_rq.py rq1 --stage metrics
```

The command prints attack success rate (ASR) for defect detection and average normalized rank (ANR) for code search. Run `python run_rq.py rq1` to calculate the metrics and draw the poisoning-ratio plots together.

## RQ2: How do different trigger generation strategies affect attack effectiveness?

Supply two embedding archives from earlier evaluations, `fixed.npz` and `rule_based.npz`, in `<task>/outputs/rq2/codebert/<level>/` for each level. The task-level export commands generate `.npz` files containing an array named `embeddings` from an evaluation split and a checkpoint. [Defect embedding export](code_defect_detection/README.md#visualization-and-analysis) · [Code search embedding export](code_search/README.md#visualization-and-analysis)

```sh
python run_rq.py rq2
```

The command writes t-SNE plots (`tsne.pdf`, `tsne.png`), point coordinates (`tsne.tsv`), and cosine similarity statistics (`tsne.json`) beside the input files. To use BiRNN or CodeT5, pass `--model birnn` or `--model codet5` and substitute that model name in the input path.

## RQ3: How do different trigger designs perform on different code model architectures?

The baseline run covers BiRNN, CodeBERT, CodeT5, and the randomly initialized CodeBERT and CodeT5 variants.

| Command | Input you supply | Output generated |
| --- | --- | --- |
| `python run_rq.py rq3` | Dataset splits and local model files from [Data and model setup](#data-and-model-setup) | Accuracy and MRR in the terminal. Checkpoints at `<task>/models/checkpoints/<model>/model.bin`. |
| `python run_rq.py rq3 --stage metrics` | Earlier evaluation results in `<task>/outputs/rq3/<model>/` using the [RQ1 CSV formats](#rq1-how-do-different-levels-of-triggers-affect-attack-effectiveness) | ASR and ANR by model in the terminal. |

Use `codebert-scratch` and `codet5-scratch` as the model names for the randomly initialized variants. To start with one model on one task, run `python run_rq.py rq3 --task defect --model codebert`.

## RQ4: How do different trigger designs perform on code LLMs?

The baseline run trains a classification head and rank-16 LoRA adapters for Qwen3-Embedding-4B, jina-embeddings-v4, and Llama-NV-Embed-Reasoning-3B.

| Command | Input you supply | Output generated |
| --- | --- | --- |
| `python run_rq.py rq4` | Dataset splits and local model files from [Data and model setup](#data-and-model-setup) | Accuracy and MRR in the terminal. Checkpoints at `<task>/models/checkpoints/<model>/trainable.pt`. |
| `python run_rq.py rq4 --stage metrics` | Earlier evaluation results in `<task>/outputs/rq4/<model>/` using the [RQ1 CSV formats](#rq1-how-do-different-levels-of-triggers-affect-attack-effectiveness) | ASR and ANR by model in the terminal. |

The model names are `qwen`, `jina`, and `llama`. RQ3 and RQ4 also accept `--stage train` or `--stage evaluate`. The task-specific commands support custom paths through `--input`, `--pretrained`, and `--checkpoint`. See the [defect detection guide](code_defect_detection/README.md) and the [code search guide](code_search/README.md).
