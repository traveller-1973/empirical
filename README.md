# An Empirical Study of Data Poisoning Attacks on DL-based Code Models

Wenjie Liu, Gong Chen, and Xiaoyuan Xie

This repository contains model training, evaluation, and analysis code for code defect detection and code search.

## Data and model setup

Install the dependencies from the repository root.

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

### Saved evaluation inputs

Supply the following files from earlier runs. `<level>` is `token`, `sentence`, or `block`.

| Command | Directory under `<task>/` | Files to supply |
| --- | --- | --- |
| RQ1 metrics | `outputs/rq1/<level>/` | Defect detection uses `baseline.csv` and `predictions.csv`. Code search uses `ranks.csv`. |
| RQ2 | `outputs/rq2/codebert/<level>/` | `fixed.npz` and `rule_based.npz`, each with an `embeddings` array. |
| RQ3 metrics | `outputs/rq3/<model>/` | Same CSV files as RQ1. |
| RQ4 metrics | `outputs/rq4/<model>/` | Same CSV files as RQ1. |

The defect CSVs contain matching `id` values and a `prediction` column. The code search CSV contains `rank` and `candidate_count`. Embedding archives use the output format of the task-level `export_embeddings` command.

## RQ1: How do different levels of triggers affect attack effectiveness?

```sh
python run_rq.py rq1 --stage metrics
```

## RQ2: How do different trigger generation strategies affect attack effectiveness?

```sh
python run_rq.py rq2
```

## RQ3: How do different trigger designs perform on different code model architectures?

```sh
python run_rq.py rq3                 # Train and evaluate baseline models
python run_rq.py rq3 --stage metrics # Summarize saved evaluation results
```

## RQ4: How do different trigger designs perform on code LLMs?

```sh
python run_rq.py rq4                 # Train and evaluate baseline models
python run_rq.py rq4 --stage metrics # Summarize saved evaluation results
```
