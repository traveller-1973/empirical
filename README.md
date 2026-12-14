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

The RQ commands run both tasks by default. Pass `--task defect` or `--task search` for a single task.

## RQ1: How do different levels of triggers affect attack effectiveness?

```sh
python run_rq.py rq1
```

The command reports ASR and ANR for the token, sentence, and block levels and draws the poisoning-ratio plots (Figures 5 and 6). Place saved results in each task's `outputs/rq1/{token,sentence,block}/`. For defect detection, `baseline.csv` and `predictions.csv` contain matching `id` values and a `prediction` column. For code search, `ranks.csv` contains `rank` and `candidate_count`. Use `--stage metrics` or `--stage plots` to run either step.

## RQ2: How do different trigger generation strategies affect attack effectiveness?

```sh
python run_rq.py rq2
```

Place `fixed.npz` and `rule_based.npz` in each task's `outputs/rq2/<model>/{token,sentence,block}/`. Both archives contain an `embeddings` array. The command saves t-SNE plots, coordinates, and cosine similarity statistics beside the input archives. CodeBERT is the default. Select another model with `--model birnn` or `--model codet5`.

## RQ3: How do different trigger designs perform on different code model architectures?

```sh
python run_rq.py rq3
python run_rq.py rq3 --stage metrics
```

The first command trains and evaluates BiRNN, CodeBERT, and CodeT5, including randomly initialized CodeBERT and CodeT5 variants. Use `--stage train` or `--stage evaluate` to run one step. The metrics command reads the RQ1 CSV formats from each task's `outputs/rq3/<model>/`. Use `codebert-scratch` and `codet5-scratch` as the model names for random initialization.

## RQ4: How do different trigger designs perform on code LLMs?

```sh
python run_rq.py rq4
python run_rq.py rq4 --stage metrics
```

The first command trains and evaluates rank-16 LoRA adapters for Qwen3-Embedding-4B, jina-embeddings-v4, and Llama-NV-Embed-Reasoning-3B. The metrics command reads the RQ1 CSV formats from each task's `outputs/rq4/{qwen,jina,llama}/`. For RQ3 and RQ4, use `--model` to select a single model.
