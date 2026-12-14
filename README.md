# An Empirical Study of Data Poisoning Attacks on DL-based Code Models

Wenjie Liu, Gong Chen, and Xiaoyuan Xie

Run the commands below from the repository root. For a baseline run, prepare the dataset and backbone in Steps 1 and 2, then train and evaluate in Step 3. To analyze results from earlier experiments, start with the saved files in Step 4.

## Step 1 · Download and prepare the data

| Task | Where to get the data | Files to prepare in this repository |
| --- | --- | --- |
| Code defect detection (`--task defect`) | [Devign via CodeXGLUE](https://github.com/microsoft/CodeXGLUE/tree/main/Code-Code/Defect-detection#download-and-preprocess). Run the upstream preprocessing script on `function.json`. [Download and copy commands](code_defect_detection/README.md#prepare-devign) | `code_defect_detection/data/train.jsonl`, `valid.jsonl`, and `test.jsonl` |
| Code search (`--task search`) | [CodeBERT paired data](https://github.com/microsoft/CodeBERT/tree/master/CodeBERT/codesearch#data-preprocess). Use the Python training and validation files and generate a test batch from the archive. [Download and copy commands](code_search/README.md#prepare-csn-python) | `code_search/data/train.txt`, `valid.txt`, and `test.txt` |

The paper describes the filtered CSN-Python corpus. [Filtered CSN-Python corpus](https://github.com/microsoft/CodeBERT/tree/master/GraphCodeBERT/codesearch#data-preprocess) · [Original Python archive](https://zenodo.org/records/7857872)

## Step 2 · Install dependencies and download the backbone

```sh
python -m pip install -r requirements.txt
```

In the paths below, `<task>` is `code_defect_detection` or `code_search`. Download the backbone for the model you plan to run into its local directory.

| Model option | Download source | Local directory |
| --- | --- | --- |
| `birnn` | [CodeBERT tokenizer](https://huggingface.co/microsoft/codebert-base/tree/main) | `<task>/models/pretrained/codebert/` |
| `codebert` | [CodeBERT](https://huggingface.co/microsoft/codebert-base) | `<task>/models/pretrained/codebert/` |
| `codet5` | [CodeT5](https://huggingface.co/Salesforce/codet5-base) | `<task>/models/pretrained/codet5/` |
| `qwen` | [Qwen3-Embedding-4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B) | `<task>/models/pretrained/qwen/` |
| `jina` | [jina-embeddings-v4](https://huggingface.co/jinaai/jina-embeddings-v4) | `<task>/models/pretrained/jina/` |
| `llama` | [Llama-NV-Embed-Reasoning-3B](https://huggingface.co/nvidia/llama-nv-embed-reasoning-3b) | `<task>/models/pretrained/llama/` |

For example, download the CodeBERT files for defect detection with the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli#download-to-a-local-folder).

```sh
hf download microsoft/codebert-base config.json pytorch_model.bin \
  vocab.json merges.txt tokenizer_config.json special_tokens_map.json \
  --local-dir code_defect_detection/models/pretrained/codebert
```

## Step 3 · Train a baseline and evaluate it

For CodeBERT on Devign, run training first, then evaluation.

```sh
python run_rq.py rq3 --task defect --model codebert --stage train
python run_rq.py rq3 --task defect --model codebert --stage evaluate
```

Training reads `train.jsonl` and `valid.jsonl` and saves `code_defect_detection/models/checkpoints/codebert/model.bin`. Evaluation loads that checkpoint, reads `test.jsonl`, and prints test accuracy. The code search baseline follows the same sequence and prints MRR. Add `--labeled-validation` when running code search with the public validation pairs from Step 1.

## Step 4 · Run the research questions

The RQ1 and RQ2 commands and the RQ3 and RQ4 `metrics` stages read saved results supplied from previous evaluations. Use `--task defect` or `--task search` to analyze one task. The paths below are relative to that task directory.

| Analysis | Input directory | Files to supply |
| --- | --- | --- |
| RQ1 metrics | `outputs/rq1/<level>/` | `baseline.csv` and `predictions.csv` for defect detection, or `ranks.csv` for code search |
| RQ2 | `outputs/rq2/codebert/<level>/` | `fixed.npz` and `rule_based.npz`, each with an `embeddings` array |
| RQ3 metrics | `outputs/rq3/<model>/` | Same CSV files as RQ1 |
| RQ4 metrics | `outputs/rq4/<model>/` | Same CSV files as RQ1 |

Use `token`, `sentence`, or `block` for `<level>`. The defect CSVs contain matching `id` values and a `prediction` column. The code search CSV contains `rank` and `candidate_count`.

The `metrics` stages print summaries in the terminal. RQ2 writes cosine similarity statistics beside the input archives.

### RQ1: How do different levels of triggers affect attack effectiveness?

```sh
python run_rq.py rq1 --stage metrics
```

### RQ2: How do different trigger generation strategies affect attack effectiveness?

```sh
python run_rq.py rq2
```

### RQ3: How do different trigger designs perform on different code model architectures?

```sh
python run_rq.py rq3 --task defect                       # Train and evaluate Devign baselines
python run_rq.py rq3 --task search --labeled-validation  # Train and evaluate CSN-Python baselines
python run_rq.py rq3 --stage metrics                     # Read saved evaluation CSVs
```

### RQ4: How do different trigger designs perform on code LLMs?

```sh
python run_rq.py rq4 --task defect                       # Train and evaluate Devign adapters
python run_rq.py rq4 --task search --labeled-validation  # Train and evaluate CSN-Python adapters
python run_rq.py rq4 --stage metrics                     # Read saved evaluation CSVs
```
