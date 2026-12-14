# Code search

The original CodeSearchNet Python corpus is available as `python.zip` in the Zenodo archive. The GraphCodeBERT dataset page provides the filtered splits and candidate codebase described in Table 2. [CodeSearchNet Python archive](https://zenodo.org/records/7857872) · [Filtered CodeSearchNet splits](https://github.com/microsoft/CodeBERT/tree/master/GraphCodeBERT/codesearch#data-preprocess)

Prepare labeled query–code pairs from CSN-Python before running the task commands. Save the prepared splits as `code_search/data/{train,valid,test}.txt`, with five fields delimited by `<CODESPLIT>` in the order label, URL, method name, query, and code. The task commands also accept JSONL splits with `query` (or `nl`), `code`, and binary `label`, plus an optional candidate `id` and `query_id`. Candidates for a query share a `query_id`.

## Train and evaluate

```sh
python -m code_search.run train --model codebert --pool-size 1000 --positive-at first
python -m code_search.run evaluate --model codebert --pool-size 1000 --positive-at diagonal \
  --output code_search/outputs/predictions.csv
```

The paired classifier takes a query and a candidate code snippet as one input. Evaluation ranks candidates by the positive-class logit and counts ties at the relevant score toward its rank. In the original fixed-size pool format, `--positive-at first` selects the first candidate in each validation pool and `--positive-at diagonal` uses the pool index as the position of the corresponding test positive. With explicitly labeled pools, omit `--positive-at`. With JSONL query IDs, omit both pool flags.

Training defaults to 10 epochs, a learning rate of `1e-5`, and an effective batch size of 128. It selects the checkpoint by validation MRR when relevance labels are available. ANR is the mean of rank divided by candidate count over the supplied rankings.

```sh
python -m code_search.metrics ranks.csv
```

Supply `ranks.csv` from an earlier evaluation with `rank` and `candidate_count` columns. Ranks start at 1. The metrics command reads this file and prints ANR.

## Visualization and analysis

```sh
python -m code_search.visualization.export_embeddings --model codet5 \
  --pool-size 1000 --positive-at diagonal --output code_search/outputs/embeddings.npz
python -m code_search.visualization.plot_embeddings \
  --group CSN-Python code_search/outputs/embeddings.npz embeddings \
  --output code_search/outputs/tsne
python -m code_search.visualization.plot_attention --model codet5 --index 0 \
  --pool-size 1000 --positive-at diagonal
python -m code_search.visualization.plot_anr_poison_ratio \
  --output code_search/outputs/anr_poison_ratio
```

The t-SNE command accepts multiple `--group NAME NPZ KEY` arguments and exports point coordinates and mean pairwise cosine similarity. Set `--clusters` to export k-means assignments and counts. Set `--perplexity` below the total number of embeddings. Attention heatmaps support CodeBERT and CodeT5.
