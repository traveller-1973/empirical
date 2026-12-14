# Code search

## Prepare CSN-Python

For the public baseline, download the CodeBERT pair archive. It contains labeled training and validation files and the Python test examples. Run the upstream preprocessor to expand one batch of test examples into candidate pools, then copy the three files into this repository. [CodeBERT data preparation](https://github.com/microsoft/CodeBERT/tree/master/CodeBERT/codesearch#data-preprocess)

```sh
python -m pip install gdown more-itertools numpy
git clone --depth 1 https://github.com/microsoft/CodeBERT.git ../CodeBERT
upstream=../CodeBERT/CodeBERT
data="$upstream/data/codesearch"
mkdir -p "$data"
(
  cd "$data"
  gdown -O codesearch_data.zip 'https://drive.google.com/uc?id=1xgSR34XO8xXZg4cZScDYj2eGerBE9iGo'
  unzip codesearch_data.zip
)
(
  cd "$upstream/codesearch"
  python - <<'PY'
from itertools import islice
import process_data

chunked = process_data.chunked

def first_batch(records, size):
    return islice(chunked(records, size), 1)

process_data.chunked = first_batch
process_data.np.object = object
process_data.preprocess_test_data("python")
PY
)
cp "$data/train_valid/python/train.txt" "$data/train_valid/python/valid.txt" code_search/data/
cp "$data/test/python/batch_0.txt" code_search/data/test.txt
```

The text files contain five fields separated by `<CODESPLIT>` in the order label, two metadata fields, query, and code. For the filtered corpus and its codebase, use the GraphCodeBERT release. [Filtered CodeSearchNet splits](https://github.com/microsoft/CodeBERT/tree/master/GraphCodeBERT/codesearch#data-preprocess) · [Original Python archive](https://zenodo.org/records/7857872)

## Train and evaluate

```sh
python -m code_search.run train --model codebert
python -m code_search.run evaluate --model codebert --pool-size 1000 --positive-at diagonal \
  --output code_search/outputs/predictions.csv
```

Training reads the existing labels in `train.txt` and `valid.txt`. Evaluation groups `test.txt` into pools of 1,000 candidates and uses each pool index as the position of its positive example. For prepared validation pools with the positive candidate first, pass `--pool-size 1000 --positive-at first` to training. For the RQ commands, use `--labeled-validation` with the public validation file above.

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
