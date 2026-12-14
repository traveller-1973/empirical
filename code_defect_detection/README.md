# Code defect detection

## Prepare Devign

From the empirical repository root, download `function.json`, run the upstream split script, and copy the generated files into `code_defect_detection/data/`. [Devign download and preprocessing](https://github.com/microsoft/CodeXGLUE/tree/main/Code-Code/Defect-detection#download-and-preprocess)

```sh
python -m pip install gdown
git clone --depth 1 https://github.com/microsoft/CodeXGLUE.git ../CodeXGLUE
devign=../CodeXGLUE/Code-Code/Defect-detection/dataset
(
  cd "$devign"
  gdown -O function.json 'https://drive.google.com/uc?id=1x6hoF7G-tSYxg8AFybggypLZgMGDNHfF'
  python preprocess.py
)
for split in train valid test; do
  cp "$devign/$split.jsonl" code_defect_detection/data/
done
```

Each JSONL record contains `idx` for the sample ID, `func` for C source, and `target` for the binary label. Label 1 denotes a defect.

## Train and evaluate

```sh
python -m code_defect_detection.run train --model codebert
python -m code_defect_detection.run evaluate --model codebert \
  --output code_defect_detection/outputs/predictions.csv
```

Training uses `train.jsonl` and `valid.jsonl` and saves the checkpoint with the highest validation accuracy. Evaluation loads that checkpoint, reads `test.jsonl`, and creates the CSV specified by `--output` with `id`, `label`, `score`, and `prediction` columns. Validation and evaluation tokenize C with Tree-sitter. Pass `--no-lex-c` to use whitespace normalization.

Use the evaluation CSVs for paired prediction analysis. The input files contain the same sample IDs. ASR divides the number of positive-to-negative changes by the number of baseline positives.

```sh
python -m code_defect_detection.metrics baseline.csv comparison.csv
```

## Visualization and analysis

```sh
python -m code_defect_detection.visualization.export_embeddings --model codebert \
  --output code_defect_detection/outputs/embeddings.npz
python -m code_defect_detection.visualization.plot_embeddings \
  --group Devign code_defect_detection/outputs/embeddings.npz embeddings \
  --output code_defect_detection/outputs/tsne
python -m code_defect_detection.visualization.plot_attention --model codebert --index 0
python -m code_defect_detection.visualization.plot_asr_poison_ratio \
  --output code_defect_detection/outputs/asr_poison_ratio
```

The t-SNE command accepts multiple `--group NAME NPZ KEY` arguments and exports point coordinates and mean pairwise cosine similarity. Set `--clusters` to export k-means assignments and counts. Set `--perplexity` below the total number of embeddings. Attention heatmaps support CodeBERT and CodeT5.
