# Code defect detection

Download Devign and generate the JSONL splits using the CodeXGLUE instructions. [Devign download and preprocessing](https://github.com/microsoft/CodeXGLUE/tree/main/Code-Code/Defect-detection#download-and-preprocess)

The Devign JSONL splits use `idx` for the sample ID, `func` for C source, and `target` for the binary label. Label 1 denotes a defect. Place the splits at `code_defect_detection/data/{train,valid,test}.jsonl` or pass paths explicitly. Training collapses whitespace. Validation and evaluation tokenize C with Tree-sitter. Pass `--no-lex-c` for whitespace normalization on those splits as well.

## Train and evaluate

```sh
python -m code_defect_detection.run train --model codebert
python -m code_defect_detection.run evaluate --model codebert \
  --output code_defect_detection/outputs/predictions.csv
```

The training defaults are 10 epochs, a learning rate of `1e-5`, and an effective batch size of 128 from 32 samples per batch and four accumulation steps. Training saves the checkpoint with the highest validation accuracy. Prediction CSVs contain `id`, `label`, `score`, and `prediction`.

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
