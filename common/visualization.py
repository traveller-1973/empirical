"""Embedding statistics, t-SNE, activation clustering and attention plots."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from threadpoolctl import threadpool_limits


def unit_vectors(vectors):
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError("Expected a finite, two-dimensional embedding matrix.")
    lengths = np.linalg.norm(vectors, axis=1)
    valid = lengths > 1e-12
    return vectors[valid] / lengths[valid, None], valid


def cosine_summary(vectors):
    unit, valid = unit_vectors(vectors)
    count = len(unit)
    pairs = count * (count - 1) // 2
    total = unit.sum(axis=0)
    mean = float(np.clip((total @ total - count) / (2 * pairs), -1, 1)) if pairs else None
    return {
        "samples": len(vectors), "zero_vectors": int((~valid).sum()),
        "pairs": pairs, "mean_cosine": mean,
    }


def project(vectors, perplexity, seed):
    if len(vectors) <= perplexity or len(vectors) < 3:
        raise ValueError("t-SNE needs at least three vectors and perplexity below the sample count.")
    components = min(50, len(vectors) - 1, vectors.shape[1])
    with threadpool_limits(limits=4):
        reduced = vectors
        if vectors.shape[1] > components:
            reduced = PCA(n_components=components, random_state=seed).fit_transform(vectors)
        return TSNE(
            n_components=2, perplexity=perplexity, learning_rate="auto",
            random_state=seed, init="pca" if components >= 2 else "random",
        ).fit_transform(reduced)


def read_group(path, key):
    with np.load(path, allow_pickle=False) as archive:
        vectors = np.asarray(archive[key], dtype=np.float64)
        ids = archive["ids"].astype(str) if "ids" in archive else np.arange(len(vectors)).astype(str)
        if len(ids) != len(vectors):
            raise ValueError(f"Sample IDs and embeddings have different lengths in {path}.")
        return vectors, ids


def plot_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", nargs=3, action="append", required=True, metavar=("NAME", "NPZ", "KEY"))
    parser.add_argument("--output", type=Path, required=True, help="Output filename stem")
    parser.add_argument("--perplexity", type=float, default=30)
    parser.add_argument("--clusters", type=int, help="Optional number of k-means clusters")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    names = [name for name, _, _ in args.group]
    if len(set(names)) != len(names):
        parser.error("Group names must be unique")
    if args.perplexity <= 0 or (args.clusters is not None and args.clusters < 1):
        parser.error("Perplexity and number of clusters must be positive")

    matrices, ids, groups = [], [], []
    summary = {}
    for name, path, key in args.group:
        vectors, identifiers = read_group(path, key)
        summary[name] = cosine_summary(vectors)
        normalized, valid = unit_vectors(vectors)
        matrices.append(normalized)
        ids.extend(identifiers[valid])
        groups.extend([name] * int(valid.sum()))
    vectors = np.concatenate(matrices)
    points = project(vectors, args.perplexity, args.seed)
    groups = np.asarray(groups)
    assignments = [""] * len(vectors)
    if args.clusters is not None:
        with threadpool_limits(limits=4):
            assignments = KMeans(
                n_clusters=args.clusters, random_state=args.seed, n_init=10,
            ).fit_predict(vectors)
        summary = {
            "groups": summary,
            "clusters": {
                name: np.bincount(assignments[groups == name], minlength=args.clusters).tolist()
                for name in names
            },
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix(".tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["id", "group", "x", "y", "cluster"])
        writer.writerows((identifier, group, *point, cluster)
                         for identifier, group, point, cluster in zip(ids, groups, points, assignments))
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    figure, axis = plt.subplots(figsize=(6, 5), layout="constrained")
    for name in names:
        subset = points[groups == name]
        axis.scatter(subset[:, 0], subset[:, 1], s=10, alpha=0.65, label=name)
    axis.set(xlabel="t-SNE dimension 1", ylabel="t-SNE dimension 2")
    axis.legend(frameon=False)
    figure.savefig(args.output.with_suffix(".pdf"))
    figure.savefig(args.output.with_suffix(".png"), dpi=300)
    plt.close(figure)


def plot_attention(matrix, tokens, output):
    side = max(5, min(20, 0.26 * len(tokens)))
    figure, axis = plt.subplots(figsize=(side, side), layout="constrained")
    mesh = axis.imshow(matrix, cmap="Blues", vmin=0)
    positions = np.arange(len(tokens))
    step = max(1, len(tokens) // 50)
    axis.set_xticks(positions[::step], tokens[::step], rotation=90, fontsize=7)
    axis.set_yticks(positions[::step], tokens[::step], fontsize=7)
    axis.set(xlabel="Key token", ylabel="Query token")
    figure.colorbar(mesh, ax=axis, fraction=0.046, label="Attention")
    figure.savefig(output.with_suffix(".pdf"))
    figure.savefig(output.with_suffix(".png"), dpi=300)
    plt.close(figure)
