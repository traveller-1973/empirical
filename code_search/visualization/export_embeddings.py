"""Export pooled representations to a NumPy archive."""

from common.runner import arguments, export_embeddings
from ..run import ROOT, read_records


if __name__ == "__main__":
    args = arguments("search", ROOT, action="embeddings")
    args.output = args.output or ROOT / "outputs" / "embeddings.npz"
    export_embeddings(args, read_records)
