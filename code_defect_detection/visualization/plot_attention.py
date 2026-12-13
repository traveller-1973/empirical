"""Export an encoder attention matrix and heatmap."""

from common.attention import export_attention
from common.runner import arguments
from ..run import ROOT, read_records


if __name__ == "__main__":
    args = arguments("defect", ROOT, action="attention")
    args.output = args.output or ROOT / "outputs" / "attention"
    export_attention(args, read_records)
