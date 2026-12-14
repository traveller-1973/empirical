"""Run the training, evaluation, and analysis commands by research question."""

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
TASKS = {"defect": "code_defect_detection", "search": "code_search"}
LEVELS = ("token", "sentence", "block")
CLASSIC_MODELS = ("birnn", "codebert", "codet5", "codebert-scratch", "codet5-scratch")
EMBEDDING_MODELS = ("qwen", "jina", "llama")


def run_module(task, module, *options):
    command = [sys.executable, "-m", f"{TASKS[task]}.{module}", *map(str, options)]
    subprocess.run(command, cwd=ROOT, check=True)


def report_metrics(task, directory):
    print(f"{task} {directory.name}", flush=True)
    if task == "defect":
        run_module(task, "metrics", directory / "baseline.csv", directory / "predictions.csv")
    else:
        run_module(task, "metrics", directory / "ranks.csv")


def compare_levels(args, task):
    directory = Path(TASKS[task]) / "outputs" / "rq1"
    if args.stage in ("all", "plots"):
        metric = "asr" if task == "defect" else "anr"
        name = f"{metric}_poison_ratio"
        run_module(task, f"visualization.plot_{name}", "--output", directory / name)
    if args.stage in ("all", "metrics"):
        for level in LEVELS:
            report_metrics(task, directory / level)


def compare_strategies(args, task):
    directory = Path(TASKS[task]) / "outputs" / "rq2" / args.model
    for level in LEVELS:
        result = directory / level
        run_module(
            task, "visualization.plot_embeddings",
            "--group", "Fixed", result / "fixed.npz", "embeddings",
            "--group", "Rule-based", result / "rule_based.npz", "embeddings",
            "--perplexity", args.perplexity, "--output", result / "tsne",
        )


def run_baselines(args, task):
    models = (args.model,) if args.model else args.models
    task_path = Path(TASKS[task])
    if args.stage == "metrics":
        for model in models:
            report_metrics(task, task_path / "outputs" / args.rq / model)
        return

    stages = ("train", "evaluate") if args.stage == "baseline" else (args.stage,)
    for variant in models:
        model = variant.removesuffix("-scratch")
        options = ["--model", model]
        if variant != model:
            checkpoint = task_path / "models" / "checkpoints" / variant / "model.bin"
            options.extend(["--no-pretrain", "--checkpoint", checkpoint])
        if model in EMBEDDING_MODELS:
            options.extend(["--dtype", "bfloat16", "--batch-size", "4"])

        for stage in stages:
            stage_options = []
            if stage == "train" and model in EMBEDDING_MODELS:
                stage_options.extend(["--gradient-accumulation", "32"])
            if task == "search" and (stage == "evaluate" or not args.labeled_validation):
                positive_at = "first" if stage == "train" else "diagonal"
                stage_options.extend(["--pool-size", "1000", "--positive-at", positive_at])
            print(f"{task} {variant} {stage}", flush=True)
            run_module(task, "run", stage, *options, *stage_options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="rq", required=True)
    task_options = argparse.ArgumentParser(add_help=False)
    task_options.add_argument("--task", choices=TASKS, help="Run one task. By default, run both.")

    rq1 = commands.add_parser("rq1", parents=[task_options], help="Compare results by trigger level")
    rq1.add_argument("--stage", choices=("all", "metrics", "plots"), default="all")
    rq1.set_defaults(run=compare_levels)

    rq2 = commands.add_parser("rq2", parents=[task_options], help="Compare embeddings by generation strategy")
    rq2.add_argument("--model", choices=("birnn", "codebert", "codet5"), default="codebert")
    rq2.add_argument("--perplexity", type=float, default=30)
    rq2.set_defaults(run=compare_strategies)

    for name, title, models in (
        ("rq3", "Compare architectures and pretraining", CLASSIC_MODELS),
        ("rq4", "Compare code embedding models", EMBEDDING_MODELS),
    ):
        command = commands.add_parser(name, parents=[task_options], help=title)
        command.add_argument(
            "--stage", choices=("baseline", "train", "evaluate", "metrics"), default="baseline",
        )
        command.add_argument("--model", choices=models)
        command.add_argument(
            "--labeled-validation", action="store_true",
            help="Use the labels in the code search validation file.",
        )
        command.set_defaults(run=run_baselines, models=models)

    args = parser.parse_args()
    tasks = (args.task,) if args.task else TASKS
    for task in tasks:
        args.run(args, task)


if __name__ == "__main__":
    main()
