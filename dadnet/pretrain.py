import argparse

import torch

from .data import SOURCES, samples, macro_pool
from .engine import (
    TrainingRun,
    loader,
    new_directory,
    runtime_args,
    seed_all,
    snapshot,
    validate_runtime,
)
from .model import WIDTHS, backbone


def pretrain(args):
    validate_runtime(args)
    seed_all(args.seed)
    target = samples(args.target, args.dataset)
    pool = macro_pool(
        samples(args.macro, args.dataset, macro=True), target, args.dataset
    )
    out = new_directory(args.output)
    model = backbone(args.width)
    run = TrainingRun(
        model, loader(pool, args, training=True, augment=True), args.epochs, args.device
    )
    for _ in range(args.epochs):
        run.epoch()
    checkpoint = out / "teacher.pt"
    sources = sorted(set(pool.Source))
    torch.save(
        dict(
            role="teacher",
            width=args.width,
            classes=3,
            dataset=args.dataset,
            sources=sources,
            persons=sorted(set(pool.Person)),
            excluded=sorted(set(target.Person)),
            state=snapshot(model),
        ),
        checkpoint,
    )
    print(
        f"Saved {args.dataset} teacher ({args.width}) trained on {len(pool)} macro clips "
        f"from {', '.join(sources)} to {checkpoint}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Pretrain a benchmark-specific macro teacher."
    )
    parser.add_argument("dataset", choices=SOURCES)
    parser.add_argument("macro")
    parser.add_argument("target")
    parser.add_argument("output")
    parser.add_argument("--width", choices=WIDTHS, default="ultralight")
    parser.add_argument("--seed", type=int, default=42)
    runtime_args(parser)
    pretrain(parser.parse_args())


if __name__ == "__main__":
    main()
