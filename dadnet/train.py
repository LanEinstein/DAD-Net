import argparse
import itertools
import json
import statistics
import uuid
from pathlib import Path

import numpy as np
import torch

from .data import SOURCES, samples
from .engine import (
    TrainingRun,
    loader,
    load_backbone,
    new_directory,
    probabilities,
    runtime_args,
    seed_all,
    snapshot,
    uf1,
    validate_runtime,
)
from .model import DADNet, WIDTHS, backbone
from .protocols import (
    emotion_map,
    inner_subject_splits,
    official_splits,
    stage_masks,
    validate_protocol_counts,
)


def folds(frame, dataset, seed):
    if dataset == "dfme":
        train, val, test = official_splits(frame)
        return [("official", [(train, val)], test)]
    subjects = sorted(frame.Subject.unique())
    if len(subjects) < 4:
        raise ValueError("Nested LOSO requires at least four target subjects")

    def outer_splits():
        for subject in subjects:
            held = frame.Subject == subject
            yield subject, inner_subject_splits(frame[~held], seed), frame[held]

    return outer_splits()


def candidates(args):
    for width, mask, weight, policy in itertools.product(
        args.widths, stage_masks(args.mask), args.weights, args.policies
    ):
        yield dict(width=width, mask=mask, weight=weight, policy=policy)


def select(splits, teacher, args, seed):
    best = -1.0
    history = []
    labels = np.concatenate([val.Label.to_numpy() for _, val in splits])
    validation = [loader(val, args) for _, val in splits]
    for config in candidates(args):
        seed_all(seed)
        runs = []
        for train, _ in splits:
            student = backbone(config["width"], args.classes)
            model = DADNet(teacher, student, config["mask"], config["weight"])
            batches = loader(
                train, args, training=True, augment=config["policy"] == "on"
            )
            runs.append(TrainingRun(model, batches, args.epochs, args.device))
        scores = []
        for epoch in range(1, args.epochs + 1):
            predictions = []
            for run, val in zip(runs, validation):
                run.epoch()
                predictions.append(
                    probabilities([run.model.student], val, args.device).argmax(1)
                )
            score = uf1(labels, torch.cat(predictions).numpy(), args.classes)
            scores.append(score)
            if score > best:
                best = score
                selected = dict(config=config, epoch=epoch, validation_uf1=score)
                states = [snapshot(run.model.student) for run in runs]
        history.append(dict(config=config, validation_uf1=scores))
    return selected, states, history


def train(args):
    validate_runtime(args)
    if len(set(args.seeds)) != len(args.seeds) or any(
        w < 0 or not np.isfinite(w) for w in args.weights
    ):
        raise ValueError(
            "Seeds must be distinct and alignment weights finite and nonnegative"
        )
    frame = samples(args.manifest, args.dataset, args.classes)
    if not args.allow_subset:
        validate_protocol_counts(
            frame, args.dataset, args.classes, emotion_map(args.dataset, args.classes)
        )
    teacher, record = load_backbone(args.teacher, "teacher")
    people = set(frame.Person)
    if (
        record["dataset"] != args.dataset
        or set(record["sources"]) != SOURCES[args.dataset]
        or people.intersection(record["persons"])
        or not people.issubset(record["excluded"])
    ):
        raise ValueError("Teacher pool does not match this evaluation population")
    plans = {seed: folds(frame, args.dataset, seed) for seed in args.seeds}
    output = new_directory(args.output)
    seed_scores = {}
    for seed, plan in plans.items():
        targets, predictions = [], []
        for index, (subject, splits, test) in enumerate(plan):
            folder = new_directory(output / f"seed{seed}" / f"fold{index:03}")
            selected, states, history = select(splits, teacher, args, seed)
            width = selected["config"]["width"]
            group = uuid.uuid4().hex
            models = []
            for i, state in enumerate(states):
                torch.save(
                    dict(
                        role="student",
                        dataset=args.dataset,
                        classes=args.classes,
                        width=width,
                        group=group,
                        member=i,
                        members=len(states),
                        state=state,
                    ),
                    folder / f"student{i}.pt",
                )
                student = backbone(width, args.classes)
                student.load_state_dict(state)
                models.append(student.to(args.device))
            probs = probabilities(models, loader(test, args), args.device).numpy()
            labels = test.Label.to_numpy()
            targets.extend(labels)
            predictions.extend(probs.argmax(1))
            np.savez(
                folder / "predictions.npz",
                paths=test.File_Path.to_numpy(dtype=str),
                labels=labels,
                probabilities=probs,
            )
            split_ids = [
                dict(train=sorted(set(t.Subject)), validation=sorted(set(v.Subject)))
                for t, v in splits
            ]
            audit = dict(
                selected=selected, candidates=history, splits=split_ids, test=subject
            )
            (folder / "selection.json").write_text(json.dumps(audit, indent=2))
            print(
                f"Seed {seed} fold {index + 1}: validation UF1 {selected['validation_uf1']:.4f}",
                flush=True,
            )
            del models, student, states
        seed_scores[seed] = uf1(targets, predictions, args.classes)
    summary = dict(
        uf1=seed_scores,
        mean=statistics.mean(seed_scores.values()),
        sample_sd=statistics.stdev(seed_scores.values())
        if len(seed_scores) > 1
        else None,
        arguments={**vars(args), "manifest": str(Path(args.manifest).resolve())},
    )
    (output / "results.json").write_text(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(
        description="Select and evaluate DAD-Net students."
    )
    parser.add_argument("dataset", choices=SOURCES)
    parser.add_argument("manifest")
    parser.add_argument("teacher")
    parser.add_argument("output")
    parser.add_argument("--classes", type=int, default=3)
    parser.add_argument("--seeds", nargs="+", type=int, default=[14, 21, 42])
    parser.add_argument(
        "--widths", nargs="+", choices=WIDTHS, default=["nano", "micro", "base"]
    )
    parser.add_argument("--mask", default="search")
    parser.add_argument("--weights", nargs="+", type=float, default=[0.2, 0.5, 1, 1.5])
    parser.add_argument(
        "--policies", nargs="+", choices=["on", "off"], default=["on", "off"]
    )
    parser.add_argument("--allow-subset", action="store_true")
    runtime_args(parser)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
