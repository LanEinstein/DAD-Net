import json
import os
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import pytest
import torch

from dadnet.data import read_flow, samples
from dadnet.engine import load_backbone


def macro_f1(labels, predictions, classes):
    scores = []
    for name in range(classes):
        actual = labels == name
        predicted = predictions == name
        denom = actual.sum() + predicted.sum()
        scores.append(2 * (actual & predicted).sum() / denom if denom else 0.0)
    return mean(scores)


def replay(models, paths, args):
    chunks = []
    for start in range(0, len(paths), args["batch_size"]):
        batch = torch.stack(
            [read_flow(p) for p in paths[start : start + args["batch_size"]]]
        ).to(args["device"])
        chunks.append(
            np.mean([m(batch).softmax(1).cpu().numpy() for m in models], axis=0)
        )
    return np.concatenate(chunks)


@pytest.mark.skipif(
    not os.getenv("DADNET_VERIFY_RUN"), reason="Requires a completed training run"
)
@torch.inference_mode()
def test_saved_run():
    root = Path(os.environ["DADNET_VERIFY_RUN"])
    report = json.loads((root / "results.json").read_text())
    args = report["arguments"]
    frame = samples(args["manifest"], args["dataset"], args["classes"])
    official = args["dataset"] == "dfme"
    for seed in args["seeds"]:
        visited = []
        all_targets, all_predictions = [], []
        folders = sorted((root / f"seed{seed}").glob("fold*"))
        assert len(folders) == (1 if official else frame.Subject.nunique())
        for folder in folders:
            audit = json.loads((folder / "selection.json").read_text())
            held = (
                frame[frame.Split == "testB"]
                if official
                else frame[frame.Subject == audit["test"]]
            )
            remaining = set(frame.Subject) - set(held.Subject)
            validation = []
            for split in audit["splits"]:
                train, val = set(split["train"]), set(split["validation"])
                assert train.isdisjoint(val) and train | val == remaining
                if official:
                    assert train == set(frame[frame.Split == "train"].Subject)
                    assert val == set(frame[frame.Split == "testA"].Subject)
                validation.extend(val)
            assert len(validation) == len(set(validation))
            if not official:
                assert set(validation) == remaining
            winner = audit["selected"]
            best = max(max(c["validation_uf1"]) for c in audit["candidates"])
            selected = next(
                c for c in audit["candidates"] if c["config"] == winner["config"]
            )
            assert (
                best
                == selected["validation_uf1"][winner["epoch"] - 1]
                == winner["validation_uf1"]
            )
            with np.load(folder / "predictions.npz") as saved:
                paths, labels, expected = (
                    saved["paths"],
                    saved["labels"],
                    saved["probabilities"],
                )
            assert paths.tolist() == held.File_Path.tolist()
            np.testing.assert_array_equal(labels, held.Label)
            visited.extend(paths)
            weights = sorted(folder.glob("student*.pt"))
            assert len(weights) == (1 if official else 3)
            models, groups, val_labels, val_preds = [], set(), [], []
            for index, (path, split) in enumerate(
                zip(weights, audit["splits"], strict=True)
            ):
                model, meta = load_backbone(path, "student")
                assert (meta["member"], meta["members"]) == (index, len(weights))
                assert (meta["dataset"], meta["width"], meta["classes"]) == (
                    args["dataset"],
                    winner["config"]["width"],
                    args["classes"],
                )
                groups.add(meta["group"])
                models.append(model.eval().to(args["device"]))
                subset = frame[frame.Subject.isin(split["validation"])]
                val_labels.extend(subset.Label)
                val_preds.extend(
                    replay([model], subset.File_Path.tolist(), args).argmax(1)
                )
            assert len(groups) == 1
            assert macro_f1(
                np.array(val_labels), np.array(val_preds), args["classes"]
            ) == pytest.approx(best)
            probs = replay(models, paths, args)
            np.testing.assert_allclose(expected, probs, atol=1e-6, rtol=1e-6)
            np.testing.assert_allclose(probs.sum(1), 1, atol=1e-6)
            all_targets.extend(labels)
            all_predictions.extend(probs.argmax(1))
        expected_paths = (
            frame[frame.Split == "testB"].File_Path if official else frame.File_Path
        )
        assert sorted(visited) == sorted(expected_paths)
        score = macro_f1(
            np.array(all_targets), np.array(all_predictions), args["classes"]
        )
        assert score == pytest.approx(report["uf1"][str(seed)])
    scores = list(report["uf1"].values())
    assert report["mean"] == pytest.approx(mean(scores))
    if len(scores) > 1:
        assert report["sample_sd"] == pytest.approx(stdev(scores))
    else:
        assert report["sample_sd"] is None
