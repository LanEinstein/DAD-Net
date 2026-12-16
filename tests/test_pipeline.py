import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest


def cli(*args):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    return subprocess.run(
        [sys.executable, "-m", *map(str, args)],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    ).stdout


@pytest.mark.parametrize("dataset", ["4dme", "dfme"])
def test_training_and_deployment(tmp_path, dataset):
    rng = np.random.default_rng(14)
    rows = []
    for i in range(8):
        p = tmp_path / f"{i}.npy"
        np.save(p, rng.normal(size=(2, 224, 224)).astype("float32"))
        rows.append(
            dict(
                File_Path=p.name,
                Emotion=["negative", "surprise", "positive"][i % 3],
                Subject=f"p{i}",
            )
        )
    macro = pd.DataFrame(rows[:3]).assign(Source=["ck+", "casme3", "4dme"])
    target = pd.DataFrame(rows[3:]).assign(
        Split=["train", "train", "testA", "testB", "testB"]
    )
    a, b = tmp_path / "macro.csv", tmp_path / "target.csv"
    macro.to_csv(a, index=False)
    target.to_csv(b, index=False)
    t, m = tmp_path / "teacher", tmp_path / "models"
    opts = ["--epochs", "1", "--batch-size", "2", "--device", "cpu"]
    cli("dadnet.pretrain", dataset, a, b, t, *opts)
    epochs = 2 if dataset == "dfme" else 1
    opts[1] = str(epochs)
    cli(
        "dadnet.train",
        dataset,
        b,
        t / "teacher.pt",
        m,
        "--allow-subset",
        "--widths",
        "nano",
        "--mask",
        "TFFT",
        "--weights",
        *(["0.5", "1"] if dataset == "dfme" else ["0.5"]),
        "--policies",
        "off",
        "--seeds",
        "14",
        *opts,
    )
    folds = sorted((m / "seed14").iterdir())
    assert len(folds) == (len(target) if dataset == "4dme" else 1)
    for fold in folds:
        members = sorted(fold.glob("student*.pt"))
        assert len(members) == (3 if dataset == "4dme" else 1)
        record = json.loads((fold / "selection.json").read_text())
        scores = [c["validation_uf1"] for c in record["candidates"]]
        assert all(len(history) == epochs for history in scores)
        assert record["selected"]["validation_uf1"] == max(map(max, scores))
        winner = next(
            c
            for c in record["candidates"]
            if c["config"] == record["selected"]["config"]
        )
        assert (
            winner["validation_uf1"].index(max(map(max, scores))) + 1
            == record["selected"]["epoch"]
        )
        for split in record["splits"]:
            assert set(split["train"]).isdisjoint(split["validation"])
    held = folds[0]
    data = np.load(held / "predictions.npz")
    out = cli(
        "dadnet.predict",
        "--students",
        *sorted(held.glob("student*.pt")),
        "--flows",
        *data["paths"],
        "--batch-size",
        "2",
    )
    probs = np.array(
        [list(json.loads(line)["probabilities"].values()) for line in out.splitlines()]
    )
    np.testing.assert_allclose(probs, data["probabilities"], atol=1e-6)
    np.testing.assert_allclose(probs.sum(axis=1), 1, atol=1e-6)
