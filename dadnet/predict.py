import argparse
import json


from .data import read_flow
from .engine import load_backbone, probabilities
from .protocols import emotion_map
from torch.utils.data import DataLoader


class Inputs:
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return read_flow(self.paths[i]), 0


def main():
    parser = argparse.ArgumentParser(
        description="Predict ordered optical flow clips with a student ensemble."
    )
    parser.add_argument("--students", nargs="+", required=True)
    parser.add_argument("--flows", nargs="+", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    loaded = [load_backbone(p, "student") for p in args.students]
    records = [record for _, record in loaded]
    first = records[0]
    if (
        len(records) != first["members"]
        or len({r["group"] for r in records}) != 1
        or {r["member"] for r in records} != set(range(first["members"]))
    ):
        raise ValueError("Supply each member of one selected ensemble exactly once")
    models = [model.to(args.device) for model, _ in loaded]
    probs = probabilities(
        models, DataLoader(Inputs(args.flows), batch_size=args.batch_size), args.device
    )
    labels = {}
    for label, index in emotion_map(first["dataset"], first["classes"]).items():
        labels.setdefault(
            index,
            "positive" if label == "happiness" and first["classes"] == 3 else label,
        )
    for path, row in zip(args.flows, probs.tolist()):
        print(
            json.dumps(
                dict(
                    path=path,
                    prediction=labels[max(range(len(row)), key=row.__getitem__)],
                    probabilities={labels[i]: p for i, p in enumerate(row)},
                )
            )
        )


if __name__ == "__main__":
    main()
