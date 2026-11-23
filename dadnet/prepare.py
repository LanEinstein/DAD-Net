import argparse
from pathlib import Path
import os
import tempfile

import dlib
import numpy as np

from .data import read_manifest
from .preprocessing import process_video_clip


def prepare(manifest, predictor_path, output):
    manifest, output = Path(manifest), Path(output)
    frame = read_manifest(manifest, ["Onset_Path", "Apex_Path", "Emotion", "Subject"])
    pairs = [
        (manifest.parent / a, manifest.parent / b)
        for a, b in zip(frame.Onset_Path, frame.Apex_Path)
    ]
    if len({(a.resolve(), b.resolve()) for a, b in pairs}) != len(pairs):
        raise ValueError("Duplicate annotated frame pairs")
    if output.exists():
        raise FileExistsError(output)
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(str(predictor_path))
    output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "flows"
        staged.mkdir()
        for index, (onset, apex) in enumerate(pairs):
            flow, used_onset, used_apex = process_video_clip(
                str(onset), str(apex), detector, predictor, return_paths=True
            )
            if not np.isfinite(flow).all():
                raise ValueError(f"Nonfinite optical flow for {onset}")
            name = f"clip_{index:06}.npy"
            np.save(staged / name, flow)
            records.append(
                {
                    "File_Path": name,
                    "Onset_Path": os.path.relpath(onset, output),
                    "Apex_Path": os.path.relpath(apex, output),
                    "Used_Onset_Path": os.path.relpath(used_onset, output),
                    "Used_Apex_Path": os.path.relpath(used_apex, output),
                    "Zero_Flow": not flow.any(),
                }
            )
        for column in records[0]:
            frame[column] = [row[column] for row in records]
        frame.to_csv(staged / "flows.csv", index=False)
        staged.rename(output)
    zeros = int(frame.Zero_Flow.sum())
    replaced = (
        (frame.Onset_Path != frame.Used_Onset_Path)
        | (frame.Apex_Path != frame.Used_Apex_Path)
    ).sum()
    print(
        f"Prepared {len(frame)} clips; {replaced} with frame replacement, {zeros} with zero flow."
    )


def main():
    parser = argparse.ArgumentParser(
        description="Extract TV-L1 flow from annotated frame pairs."
    )
    parser.add_argument("manifest")
    parser.add_argument("predictor_path")
    parser.add_argument("output")
    prepare(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
