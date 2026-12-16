from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .protocols import canonicalize_4dme_subjects, emotion_map

SOURCES = {
    "4dme": {"ck+", "casme3"},
    "casme3": {"ck+", "4dme"},
    "dfme": {"ck+", "4dme", "casme3"},
}


def read_manifest(path, required):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    for key in ("Subject", "Global_Subject", "Split", "Modality", "Source", "Emotion"):
        if key in frame:
            frame[key] = frame[key].str.strip()
    for key in required:
        if key not in frame or frame.empty or frame[key].str.strip().eq("").any():
            raise ValueError(f"Missing or empty manifest field: {key}")
    return frame


def samples(path, dataset, classes=3, macro=False):
    required = ["File_Path", "Emotion", "Subject"]
    if macro:
        required.append("Source")
    frame = read_manifest(path, required)
    frame["File_Path"] = [
        str((Path(path).parent / p).resolve()) for p in frame.File_Path
    ]
    if frame.File_Path.duplicated().any():
        raise ValueError("Duplicate flow paths")
    if not macro and dataset == "4dme":
        if "Modality" in frame:
            frame = frame[frame.Modality.str.lower().isin(["gray", "grayscale"])].copy()
        frame = canonicalize_4dme_subjects(frame)
    if macro:
        frame["Source"] = frame.Source.str.strip().str.lower()
        frame = frame[frame.Source.isin(SOURCES[dataset])].copy()
    else:
        frame["Source"] = dataset
    frame["Emotion"] = frame.Emotion.str.strip().str.lower()
    frame["Label"] = frame.Emotion.map(emotion_map(dataset, classes))
    frame = frame.dropna(subset=["Label"]).copy()
    frame["Label"] = frame.Label.astype(int)
    if frame.empty:
        raise ValueError("No eligible clips")
    if "Global_Subject" in frame:
        ids = frame.Global_Subject.str.strip()
        if ids.eq("").any():
            raise ValueError("Global_Subject must be complete")
        assignments = frame.groupby(["Source", "Subject"]).Global_Subject.nunique()
        if assignments.gt(1).any():
            raise ValueError("One local subject maps to multiple global identities")
        frame["Person"] = "global:" + ids
        frame["Subject"] = ids
    else:
        frame["Person"] = frame.Source + ":" + frame.Subject
    return frame.reset_index(drop=True)


def macro_pool(macro, target, dataset):
    if ("Global_Subject" in macro) != ("Global_Subject" in target):
        raise ValueError("Use the same identity convention in both manifests")
    pool = macro[~macro.Person.isin(target.Person)]
    if set(pool.Source) != SOURCES[dataset]:
        raise ValueError("Incomplete macro source pool after subject exclusion")
    if set(pool.File_Path) & set(target.File_Path):
        raise ValueError("Macro and micro clip overlap")
    return pool


def read_flow(path, size=224):
    array = np.load(path, allow_pickle=False)
    if array.shape == (size, size, 2):
        array = array.transpose(2, 0, 1)
    if array.shape != (2, size, size) or array.dtype.kind != "f":
        raise ValueError(
            f"Expected floating point two-channel {size}x{size} flow: {path}"
        )
    flow = torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))
    if not flow.isfinite().all():
        raise ValueError(f"Nonfinite flow: {path}")
    return flow


class FlowDataset(Dataset):
    def __init__(self, frame, transform=None):
        self.paths = frame.File_Path.tolist()
        self.labels = frame.Label.tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        flow = read_flow(self.paths[index])
        if self.transform is not None:
            flow = self.transform(flow)
        return flow, self.labels[index]
