import numpy as np


ALIASES = {
    "happy": "happiness",
    "positive": "happiness",
    "sad": "sadness",
    "surprised": "surprise",
    "angry": "anger",
    "fearful": "fear",
}


def emotion_map(dataset, classes=3):
    if dataset.lower() not in {"4dme", "casme3", "dfme"}:
        raise ValueError(f"Unknown paper benchmark {dataset}")
    if classes == 3:
        result = {"negative": 0, "happiness": 1, "surprise": 2}
        result.update(
            {name: 0 for name in ("anger", "disgust", "fear", "sadness", "contempt")}
        )
    else:
        labels = {
            ("casme3", 4): ("disgust", "surprise", "happiness", "fear"),
            ("casme3", 6): (
                "disgust",
                "surprise",
                "happiness",
                "fear",
                "sadness",
                "anger",
            ),
            ("dfme", 4): ("disgust", "surprise", "happiness", "sadness"),
            ("dfme", 7): (
                "disgust",
                "surprise",
                "happiness",
                "fear",
                "sadness",
                "anger",
                "contempt",
            ),
        }.get((dataset.lower(), classes))
        if labels is None:
            raise ValueError(f"No paper protocol for {dataset}/{classes} classes")
        result = dict(zip(labels, range(classes)))
    for alias, canonical in ALIASES.items():
        if canonical in result:
            result[alias] = result[canonical]
    return result


def inner_subject_splits(frame, seed):
    subjects = np.array(sorted(frame.Subject.unique()))
    if len(subjects) < 3:
        raise ValueError("Nested LOSO requires at least three outer-training subjects")
    np.random.default_rng(seed).shuffle(subjects)
    splits = []
    for group in np.array_split(subjects, 3):
        valid = frame.Subject.isin(group)
        splits.append(
            (frame[~valid].reset_index(drop=True), frame[valid].reset_index(drop=True))
        )
    return splits


def official_splits(frame):
    if "Split" not in frame:
        raise ValueError(
            "DFME requires Split=train/testA/testB in CSV or directory structure"
        )
    if not set(frame.Split) <= {"train", "testA", "testB"}:
        raise ValueError("Unknown official DFME split")
    parts = [
        frame[frame.Split == name].reset_index(drop=True)
        for name in ("train", "testA", "testB")
    ]
    if any(part.empty for part in parts):
        raise ValueError("DFME requires nonempty train, testA and testB")
    for i, part in enumerate(parts):
        for other in parts[i + 1 :]:
            if set(part.Subject) & set(other.Subject):
                raise ValueError("Subject overlap between official DFME partitions")
    return parts


def stage_masks(spec="search"):
    if spec == "search":
        return [{s: bool(bits & (1 << s)) for s in range(4)} for bits in range(1, 16)]
    if len(spec) == 4 and set(spec.upper()) <= {"T", "F"}:
        return [{s: flag == "T" for s, flag in enumerate(spec.upper())}]
    raise ValueError("Use search or a four-character T/F mask")


def canonicalize_4dme_subjects(frame):
    frame = frame.copy()
    if "Session_Subject" not in frame:
        frame["Session_Subject"] = frame.Subject
    frame["Subject"] = frame.Subject.str.replace(r"_[12]$", "", regex=True)
    return frame


def validate_protocol_counts(
    frame,
    dataset,
    classes,
    mapping,
):
    specifications = {
        ("4dme", 3): (190, 41, [127, 34, 29]),
        ("casme3", 3): (354, 88, [224, 36, 94]),
        ("casme3", 4): (280, 80, [113, 94, 36, 37]),
        ("casme3", 6): (354, 88, [113, 94, 36, 37, 37, 37]),
        ("dfme", 3): (2629, 259, [1871, 311, 447]),
        ("dfme", 4): (1852, 252, [735, 447, 311, 359]),
        ("dfme", 7): (2629, 259, [735, 447, 311, 365, 359, 241, 171]),
    }
    clips, subjects, counts = specifications[(dataset, classes)]
    actual = (
        frame.Emotion.map(mapping)
        .value_counts()
        .reindex(range(classes), fill_value=0)
        .tolist()
    )
    if len(frame) != clips or frame.Subject.nunique() != subjects or actual != counts:
        raise ValueError(
            f"Population differs from the paper protocol: expected {clips} clips, {subjects} subjects, "
            f"class counts {counts}; got {len(frame)}, {frame.Subject.nunique()}, {actual}. "
            "Use --allow-subset only for diagnostic runs."
        )
