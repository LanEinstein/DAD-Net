import cv2
import numpy as np
import pandas as pd
import pytest

from dadnet import preprocessing
from dadnet.protocols import inner_subject_splits, official_splits, stage_masks
from dadnet.data import macro_pool, samples
from dadnet.engine import uf1


def test_temporal_recovery_and_tvl1(tmp_path, monkeypatch):
    frames = []
    for i in range(5):
        path = tmp_path / f"frame{i}.png"
        cv2.imwrite(str(path), np.full((32, 32, 3), i + 1, np.uint8))
        frames.append(str(path))
    seen = []

    def crop(image, *args):
        index = image[0, 0, 0]
        seen.append(index)
        return image if index in [2, 4] else None

    monkeypatch.setattr(preprocessing, "align_and_crop_face", crop)
    result = preprocessing.process_video_clip(frames[2], frames[4], None, None)
    assert seen == [3, 2, 5, 4]
    assert result.shape == (32, 32, 2) and np.isfinite(result).all()
    monkeypatch.setattr(preprocessing, "align_and_crop_face", lambda *args: None)
    with pytest.raises(ValueError, match="No valid"):
        preprocessing.process_video_clip(frames[0], frames[3], None, None)


def test_subjects_masks_and_uf1():
    frame = pd.DataFrame({"Subject": list("aabcdde")})
    val = []
    for train, test in inner_subject_splits(frame, 14):
        assert set(train.Subject).isdisjoint(test.Subject)
        val.extend(test.Subject)
    assert sorted(val) == sorted(frame.Subject)
    masks = stage_masks()
    assert len({tuple(x.values()) for x in masks}) == 15 and all(
        any(x.values()) for x in masks
    )
    assert uf1([0, 0, 1, 2], [0, 1, 1, 1], 3) == pytest.approx((2 / 3 + 0.5) / 3)
    with pytest.raises(ValueError, match="overlap"):
        official_splits(
            pd.DataFrame({"Subject": list("aba"), "Split": ["train", "testA", "testB"]})
        )


def test_pool_identity_exclusion(tmp_path):
    target = tmp_path / "micro.csv"
    macro = tmp_path / "macro.csv"
    target.write_text("File_Path,Subject,Emotion,Global_Subject\na.npy,S1,negative,P\n")
    macro.write_text(
        "File_Path,Subject,Emotion,Global_Subject,Source\nb.npy,S2,surprise,P,ck+\nc.npy,S3,positive,Q,ck+\nd.npy,S1,fear,R,casme3\ne.npy,S4,negative,S,4dme\n"
    )
    pool = macro_pool(
        samples(macro, "4dme", macro=True), samples(target, "4dme"), "4dme"
    )
    assert set(pool.Person) == {"global:Q", "global:R"}


def test_whitespace_cannot_split_one_person(tmp_path):
    path = tmp_path / "target.csv"
    path.write_text(
        "File_Path,Subject,Emotion,Split\na.npy,S01 ,anger,train \nb.npy,S01,surprise,testA\nc.npy,S02,positive,testB\n"
    )
    frame = samples(path, "dfme")
    with pytest.raises(ValueError, match="overlap"):
        official_splits(frame)


def test_prepare_cli_preserves_metadata(tmp_path, monkeypatch):
    import sys
    from dadnet import prepare
    from dadnet.data import read_flow

    raw = tmp_path / "raw.csv"
    raw.write_text(
        "Onset_Path,Apex_Path,Subject,Emotion,Split\non.png,ap.png,S01,anger,testA\n"
    )
    monkeypatch.setattr(prepare.dlib, "shape_predictor", lambda path: object())

    def process(onset, apex, *args, return_paths):
        assert onset == str(tmp_path / "on.png") and apex == str(tmp_path / "ap.png")
        assert return_paths
        return np.ones((224, 224, 2), dtype=np.float32), onset, apex

    monkeypatch.setattr(prepare, "process_video_clip", process)
    out = tmp_path / "output"
    monkeypatch.setattr(sys, "argv", ["prepare", str(raw), "landmarks.dat", str(out)])
    prepare.main()
    result = samples(out / "flows.csv", "dfme")
    assert result.iloc[0].Split == "testA"
    assert read_flow(result.iloc[0].File_Path).shape == (2, 224, 224)


def test_local_subject_requires_consistent_global_identity(tmp_path):
    path = tmp_path / "micro.csv"
    path.write_text(
        "File_Path,Subject,Emotion,Global_Subject\na.npy,S1,anger,p1\nb.npy,S1,anger,p2\n"
    )
    with pytest.raises(ValueError, match="multiple global"):
        samples(path, "dfme")


def test_partial_preparation_can_be_retried(tmp_path, monkeypatch):
    from dadnet import prepare

    raw = tmp_path / "pairs.csv"
    raw.write_text(
        "Onset_Path,Apex_Path,Emotion,Subject\n1.jpg,2.jpg,anger,a\n3.jpg,4.jpg,happy,b\n"
    )
    dest = tmp_path / "export"
    monkeypatch.setattr(prepare.dlib, "shape_predictor", lambda path: object())
    fail = True

    def process(onset, apex, *args, return_paths):
        if fail and apex.endswith("4.jpg"):
            raise ValueError("No valid localized face in the clip")
        return np.zeros((224, 224, 2), np.float32), apex, apex

    monkeypatch.setattr(prepare, "process_video_clip", process)
    with pytest.raises(ValueError, match="No valid"):
        prepare.prepare(raw, "model", dest)
    assert not dest.exists()
    fail = False
    prepare.prepare(raw, "model", dest)
    result = pd.read_csv(dest / "flows.csv")
    assert result.Zero_Flow.all()
    assert (result.Used_Onset_Path == result.Apex_Path).all()
    assert (result.Onset_Path != result.Used_Onset_Path).all()
    with pytest.raises(FileExistsError):
        prepare.prepare(raw, "model", dest)


def test_invalid_protocol_fails_before_writing_outputs(tmp_path, monkeypatch):
    from argparse import Namespace
    from dadnet import train

    path = tmp_path / "target.csv"
    path.write_text("File_Path,Subject,Emotion\na.npy,S1,negative\nb.npy,S2,positive\n")
    dest = tmp_path / "result"
    args = Namespace(
        dataset="4dme",
        manifest=path,
        classes=3,
        allow_subset=True,
        epochs=1,
        batch_size=32,
        workers=0,
        seeds=[14],
        weights=[0.5],
        output=dest,
        teacher=None,
    )
    record = dict(
        dataset="4dme",
        sources=["ck+", "casme3"],
        persons=[],
        excluded=["4dme:S1", "4dme:S2"],
    )
    monkeypatch.setattr(train, "load_backbone", lambda *args: (None, record))
    with pytest.raises(ValueError, match="four target subjects"):
        train.train(args)
    assert not dest.exists()
