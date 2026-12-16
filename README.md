# DAD-Net

PyTorch implementation for micro expression recognition.

## Installation

Use Python 3.10 or later. Install PyTorch and torchvision for your CPU or CUDA environment, then run the following command from the repository root.

```bash
python -m pip install -e '.[prepare,test]'
```

For training and inference with precomputed flow, use `python -m pip install -e .`.

## Input data

Create separate CSV files for the target clips and the pretraining clips. Resolve relative paths from the directory containing each CSV.

| Field | Value |
| --- | --- |
| `Subject`, `Emotion` | Subject identifier and expression label for each clip |
| `Onset_Path`, `Apex_Path` | Frame paths for raw input |
| `File_Path` | For precomputed flow, replace the two frame paths with a floating-point `.npy` file of shape `(224, 224, 2)` or `(2, 224, 224)` in horizontal, vertical order |
| `Source` | Required for pretraining data. Use `ck+`, `casme3`, or `4dme` |
| `Split` | Required for DFME targets. Use `train`, `testA`, or `testB` |
| `Global_Subject` | If identities span datasets, supply a consistent identifier for every row in both files |
| `Modality` | Optional for 4DME. Use `gray` or `grayscale` for grayscale clips |

For raw frames, download and unpack the [dlib landmark predictor](https://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2). Keep each clip's numbered frames in a separate directory. Use a new output directory for each command.

```bash
python -m dadnet.prepare annotations/4dme.csv shape_predictor_68_face_landmarks.dat flows/4dme
python -m dadnet.prepare annotations/macro.csv shape_predictor_68_face_landmarks.dat flows/macro
```

For precomputed flow, pass the CSV files containing `File_Path` directly to the training commands.

## Training

Choose `4dme`, `casme3`, or `dfme` and provide the corresponding input files. For a 4DME target, include CK+ and CASME3 in the pretraining CSV. For CASME3, include CK+ and 4DME. For DFME, include all three sources.

```bash
python -m dadnet.pretrain 4dme flows/macro/flows.csv flows/4dme/flows.csv outputs/teacher
python -m dadnet.train 4dme flows/4dme/flows.csv outputs/teacher/teacher.pt outputs/4dme
```

The default training command searches multiple configurations. Use `python -m dadnet.train --help` to review options for limiting the search. Each run writes a summary to `results.json` and stores checkpoints by seed and fold.

## Inference

Pass all student checkpoints from one seed and fold. The command prints one JSON record per clip. To reproduce saved batch predictions, keep the original clip order and batch size.

```bash
python -m dadnet.predict \
  --students outputs/4dme/seed14/fold000/student*.pt \
  --flows flows/4dme/clip_000000.npy \
  --device cpu
```

## Tests

```bash
OMP_NUM_THREADS=1 python -m pytest -q
```

Set `DADNET_VERIFY_RUN` to a completed run directory to include checkpoint replay.

## License

[MIT](LICENSE)
