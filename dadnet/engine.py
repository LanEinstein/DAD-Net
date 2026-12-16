import contextlib
import io
import math
import random
from pathlib import Path

import numpy as np
import torch
from adabelief_pytorch import AdaBelief
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .augmentation import OpticalFlowAugmentation
from .data import FlowDataset
from .model import DADNet, backbone


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _seed_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def loader(frame, args, training=False, augment=False):
    dataset = FlowDataset(frame, OpticalFlowAugmentation() if augment else None)
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=training,
        num_workers=args.workers,
        drop_last=False,
        worker_init_fn=_seed_worker if args.workers > 0 else None,
    )


class TrainingRun:
    def __init__(self, model, batches, epochs, device):
        self.model = model.to(device)
        self.batches = batches
        self.device = device
        with contextlib.redirect_stdout(io.StringIO()):
            self.optimizer = AdaBelief(
                (p for p in model.parameters() if p.requires_grad),
                lr=3e-5,
                weight_decay=0.05,
                rectify=False,
                eps=1e-16,
                weight_decouple=True,
                print_change_log=False,
            )
        warmup, total = 5 * len(batches), epochs * len(batches)

        def rate(step):
            if step < warmup:
                return (step + 1) / warmup
            return 0.5 * (
                1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup))
            )

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, rate)

    def epoch(self):
        self.model.train()
        for flow, labels in self.batches:
            flow, labels = flow.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad(set_to_none=True)
            if isinstance(self.model, DADNet):
                loss = self.model(flow, labels)
            else:
                loss = F.cross_entropy(self.model(flow), labels, label_smoothing=0.05)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()


@torch.inference_mode()
def probabilities(models, batches, device):
    for model in models:
        model.eval()
    output = []
    for flow, _ in batches:
        flow = flow.to(device)
        probs = torch.stack([model(flow).softmax(1) for model in models]).mean(0)
        if not probs.isfinite().all():
            raise FloatingPointError("Nonfinite class probabilities")
        output.append(probs.cpu())
    return torch.cat(output)


def uf1(labels, predictions, classes):
    counts = np.bincount(
        np.asarray(labels) * classes + np.asarray(predictions), minlength=classes**2
    ).reshape(classes, classes)
    denom = counts.sum(0) + counts.sum(1)
    return float((2 * counts.diagonal() / np.maximum(denom, 1)).mean())


def snapshot(model):
    return {
        key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()
    }


def load_backbone(path, role):
    record = torch.load(path, map_location="cpu", weights_only=True)
    if record.get("role") != role:
        raise ValueError(f"Expected a {role} checkpoint at {path}")
    model = backbone(record["width"], record["classes"])
    model.load_state_dict(record["state"], strict=True)
    return model, record


def runtime_args(parser):
    parser.add_argument("--epochs", type=int, default=105)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )


def validate_runtime(args):
    if min(args.epochs, args.batch_size) < 1 or args.workers < 0:
        raise ValueError("Invalid training duration, batch size or worker count")


def new_directory(path):
    folder = Path(path)
    folder.mkdir(parents=True, exist_ok=False)
    return folder
