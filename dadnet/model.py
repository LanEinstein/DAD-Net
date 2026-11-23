import torch
from torch import nn
from torch.nn import functional as F

from .backbone import MicroFlowNeXt
from .alignment import gaussian_sliced_wasserstein_distance

WIDTHS = {
    "ultralight": [24, 48, 64, 128],
    "nano": [32, 64, 128, 256],
    "micro": [48, 96, 192, 384],
    "base": [128, 256, 512, 1024],
}


def backbone(width, classes=3):
    return MicroFlowNeXt(dims=WIDTHS[width], num_classes=classes)


class DADNet(nn.Module):
    def __init__(self, teacher, student, stages, weight):
        super().__init__()
        self.teacher = teacher.requires_grad_(False).eval()
        self.student = student
        self.weight = weight
        self.adapters = nn.ModuleDict()
        for i, active in stages.items():
            if active:
                t, s = teacher.dims[i], student.dims[i]
                self.adapters[str(i)] = (
                    nn.Identity()
                    if t == s
                    else nn.Sequential(
                        nn.Conv2d(t, s, 1, bias=False), nn.BatchNorm2d(s)
                    )
                )

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        return self

    def forward(self, x, labels):
        features = self.student.forward_features_staged(x)
        logits = self.student.classify(features[-1])
        loss = F.cross_entropy(logits, labels, label_smoothing=0.05)
        if self.weight and self.adapters:
            with torch.no_grad():
                reference = self.teacher.forward_features_staged(x)
            distances = [
                gaussian_sliced_wasserstein_distance(
                    features[int(i)], adapter(reference[int(i)])
                )
                for i, adapter in self.adapters.items()
            ]
            loss = loss + self.weight * torch.stack(distances).mean()
        return loss
