from __future__ import annotations

import torch
import torch.nn.functional as F


def _to_tokens(feature: torch.Tensor) -> torch.Tensor:
    if feature.dim() == 4:
        b, c, h, w = feature.shape
        return feature.permute(0, 2, 3, 1).reshape(b * h * w, c)
    if feature.dim() == 2:
        return feature
    raise ValueError(f"expected a 2D or 4D tensor, got shape {tuple(feature.shape)}")


def gaussian_sliced_wasserstein_distance(
    student: torch.Tensor,
    teacher: torch.Tensor,
    num_projections: int = 100,
    eps: float = 1e-8,
) -> torch.Tensor:
    student_tokens = _to_tokens(student)
    teacher_tokens = _to_tokens(teacher)

    channels = student_tokens.shape[1]
    if channels != teacher_tokens.shape[1]:
        raise ValueError(
            f"channel mismatch: student {channels} vs teacher {teacher_tokens.shape[1]}"
        )
    if channels == 0 or num_projections < 1:
        raise ValueError("Channels and projection count must be positive")

    directions = torch.randn(
        num_projections, channels, device=student.device, dtype=student.dtype
    )
    directions = F.normalize(directions, dim=1)

    student_proj = student_tokens @ directions.T
    teacher_proj = teacher_tokens @ directions.T

    mean_diff = student_proj.mean(dim=0) - teacher_proj.mean(dim=0)
    std_diff = student_proj.std(dim=0, unbiased=False).clamp(
        min=eps
    ) - teacher_proj.std(dim=0, unbiased=False).clamp(min=eps)
    return (mean_diff.pow(2) + std_diff.pow(2)).mean()
