import random
import numpy as np
import torch
import torch.nn.functional as F
from typing import Tuple


class OpticalFlowAugmentation:
    def __init__(
        self,
        horizontal_flip_prob: float = 0.5,
        vertical_flip_prob: float = 0.2,
        rotation_prob: float = 0.3,
        rotation_range: float = 10.0,
        scale_prob: float = 0.3,
        scale_range: Tuple[float, float] = (0.9, 1.1),
        noise_prob: float = 0.4,
        noise_std: float = 0.02,
        contrast_prob: float = 0.3,
        contrast_range: Tuple[float, float] = (0.8, 1.2),
        translation_prob: float = 0.2,
        translation_range: int = 3,
    ):
        self.horizontal_flip_prob = horizontal_flip_prob
        self.vertical_flip_prob = vertical_flip_prob
        self.rotation_prob = rotation_prob
        self.rotation_range = rotation_range
        self.scale_prob = scale_prob
        self.scale_range = scale_range
        self.noise_prob = noise_prob
        self.noise_std = noise_std
        self.contrast_prob = contrast_prob
        self.contrast_range = contrast_range
        self.translation_prob = translation_prob
        self.translation_range = translation_range

    def __call__(self, flow: torch.Tensor) -> torch.Tensor:
        if flow.dim() != 3 or flow.shape[0] != 2:
            raise ValueError(f"expected (2, H, W); got {tuple(flow.shape)}")

        flow = flow.float()

        if random.random() < self.horizontal_flip_prob:
            flow = self._horizontal_flip(flow)

        if random.random() < self.vertical_flip_prob:
            flow = self._vertical_flip(flow)

        if random.random() < self.rotation_prob:
            angle = random.uniform(-self.rotation_range, self.rotation_range)
            flow = self._rotate_flow(flow, angle)

        if random.random() < self.scale_prob:
            scale_factor = random.uniform(*self.scale_range)
            flow = self._scale_flow(flow, scale_factor)

        if random.random() < self.translation_prob:
            tx = random.randint(-self.translation_range, self.translation_range)
            ty = random.randint(-self.translation_range, self.translation_range)
            flow = self._translate_flow(flow, tx, ty)

        if random.random() < self.noise_prob:
            flow = self._add_noise(flow)

        if random.random() < self.contrast_prob:
            contrast_factor = random.uniform(*self.contrast_range)
            flow = self._adjust_contrast(flow, contrast_factor)

        return flow

    def _horizontal_flip(self, flow: torch.Tensor) -> torch.Tensor:
        flipped = torch.flip(flow, dims=[2])
        flipped[0] = -flipped[0]
        return flipped

    def _vertical_flip(self, flow: torch.Tensor) -> torch.Tensor:
        flipped = torch.flip(flow, dims=[1])
        flipped[1] = -flipped[1]
        return flipped

    def _rotate_flow(self, flow: torch.Tensor, angle: float) -> torch.Tensor:
        angle_rad = np.deg2rad(angle)
        cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)

        rotation_matrix = torch.tensor(
            [[cos_a, -sin_a], [sin_a, cos_a]],
            dtype=flow.dtype,
            device=flow.device,
        )

        flow_batch = flow.unsqueeze(0)
        theta = torch.tensor(
            [[cos_a, -sin_a, 0.0], [sin_a, cos_a, 0.0]],
            dtype=flow.dtype,
            device=flow.device,
        ).unsqueeze(0)

        grid = F.affine_grid(theta, flow_batch.shape, align_corners=False)
        rotated_image = F.grid_sample(
            flow_batch, grid, align_corners=False, padding_mode="border"
        ).squeeze(0)

        h, w = flow.shape[1], flow.shape[2]
        flow_vectors = rotated_image.view(2, -1).t()
        rotated_vectors = torch.mm(flow_vectors, rotation_matrix)
        return rotated_vectors.t().view(2, h, w)

    def _scale_flow(self, flow: torch.Tensor, scale_factor: float) -> torch.Tensor:
        flow_batch = flow.unsqueeze(0)
        _, _, h, w = flow_batch.shape
        new_h, new_w = int(h * scale_factor), int(w * scale_factor)

        scaled = F.interpolate(
            flow_batch, size=(new_h, new_w), mode="bilinear", align_corners=False
        )

        if new_h != h or new_w != w:
            if new_h >= h and new_w >= w:
                start_h = (new_h - h) // 2
                start_w = (new_w - w) // 2
                scaled = scaled[:, :, start_h : start_h + h, start_w : start_w + w]
            else:
                pad_h = (h - new_h) // 2
                pad_w = (w - new_w) // 2
                scaled = F.pad(
                    scaled,
                    (pad_w, w - new_w - pad_w, pad_h, h - new_h - pad_h),
                    mode="replicate",
                )

        vector_scale = flow.new_tensor([new_w / w, new_h / h]).view(1, 2, 1, 1)
        scaled = scaled * vector_scale
        return scaled.squeeze(0)

    def _translate_flow(self, flow: torch.Tensor, tx: int, ty: int) -> torch.Tensor:
        if tx == 0 and ty == 0:
            return flow
        flow_batch = flow.unsqueeze(0)
        theta = torch.tensor(
            [
                [1.0, 0.0, 2.0 * tx / flow.shape[2]],
                [0.0, 1.0, 2.0 * ty / flow.shape[1]],
            ],
            dtype=flow.dtype,
            device=flow.device,
        ).unsqueeze(0)
        grid = F.affine_grid(theta, flow_batch.shape, align_corners=False)
        translated = F.grid_sample(
            flow_batch, grid, align_corners=False, padding_mode="border"
        )
        return translated.squeeze(0)

    def _add_noise(self, flow: torch.Tensor) -> torch.Tensor:
        noise = torch.randn_like(flow) * self.noise_std
        return flow + noise

    def _adjust_contrast(
        self, flow: torch.Tensor, contrast_factor: float
    ) -> torch.Tensor:
        mean = flow.mean(dim=(1, 2), keepdim=True)
        return (flow - mean) * contrast_factor + mean
