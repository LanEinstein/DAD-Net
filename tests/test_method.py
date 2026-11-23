import math

import numpy as np
import pytest
import torch

from dadnet.alignment import gaussian_sliced_wasserstein_distance as gswd
from dadnet.backbone import MicroFlowNeXt, MicroSelfAttention
from dadnet.model import DADNet
from dadnet.augmentation import OpticalFlowAugmentation
from dadnet.data import read_flow


def test_projected_gaussian_moments_and_permutation():
    student = torch.tensor([[1.0], [3.0]], requires_grad=True)
    teacher = torch.tensor([[2.0], [6.0]], requires_grad=True)
    loss = gswd(student, teacher)
    torch.testing.assert_close(loss, torch.tensor(5.0))
    loss.backward()
    assert torch.isfinite(student.grad).all() and torch.isfinite(teacher.grad).all()
    data = torch.randn(2, 3, 4, 4)
    assert gswd(data, data.flip([0, 2])).item() < 1e-10
    assert gswd(student[:1], student[:1]).item() == 0


def test_fc_sn_and_vector_augmentation():
    model = MicroFlowNeXt(input_size=32, dims=[4, 8, 12, 16])
    x = torch.zeros(1, 2, 32, 32)
    x[:, 0] = 1
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(model.spatial_transform(x), x, atol=2e-6, rtol=0)
        model.fc_loc[-1].bias.copy_(torch.tensor([0.0, -1.0, 0.25, 1.0, 0.0, 0.0]))
        result = model.spatial_transform(x)[0, :, 16, 16]
        torch.testing.assert_close(result, torch.tensor([0.0, -1.0]), atol=2e-6, rtol=0)
    aug = OpticalFlowAugmentation()
    torch.testing.assert_close(
        aug._rotate_flow(x[0], 90)[:, 16, 16], torch.tensor([0.0, -1.0])
    )
    torch.testing.assert_close(aug._horizontal_flip(x[0])[0], -x[0, 0])


def test_attention_axis_and_frozen_teacher():
    attn = MicroSelfAttention(8)
    x = torch.randn(3, 8)
    y, a = attn(x)
    z = attn.norm(x)
    p = attn.projection(z)
    torch.testing.assert_close(a, (p @ p.T / math.sqrt(8)).softmax(1))
    torch.testing.assert_close(y, a @ z + 0.1 * attn.enhance(z))
    teacher = MicroFlowNeXt(input_size=32, dims=[4, 8, 12, 16])
    student = MicroFlowNeXt(input_size=32, dims=[4, 6, 10, 14])
    dual = DADNet(teacher, student, {0: True, 1: True, 2: False, 3: False}, 0.5).train()
    original = {k: v.clone() for k, v in teacher.state_dict().items()}
    assert isinstance(dual.adapters["0"], torch.nn.Identity)
    assert set(dual.adapters) == {"0", "1"}
    loss = dual(torch.randn(3, 2, 32, 32), torch.tensor([0, 1, 2]))
    loss.backward()
    assert dual.adapters["1"][0].weight.grad.abs().sum() > 0
    assert student.head.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in teacher.parameters())
    for k, v in teacher.state_dict().items():
        torch.testing.assert_close(v, original[k])


def test_input_checks(tmp_path):
    path = tmp_path / "flow.npy"
    arr = np.ones((224, 224, 2), dtype=np.float32)
    np.save(path, arr)
    assert read_flow(path).shape == (2, 224, 224)
    arr[0, 0, 1] = np.nan
    np.save(path, arr)
    with pytest.raises(ValueError, match="Nonfinite"):
        read_flow(path)
    np.save(path, arr[:32])
    with pytest.raises(ValueError, match="two-channel"):
        read_flow(path)


def test_scale_reorients_by_realized_grid_dimensions():
    aug = OpticalFlowAugmentation()
    flow = torch.ones(2, 224, 224)
    torch.testing.assert_close(aug._scale_flow(flow, 1.004), flow)
    rectangular = torch.ones(2, 30, 50)
    scaled = aug._scale_flow(rectangular, 0.95)
    torch.testing.assert_close(scaled[:, 15, 25], torch.tensor([47 / 50, 28 / 30]))
