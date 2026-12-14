from copy import deepcopy
import numpy as np
import pytest
import torch
from hlt_classification.config import DEFAULT
from hlt_classification.model import new_model, forward, Classifier, load_weaver, model_config


def particle_batch(device):
    gen = torch.Generator().manual_seed(22)
    features = torch.randn(3, 17, 16, generator=gen).to(device)
    xyz = torch.randn(3, 3, 16, generator=gen).to(device)
    vectors = torch.cat((xyz, (xyz.square().sum(1, keepdim=True) + 1).sqrt()), 1)
    mask = torch.ones(3, 1, 16, dtype=torch.bool, device=device)
    return dict(features=features, vectors=vectors, mask=mask,
                context_features=features.clone(), context_vectors=vectors.clone(), context_mask=mask.clone())


def test_optional_fusion_native_primary_and_cross_attention():
    config = dict(deepcopy(DEFAULT), use_fusion=True, precision="fp32")
    net = new_model("FUSION", config).eval()
    raw = particle_batch("cpu")
    # Injection projections start at zero, so the freshly initialized model is
    # exactly the primary ParT. Then verify the live residual actually learns.
    logits, embedding, _, _ = forward(net, raw, "FUSION")
    baseline = net.primary_mod(raw["features"], v=raw["vectors"], mask=raw["mask"])
    torch.testing.assert_close(logits, baseline, atol=1e-6, rtol=1e-5)
    assert embedding.shape == (3, 128)
    loss = torch.nn.functional.cross_entropy(logits, torch.arange(3))
    loss.backward()
    assert net.injections[0].residual_projection.weight.grad.abs().sum() > 0
    with torch.no_grad():
        net.injections[0].residual_projection.weight.normal_(std=.01)
    altered = forward(net, raw, "FUSION")[0]
    assert not torch.allclose(altered, baseline, atol=1e-7, rtol=1e-7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not installed")
def test_full_paper_model_gpu_fp32_parity_and_bf16_backward():
    device = torch.device("cuda")
    raw = particle_batch(device)
    net = Classifier(["OFFLINE"]).to(device).eval()
    direct = load_weaver()(**model_config()).to(device).eval()
    direct.load_state_dict(net.mod.state_dict(), strict=True)
    x1 = raw["features"].detach().clone().requires_grad_()
    x2 = raw["features"].detach().clone().requires_grad_()
    a = net(x1, raw["vectors"], raw["mask"])[0]
    b = direct(x2, v=raw["vectors"], mask=raw["mask"])
    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
    a.square().mean().backward()
    b.square().mean().backward()
    torch.testing.assert_close(x1.grad, x2.grad, atol=1e-6, rtol=1e-5)
    for (name, param), other in zip(net.mod.named_parameters(), direct.parameters()):
        assert (param.grad is None) == (other.grad is None), name
        if param.grad is not None:
            torch.testing.assert_close(param.grad, other.grad, atol=1e-6, rtol=1e-5)
    if torch.cuda.is_bf16_supported():
        net.train()
        net.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, h, predictions, aux = net(raw["features"], raw["vectors"], raw["mask"], auxiliary=True)
        loss = logits.float().square().mean() + predictions["OFFLINE"].square().mean() + aux["OFFLINE"].square().mean()
        loss.backward()
        assert torch.isfinite(loss)
        assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
