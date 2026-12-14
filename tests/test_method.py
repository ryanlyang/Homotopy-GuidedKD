from copy import deepcopy
import itertools
import numpy as np
import pytest
import torch
from torch.nn import functional as F
from hlt_classification.artifacts import load, seal, verify, write_json, reference
from hlt_classification.config import DEFAULT, LADDER, learning_rate, stages, teachers
from hlt_classification.data import balanced_draws, batches
from hlt_classification.losses import objective
from hlt_classification.matching import match_particles, _integer_hungarian
from hlt_classification.metrics import evaluate, recovery, selection_key
from hlt_classification.model import Classifier, load_weaver, model_config
from hlt_classification.particles import physical, build_inputs
from hlt_classification.views import build_view, union


def test_teacher_graph_and_schedule():
    c = deepcopy(DEFAULT)
    assert teachers("DE000", c) == ["OFFLINE", "CONCAT", *LADDER[:-1]]
    assert teachers("UE050", c) == ["OFFLINE", "CONCAT"]
    assert teachers("DirectKD", c) == ["OFFLINE"]
    assert "FUSION" not in stages(c)
    c["use_fusion"] = True
    assert "FUSION" in teachers("DE000", c)
    assert "M0HLT" not in teachers("DE000", c)
    assert learning_rate(2., c) == c["learning_rate"]
    assert learning_rate(20., c) == c["minimum_learning_rate"]


@pytest.mark.parametrize("nh,no", [(2, 5), (5, 2), (3, 3)])
def test_geometry_endpoints_and_nested_tail(raw_particles, nh, no):
    h, o = physical(raw_particles(nh, .03)), physical(raw_particles(no))
    mapping = match_particles(h, o)
    assert (mapping >= 0).sum() == min(nh, no)
    ident = "a" * 64
    hlt = build_view(identity=ident, proxy=h, offline=None, coordinate="D000")
    assert hlt is h
    hybrid = build_view(identity=ident, proxy=h, offline=o, coordinate="U000", mapping=mapping)
    middle = build_view(identity=ident, proxy=h, offline=o, coordinate="U050", mapping=mapping)
    aligned = build_view(identity=ident, proxy=h, offline=o, coordinate="U100", mapping=mapping)
    assert len(aligned) == nh
    assert len(hybrid) == max(nh, no)
    assert len(aligned) <= len(middle) <= len(hybrid)
    assert len(union(h, o)) == nh + no
    feature_view = build_view(identity=ident, proxy=h, offline=o, coordinate="D066", mapping=mapping)
    ix = np.flatnonzero(mapping >= 0)
    np.testing.assert_allclose(feature_view.p4[ix], h.p4[ix] / 3 + 2 * o.p4[mapping[ix]] / 3)
    for p in (h, o, hybrid, middle, aligned, feature_view):
        features, vectors = build_inputs(p)
        assert features.shape == (len(p), 17) and vectors.shape == (len(p), 4)


def test_exact_hungarian_against_exhaustive():
    rng = np.random.default_rng(12)
    for n, m in ((2, 3), (3, 3), (3, 5)):
        cost = [[int(v) * 10**40 for v in row] for row in rng.integers(0, 100, size=(n, m))]
        actual = _integer_hungarian(cost)
        score = sum(cost[i][j] for i, j in enumerate(actual))
        reference_score = min(sum(cost[i][j] for i, j in enumerate(js)) for js in itertools.permutations(range(m), n))
        assert score == reference_score


def test_class_sampler_keeps_population_and_has_no_pt_argument():
    labels = np.r_[np.zeros(1000, dtype=int), np.repeat(np.arange(1, 6), 10)]
    draws = balanced_draws(labels, 60000, 42, 1)
    counts = np.bincount(labels[draws], minlength=6)
    assert np.all(np.abs(counts - 10000) < 400)
    assert np.array_equal(draws, balanced_draws(labels, 60000, 42, 1))
    assert len(np.unique(draws)) < len(draws)
    assert sum(map(len, batches(np.arange(17), 8))) == 17
    assert all(2 <= len(b) <= 8 for b in batches(np.arange(17), 8))


def test_auxiliary_gradients_do_not_train_deployed_head():
    torch.manual_seed(3)
    c = deepcopy(DEFAULT)
    encoder = torch.nn.Linear(4, 8)
    classifier = torch.nn.Linear(8, 6)
    emb_head, logit_head = torch.nn.Linear(8, 8), torch.nn.Linear(8, 6)
    h = encoder(torch.randn(5, 4))
    logits = classifier(h)
    target_h = torch.randn(5, 8, requires_grad=True)
    target_p = torch.randn(5, 6).softmax(-1).requires_grad_()
    targets = {"OFFLINE": dict(embeddings=target_h, probabilities=target_p)}
    loss, parts = objective(logits, torch.arange(5), {"OFFLINE": emb_head(h)}, {"OFFLINE": logit_head(h)}, targets, stage="UE050", config=c)
    auxiliary = c["embedding_weight"] * parts["embedding"] + c["auxiliary_kd_weight"] * parts["kd"]
    gradients = torch.autograd.grad(auxiliary, [encoder.weight, classifier.weight, target_h, target_p], allow_unused=True, retain_graph=True)
    assert gradients[0].abs().sum() > 0
    assert gradients[1:] == (None, None, None)
    expected = parts["ce"] + 10 * parts["embedding"] + parts["kd"]
    torch.testing.assert_close(loss, expected)
    direct, terms = objective(logits, torch.arange(5), {}, {}, targets, stage="DirectKD", config=c)
    torch.testing.assert_close(direct, .25 * terms["ce"] + .75 * terms["kd"])
    assert torch.autograd.grad(terms["kd"], classifier.weight)[0].abs().sum() > 0


def test_metrics_ties_censoring_and_recovery():
    labels = np.tile(np.arange(6), 4)
    p = np.eye(6)[labels] * .9 + np.ones((len(labels), 6)) / 60
    m = evaluate(labels, p)
    assert m["macro_auc"] == m["accuracy"] == 1
    assert m["rejection"]["X_bb"]["R50"]["status"] == "censored"
    assert recovery(12., 10., 20.) == 20.
    assert recovery(12., 10., 10.) is None
    assert recovery(None, 10., 20.) is None
    assert selection_key(m, 1) > selection_key(m, 2)


def test_payload_and_metadata_corruption_fail(tmp_path):
    p = tmp_path / "test.bin"
    p.write_bytes(b"abc")
    ref = reference(p, tmp_path)
    assert verify(tmp_path, ref) == p
    p.write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        verify(tmp_path, ref)
    value = seal("PROBE", parent="a" * 64)
    write_json(tmp_path / "meta.json", value)
    assert load(tmp_path / "meta.json", "PROBE") == value
    value["parent"] = "b" * 64
    write_json(tmp_path / "meta.json", value)
    with pytest.raises(ValueError, match="Invalid"):
        load(tmp_path / "meta.json", "PROBE")


def test_native_weaver_adapter_forward_gradient_and_auxiliary_removal():
    overrides = dict(embed_dims=[16, 32, 16], pair_embed_dims=[8, 8, 8], num_heads=2, num_layers=2, num_cls_layers=1)
    net = Classifier(["OFFLINE"], overrides=overrides).eval()
    direct = load_weaver()(**model_config(overrides)).eval()
    direct.load_state_dict(net.mod.state_dict())
    x = torch.randn(3, 17, 16)
    xyz = torch.randn(3, 3, 16)
    v = torch.cat((xyz, torch.sqrt(xyz.square().sum(1, keepdim=True) + 1)), 1)
    mask = torch.ones(3, 1, 16, dtype=torch.bool)
    logits, h, predicted, aux = net(x, v, mask, auxiliary=True)
    torch.testing.assert_close(logits, direct(x, v=v, mask=mask), atol=1e-6, rtol=1e-5)
    loss = logits.square().mean() + predicted["OFFLINE"].square().mean() + aux["OFFLINE"].square().mean()
    loss.backward()
    assert net.mod.embed.embed[0].weight.grad is not None
    deploy = Classifier(overrides=overrides).eval()
    deploy.load_state_dict(net.native_state(), strict=True)
    torch.testing.assert_close(logits, deploy(x, v, mask)[0], atol=1e-6, rtol=1e-5)
