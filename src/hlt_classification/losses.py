"""Main-head CE for HGKD; main-head CE+KD only for the direct control."""
import torch
from torch.nn import functional as F


def kd(logits, target, temperature):
    target = target.detach().float()
    if target.shape != logits.shape or not torch.isfinite(target).all() or (target < 0).any():
        raise ValueError("Invalid teacher probability targets")
    if not torch.allclose(target.sum(-1), torch.ones_like(target[:, 0]), atol=2e-6, rtol=0):
        raise ValueError("Teacher probabilities do not sum to one")
    return temperature**2 * F.kl_div((logits.float() / temperature).log_softmax(-1), target, reduction="batchmean")


def objective(logits, labels, predictions, auxiliary_logits, targets, *, stage, config):
    ce = F.cross_entropy(logits.float(), labels.long())
    parts = {"ce": ce}
    if stage == "DirectKD":
        parts["kd"] = kd(logits, targets["OFFLINE"]["probabilities"], config["temperature"])
        total = config["direct_ce_weight"] * ce + config["direct_kd_weight"] * parts["kd"]
    elif targets:
        if set(predictions) != set(targets) or set(auxiliary_logits) != set(targets):
            raise ValueError("Teacher head and target inventories differ")
        parts["embedding"] = sum(F.smooth_l1_loss(predictions[t].float(), targets[t]["embeddings"].detach().float(), beta=1.) for t in targets) / len(targets)
        parts["kd"] = sum(kd(auxiliary_logits[t], targets[t]["probabilities"], config["temperature"]) for t in targets) / len(targets)
        total = ce + config["embedding_weight"] * parts["embedding"] + config["auxiliary_kd_weight"] * parts["kd"]
    else:
        total = ce
    if not torch.isfinite(total):
        raise ValueError("Nonfinite training objective")
    return total, parts
