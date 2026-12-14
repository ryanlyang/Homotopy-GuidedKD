"""Six-class accuracy/AUC and pairwise QCD rejection, with explicit censoring."""
import numpy as np
from sklearn.metrics import roc_auc_score
from .config import CLASS_NAMES


def rejection(labels, probabilities, signal, efficiency):
    score = probabilities[:, signal] / np.maximum(probabilities[:, signal] + probabilities[:, 0], 1e-300)
    sig = score[labels == signal]
    bkg = score[labels == 0]
    if not len(sig) or not len(bkg):
        raise ValueError("Signal and QCD required for rejection")
    rank = max(0, int(np.ceil(efficiency * len(sig))) - 1)
    threshold = float(np.sort(sig)[::-1][rank])
    passing = int(np.count_nonzero(bkg >= threshold))
    return dict(status="measured" if passing else "censored", rejection=len(bkg) / passing if passing else None,
                threshold=threshold, qcd_passing=passing, qcd_total=len(bkg),
                signal_total=len(sig), achieved_efficiency=float(np.mean(sig >= threshold)))


def evaluate(labels, probabilities):
    labels = np.asarray(labels)
    p = np.asarray(probabilities, np.float64)
    if p.shape != (len(labels), 6) or not np.isfinite(p).all() or np.any(p < 0) or not np.allclose(p.sum(1), 1., atol=2e-6):
        raise ValueError("Invalid prediction probabilities")
    if set(np.unique(labels)) != set(range(6)):
        raise ValueError("Evaluation requires all six classes")
    ce = float(-np.log(np.maximum(p[np.arange(len(labels)), labels], 1e-30)).mean())
    auc = float(np.mean([roc_auc_score(labels == c, p[:, c]) for c in range(6)]))
    return dict(rows=len(labels), accuracy=float(np.mean(p.argmax(1) == labels)), macro_auc=auc,
                cross_entropy=ce, class_counts=np.bincount(labels, minlength=6).tolist(),
                rejection={name: {f"R{int(100 * eff)}": rejection(labels, p, c, eff)
                                  for eff in (.3, .5, .7)} for c, name in enumerate(CLASS_NAMES) if c})


def selection_key(metrics, epoch):
    values = [r["R50"]["rejection"] for r in metrics["rejection"].values()]
    log_rejection = float(np.mean(np.log(values))) if all(v is not None for v in values) else -float("inf")
    return metrics["macro_auc"], -metrics["cross_entropy"], log_rejection, -epoch


def recovery(value, low, high, *, logarithmic=False):
    if any(x is None for x in (value, low, high)) or high <= low:
        return None
    if logarithmic:
        if min(value, low, high) <= 0:
            return None
        return float(100 * np.log(value / low) / np.log(high / low))
    return 100 * (value - low) / (high - low)
