"""Physical particles and validity checks; no model-visible provenance fields."""
from dataclasses import dataclass
import numpy as np

FIELDS = ("px", "py", "pz", "energy", "charge", "isChargedHadron",
          "isNeutralHadron", "isPhoton", "isElectron", "isMuon",
          "d0val", "dzval", "d0err", "dzerr")
FEATURE_NAMES = ("pt_log", "e_log", "logptrel", "logerel", "deltaR", "charge",
                 "isChargedHadron", "isNeutralHadron", "isPhoton", "isElectron", "isMuon",
                 "d0", "d0err", "dz", "dzerr", "deta", "dphi")

@dataclass(frozen=True)
class Particles:
    p4: np.ndarray
    charge: np.ndarray
    category: np.ndarray
    tracking: np.ndarray
    valid: np.ndarray
    keys: tuple[str, ...]

    def __post_init__(self):
        n = len(self.keys)
        if len(set(self.keys)) != n or any(not isinstance(k, str) or not k for k in self.keys):
            raise ValueError("Particle keys must be unique nonempty strings")
        arrays = {"p4": (self.p4, np.float64, (n, 4)),
                  "charge": (self.charge, np.int8, (n,)),
                  "category": (self.category, np.int8, (n,)),
                  "tracking": (self.tracking, np.float64, (n, 4)),
                  "valid": (self.valid, np.bool_, (n, 4))}
        for name, (raw, dtype, shape) in arrays.items():
            original = np.asarray(raw)
            if original.shape != shape or not np.isfinite(original).all():
                raise ValueError(f"Invalid shared particle {name}")
            arr = np.array(original, dtype=dtype, copy=True)
            if not np.array_equal(original, arr):
                raise ValueError(f"Lossy discrete conversion: {name}")
            arr.setflags(write=False)
            object.__setattr__(self, name, arr)
        if not np.isin(self.category, range(6)).all() or not np.isin(self.charge, (-1, 0, 1)).all():
            raise ValueError("Invalid identity/charge")
        known = self.category != 5
        charged = self.charge != 0
        if np.any(known & (charged != np.isin(self.category, (0, 3, 4)))):
            raise ValueError("Charge/category inconsistency")
        if np.any(self.valid[~charged]) or np.any(self.tracking[~self.valid] != 0):
            raise ValueError("Tracking applicability/invalid placeholders differ")
        if np.any(self.valid[:, 2:] & ~self.valid[:, :2]):
            raise ValueError("Valid uncertainty without a valid value")
        if np.any((self.tracking[:, 2:] <= 0) & self.valid[:, 2:]):
            raise ValueError("Nonpositive valid uncertainty")
        p2 = (self.p4[:, :3] ** 2).sum(axis=1)
        if np.any(self.p4[:, 3] <= 0) or np.any(self.pt <= 0):
            raise ValueError("Nonpositive pT/energy")
        if np.any(self.p4[:, 3] ** 2 < p2 - 2e-6 * np.maximum(p2, 1.)):
            raise ValueError("Spacelike four-vector beyond source-rounding tolerance")

    def __len__(self):
        return len(self.keys)

    @property
    def pt(self):
        return np.hypot(self.p4[:, 0], self.p4[:, 1])

    @property
    def eta(self):
        return np.arcsinh(self.p4[:, 2] / self.pt)

    @property
    def phi(self):
        return np.arctan2(self.p4[:, 1], self.p4[:, 0])

    @property
    def mass(self):
        return np.sqrt(np.maximum(0., self.p4[:, 3] ** 2 - (self.p4[:, :3] ** 2).sum(axis=1)))

    def take(self, indices) -> "Particles":
        i = np.asarray(indices, dtype=np.int64)
        return Particles(self.p4[i], self.charge[i], self.category[i], self.tracking[i],
                         self.valid[i], tuple(self.keys[k] for k in i))


def wrap_phi(value):
    return (np.asarray(value) + np.pi) % (2 * np.pi) - np.pi


def physical(raw, *, unit="mm", zero_error="error_only_unavailable"):
    """Convert explicit source units; never infer invalid measurements."""
    raw = np.asarray(raw, np.float64)
    if raw.ndim != 2 or raw.shape[1] != 14 or not len(raw) or not np.isfinite(raw).all():
        raise ValueError("Expected nonempty finite [particles,14] source columns")
    if unit not in ("mm", "cm") or zero_error not in ("error_only_unavailable", "value_and_error_unavailable"):
        raise ValueError("Explicit tracking units and zero-error convention required")
    charge, flags = raw[:, 4], raw[:, 5:10]
    if not np.isin(charge, (-1, 0, 1)).all() or not np.isin(flags, (0, 1)).all() or np.any(flags.sum(1) > 1):
        raise ValueError("Invalid charge or PID flags")
    category = np.where(flags.sum(1) == 1, flags.argmax(1), 5)
    tr = raw[:, 10:14].copy()
    if np.any(tr[:, 2:] < 0):
        raise ValueError("Negative uncertainty: resolve source sentinel convention")
    valid = np.broadcast_to(charge[:, None] != 0, tr.shape).copy()
    valid[:, 2:] &= tr[:, 2:] > 0
    if zero_error == "value_and_error_unavailable":
        valid[:, :2] &= valid[:, 2:]
    tr[~valid] = 0.
    tr *= 10. if unit == "cm" else 1.
    return Particles(raw[:, :4], charge, category, tr, valid, tuple(map(str, range(len(raw)))))


def build_inputs(p):
    """Historical FullSim frontend: 17 scalar channels plus physical p4."""
    if not len(p):
        raise ValueError("Empty jet")
    p4 = p.p4
    summed = p4.sum(0)
    jet_pt = max(float(np.hypot(*summed[:2])), 1e-8)
    jet_energy = max(float(summed[3]), 1e-8)
    jet_eta = np.arcsinh(summed[2] / jet_pt)
    jet_phi = np.arctan2(summed[1], summed[0])
    pt = np.maximum(p.pt, 1e-8)
    eta = np.arcsinh(p4[:, 2] / pt)
    phi = np.arctan2(p4[:, 1], p4[:, 0])
    deta = (eta - jet_eta) * (-1 if jet_eta < 0 else 1)
    dphi = wrap_phi(phi - jet_phi)
    energy = np.maximum(p4[:, 3], 1e-8)
    one_hot = np.zeros((len(p), 5))
    known = p.category < 5
    one_hot[np.flatnonzero(known), p.category[known]] = 1.
    tr = p.tracking
    values = np.column_stack((
        np.clip((np.log(pt) - 1.7) * .7, -5, 5),
        np.clip((np.log(energy) - 2.) * .7, -5, 5),
        np.clip((np.log(pt / jet_pt) + 4.7) * .7, -5, 5),
        np.clip((np.log(energy / jet_energy) + 4.7) * .7, -5, 5),
        np.clip((np.hypot(deta, dphi) - .2) * 4, -5, 5), p.charge, one_hot,
        np.arcsinh(tr[:, 0] / .1) / 4, np.log1p(tr[:, 2] / .02) / 2,
        np.arcsinh(tr[:, 1] / .2) / 4, np.log1p(tr[:, 3] / .05) / 2,
        deta, dphi)).astype(np.float32)
    vectors = p4.astype(np.float32)
    if not np.isfinite(values).all() or not np.isfinite(vectors).all():
        raise ValueError("Nonfinite model inputs")
    return values, vectors
