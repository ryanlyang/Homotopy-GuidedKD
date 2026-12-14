"""Exact integer salience matcher, extracted from the research implementation."""
import numpy as np


def match_particles(hlt, offline):
    """Maximize salience x angular closeness, then exact documented tie breaks."""
    hpt, opt = hlt.pt, offline.pt
    dr = np.hypot(hlt.eta[:, None] - offline.eta,
                  (hlt.phi[:, None] - offline.phi + np.pi) % (2 * np.pi) - np.pi)
    qdr = np.rint(dr / 1e-7).astype(np.int64)
    response = np.abs(np.log(hpt[:, None] / opt))
    qresponse = np.rint(response / 1e-7).astype(np.int64)
    hw = 10000 + np.rint(hpt / hpt.sum() * 1000000).astype(np.int64)
    ow = 10000 + np.rint(opt / opt.sum() * 1000000).astype(np.int64)
    utility = (hw[:, None].astype(object) + ow.astype(object)) * np.maximum(8000000 - np.minimum(qdr, 8000000), 0).astype(object)
    result = production_pairing_from_matrices(utility=utility, qdr=qdr, qresponse=qresponse,
        hlt_salience=hw, offline_salience=ow, hlt_category=hlt.category,
        offline_category=offline.category, hlt_charge=hlt.charge,
        offline_charge=offline.charge, native_offline_index=np.arange(len(offline)))
    validate_pairing(result, nh=len(hlt), no=len(offline))
    return result

def _integer_hungarian(cost: list[list[int]]) -> list[int]:
    """Exact rectangular Hungarian solver over arbitrary-precision integers."""

    n = len(cost)
    m = len(cost[0]) if n else 0
    if n > m or any(len(row) != m for row in cost):
        raise ValueError("integer Hungarian requires a rectangular n <= m matrix")
    if n == 0:
        return []
    u = [0] * (n + 1)
    v = [0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv: list[int | None] = [None] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta: int | None = None
            j1 = 0
            row = cost[i0 - 1]
            for j in range(1, m + 1):
                if used[j]:
                    continue
                current = row[j - 1] - u[i0] - v[j]
                if minv[j] is None or current < minv[j]:
                    minv[j] = current
                    way[j] = j0
                if delta is None or minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            if delta is None:
                raise RuntimeError("integer Hungarian found no augmenting column")
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                elif minv[j] is not None:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    assignment = [-1] * n
    for j in range(1, m + 1):
        if p[j]:
            assignment[p[j] - 1] = j - 1
    if any(value < 0 for value in assignment):
        raise RuntimeError("integer Hungarian returned an incomplete assignment")
    return assignment


def validate_pairing(mapping: np.ndarray, *, nh: int, no: int) -> None:
    value = np.asarray(mapping)
    if value.dtype.kind not in "iu" or value.shape != (nh,):
        raise ValueError("full-cardinality mapping must be integer [HLT particles]")
    if np.any((value < -1) | (value >= no)):
        raise ValueError("full-cardinality mapping contains an out-of-bounds endpoint")
    accepted = value[value >= 0]
    if len(accepted) != min(nh, no):
        raise ValueError("full-cardinality mapping does not cover the smaller side")
    if len(np.unique(accepted)) != len(accepted):
        raise ValueError("full-cardinality mapping reuses an offline endpoint")
    if nh <= no and np.any(value < 0):
        raise ValueError("full-cardinality mapping abstained despite HLT being smaller")

def _validated_arrays(**arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    utility = np.asarray(arrays["utility"], dtype=object)
    qdr = np.asarray(arrays["qdr"], np.int64)
    qresponse = np.asarray(arrays["qresponse"], np.int64)
    if qdr.ndim != 2 or utility.shape != qdr.shape or qresponse.shape != qdr.shape:
        raise ValueError("salience production edge matrices differ")
    nh, no = qdr.shape
    vectors = (
        np.asarray(arrays["hlt_salience"], np.int64),
        np.asarray(arrays["offline_salience"], np.int64),
        np.asarray(arrays["hlt_category"]), np.asarray(arrays["offline_category"]),
        np.asarray(arrays["hlt_charge"]), np.asarray(arrays["offline_charge"]),
        np.asarray(arrays["native_offline_index"], np.int64),
    )
    shapes = ((nh,), (no,), (nh,), (no,), (nh,), (no,), (no,))
    if any(value.shape != shape for value, shape in zip(vectors, shapes, strict=True)):
        raise ValueError("salience particle vectors differ from edge matrices")
    if np.any(qdr < 0) or np.any(qresponse < 0):
        raise ValueError("canonical salience edge matrices must be nonnegative")
    if any(int(value) < 0 for value in utility.flat):
        raise ValueError("salience utility must be nonnegative")
    hweight, oweight, _, _, _, _, native = vectors
    if np.any(hweight <= 0) or np.any(oweight <= 0):
        raise ValueError("salience weights must be positive")
    if np.any(native < 0) or len(np.unique(native)) != no:
        raise ValueError("native offline indices must be unique and nonnegative")
    return (utility, qdr, qresponse, *vectors)


def production_pairing_from_matrices(**arrays: np.ndarray) -> np.ndarray:
    """Solve every registered objective exactly with arbitrary integers."""

    (
        utility, qdr, qresponse, hweight, oweight, hcat, ocat,
        hcharge, ocharge, native,
    ) = _validated_arrays(**arrays)
    nh, no = qdr.shape
    if nh == 0 or no == 0:
        return np.full(nh, -1, np.int32)
    pair_count = min(nh, no)
    sentinel = int(np.max(native)) + 1
    native_base = sentinel + 1
    native_places = [pow(native_base, nh - 1 - row) for row in range(nh)]
    native_max = sentinel * sum(native_places)

    lower_max = native_max
    charge_unit = lower_max + 1
    lower_max += pair_count * charge_unit
    category_unit = lower_max + 1
    lower_max += pair_count * category_unit
    response_unit = lower_max + 1
    lower_max += pair_count * int(np.max(qresponse, initial=0)) * response_unit
    larger_max = int(max(np.max(hweight, initial=0), np.max(oweight, initial=0)))
    salience_unit = lower_max + 1
    lower_max += pair_count * larger_max * salience_unit
    qdr_unit = lower_max + 1
    lower_max += pair_count * int(np.max(qdr, initial=0)) * qdr_unit
    primary_unit = lower_max + 1
    utility_max = max(int(value) for value in utility.flat)

    valid_hcharge = np.isin(hcharge, (-1, 0, 1))
    valid_ocharge = np.isin(ocharge, (-1, 0, 1))
    real_cost: list[list[int]] = []
    for i in range(nh):
        row = []
        for j in range(no):
            larger = int(oweight[j] if nh <= no else hweight[i])
            row.append(
                (utility_max - int(utility[i, j])) * primary_unit
                + int(qdr[i, j]) * qdr_unit
                + (larger_max - larger) * salience_unit
                + int(qresponse[i, j]) * response_unit
                + int(hcat[i] != ocat[j]) * category_unit
                + int(valid_hcharge[i] and valid_ocharge[j] and hcharge[i] != ocharge[j])
                * charge_unit
                + int(native[j]) * native_places[i]
            )
        real_cost.append(row)

    if nh <= no:
        return np.asarray(_integer_hungarian(real_cost), np.int32)

    dummy_count = nh - no
    cost = [
        row + [sentinel * native_places[i]] * dummy_count
        for i, row in enumerate(real_cost)
    ]
    selected = _integer_hungarian(cost)
    return np.asarray([column if column < no else -1 for column in selected], np.int32)
