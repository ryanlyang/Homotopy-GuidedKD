"""ROOT indexing and bounded, memory-mapped input shards for one model view."""
import glob
import hashlib
import json
from pathlib import Path
import awkward as ak
import numpy as np
import torch
import uproot
from .artifacts import load, new_directory, reference, seal, sha256, verify, write_json
from .config import CLASS_NAMES
from .matching import match_particles
from .particles import FIELDS, physical, build_inputs
from .views import build_view, union

SIGNALS = {0: 1, 1: 2, 2: 3, 3: 4, 9: 5}
QCD = set(range(161, 188))
ROLES = ("train", "validation", "final_test")


def input_source():
    root = Path(__file__).parent
    return {name: sha256(root / name) for name in ("data.py", "particles.py", "matching.py", "views.py")}


def _quotas(size, populations):
    if size > sum(populations) or size < 0:
        raise ValueError("Requested split exceeds eligible population")
    if not size:
        return np.zeros(len(populations), np.int64)
    ideal = size * np.asarray(populations, np.float64) / sum(populations)
    quota = np.floor(ideal).astype(np.int64)
    for i in np.argsort(-(ideal - quota), kind="stable")[:size - quota.sum()]:
        quota[i] += 1
    return quota


def prepare(dataset_config, output):
    """Read scalar metadata only; reserve test rows without decoding particles."""
    config_path = Path(dataset_config).resolve()
    c = json.loads(config_path.read_text(encoding="utf-8"))
    allowed = {"sources", "tree", "counts", "seed", "minimum_pt", "tracking_units", "zero_error"}
    if set(c) != allowed or set(c["counts"]) != set(ROLES) or set(c["tracking_units"]) != {"offline", "hlt"}:
        raise ValueError("Dataset configuration must explicitly define sources, tree, counts, seed, pT and units")
    if any(type(c["counts"][r]) is not int or c["counts"][r] < 6 for r in ROLES):
        raise ValueError("Each requested split must contain at least six jets")
    if any(u not in ("mm", "cm") for u in c["tracking_units"].values()):
        raise ValueError("Tracking units must be explicit mm or cm")
    if c["zero_error"] not in ("error_only_unavailable", "value_and_error_unavailable"):
        raise ValueError("Explicit zero-error convention required")
    if not np.isfinite(c["minimum_pt"]) or c["minimum_pt"] < 0 or type(c["seed"]) is not int:
        raise ValueError("Invalid dataset seed or pT threshold")
    records, chunks, seen = [], [], set()
    scalars = ["jet_label", "hlt_matched", "jet_nparticles", "hlt_jet_nparticles", "jet_pt"]
    for group in c["sources"]:
        if set(group) != {"glob", "category"} or group["category"] not in ("qcd", "signal"):
            raise ValueError("Each source requires glob and qcd/signal category")
        pattern = Path(group["glob"])
        pattern = str(pattern if pattern.is_absolute() else config_path.parent / pattern)
        paths = sorted(Path(p).resolve(strict=True) for p in glob.glob(pattern, recursive=True))
        if not paths:
            raise FileNotFoundError(f"No sources matched: {group['glob']}")
        for path in paths:
            checksum = sha256(path)
            if path in seen or checksum in seen:
                raise ValueError("Duplicate source file or byte-identical source copy")
            seen.update((path, checksum))
            file_index = len(records)
            with uproot.open(path) as handle:
                tree = handle[c["tree"]]
                a = tree.arrays(scalars, library="np")
                get = lambda key: np.asarray(a[key])
                labels = get("jet_label")
                if not np.isfinite(labels).all() or not np.equal(labels, labels.astype(np.int64)).all():
                    raise ValueError("Invalid source label codes")
                mapped = np.full(len(labels), -1, np.int8)
                if group["category"] == "qcd":
                    mapped[np.isin(labels, list(QCD))] = 0
                else:
                    for code, target in SIGNALS.items():
                        mapped[labels == code] = target
                for key in scalars:
                    if not np.isfinite(get(key)).all():
                        raise ValueError(f"Nonfinite scalar metadata: {path}: {key}")
                paired = ((get("hlt_matched") == 1) & (get("jet_nparticles") > 0) &
                          (get("hlt_jet_nparticles") > 0) & (get("jet_pt") > c["minimum_pt"]))
                entries = np.flatnonzero((mapped >= 0) & paired)
                chunks.append(np.column_stack((np.full(len(entries), file_index), entries, mapped[entries])).astype(np.int64))
                codes, counts = np.unique(labels, return_counts=True)
                records.append(dict(path=str(path), sha256=checksum, bytes=path.stat().st_size,
                                    category=group["category"], entries=int(tree.num_entries),
                                    eligible=len(entries), raw_label_counts={str(int(k)): int(v) for k, v in zip(codes, counts)}))
            if sha256(path) != checksum:
                raise ValueError("Source changed during indexing")
            print(f"Indexed {file_index + 1} source files; {len(entries):,} eligible rows in latest file", flush=True)
    all_rows = np.concatenate(chunks)
    rng = np.random.default_rng(c["seed"])
    pools = [rng.permutation(np.flatnonzero(all_rows[:, 2] == label)) for label in range(6)]
    if any(not len(p) for p in pools):
        raise ValueError("Every class must be present")
    selected, offsets = {}, np.zeros(6, np.int64)
    for role in ROLES:
        quota = _quotas(c["counts"][role], [len(p) - int(n) for p, n in zip(pools, offsets)])
        if np.any(quota == 0):
            raise ValueError("Each split must contain every class")
        ix = np.concatenate([p[n:n + q] for p, n, q in zip(pools, offsets, quota)])
        rows = all_rows[ix]
        selected[role] = rows[np.lexsort((rows[:, 1], rows[:, 0]))]
        offsets += quota
    with new_directory(output) as out:
        refs = {}
        for role, rows in selected.items():
            p = out / f"{role}.npy"
            np.save(p, rows, allow_pickle=False)
            refs[role] = reference(p, out)
        manifest = seal("DATASET", config=c, class_names=list(CLASS_NAMES), files=records,
                        indexer_source_sha256=sha256(Path(__file__)),
                        splits=refs, eligible=len(all_rows),
                        split_class_counts={r: np.bincount(v[:, 2], minlength=6).tolist() for r, v in selected.items()},
                        split_unit="jet_row", event_independence_verified=False,
                        final_test_accessed=False)
        write_json(out / "dataset.json", manifest)
    return manifest


def read_dataset(root):
    root = Path(root)
    value = load(root / "dataset.json", "DATASET")
    if value["class_names"] != list(CLASS_NAMES) or value["indexer_source_sha256"] != sha256(Path(__file__)):
        raise ValueError("Dataset index source/class semantics changed; prepare a new index")
    rows = {r: np.load(verify(root, ref), mmap_mode="r", allow_pickle=False) for r, ref in value["splits"].items()}
    return value, rows


def row_id(record, entry):
    return hashlib.sha256(f"HGKD_ROW/v1:{record['sha256']}:{int(entry)}".encode()).digest()


def _raw(arrays, prefix, row):
    values = [np.asarray(ak.to_numpy(arrays[prefix + field][row])) for field in FIELDS]
    if any(v.ndim != 1 or len(v) != len(values[0]) for v in values):
        raise ValueError("Particle branch cardinalities differ")
    return np.column_stack(values)


def _ranges(entries, chunk=512):
    """Decode only contiguous selected rows, never a held-out particle row."""
    start = previous = int(entries[0])
    for raw in entries[1:]:
        entry = int(raw)
        if entry != previous + 1 or entry - start >= chunk:
            yield start, previous + 1
            start = entry
        previous = entry
    yield start, previous + 1


def _write_block(out, totals, values, context, ids):
    """Append bounded blocks to a few flat files; random training does no opens."""
    arrays = {"ids": np.stack(ids)}
    for prefix, items in (("", values), ("context_", context)):
        if not items:
            continue
        lengths = [len(item[0]) for item in items]
        arrays[prefix + "offsets"] = (totals[prefix + "particles"] + np.r_[0, np.cumsum(lengths[:-1])]).astype(np.int64)
        arrays[prefix + "features"] = np.concatenate([item[0] for item in items])
        arrays[prefix + "vectors"] = np.concatenate([item[1] for item in items])
        totals[prefix + "particles"] += sum(lengths)
    for name, array in arrays.items():
        with (out / f"{name}.bin").open("ab") as handle:
            np.asarray(array).tofile(handle)
    totals["rows"] += len(values)


def build_cache(dataset_root, output, view, role, *, test_lock=None):
    manifest, splits = read_dataset(dataset_root)
    if role not in ("train", "validation"):
        if role != "final_test" or test_lock is None:
            raise PermissionError("Final-test particle access requires a finalist lock")
        lock = load(test_lock, "FINALISTS")
        if lock["dataset"] != manifest["content_hash"]:
            raise ValueError("Finalist lock belongs to another dataset")
    if view not in ("D000", "OFFLINE", "CONCAT", "FUSION", "U050", "U100", "D066", "D033"):
        raise ValueError("Unknown model input view")
    rows = splits[role]
    with new_directory(output) as out:
        totals = dict(rows=0, particles=0, context_particles=0)
        values, context, ids = [], [], []
        boundaries = np.r_[0, np.flatnonzero(np.diff(rows[:, 0])) + 1, len(rows)]
        for lo, hi in zip(boundaries[:-1], boundaries[1:]):
            local = rows[lo:hi]
            file_index = int(local[0, 0])
            record = manifest["files"][int(file_index)]
            path = Path(record["path"])
            if sha256(path) != record["sha256"]:
                raise ValueError(f"Raw source checksum differs: {path}")
            include_hlt = view != "OFFLINE"
            include_offline = view != "D000"
            prefixes = (["hlt_part_"] if include_hlt else []) + (["part_"] if include_offline else [])
            branches = [prefix + field for prefix in prefixes for field in FIELDS]
            branches += (["hlt_jet_nparticles"] if include_hlt else []) + (["jet_nparticles"] if include_offline else [])
            with uproot.open(path) as handle:
                tree = handle[manifest["config"]["tree"]]
                for first, last in _ranges(local[:, 1]):
                    a = tree.arrays(branches, entry_start=first, entry_stop=last, library="ak", how=dict)
                    for j, entry in enumerate(range(first, last)):
                        identity = row_id(record, entry)
                        def endpoint(prefix, side):
                            raw = _raw(a, prefix, j)
                            count_key = "hlt_jet_nparticles" if side == "hlt" else "jet_nparticles"
                            if len(raw) != int(a[count_key][j]):
                                raise ValueError("Source particle count mismatch")
                            return physical(raw, unit=manifest["config"]["tracking_units"][side],
                                            zero_error=manifest["config"]["zero_error"])
                        hlt = endpoint("hlt_part_", "hlt") if include_hlt else None
                        off = endpoint("part_", "offline") if include_offline else None
                        if view == "FUSION":
                            p = hlt
                            context.append(build_inputs(off))
                        elif view == "CONCAT":
                            p = union(hlt, off)
                        elif view == "OFFLINE":
                            p = off
                        elif view == "D000":
                            p = hlt
                        else:
                            mapping = match_particles(hlt, off)
                            p = build_view(identity=identity.hex(), proxy=hlt, offline=off, coordinate=view, mapping=mapping)
                        values.append(build_inputs(p))
                        ids.append(np.frombuffer(identity, dtype=np.uint8))
                        if len(values) == 512:
                            _write_block(out, totals, values, context, ids)
                            values, context, ids = [], [], []
            if sha256(path) != record["sha256"]:
                raise ValueError("Raw source changed during input construction")
            print(f"Inputs {role}/{view}: {totals['rows'] + len(values):,}/{len(rows):,} rows", flush=True)
        if values:
            _write_block(out, totals, values, context, ids)
        if totals["rows"] != len(rows):
            raise ValueError("Input cache row coverage differs")
        arrays = {"ids": dict(dtype="uint8", shape=[len(rows), 32])}
        for prefix in (("", "context_") if view == "FUSION" else ("",)):
            count = totals[prefix + "particles"]
            with (out / f"{prefix}offsets.bin").open("ab") as handle:
                np.asarray([count], np.int64).tofile(handle)
            arrays[prefix + "offsets"] = dict(dtype="int64", shape=[len(rows) + 1])
            arrays[prefix + "features"] = dict(dtype="float32", shape=[count, 17])
            arrays[prefix + "vectors"] = dict(dtype="float32", shape=[count, 4])
        for name, info in arrays.items():
            info["file"] = reference(out / f"{name}.bin", out)
        labels_path = out / "labels.npy"
        np.save(labels_path, rows[:, 2], allow_pickle=False)
        write_json(out / "cache.json", seal("CACHE", dataset=manifest["content_hash"], role=role,
                   input_source=input_source(),
                   view=view, rows=len(rows), labels=reference(labels_path, out), arrays=arrays))


class InputCache:
    def __init__(self, root, *, dataset_hash, role, view):
        self.root = Path(root)
        self.manifest = load(self.root / "cache.json", "CACHE")
        m = self.manifest
        if m["input_source"] != input_source():
            raise ValueError("Input cache source changed; rebuild inputs")
        if (m["dataset"], m["role"], m["view"]) != (dataset_hash, role, view):
            raise ValueError("Input cache dataset/role/view mismatch")
        self.labels = np.load(verify(self.root, m["labels"]), mmap_mode="r", allow_pickle=False)
        self.arrays = {}
        for name, info in m["arrays"].items():
            path = verify(self.root, info["file"])
            if path.stat().st_size != np.prod(info["shape"]) * np.dtype(info["dtype"]).itemsize:
                raise ValueError("Input array shape/byte size mismatch")
            self.arrays[name] = np.memmap(path, mode="r", dtype=info["dtype"], shape=tuple(info["shape"]))
        if m["rows"] != len(self.labels) or self.arrays["ids"].shape != (len(self.labels), 32):
            raise ValueError("Input cache row count differs")
        for prefix in (("", "context_") if view == "FUSION" else ("",)):
            offsets = self.arrays[prefix + "offsets"]
            if offsets[0] != 0 or offsets[-1] != len(self.arrays[prefix + "features"]) or np.any(np.diff(offsets) <= 0):
                raise ValueError("Invalid nonempty-jet input offsets")

    def __len__(self):
        return len(self.labels)

    def close(self):
        self.arrays.clear()
        del self.labels

    def batch(self, indices):
        indices = np.asarray(indices, np.int64)
        if indices.ndim != 1 or not len(indices) or np.any(indices < 0) or np.any(indices >= len(self)):
            raise ValueError("Invalid input row indices")
        result = {"labels": torch.as_tensor(np.asarray(self.labels[indices], np.int64)),
                  "indices": indices, "ids": np.asarray(self.arrays["ids"][indices]).copy()}
        for prefix in (("", "context_") if self.manifest["view"] == "FUSION" else ("",)):
            offsets = self.arrays[prefix + "offsets"]
            spans = [(int(offsets[i]), int(offsets[i + 1])) for i in indices]
            maximum = max(16, max(hi - lo for lo, hi in spans))
            features = np.zeros((len(indices), 17, maximum), np.float32)
            vectors = np.zeros((len(indices), 4, maximum), np.float32)
            mask = np.zeros((len(indices), 1, maximum), bool)
            for j, (lo, hi) in enumerate(spans):
                features[j, :, :hi - lo] = self.arrays[prefix + "features"][lo:hi].T
                vectors[j, :, :hi - lo] = self.arrays[prefix + "vectors"][lo:hi].T
                mask[j, :, :hi - lo] = True
            result.update({prefix + "features": torch.from_numpy(features),
                           prefix + "vectors": torch.from_numpy(vectors),
                           prefix + "mask": torch.from_numpy(mask)})
        return result


def balanced_draws(labels, budget, seed, epoch):
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
    pools = [np.flatnonzero(labels == c) for c in range(6)]
    if any(not len(p) for p in pools):
        raise ValueError("Equal-class sampling requires every class")
    classes = rng.integers(0, 6, size=budget)
    order = np.empty(budget, np.int64)
    for c, pool in enumerate(pools):
        positions = np.flatnonzero(classes == c)
        order[positions] = pool[rng.integers(0, len(pool), size=len(positions))]
    return order


def batches(order, size):
    """Preserve every draw; avoid a final one-row training BatchNorm batch."""
    start = 0
    while start < len(order):
        stop = min(start + size, len(order))
        if len(order) - stop == 1:
            stop -= 1
        yield order[start:stop]
        start = stop
