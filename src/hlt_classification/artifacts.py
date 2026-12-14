"""Content-addressed metadata, verified payloads, and atomic publication."""
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import tempfile


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def seal(kind, **fields):
    body = dict(contract=f"HGKD_{kind}/v1", **fields)
    return dict(body, content_hash=digest(body))


def load(path, kind):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    body = {k: v for k, v in value.items() if k != "content_hash"}
    if value.get("content_hash") != digest(body) or value.get("contract") != f"HGKD_{kind}/v1":
        raise ValueError(f"Invalid {kind} metadata: {path}")
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     delete=False, suffix=".tmp") as handle:
        name = handle.name
        json.dump(value, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(name, path)


def reference(path, base):
    p = Path(path)
    return dict(path=p.relative_to(base).as_posix(), bytes=p.stat().st_size, sha256=sha256(p))


def verify(base, ref):
    base = Path(base).resolve()
    path = (base / ref["path"]).resolve()
    if not path.is_relative_to(base) or not path.is_file():
        raise ValueError("Missing or escaping artifact payload")
    if path.stat().st_size != ref["bytes"] or sha256(path) != ref["sha256"]:
        raise ValueError(f"Payload checksum differs: {path}")
    return path


@contextmanager
def new_directory(path):
    """Publish a complete directory last; preserve failures for inspection."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Output already exists; choose a new path: {path}")
    staging = path.with_name(path.name + ".incomplete")
    staging.mkdir()  # A previous failure is never silently reused.
    yield staging
    staging.rename(path)


def source_state():
    root = Path(__file__).parent
    files = {p.name: sha256(p) for p in sorted(root.glob("*.py"))}
    versions = {n: importlib.metadata.version(n) for n in
                ("torch", "weaver-core", "numpy", "uproot", "awkward", "scipy", "scikit-learn")}
    import weaver
    weaver_root = Path(next(iter(weaver.__path__)))
    factory = weaver_root / "nn/model/ParticleTransformer.py"
    return seal("SOURCE", files=files, versions=versions, weaver_factory_sha256=sha256(factory))
