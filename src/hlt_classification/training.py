"""One fresh fit per stage, frozen TRAIN banks, and selected native checkpoints."""
from pathlib import Path
import tempfile
import time
import numpy as np
import torch
from .artifacts import (load, new_directory, reference, seal, source_state,
                        verify, write_json)
from .config import VIEWS, LADDER, teachers, stages, learning_rate
from .data import InputCache, balanced_draws, batches, build_cache, read_dataset
from .losses import objective
from .metrics import evaluate, selection_key
from .model import forward, new_model


def device_context(device, config):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                          enabled=device.type == "cuda" and config["precision"] == "bf16")


def to_device(batch, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def campaign(dataset_root, work, config):
    m, _ = read_dataset(dataset_root)
    source = source_state()
    value = seal("CAMPAIGN", dataset=m["content_hash"], config=config, source=source,
                 stages=stages(config), final_test_accessed=False)
    path = Path(work) / "campaign.json"
    if path.exists():
        old = load(path, "CAMPAIGN")
        if old != value:
            raise ValueError("Campaign source/config/dataset changed; choose a new work directory")
    else:
        write_json(path, value)
    return value


def completed(work, stage, registration):
    path = Path(work) / stage
    r = load(path / "result.json", "RESULT")
    if r["stage"] != stage or r["campaign"] != registration["content_hash"]:
        raise ValueError("Completed result belongs to another stage/campaign")
    for ref in r["files"].values():
        verify(path, ref)
    return r


def load_bank(work, teacher, registration, train):
    result = completed(work, teacher, registration)
    root = Path(work) / teacher
    path = verify(root, result["files"]["bank"])
    m = load(path, "BANK")
    if (m["campaign"], m["teacher"], m["dataset"], m["role"], m["temperature"]) != (
            registration["content_hash"], teacher, registration["dataset"], "train", registration["config"]["temperature"]):
        raise ValueError("Teacher bank provenance/role/temperature differs")
    if m["checkpoint"] != result["files"]["checkpoint"]["sha256"]:
        raise ValueError("Teacher bank does not use the selected native checkpoint")
    arrays = {k: np.load(verify(root, ref), mmap_mode="r", allow_pickle=False) for k, ref in m["arrays"].items()}
    if len(arrays["labels"]) != len(train) or not np.array_equal(arrays["labels"], train.labels):
        raise ValueError("Teacher labels/row count differ")
    return dict(manifest=m, arrays=arrays)


def targets_for(banks, raw, device):
    result = {}
    ix = raw["indices"]
    for name, bank in banks.items():
        a = bank["arrays"]
        if not np.array_equal(a["ids"][ix], raw["ids"]):
            raise ValueError("Teacher and student jet identity/order mismatch")
        result[name] = {k: torch.from_numpy(np.asarray(a[k][ix]).copy()).to(device)
                        for k in ("embeddings", "probabilities")}
    return result


@torch.inference_mode()
def predict(model, cache, stage, config, device):
    model.eval()
    p = np.empty((len(cache), 6), np.float64)
    for ix in batches(np.arange(len(cache)), config["validation_batch_size"]):
        raw = to_device(cache.batch(ix), device)
        with device_context(device, config):
            logits = forward(model, raw, stage)[0]
        p[ix] = logits.float().softmax(-1).cpu().numpy()
    return p


@torch.inference_mode()
def export_bank(model, cache, out, stage, config, device, registration, checkpoint):
    model.eval()
    width = model.primary_mod.fc[0].in_features if stage == "FUSION" else model.width
    arrays = {}
    for name, shape, dtype in (("embeddings", (len(cache), width), np.float32),
                               ("probabilities", (len(cache), 6), np.float32),
                               ("ids", (len(cache), 32), np.uint8),
                               ("labels", (len(cache),), np.int64)):
        arrays[name] = np.lib.format.open_memmap(out / f"bank_{name}.npy", mode="w+", dtype=dtype, shape=shape)
    mean, square, count = np.zeros(width), np.zeros(width), 0
    for ix in batches(np.arange(len(cache)), config["validation_batch_size"]):
        raw = cache.batch(ix)
        batch = to_device(raw, device)
        # Teacher targets use the selected RAW native state and FP32 evaluation.
        logits, h, _, _ = forward(model, batch, stage)
        h = h.float().cpu().numpy()
        if not np.isfinite(h).all():
            raise ValueError("Nonfinite teacher embeddings")
        arrays["embeddings"][ix] = h
        arrays["probabilities"][ix] = (logits.float() / config["temperature"]).softmax(-1).cpu().numpy()
        arrays["ids"][ix] = raw["ids"]
        arrays["labels"][ix] = raw["labels"].numpy()
        mean += h.astype(np.float64).sum(0)
        square += (h.astype(np.float64)**2).sum(0)
        count += len(ix)
    mean /= count
    scale = np.maximum(np.sqrt(np.maximum(square / count - mean**2, 0)), 1e-3)
    for ix in batches(np.arange(len(cache)), config["validation_batch_size"]):
        arrays["embeddings"][ix] = ((arrays["embeddings"][ix].astype(np.float64) - mean) / scale).astype(np.float32)
    for array in arrays.values():
        array.flush()
    arrays.clear()
    refs = {k: reference(out / f"bank_{k}.npy", out) for k in ("embeddings", "probabilities", "ids", "labels")}
    m = seal("BANK", campaign=registration["content_hash"], dataset=registration["dataset"],
             teacher=stage, role="train", checkpoint=checkpoint["sha256"], temperature=config["temperature"],
             mean=mean.tolist(), scale=scale.tolist(), normalization="unique_TRAIN_population_std_floor_1e-3",
             arrays=refs)
    write_json(out / "bank.json", m)


def fit(dataset_root, work, stage, config, *, device="cuda", cache_directory=None, keep_inputs=False):
    registration = campaign(dataset_root, work, config)
    if stage not in registration["stages"]:
        raise ValueError("Stage not enabled in this campaign")
    work = Path(work)
    if (work / stage).exists():
        return completed(work, stage, registration)
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; use --device cpu for a technical run")
    if device.type == "cuda" and config["precision"] == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("GPU does not support bfloat16; explicitly choose fp32")
    for t in teachers(stage, config):
        completed(work, t, registration)
    cache_parent = Path(cache_directory) if cache_directory else work / "inputs"
    cache_parent.mkdir(parents=True, exist_ok=True)
    # Retained inputs are reusable only after their complete metadata/hash checks.
    temporary = None if keep_inputs else tempfile.TemporaryDirectory(prefix=stage + "_", dir=cache_parent)
    cache_root = cache_parent / VIEWS[stage] if keep_inputs else Path(temporary.name)
    cache_root.mkdir(exist_ok=True)
    try:
        for role in ("train", "validation"):
            if not (cache_root / role).exists():
                build_cache(dataset_root, cache_root / role, VIEWS[stage], role)
        train, val = [InputCache(cache_root / role, dataset_hash=registration["dataset"], role=role,
                                 view=VIEWS[stage]) for role in ("train", "validation")]
        banks = {t: load_bank(work, t, registration, train) for t in teachers(stage, config)}
        net = new_model(stage, config, teachers(stage, config) if stage in LADDER else ()).to(device)
        excluded = net.no_weight_decay()
        groups = [dict(params=[p for n, p in net.named_parameters() if p.requires_grad and (n in excluded) == ex],
                       weight_decay=0. if ex else config["weight_decay"]) for ex in (False, True)]
        optimizer = torch.optim.AdamW(groups, lr=config["learning_rate"], betas=(.9, .999), eps=1e-8)
        budget = config["draws_per_epoch"] or len(train)
        history, best, best_state, best_p = [], None, None, None
        with new_directory(work / stage) as out:
            for epoch in range(1, config["epochs"] + 1):
                net.train()
                order = balanced_draws(train.labels, budget, config["seed"], epoch)
                batch_list = list(batches(order, config["batch_size"]))
                sums, started = {}, time.monotonic()
                for step, ix in enumerate(batch_list, 1):
                    lr = learning_rate(epoch - 1 + step / len(batch_list), config)
                    for group in optimizer.param_groups:
                        group["lr"] = lr
                    raw = train.batch(ix)
                    batch = to_device(raw, device)
                    optimizer.zero_grad(set_to_none=True)
                    with device_context(device, config):
                        logits, _, pred, aux = forward(net, batch, stage, auxiliary=stage in LADDER)
                    target = targets_for(banks, raw, device)
                    with torch.autocast(device_type=device.type, enabled=False):
                        loss, parts = objective(logits, batch["labels"], pred, aux, target, stage=stage, config=config)
                    loss.backward()
                    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in net.parameters()):
                        raise ValueError("Nonfinite parameter gradients")
                    optimizer.step()
                    for key, value in dict(parts, total=loss).items():
                        sums[key] = sums.get(key, 0.) + float(value.detach()) * len(ix)
                    if step % 128 == 0:
                        print(f"{stage} epoch={epoch}/{config['epochs']} batch={step}/{len(batch_list)}", flush=True)
                seconds = time.monotonic() - started
                p = predict(net, val, stage, config, device)
                metrics = evaluate(val.labels, p)
                row = dict(epoch=epoch, learning_rate=lr, training_losses={k: v / budget for k, v in sums.items()},
                           train_seconds=seconds, validation=metrics)
                history.append(row)
                if best is None or selection_key(metrics, epoch) > selection_key(best["validation"], best["epoch"]):
                    best = row
                    best_state = net.native_state() if stage != "FUSION" else {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                    best_p = p.copy()
                write_json(out / "history.json", seal("HISTORY", campaign=registration["content_hash"],
                           stage=stage, history=history, selected_epoch=best["epoch"]))
                print(f"{stage} epoch={epoch} AUC={metrics['macro_auc']:.8f} accuracy={metrics['accuracy']:.6f} selected={best['epoch']}", flush=True)
            native = new_model(stage, config).to(device)
            native.load_state_dict(best_state, strict=True)
            native.eval()
            replay = predict(native, val, stage, config, device)
            if not np.array_equal(replay, best_p):
                if not np.allclose(replay, best_p, atol=2e-6, rtol=1e-5):
                    raise ValueError("Selected native state does not reproduce selected validation predictions")
            # Store the replay and its metrics together, avoiding rounded/readout mismatch.
            checkpoint = dict(stage=stage, config=config, campaign=registration["content_hash"],
                              dataset=registration["dataset"], selected_epoch=best["epoch"], state=best_state)
            torch.save(checkpoint, out / "selected.pt")
            reread = torch.load(out / "selected.pt", map_location="cpu", weights_only=True)
            if any(not torch.equal(v, reread["state"][k]) for k, v in best_state.items()):
                raise ValueError("Checkpoint serialization round trip differs")
            np.save(out / "validation_probabilities.npy", replay, allow_pickle=False)
            np.save(out / "validation_labels.npy", val.labels, allow_pickle=False)
            refs = {name: reference(out / filename, out) for name, filename in
                    (("checkpoint", "selected.pt"), ("history", "history.json"),
                     ("predictions", "validation_probabilities.npy"), ("labels", "validation_labels.npy"))}
            outgoing = stage in {"OFFLINE", "CONCAT", "FUSION", *LADDER[:-1]}
            if outgoing:
                export_bank(native, train, out, stage, config, device, registration, refs["checkpoint"])
                refs["bank"] = reference(out / "bank.json", out)
            result = seal("RESULT", campaign=registration["content_hash"], dataset=registration["dataset"],
                stage=stage, view=VIEWS[stage], selected_epoch=best["epoch"], validation=evaluate(val.labels, replay),
                teachers={t: b["manifest"]["content_hash"] for t, b in banks.items()},
                deployable=stage in ("M0HLT", "DirectKD", "DE000"),
                files=refs, final_test_accessed=False)
            if source_state() != registration["source"]:
                raise ValueError("Source/runtime changed during training")
            write_json(out / "result.json", result)
        # Release all mapped files before temporary-directory cleanup on Windows.
        train.close()
        val.close()
        del train, val, banks, net, native, optimizer
        return result
    finally:
        if temporary is not None:
            temporary.cleanup()
