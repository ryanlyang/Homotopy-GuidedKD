"""Portable local/cluster commands; no automatic scheduler submission."""
import argparse
from pathlib import Path
import tempfile
import numpy as np
import torch
from .artifacts import load, new_directory, reference, seal, verify, write_json
from .config import CLASS_NAMES, VIEWS, read_config, teachers, stages
from .data import InputCache, build_cache, prepare, read_dataset
from .metrics import evaluate, recovery
from .model import new_model
from .training import completed, fit, predict


def results(work):
    work = Path(work)
    registration = load(work / "campaign.json", "CAMPAIGN")
    found = {}
    for stage in registration["stages"]:
        if (work / stage / "result.json").is_file():
            found[stage] = completed(work, stage, registration)
    print("Selected RAW checkpoints; natural-frequency validation")
    print(f"{'Model':<12} {'Epoch':>6} {'Accuracy':>10} {'AUC':>12} {'AUC rec.%':>11}")
    low, high = found.get("M0HLT"), found.get("OFFLINE")
    def percentage(value):
        return "n/a" if value is None else f"{value:.2f}"
    for name, r in found.items():
        m = r["validation"]
        rec = recovery(m["macro_auc"], low["validation"]["macro_auc"], high["validation"]["macro_auc"]) if low and high else None
        print(f"{name:<12} {r['selected_epoch']:>6} {m['accuracy']:>10.6f} {m['macro_auc']:>12.8f} {percentage(rec):>11}")
    print("\nQCD rejection at 50% signal efficiency")
    print("Class         " + " ".join(f"{name:>12}" for name in found))
    for cls in CLASS_NAMES[1:]:
        vals = [r["validation"]["rejection"][cls]["R50"]["rejection"] for r in found.values()]
        print(f"{cls:<13} " + " ".join(f"{v:>12.1f}" if v is not None else f"{'censored':>12}" for v in vals))
    if low and high:
        print("\nR50 recovery (%): linear / logarithmic")
        print("Class         " + " ".join(f"{name:>17}" for name in found if name not in ("M0HLT", "OFFLINE")))
        for cls in CLASS_NAMES[1:]:
            get = lambda r: r["validation"]["rejection"][cls]["R50"]["rejection"]
            vals = []
            for name, r in found.items():
                if name in ("M0HLT", "OFFLINE"):
                    continue
                vals.append(f"{percentage(recovery(get(r), get(low), get(high)))} / {percentage(recovery(get(r), get(low), get(high), logarithmic=True))}")
            print(f"{cls:<13} " + " ".join(f"{v:>17}" for v in vals))
    print("\nCensored = zero QCD passing; unresolved recovery = n/a. No test evaluation.")
    return found


def lock_test(dataset_root, work, names, output):
    registration = load(Path(work) / "campaign.json", "CAMPAIGN")
    dataset, _ = read_dataset(dataset_root)
    if dataset["content_hash"] != registration["dataset"]:
        raise ValueError("Finalists belong to another dataset")
    selected = {name: completed(work, name, registration) for name in names}
    if not {"M0HLT", "OFFLINE"}.issubset(selected):
        raise ValueError("Lock the M0HLT and OFFLINE anchors with the finalists")
    value = seal("FINALISTS", dataset=dataset["content_hash"], campaign=registration["content_hash"],
                 selections={n: dict(result=r["content_hash"], checkpoint=r["files"]["checkpoint"]["sha256"],
                                    epoch=r["selected_epoch"]) for n, r in selected.items()},
                 selection_population="validation", execution_source=registration["source"])
    if Path(output).exists():
        raise FileExistsError("Finalist lock already exists")
    write_json(output, value)
    return value


def evaluate_test(dataset_root, work, lock_path, output, device):
    lock = load(lock_path, "FINALISTS")
    registration = load(Path(work) / "campaign.json", "CAMPAIGN")
    if lock["campaign"] != registration["content_hash"]:
        raise ValueError("Finalist lock campaign mismatch")
    config, device = registration["config"], torch.device(device)
    with new_directory(output) as out:
        report = {}
        with tempfile.TemporaryDirectory(prefix="hgkd_test_") as temp:
            for name, selection in lock["selections"].items():
                r = completed(work, name, registration)
                if r["content_hash"] != selection["result"] or r["files"]["checkpoint"]["sha256"] != selection["checkpoint"]:
                    raise ValueError("Finalist result/checkpoint changed")
                cache_path = Path(temp) / VIEWS[name]
                if not cache_path.exists():
                    build_cache(dataset_root, cache_path, VIEWS[name], "final_test", test_lock=lock_path)
                cache = InputCache(cache_path, dataset_hash=registration["dataset"], role="final_test", view=VIEWS[name])
                checkpoint = torch.load(verify(Path(work) / name, r["files"]["checkpoint"]), map_location="cpu", weights_only=True)
                net = new_model(name, config).to(device)
                net.load_state_dict(checkpoint["state"], strict=True)
                p = predict(net, cache, name, config, device)
                np.save(out / f"{name}_probabilities.npy", p, allow_pickle=False)
                report[name] = dict(selected_epoch=selection["epoch"], metrics=evaluate(cache.labels, p),
                                    predictions=reference(out / f"{name}_probabilities.npy", out))
                cache.close()
                del cache, net
        value = seal("TEST_REPORT", finalists=lock["content_hash"], dataset=registration["dataset"], results=report)
        write_json(out / "report.json", value)
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare", help="Index scalar metadata and freeze disjoint splits")
    p.add_argument("--dataset-config", required=True)
    p.add_argument("--output", required=True)
    for name in ("plan", "train", "run"):
        p = commands.add_parser(name)
        p.add_argument("--config", required=True)
        if name != "plan":
            p.add_argument("--dataset", required=True)
            p.add_argument("--work", required=True)
            p.add_argument("--device", default="cuda")
            p.add_argument("--cache-directory")
            p.add_argument("--keep-inputs", action="store_true")
        if name == "train":
            p.add_argument("--stage", required=True, choices=list(VIEWS))
    p = commands.add_parser("results")
    p.add_argument("--work", required=True)
    p = commands.add_parser("lock-test")
    p.add_argument("--dataset", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--models", nargs="+", default=["M0HLT", "OFFLINE", "DirectKD", "DE000"])
    p.add_argument("--output", required=True)
    p = commands.add_parser("evaluate-test")
    p.add_argument("--dataset", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--lock", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cuda")
    a = parser.parse_args(argv)
    if a.command == "prepare":
        value = prepare(a.dataset_config, a.output)
        print(json.dumps(value["split_class_counts"], indent=2))
    elif a.command in ("plan", "train", "run"):
        config = read_config(a.config)
        if a.command == "plan":
            for stage in stages(config):
                ts = teachers(stage, config)
                print(f"{stage:<9} input={VIEWS[stage]:<7} teachers={','.join(ts) or 'none'}")
        else:
            for stage in stages(config) if a.command == "run" else [a.stage]:
                fit(a.dataset, a.work, stage, config, device=a.device,
                    cache_directory=a.cache_directory, keep_inputs=a.keep_inputs)
    elif a.command == "results":
        results(a.work)
    elif a.command == "lock-test":
        lock_test(a.dataset, a.work, a.models, a.output)
    elif a.command == "evaluate-test":
        value = evaluate_test(a.dataset, a.work, a.lock, a.output, a.device)
        for name, row in value["results"].items():
            print(name, row["metrics"]["macro_auc"])
