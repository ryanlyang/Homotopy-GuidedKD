from copy import deepcopy
import json
from pathlib import Path
import awkward as ak
import numpy as np
import pytest
import uproot
from hlt_classification.artifacts import load
from hlt_classification.cli import lock_test, evaluate_test, results
from hlt_classification.config import DEFAULT, stages
from hlt_classification.data import prepare, read_dataset, build_cache, InputCache, row_id
from hlt_classification.particles import FIELDS
from hlt_classification.training import campaign, completed, fit
from hlt_classification.artifacts import seal, write_json


def fixture_dataset(tmp_path, raw_particles, *, jets_per_class=30, counts=None):
    # Entirely synthetic ROOT files; no research data or existing test set.
    for category, codes in (("qcd", [161]), ("signal", [0, 1, 2, 3, 9])):
        rows = [raw_particles(3 + j % 2, shift=.01 * (j % 4)) for code in codes for j in range(jets_per_class)]
        raw_labels = np.repeat(codes, jets_per_class).astype(np.int32)
        columns = dict(jet_label=raw_labels, hlt_matched=np.ones(len(rows), dtype=np.int32),
                       jet_nparticles=np.asarray([len(r) for r in rows]),
                       hlt_jet_nparticles=np.asarray([len(r) for r in rows]),
                       jet_pt=np.full(len(rows), 500.))
        for prefix in ("part_", "hlt_part_"):
            for i, field in enumerate(FIELDS):
                columns[prefix + field] = ak.Array([row[:, i] for row in rows])
        with uproot.recreate(tmp_path / f"{category}.root") as handle:
            handle["tree"] = columns
    config = dict(sources=[dict(glob="qcd.root", category="qcd"), dict(glob="signal.root", category="signal")],
                  tree="tree", counts=counts or dict(train=60, validation=30, final_test=30), seed=22,
                  minimum_pt=200., tracking_units=dict(hlt="mm", offline="mm"), zero_error="error_only_unavailable")
    p = tmp_path / "dataset_config.json"
    p.write_text(json.dumps(config), encoding="utf-8")
    output = tmp_path / "dataset"
    prepare(p, output)
    return output


def test_flat_cache_block_boundaries_and_random_draws_open_no_files(tmp_path, raw_particles, monkeypatch):
    dataset = fixture_dataset(tmp_path, raw_particles, jets_per_class=120,
                              counts=dict(train=540, validation=30, final_test=30))
    manifest, rows = read_dataset(dataset)
    build_cache(dataset, tmp_path / "cache", "D000", "train")
    cache = InputCache(tmp_path / "cache", dataset_hash=manifest["content_hash"], role="train", view="D000")
    indices = [539, 0, 512, 511, 512]
    def no_open(*args, **kwargs):
        raise AssertionError("Random training batch reopened a file")
    monkeypatch.setattr(Path, "open", no_open)
    batch = cache.batch(indices)
    for j, index in enumerate(indices):
        file_index, entry, label = rows["train"][index]
        assert batch["labels"][j] == label
        assert batch["ids"][j].tobytes() == row_id(manifest["files"][int(file_index)], entry)
        expected = raw_particles(3 + int(entry) % 2, shift=.01 * (int(entry) % 4))[:, :4].astype(np.float32)
        n = len(expected)
        np.testing.assert_array_equal(batch["vectors"][j, :, :n].numpy().T, expected)
        assert batch["mask"][j].sum() == n
    cache.close()


def test_complete_cpu_campaign_and_locked_synthetic_test(tmp_path, raw_particles):
    dataset = fixture_dataset(tmp_path, raw_particles)
    m, rows = read_dataset(dataset)
    populations = [{tuple(row[:2]) for row in rows[r]} for r in ("train", "validation", "final_test")]
    assert not populations[0] & populations[1] and not populations[0] & populations[2] and not populations[1] & populations[2]
    with pytest.raises(PermissionError):
        build_cache(dataset, tmp_path / "forbidden", "D000", "final_test")
    c = dict(deepcopy(DEFAULT), epochs=1, warmup_epochs=0, batch_size=12, validation_batch_size=12,
             draws_per_epoch=24, precision="fp32", model=dict(embed_dims=[16, 32, 16], pair_embed_dims=[8, 8, 8],
             num_heads=2, num_layers=2, num_cls_layers=1))
    work = tmp_path / "work"
    for stage in stages(c):
        r = fit(dataset, work, stage, c, device="cpu")
        assert r["selected_epoch"] == 1 and r["validation"]["rows"] == 30
        assert not r["final_test_accessed"]
    assert len(results(work)) == 9
    bank = load(work / "OFFLINE/bank.json", "BANK")
    embeddings = np.load(work / "OFFLINE" / bank["arrays"]["embeddings"]["path"])
    assert np.max(np.abs(embeddings.mean(0))) < 2e-5
    assert bank["role"] == "train"
    assert len(embeddings) == 60  # unique jets, not the 24 sampled draws
    r = fit(dataset, work, "DE000", c, device="cpu")
    assert r == completed(work, "DE000", campaign(dataset, work, c))
    with pytest.raises(ValueError, match="changed"):
        campaign(dataset, work, dict(c, seed=99))
    lock = tmp_path / "finalists.json"
    lock_test(dataset, work, ["M0HLT", "OFFLINE", "DirectKD", "DE000"], lock)
    report = evaluate_test(dataset, work, lock, tmp_path / "test_results", "cpu")
    assert len(report["results"]) == 4
    assert all(r["metrics"]["rows"] == 30 for r in report["results"].values())


def test_fusion_teacher_export_and_student_consumption(tmp_path, raw_particles):
    dataset = fixture_dataset(tmp_path, raw_particles)
    c = dict(deepcopy(DEFAULT), epochs=1, warmup_epochs=0, batch_size=6,
             validation_batch_size=12, draws_per_epoch=12, precision="fp32", use_fusion=True)
    work = tmp_path / "fusion_campaign"
    for stage in ("OFFLINE", "CONCAT", "FUSION", "UE050"):
        r = fit(dataset, work, stage, c, device="cpu")
        assert r["selected_epoch"] == 1
    student = load(work / "UE050/result.json", "RESULT")
    assert set(student["teachers"]) == {"OFFLINE", "CONCAT", "FUSION"}
    bank = load(work / "FUSION/bank.json", "BANK")
    assert bank["teacher"] == "FUSION" and bank["role"] == "train"
    assert len(bank["mean"]) == 128


def test_retained_input_cache_rejects_changed_source(tmp_path, raw_particles):
    dataset = fixture_dataset(tmp_path, raw_particles)
    m, _ = read_dataset(dataset)
    out = tmp_path / "inputs"
    build_cache(dataset, out, "D000", "train")
    value = load(out / "cache.json", "CACHE")
    body = {k: v for k, v in value.items() if k not in ("content_hash", "contract")}
    body["input_source"]["particles.py"] = "0" * 64
    write_json(out / "cache.json", seal("CACHE", **body))
    with pytest.raises(ValueError, match="source changed"):
        InputCache(out, dataset_hash=m["content_hash"], role="train", view="D000")
