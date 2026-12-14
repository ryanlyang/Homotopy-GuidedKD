# Homotopy-Guided Knowledge Distillation

Particle Transformer training for paired offline and high-level-trigger (HLT)
jet representations. The final student uses HLT constituents only. Richer
representations supply frozen targets during training.

This repository contains the method implementation, model training, checkpoint
selection, and evaluation. The data and trained weights are not included.
The default recipe follows the class-balanced, non-pT-balanced setup in the
paper. See [the method](docs/METHOD.md) and [code guide](docs/CODE.md).

| Model | Input | Training objective |
|---|---|---|
| M0HLT | HLT constituents | True-label CE |
| OFFLINE | Offline constituents | True-label CE |
| DirectKD | HLT constituents | 0.25 CE + 0.75 temperature-scaled KD from OFFLINE, on the main head |
| CONCAT | Union of offline and HLT constituents | True-label CE |
| UE050, UE100, DE066, DE033, DE000 | Successive intermediate views, ending at HLT | Main-head CE + separate teacher embedding/logit prediction heads |
| FUSION (optional) | Separate HLT and offline streams | True-label CE; cross-attention from offline to HLT |

The default ladder is:

```text
OFFLINE -> UE050 -> UE100 -> DE066 -> DE033 -> DE000
              + CONCAT and all earlier ladder models as teachers
```

Every fit starts from scratch. M0HLT is a comparison baseline, not a ladder
teacher. FUSION is an optional extension and is not in the default paper recipe.
There is no pT reweighting, EMA, contrastive loss, or subclass objective here.

## Installation

Use Python 3.10 or later and install a PyTorch build suitable for your GPU first.
Then, from this directory:

```bash
python -m pip install -e '.[dev]'
hgkd --help
```

The native model comes from `weaver-core==0.5.3`; its implementation is not
vendored. CUDA training defaults to bfloat16. Use a GPU that supports it, or
set `"precision": "fp32"` explicitly. CPU execution is supported for small checks.

`python -m hlt_classification` is equivalent to `hgkd`. The package has the same
namespace as the private development project: install this repository in a
separate environment so the two implementations cannot shadow one another.

## 1. Supply paired ROOT files and freeze the splits

Copy `configs/dataset.example.json` to a local dataset configuration and edit the
source patterns and requested counts. Relative patterns resolve against the
configuration file's directory. Assign each source group `qcd` or `signal`;
QCD-like rows embedded in a signal source are excluded from the QCD pool.
The original samples must be obtained separately from their provider.

The reader expects a `tree` with paired `part_*` and `hlt_part_*` columns.
[The method guide](docs/METHOD.md#input-schema) lists every required branch and
the label mapping. Tracking units and the meaning of zero uncertainty must be
specified explicitly; the example uses the historical mm/error-only convention.

```bash
hgkd prepare --dataset-config configs/dataset.local.json --output data/prepared
```

The example reserves 2,777,855 training, 957,541 validation, and 899,779 test jets,
matching the counts quoted in the draft. Preparation fails if the supplied
eligible population cannot provide those counts. Counts may be changed for
another sample. This command constructs a new deterministic split; reproducing
published numerical results also requires the original sample, membership,
seeds, and checkpoints, which are not supplied here.

Splitting is stratified by class at the jet-row level. Event grouping is not
implemented; event-level independence is not claimed. The index records source
checksums and disjoint row membership. Preparation reads scalar metadata, not
particle arrays. Unknown/nonselected labels are excluded and their raw counts
remain in the dataset manifest.

## 2. Inspect and train the campaign

```bash
hgkd plan --config configs/paper.json
hgkd run --dataset data/prepared --config configs/paper.json --work runs/paper --device cuda
```

The nine default fits run in dependency order: OFFLINE, M0HLT, CONCAT, DirectKD,
UE050, UE100, DE066, DE033, DE000. Each uses 20 epochs, batch 256, AdamW, and
peak learning rate `1e-4`. Every epoch draws as many jets as the unique TRAIN
population unless `draws_per_epoch` is explicitly set. Each draw chooses a class
uniformly, then a jet uniformly within that class, with replacement. Validation
retains its natural class and pT frequencies.

To run stages separately, use the same configuration and working directory:

```bash
hgkd train --dataset data/prepared --config configs/paper.json --work runs/paper --stage OFFLINE --device cuda
hgkd train --dataset data/prepared --config configs/paper.json --work runs/paper --stage M0HLT --device cuda
hgkd train --dataset data/prepared --config configs/paper.json --work runs/paper --stage CONCAT --device cuda
hgkd train --dataset data/prepared --config configs/paper.json --work runs/paper --stage DirectKD --device cuda
hgkd train --dataset data/prepared --config configs/paper.json --work runs/paper --stage UE050 --device cuda
hgkd train --dataset data/prepared --config configs/paper.json --work runs/paper --stage UE100 --device cuda
hgkd train --dataset data/prepared --config configs/paper.json --work runs/paper --stage DE066 --device cuda
hgkd train --dataset data/prepared --config configs/paper.json --work runs/paper --stage DE033 --device cuda
hgkd train --dataset data/prepared --config configs/paper.json --work runs/paper --stage DE000 --device cuda
```

The CLI does not submit scheduler jobs. These same commands can run inside a
GPU allocation. For Slurm, set `PYTHONNOUSERSITE=1` and prepend
`${CONDA_PREFIX}/lib` to `LD_LIBRARY_PATH` in the job environment.

Inputs are built into temporary memory-mapped shards for the current stage;
ROOT files are not reopened during training batches. Put temporary inputs on
scratch with `--cache-directory /path/to/scratch/hgkd-inputs`. Shards preserve
every constituent and are padded per batch; no truncation is applied. Local
disk headroom is needed for TRAIN and validation features for one stage.
The transform stores 21 float32 numbers per constituent (84 bytes), plus offsets
and row metadata. CONCAT contains both full constituent sets; FUSION has two
streams. Preparation and exact matching can take substantial time.

Use `--keep-inputs` to retain verified inputs for later reuse. Completed stage
outputs are verified before reuse; a changed dataset, configuration, source,
or runtime requires a new working directory. Incomplete fits remain in
`STAGE.incomplete` for inspection. There is no optimizer-resume implementation;
use a new working directory for a fresh attempt after a failed fit.

## 3. Read validation results

```bash
hgkd results --work runs/paper
```

This prints the selected epoch, accuracy, macro one-vs-rest AUC, R50, and
recovery against M0HLT/OFFLINE. Both linear and logarithmic R50 recoveries are
reported with distinct labels. R30/R50/R70 values, thresholds, achieved signal
efficiencies, and QCD passing counts are saved in each `result.json`.

The selected checkpoint maximizes validation macro AUC. Exact ties use lower
cross-entropy, then larger mean log R50, then the earlier epoch. The same selected
checkpoint supplies all metrics; there is no per-class checkpoint reselection.
Zero QCD passing is censored, not measured infinite rejection.

## Optional FUSION teacher

```bash
hgkd plan --config configs/paper_with_fusion.json
hgkd run --dataset data/prepared --config configs/paper_with_fusion.json --work runs/with_fusion --device cuda
```

This runs ten fits and adds FUSION to each ladder student's teacher set. Total
embedding and auxiliary-KD coefficients remain fixed: each is divided equally
over the enabled teachers. FUSION itself needs both inputs and is a training
teacher/oracle, not an HLT-only deployable model.

## 4. Freeze finalists before test evaluation

Only do this after fixing the models and analysis choices using validation:

```bash
hgkd lock-test --dataset data/prepared --work runs/paper --models M0HLT OFFLINE DirectKD DE000 --output runs/paper/finalists.json
hgkd evaluate-test --dataset data/prepared --work runs/paper --lock runs/paper/finalists.json --output runs/paper/test --device cuda
```

Test access requires the content-hashed finalist lock and exact selected
checkpoints. Test evaluation makes no checkpoint selection. `selected.pt` for
DE000 contains only the HLT encoder and classifier; its teacher heads are removed.

## Tests and provenance

```bash
python -m pytest -q
```

Tests cover matching, endpoints, class sampling, auxiliary-gradient isolation,
native Weaver parity, target normalization and a complete synthetic ROOT-to-model
campaign. [Release checks](docs/RELEASE_CHECKS.md) distinguish local checks from
full-scale cluster qualification. [The source map](docs/source_map.json) records
the original scientific kernels and their hashes.

Licensing is pending author confirmation; MIT is the proposed license. Dependency
licenses remain with their respective projects. No data or model license is
granted by this repository.
