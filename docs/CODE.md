# Working with the code

The package is `src/hlt_classification`. There is one CLI and no dependency on
the private project's modules, source checkout, campaigns, or scheduler tooling.

| File | Responsibility |
|---|---|
| `config.py` | Stage graph, teacher sets, validated recipe, learning-rate schedule |
| `data.py` | ROOT scalar index, disjoint splits, view caches, class-balanced draws |
| `particles.py` | Physical particles, source validation and the 17-channel frontend |
| `matching.py` | Exact integer assignment and deterministic tie breaks |
| `views.py` | Structural/feature transitions and the CONCAT union |
| `model.py` | Native Weaver adapter, teacher heads and deployed-state extraction |
| `fusion.py` | Optional two-stream cross-attention teacher |
| `losses.py` | Baseline CE, direct main-head KD and auxiliary-head ladder objective |
| `training.py` | Fresh fits, validation selection, checkpoint publication and target banks |
| `metrics.py` | AUC, accuracy, rejection and recovery conventions |
| `artifacts.py` | Metadata and payload authentication, atomic publication |
| `cli.py` | Commands and saved-result inspection |

Configuration files override the defaults explicitly; unknown keys fail.
`paper_with_fusion.json` changes only `use_fusion`. Make a separate JSON file
and working directory for an ablation or seed. Do not replace a completed
teacher's checkpoint or targets inside a campaign.

To add a ladder coordinate, first define its input construction in `views.py`,
then its coordinate name and prior-teacher order in `config.py`. Add endpoint
and teacher-graph tests. Scientific changes to feature transforms, matching,
target normalization, loss meaning or artifact compatibility need a new contract
version and corresponding tests. Do not give old and new artifacts the same
scientific identity.

The saved native checkpoint has no auxiliary modules. Load its `state` with a
fresh `new_model(stage, config)` and `load_state_dict(..., strict=True)`. For an
HLT-only stage, pass only `features`, `vectors`, and `mask`. `selected.pt` is a
PyTorch state artifact, not an ONNX or trigger deployment export.

For a short local check use `python -m pytest -q`. The complete synthetic test
uses a reduced model and one epoch to exercise all nine default stages, then
tests the explicit finalist-lock workflow on synthetic test rows. Those runs
are technical checks, not physics results.
