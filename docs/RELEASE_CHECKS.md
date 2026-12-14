# Release preparation and validation

The public implementation is local and reviewable. No remote commit, push,
repository visibility change, or research-compute submission was performed.

## Implemented scope

- M0HLT, OFFLINE, DirectKD, CONCAT, and the five-student auxiliary-head ladder.
- Optional FUSION cross-attention teacher and its embedding/logit targets.
- Six-class source selection, deterministic split indexing, equal-class draws,
  full-support input construction, native checkpoint selection and evaluation.
- Content-hashed target banks, results, code/runtime identity and finalist locks.
- A single portable CLI, two training configurations, a dataset example, and
  method/code documentation. No private campaign orchestration is required.

The scientific definition is [METHOD.md](METHOD.md), contract HGKD v1. Inputs,
banks, results, histories, source records and finalist locks have distinct v1
artifact families. They do not claim compatibility with historical campaign
artifacts.

## Local checks

The local suite uses the actual Weaver 0.5.3 implementation and synthetic data.
It covers:

- Exact matching cardinality, arbitrary-integer assignment and path endpoints.
- Seeded equal-class draws and preservation of every training draw.
- Main-head gradient isolation and detached teacher targets.
- Native Weaver forward/backward parity; selected auxiliary-free deployment.
- FP32 full-architecture CUDA parity and finite BF16 training gradients on an
  NVIDIA RTX 2000 Ada Generation Laptop GPU.
- All nine default stages through ROOT inputs, training, checkpoint selection,
  outgoing teacher banks and an explicitly locked synthetic test evaluation.
- Optional FUSION training/export and consumption by a ladder student.
- Cross-block input offsets, identities and padding, with no file opens during
  random training batches.
- Hash corruption rejection and rejection/AUC edge cases.

The separate [donor parity record](donor_parity.json) compares 32 synthetic jets,
eight views each, against the original code. All 1,824 array comparisons match
exactly. The [source map](source_map.json) lists 18 donor files at commit
`123d193b1ff6602f67707cbf97470479a1683da7`; all recorded working bytes match
the corresponding Git blobs. Those private source paths are provenance only,
not runtime dependencies.

The package wheel builds without vendoring Weaver or including ROOT files,
weights, datasets, credentials, private site paths, or campaign outputs.

## Before publication or a full run

1. Confirm the repository license. MIT is recommended; no license grant has been
   added while author confirmation is pending.
2. Obtain access to the intended paired ROOT data and confirm source label/unit
   conventions. Data and trained weights are not distributed here.
3. For numerical reproduction, supply the original authenticated split and
   execution information. The default preparation command creates a new split.
4. Run a genuine miniature on the intended research-compute system and measure
   full-support memory/time before a production campaign. Local synthetic CUDA
   checks do not establish cluster capacity or reproduce physics performance.

Teacher overconfidence from in-sample targets remains a method question; the
code implements the paper's in-sample targets rather than an unreported
out-of-fold variant. Event grouping and optimizer-state resume are not provided.
PyTorch 2.5 emits a deprecated mixed-mask-type warning in the inherited optional
FUSION attention path; its tested outputs and gradients remain finite.
