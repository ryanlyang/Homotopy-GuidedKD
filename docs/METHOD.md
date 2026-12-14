# Method and data contract (HGKD v1)

This is the scientific definition of the public implementation. It follows the
current class-balanced draft and supersedes the private campaign-specific
recipes for this new repository. Historical checkpoints are not interchangeable
with these newly trained artifacts.

## Input schema

ROOT scalar columns: `jet_label`, `hlt_matched`, `jet_nparticles`,
`hlt_jet_nparticles`, `jet_pt`. The last is offline jet pT in GeV.
Eligible jets have `hlt_matched == 1`, both particle counts positive, offline
`jet_pt > minimum_pt`, and a selected label from the declared source category.
The default minimum is 200 GeV; there is no upper-pT cut or pT balancing.

For each prefix `part_` (offline) and `hlt_part_` (HLT), the reader requires:

```text
px py pz energy charge
isChargedHadron isNeutralHadron isPhoton isElectron isMuon
d0val dzval d0err dzerr
```

Four-momenta are in GeV. All required values must be finite. Known PID flags
are exclusive; charge and charged/neutral identity must agree. Unknown PID
activates no category flag. Invalid tracking is zeroed, not synthesized from the
other reconstruction. Zero uncertainty makes the uncertainty unavailable; the
dataset configuration selects whether its associated value is also unavailable.
Negative uncertainties fail rather than being interpreted as an unknown sentinel.

Six-class order: `QCD, X_bb, X_cc, X_ss, X_qq, X_gg`. Historical source codes
`0,1,2,3,9` map to the five signals in that order. Codes 161 through 187 map
to QCD only in a source explicitly marked `qcd`. Other codes, including 206,
are excluded and recorded in the indexing report. Confirm the map with the
producer before using a different ntuple production.

## Model inputs

The Particle Transformer sees 17 scalar channels and a separate four-vector.
The channel order is `FEATURE_NAMES` in `particles.py`. It is:

| Group | Scalar features |
|---|---|
| Kinematics | log pT, log E, log(pT/jet pT), log(E/jet E), deltaR, deltaEta, deltaPhi |
| Identification | charge and five PID indicators |
| Tracking | d0, uncertainty(d0), dz, uncertainty(dz) |

Each view's jet axis and relative features are recomputed from its own summed
four-vector. Eta is reflected using the sign of that view's jet eta. Kinematic
log features use the historical analytic shifts/scales and clipping in code.
The tracking frontend matches the FullSim training implementation:

```text
d0 channel    = asinh(d0_mm / 0.1) / 4
dz channel    = asinh(dz_mm / 0.2) / 4
d0err channel = log1p(d0err_mm / 0.02) / 2
dzerr channel = log1p(dzerr_mm / 0.05) / 2
```

These are not the original ParT table's tanh impact-parameter transforms.
There are no track-quality, hit-pattern, SV, or PUPPI features. Measurement
validity, source flags, particle keys, pairing indices, labels and view parameters
never enter the classifier. The padding mask only masks padded constituents.

## Matching and intermediate representations

For every jet, exactly `min(n_hlt,n_offline)` pairs are selected. Primary utility
is the sum of `(w_hlt+w_offline) * max(0,0.8-deltaR)`, where each endpoint uses
`w = 10000 + round_even(1e6 * pT / sum(pT))`. Integer arithmetic encodes the
complete deterministic hierarchy: maximize utility; minimize total uncapped
deltaR; maximize selected salience on the larger side; minimize absolute log-pT
response, category mismatch and charge mismatch; choose the smallest offline
index sequence in HLT-slot order. The last criteria only break earlier ties.
An angularly distant pair is still permitted to ensure full cardinality.

The HLT slots persist. The hybrid at zero removal contains matched offline
particles, unavoidable unmatched HLT particles, and the remaining offline tail.
Structural progress removes only the unmatched offline tail. Removal weights
are stratified by PID, charge and tracking validity, with deterministic jet- and
particle-keyed phases; they use the original fixed hash domain for view parity.
Thresholds are quantized on a 65,536-point grid with explicit endpoint overrides.

| Name | Structural removal s | HLT feature fraction f |
|---|---:|---:|
| OFFLINE | Pure offline endpoint | Pure offline endpoint |
| UE050 | 1/2 | 0 |
| UE100 | 1 | 0 |
| DE066 | 1 | 1/3 |
| DE033 | 1 | 2/3 |
| DE000 | 1 | 1, exact original HLT |

At fixed HLT support, paired four-momenta interpolate linearly. Categorical
identity switches atomically using fixed per-particle thresholds. Tracking
interpolates only where both endpoint validity states agree; otherwise whole
value/error states switch. Unpaired HLT constituents keep their native values.
The hybrid equals offline up to permutation when HLT has no more constituents
than offline; otherwise it includes the excess HLT particles.

CONCAT includes both complete sets, including both members of each pair, without
a source-indicator input. Optional FUSION uses separate ParT streams, with gated
offline-to-HLT cross-attention injections after blocks 2, 4, 6 and 8. It is not
an output average or a logit ensemble. Its native target embedding is the fused
128-vector immediately before the primary classifier.

## Supervision

Baselines, CONCAT, and optional FUSION use ordinary CE. DirectKD uses
`0.25*CE(main,y) + 0.75*T^2*KL(q_OFFLINE || p_main)` with `T=2`.

Each ladder student has independent embedding MLPs (128 -> 128 -> 128, GELU)
and linear logit heads (128 -> 6), one pair per teacher. Its objective is:

```text
CE(main,y)
+ (10 / number_of_teachers) * sum_teacher mean_SmoothL1(predicted_embedding, target)
+ ( 1 / number_of_teachers) * sum_teacher T^2 * mean_KL(q_teacher || p_auxiliary)
```

SmoothL1 uses beta=1, averaged over rows and embedding coordinates. KL sums
classes and averages rows. The main classifier weights receive CE gradients
only; auxiliary losses also train the shared encoder. Teacher targets are
detached. All prior ladder models plus OFFLINE and CONCAT are teachers; optional
FUSION adds one more. Teacher embeddings are not averaged together.

The selected RAW teacher is evaluated in FP32 on every unique TRAIN jet.
Embedding coordinates are standardized using unique-TRAIN population moments
and a standard-deviation floor of 1e-3. Soft probabilities use T=2. Neither
validation targets nor training-draw repetition enters those moments. Targets
are in-sample; out-of-fold teaching is not implemented. A teacher's native head,
not its auxiliary predictions, produces outgoing targets.

Every model starts fresh. AdamW uses betas (0.9,0.999), epsilon 1e-8 and weight
decay 0.01, excluding the native class token. The default is batch 256 and 20
epochs: two-epoch linear warmup to 1e-4 followed by cosine decay to 5e-6. All
stages use the same seeded equal-class draw order and draw budget. There is no
automatic patience rule. Auxiliary heads are discarded in published checkpoints.

## Evaluation and artifacts

Validation uses all reserved validation jets with natural frequencies. Selection
maximizes macro one-vs-rest AUC, then minimizes CE, maximizes mean log R50, and
prefers the earlier epoch. All reported metrics use that single selected state.
For signal X, the rejection score is `p_X/(p_X+p_QCD)`. Thresholds select at least
the requested fraction of signal rows, including ties. R50 is QCD total divided
by QCD passing. Zero passing is censored. Recoveries require a positive
OFFLINE-minus-M0HLT gap and remain unclipped. Linear and logarithmic recovery
are separate outputs.

Dataset, inputs, banks, histories, results and finalist locks use versioned,
content-hashed metadata. Payloads carry file hashes, sizes and explicit parents.
Complete directories publish by rename; partial work is preserved. Inputs,
teacher labels/IDs, selected-checkpoint provenance and source/runtime identity
are checked before reuse. Final test inference requires locked validation-selected
finalists; no test metric influences training or selection.
