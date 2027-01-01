# External comparison methods: common record format

**What exists: an interface, tested on synthetic data. What does not exist: a comparison.** No Reverse Distillation,
EfficientAD, ADShift or other external method has been trained or run in this project's current code. C1 and C2 of the
[traceability matrix](TRACEABILITY_MATRIX.md) are **NOT RUN**. The choice of the methods is still open (D-COMP-family and
D-COMP-adapt in [DECISIONS_PENDING.md](DECISIONS_PENDING.md)).

Code: [comparators.py](../src/lightshift/study/comparators.py), and the `comparator` block in
[schemas.py](../src/lightshift/study/schemas.py). Tests: `tests/test_study_comparators.py`.

## Principle

The external method gives **raw scores only**. This project computes the threshold, the decisions and every metric, with the
same code as for PatchCore. So the external method cannot bring its own threshold, its own split or its own metric.

1. `request(...)` lists the images of one condition (one seed, draw, lighting family and level), by group.
2. The external program, in its own environment, scores them and writes one JSON export.
3. `evaluate(...)` checks the export against the request and returns one ordinary study record.

Image names often reveal the label (`crack/000.png`, or `d0003` in the synthetic sets). The request therefore contains
neutral IDs, in an order that does not depend on the label, and no label.

## What the external method must export

| Field | Content |
|---|---|
| `export_version` | 1 |
| `request_sha256` | Hash of the request it answers. It fixes the split, the condition, the seed, the draw and the groups |
| `method` | The `comparator` fields marked "declared" below |
| `used_ids` | `training` and `correction`: the images really used to fit and to adapt. Any other image is refused |
| `scores` | `source_calibration`, `calibration` and `test`: one finite number per image, higher = more anomalous, no image missing and none added |

Anomaly maps are optional and separate: one two-dimensional map per test image, at image size. Without them, AU-PRO is
undefined and the record says why. Nothing else is accepted: an export with a threshold, a decision or a label is refused.

## The `comparator` block of a record

| Field | Origin | Why it is needed |
|---|---|---|
| `name` | declared | The record's `method` is `ext:<name>`, or `ext:<name>+B3` with the target conformal threshold |
| `role` | declared | `C1` (model of a different family), `C2` (adaptation method) or `interface-check` (a test of the format) |
| `backbone` | declared | C1 asks for a different kind of model; shared pretrained features must be visible |
| `source`, `revision`, `license` | declared | Which code was run, at which version, and the right to use it |
| `config_sha256`, `weights_sha256` | declared | Exact settings and weights. The weights hash is empty only without training |
| `trained` | declared | Training needs an authorization |
| `augmentation_families` | declared | Lighting families seen in training |
| `test_time` | declared | `none` or `per-image`. Adapting on the whole test set is refused: it would fit on test images |
| `differences` | declared | Differences from the published method, one sentence each |
| `alpha` | computed here | α of the conformal threshold |
| `training_images` | computed here | Number of images used to fit |
| `tested_family_seen` | computed here | True if the tested family is in `augmentation_families` |
| `request_sha256`, `export_sha256` | computed here | Link to the exact request and the exact scores |

A NOT RUN record has only `name` and `role`: nothing else is known before the run.

## Compatibility with the PatchCore records

| PatchCore record field | For an external method |
|---|---|
| `schema_version`, `dataset`, `family`, `level`, `seed`, `draw`, `status`, `reason`, `evidence` | Same meaning, same checks |
| `qr` | `comparators` (new value) |
| `method` | Starts with `ext:`, so it can never be read as a PatchCore variant |
| `n_correction`, `n_calibration` | Same meaning. The budget rule P3 applies to external methods too |
| `metrics`: AUROC, FPR, recall, threshold, balanced accuracy | Same keys, same functions |
| Secondary metrics, `threshold_rule`, `undefined_metrics` | Same, always present |
| `split_sha256` | Always present |
| `coreset_percentage`, `b1_families`, `layers` | Absent: they describe a PatchCore bank |

Checked before the implementation: the 26,770 saved PatchCore records (22 files) are valid and are written back byte for
byte. The change is one optional field, so these records stay as they are and `schema_version` stays 1.

**Two limits found in the existing records:**

1. They do not contain α.
2. Only the layer ablation stores the split hash. The same seed can give another split when the pool size changes.

So an external record must not be paired with an old PatchCore record on the seed alone. For a comparison, run PatchCore
again on the same request.

## Interface check or comparison?

| | Interface check | Experimental comparison |
|---|---|---|
| `role` | `interface-check` | `C1` or `C2` |
| Scores from | An untrained scoring rule, or PatchCore itself passed through the format | The real external method |
| Data | Synthetic | Authorized real data |
| Status today | Implemented and tested | **NOT RUN**: the code refuses a RUN record |
| What it shows | The format and the checks work | How the method performs |

The refusal is in the schema itself: `C1` and `C2` accept only NOT RUN, and an interface check refuses `trained = true`.
A real comparison therefore needs an authorization **and** a reviewed code change.

## Still open

- **D-COMP-family, D-COMP-adapt:** which methods.
- **D-COMP-aug:** protocol P13 forbids testing B1 on a family present in its bank. It says nothing about the training
  augmentations of an external method. The record shows the overlap (`tested_family_seen`) and decides nothing.
- **Clean-data check:** the tolerance around the published AUROC must be fixed before the run.
