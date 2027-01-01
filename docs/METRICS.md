# Secondary metrics: AP, F1 and AU-PRO

Code: [secondary_metrics.py](../src/lightshift/secondary_metrics.py), on top of the formulas of
[metrics.py](../src/lightshift/metrics.py), which did not change. These are the metrics of protocol rule P10. **FPR and recall at the
calibrated threshold stay the primary metrics** (P9); nothing here changes a frozen rule.

Conventions: defect = 1 = positive class; a higher score is more anomalous; an image is called defective when
`score > threshold`.

## Definitions

| Metric | Definition | Read it with |
|---|---|---|
| AP (image) | Sum over the distinct scores, from high to low, of (increase in recall) × (precision at that score). No interpolation; tied scores enter together | The defect rate. A random detector gets an AP equal to the defect rate, so two APs can be compared only at the same rate |
| Defect rate | Defective test images / all test images. Recorded next to every AP | — |
| F1 (image) | 2 TP / (2 TP + FP + FN) at the method's own threshold | FPR and recall. F1 also depends on the defect rate, and it has a floor of about 0.84 on the full MVTec AD test set ([chunk03.md](chunk03.md)) |
| AU-PRO at 0.30 and at 0.05 (pixel) | Area under the PRO curve from FPR 0 to the limit, divided by the limit. PRO is the mean, over all defect regions, of the detected share of the region. Regions are 8-connected and weigh the same whatever their size. The FPR counts every normal pixel of every test image, normal images included. The curve is cut exactly at the limit by linear interpolation | Its limit. The two values are not comparable with each other |

AU-PRO maps: patch scores resized to the image, then a Gaussian filter of sigma 4 (`patchcore.segmentation_maps`).

## The threshold of F1

F1 uses the threshold that the method already uses for its decisions. It is fixed before any test image is scored. No
F1-optimal threshold exists in the study code.

| `threshold_rule` in the record | Used by | Fitted on |
|---|---|---|
| `source-conformal` | Every method without a target threshold | Source-calibration **normal** images, reference lighting |
| `target-conformal` | B3 | Target-calibration **normal** images |
| `target-tolerance` | B3-tol (P19) | Same |
| `target-mean3std` | T4 | Same |

Three guards protect this. F1 refuses a bare number: it needs a `FittedThreshold` with its rule and its calibration images.
It refuses any rule outside the table, such as an oracle. It raises `LeakageError` if a calibration image is also a test image.

## Undefined values

An undefined metric is `None`, with its reason in `undefined_metrics`. It is never replaced by 0, 1 or NaN. Summary tables
average the defined values only and give the number of undefined ones.

| Test set | AP | F1 | AU-PRO |
|---|---|---|---|
| Normal images only | undefined: no recall | undefined: no recall | undefined: no region |
| Defective images only | undefined: AP is 1 whatever the scores | defined (precision is 1 as soon as one image is flagged) | defined, if the images have normal pixels |
| Both classes, any defect rate | defined | defined; 0 if no defect is found | defined |
| Perspective shift | defined | defined | undefined: pixels move, so the masks are invalid |
| No normal pixel at all | — | — | undefined: no pixel FPR |

**Invalid input is an error, not an undefined value:** labels or masks other than 0 and 1, non-finite scores, maps or thresholds,
empty input, shapes that do not match, repeated test IDs, or an AU-PRO limit other than 0.30 and 0.05.

Reporting AP as undefined when there is no normal image is a choice of this project: scikit-learn returns 1.

## Use

```powershell
.venv\Scripts\python experiments\next_study.py --qr qr3 --secondary-metrics --out outputs\qr3_secondary
```

Without the option, records are exactly what they were before. QR5 (cost) does not use these metrics.
