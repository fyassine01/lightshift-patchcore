# Protocol v2.2: proposal for review (M2AD rules)

> **Superseded.** Approved on 29 December 2026 **with amendments** (primary recall is `view_visible_defect_recall`, `release_detectable_flag` is secondary, a third diagnostic `all_specimen_end_to_end_recall` is added, illumination `01` is an index only). The rules in force are in [PROTOCOL.md §7](PROTOCOL.md) and [configs/protocol_v2.2.toml](../configs/protocol_v2.2.toml). This page is kept as the review record; Q3, Q4 and §3 below are the proposal as submitted.

Status at submission: **PROPOSED, not in force.** Protocol v2.1 stays frozen (`configs/protocol.toml`, SHA-256 `2b07012e…9588`, tag `protocol-v2.1-frozen`). v2.2 changes only the M2AD part, which v2.1 left open. Machine-readable form at submission: `configs/protocol_v2.2_proposal.toml` (replaced by the frozen `configs/protocol_v2.2.toml`). No M2AD image has been downloaded and no M2AD result exists. These rules are fixed **before** any M2AD result, from metadata only.

Source of each decision: "review" = the milestone 2 preparation review; "proposed" = my proposal, to accept or change.

## 1. Decisions

| # | Rule | Source |
|---|---|---|
| Q1 | One fixed view and one reference illumination for every category: **view `000`, illumination `01`** (provisional identifiers, see §2) | review |
| Q2 | Bank and source calibration under the reference illumination; correction, calibration and test under each target illumination `02`–`10`, **each evaluated separately**, never mixed | v2.1 §3, restated |
| Q3 | **Primary defect-recall population:** images of defective specimens with `image_anomaly = 1` **and** `detectable = true`, at the view and target illumination | review |
| Q4 | **All-defect recall**, reported separately: `image_anomaly = 1`, any `detectable` value | review; the reading of "all-defect" is proposed (§3, point 2) |
| Q5 | **Invisible defects** (`image_anomaly = 0` in the view) are never counted as normal: they are excluded from FPR and from both recalls, and their number is reported | review |
| Q6 | FPR is measured on the normal specimens of the test group only; the unit is the specimen (v2.1 P20, LOW SAMPLE flag unchanged) | v2.1, restated |
| Q7 | Specimen-level independence: bank, source calibration, target pool (correction + calibration) and test normals are **disjoint by specimen**. Defective specimens appear only in the test | review; v2.1 |
| Q8 | Groups are drawn from all normal specimens of a category with the split seed (0–4). The official 60 % train split is not used; this is why the protocol is "custom" | proposed |
| Q9 | Validity of a budget n in a category: target pool ≥ n + 10 (v2.1 rule), source calibration ≥ 9 (conformal minimum at α = 10 %), **bank ≥ 5, test normals ≥ 5** (proposed minimums). Bank = max(5, left // 2), test normals = the rest | review (rule); proposed (minimums) |
| Q10 | n = 20 stays the main budget **only where Q9 is met**. Infeasible cells are **NOT RUN**, never run with smaller groups | review |
| Q11 | The evaluation uses the release as published (998 specimens, §4), with no imputation; the gap with the paper is reported | proposed |

## 2. View 000 and illumination 01: what the metadata confirms

From [results/m2ad_metadata/summary.json](../results/m2ad_metadata/summary.json) (`per_view`), official metadata only:

- Every specimen of every category has all 120 view × illumination images, so `A000_I01` exists for all 998 specimens. The zip listings agree file by file (§4).
- Defective specimens whose defect is visible in view `000` (`image_anomaly = 1`): Bird 39, Car 37, Cube 47, Dice 31, Doll 41, Holder 37, Motor 50, Ring 48, Teapot 41, Tube 43. Every category keeps defects to detect.
- Smallest number of primary-population images (detectable) in view `000` over the 10 illuminations: Bird 30, Car 27, Cube 33, Dice 18, Doll 39, Holder 36, Motor 39, Ring 44, Teapot 30, Tube 38.
- For information: among the 12 views, `000` has the lowest minimum of visible defective specimens over categories (31, Dice); view `060` has the highest (40). Choosing a view from these counts uses defect labels, not results. Q1 keeps `000` as you decided; changing it is your call.
- **Not confirmed:** what illumination `01` is physically. The paper describes four bar lights and one coaxial ring light combined into ten regimes (§3.1 and appendix A.2, Fig. 10) but gives no table mapping the indices `01`–`10` to configurations.

## 3. Points that need your decision

1. **The `detectable` flag may not be the paper's.** The paper says that "only on average about 75 % of abnormal images are discerned as detectable" and kept for M2AD-Invariant (§3.2). The ten values printed by the "All/Detectable Abnormal" label of Fig. 3 sum to 38,635 (76 % of 50,810); they come from text extracted from the figure, so their mapping to categories is not certain. In the released metadata, 47,855 of the 50,800 abnormal images (94 %) have `detectable = true`. The authors' code (`data/gen_metadata/m2ad.py`, commit `a606aa0`) reads the flag from `jsons/detectable/<category>.json` and sets **true by default** for any image those files do not list. Those files are in neither the Hugging Face release nor the GitHub repository. So Q3's population cannot be traced to the paper's criterion. Options: (a) use the released flag, labelled "release detectability flag"; (b) ask the authors for the detectability files before evaluating; (c) make all-defect recall (Q4) primary until (b) is resolved.
2. **"All-defect recall"**: I read it as all visible defects (`image_anomaly = 1`). The other reading, all images of defective specimens including invisible ones, contradicts Q5 for recall only; it can be added as a third count if you want it.
3. **Minimums** bank ≥ 5 and test normals ≥ 5 (Q9) are mine. At n = 20 they leave a bank of 5 images (one per specimen) and 5–6 test normal specimens per category. Any FPR from 5 specimens is LOW SAMPLE: zero false alarms out of 5 only bounds the FPR below 45.1 %, and out of 6 below 39.3 % (`metrics.fpr_upper_bound`, the 95 % bound used for the chunk 04 examples).
4. **Source calibration** keeps its own 9 specimens, as v2.1 requires it to be disjoint from the bank. Sharing it with the target pool would break Q7.

## 4. The 998 versus 999 specimens

| Source | Specimens | Images | Normal / abnormal images |
|---|---|---|---|
| Paper (arXiv 2505.10996v1: abstract and introduction; Table 1 for image counts) | 999 | 119,880 | 69,070 / 50,810 |
| `meta_unsupervised.json` | 998 (499 normal, 499 defective) | 119,760 | 68,960 / 50,800 |
| Zip listings of the 10 category archives ([archive_listing.json](../results/m2ad_metadata/archive_listing.json)) | 998 (499 / 499) | 119,760 | — |

- The zip listings were read from each archive's table of contents with HTTP range requests (3–4 requests per archive, no image downloaded): every image and mask listed in the metadata is in the zips, and the zips hold no other image. The released data therefore has 998 specimens: Dice has 49 normal specimens (`033` absent), Holder has 49 defective ones.
- The paper's image counts differ from the release by 110 normal and 10 abnormal images. This is what one **defective** specimen whose defect is visible in exactly one view would contribute (one view × 10 illuminations abnormal, the other 110 images normal). A missing normal specimen would remove 120 normal images. The counts are therefore consistent with the paper including one more Holder defective specimen, and with Dice `033` absent from the paper too. This is an inference from counts, not a confirmation from the authors.
- Proposal (Q11): evaluate on the 998 released specimens and report the gap.

## 5. Budget feasibility (Q9), per category

`lightshift.splits.specimen_feasibility`, 50 normal specimens (Dice: 49):

| n | target pool | source calibration | left | bank / test normals | status |
|---|---|---|---|---|---|
| 10 | 20 | 9 | 21 (Dice 20) | 10 / 11 (Dice 10 / 10) | RUN |
| 20 | 30 | 9 | 11 (Dice 10) | 5 / 6 (Dice 5 / 5) | RUN (main budget) |
| 30 | 40 | 9 | 1 (Dice 0) | — | NOT RUN |
| 50 | 60 | 9 | < 0 | — | NOT RUN |

## 6. What changes when v2.2 is approved

1. The `[m2ad]` section of the proposal is merged into `configs/protocol.toml`, version 2.2, status frozen; a new `configs/protocol.lock.json` with the new hash.
2. `check_protocol` gains the M2AD checks (view and illumination exist; populations defined; minimums).
3. The change log in PROTOCOL.md gets a "2.2 frozen" row.
4. M2AD stays NOT RUN until the PatchCore reproduction gate passes and the VisA selection is frozen (v2.1 P21).
