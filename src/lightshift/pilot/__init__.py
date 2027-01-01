"""Milestone 3 pilot (QR1/QR2, synthetic shifts), following docs/MILESTONE3_PILOT_PLAN.md (revision 7).

Every module of this package is opt-in: nothing here changes `lightshift.patchcore` or the
Milestone 2 gate path. The decision codes in the docstrings (D1-D22, R1-R8, V1-V2) refer to the plan.

Modules
* access      -- guards: pilot dataset (D2) and real-data authorization (D16, D19, D21, R2).
* transforms  -- image pipeline with the shift after the canonical 224 x 224 crop (D18, R1).
* masks       -- mask encoding (R3), nearest-neighbour mask pipeline and crop check (D20, R4, V1).
* features    -- raw layer2/layer3 and embedding channel sums (D5, D6), drift sufficient statistics (V2).
* groups      -- bank / source_calibration / target_pool / test (D10, D14).
* analysis    -- QR1 (D3, D4, D7, D9) and QR2 (D8, D9, R7), statuses (D15).
* artifacts   -- storage rules: Git vs outside Git, manifest of external files (D17, D22, R5, V2).
* resources   -- memory gate (D12) and disk gate (R6).
* preflight   -- visual check evidence and attribution (D11, R8).
* runner      -- one object end to end, on a dataset adapter (synthetic in tests).
"""
