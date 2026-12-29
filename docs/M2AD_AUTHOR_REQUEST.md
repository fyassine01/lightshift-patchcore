# Request to the M2AD authors (draft, not sent)

Status: **draft, not sent.** To be sent by the team, for example as an issue on https://github.com/hustCYQ/M2AD. Protocol v2.2 (M4) asks for it. Until an answer arrives, `release_detectable_flag` stays a secondary sensitivity analysis.

---

**Title:** Detectability files (`jsons/detectable/<category>.json`) and the 999th specimen

Hello, and thank you for releasing M2AD.

We use M2AD in a student project on anomaly detection under illumination change, with our own single-view protocol (not M2AD-Invariant). While preparing it from the released files, we found two points we could not resolve ourselves.

1. **Detectability flags.** `data/gen_metadata/m2ad.py` reads `detectable` from `jsons/detectable/<category>.json` and sets it to `True` when an image is not listed there. These files are not in `jsons.zip` on Hugging Face nor in the GitHub repository. In the released `meta_unsupervised.json`, 47,855 of 50,800 abnormal images (94 %) have `detectable = true`, while the paper says about 75 % of abnormal images are detectable and kept for M2AD-Invariant (Sec. 3.2). Could you share the detectability files used for the paper, or confirm which flag values correspond to the M2AD-Invariant subset?

2. **Number of specimens.** The paper reports 999 specimens and 119,880 images (69,070 normal, 50,810 abnormal). The released zips and `meta_unsupervised.json` contain 998 specimens and 119,760 images: Dice has 49 normal specimens (`033` is absent) and Holder has 49 defective ones. Is one specimen intentionally left out of the release, and if so which one?

Files we checked: `jsons.zip` (SHA-256 `bbeaa75c231c981e443c818859a701fcc0daf1769065abd91631f7e676725980`), `meta_unsupervised.json` (SHA-256 `272357f15df450ae33279dfa3264660a414eb4ee8beadfae4cce15af7522e584`), and the table of contents of each of the 10 category zips on huggingface.co/datasets/Darren1988/M2AD.

Thank you for your help.

[names, institution]
