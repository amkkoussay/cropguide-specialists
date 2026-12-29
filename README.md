# CropGuide Specialists (experimental)

Router + per-crop specialists for leaf-disease screening. The user picks the crop
in the UI; a router model confirms it and asks the user when its crop confidence
is below 70%. Uncovered crops are refused (`not_covered`), never guessed.
This is a screening probability list, NOT a definitive diagnosis.

## Measured field accuracy (2026-12-28, untouched splits unless stated)

| Crop | Specialist | Clean field test | Accuracy | Top-3 |
|---|---|---|---|---|
| Maize | OCDF EfficientNet-B0 TFLite (CC BY 4.0) | TOM2024 maize, n=812 | 76.1% | 95.4% |
| Potato | Shaq2 ChashiBhAI TFLite fp16 (MIT) | PlantDoc potato, n=110 | 62.7% | 100% (3 classes) |
| Tomato (clean, default) | OCDF GAP + 6-head ensemble (phase9) | PlantDoc tomato test, n=375 | 45.9% EXPERIMENTAL | 71.7% |
| Tomato (clean, default) | same | TOM2024 held-out test, n=234 (3 classes) | 86.3% | 97.0% |
| Tomato (same_source) | Varshaveda GAP + logistic head (phase8) | TOM2024 held-out test, n=234 (3 classes) | 94.9% EXPERIMENTAL | 99.6% |
| Apple (phase10) | OCDF GAP + logistic head, PlantVillage-only training | PlantDoc apple ALL, n=273, unseen source | 45.1% EXPERIMENTAL | 85.0% |
| Grape (phase10) | OCDF GAP + logistic head, PlantVillage-only training | PlantDoc grape ALL, n=133, unseen source | 45.1% EXPERIMENTAL | 85.0% |
| Grape (phase10) | same | FieldVitis deduped, n=535, unseen source | 36.6% EXPERIMENTAL | 81.5% |
| Pepper, bell (phase10) | OCDF GAP + logistic head, PlantVillage-only training | PlantDoc pepper ALL, n=132, unseen source | 64.4% EXPERIMENTAL | — (2 classes) |

Router (Varshaveda) on clean TOM2024: crop accuracy 87.0%, asks the user in
9.5% of cases at the 70% threshold.

## Calibration and abstention (phase10)

- Tomato clean: temperature 0.85 fitted on PlantDoc tomato validation only
  (n=74). PlantDoc test ECE 0.104 -> 0.062; abstaining below 50% top probability
  answers 23.5% of PlantDoc test at 67.1% accuracy (n=88 answered / 375).
- Apple/grape/pepper heads: temperature fitted on PlantDoc train+val splits only
  (apple T=7.2, n=137; grape T=4.9, n=67; pepper T=8.1, n=66). On the untouched
  PlantDoc test splits ECE fell apple 0.406->0.016 (n=136), grape 0.453->0.120
  (n=66), pepper 0.242->0.028 (n=66). Raw probabilities were badly overconfident;
  even calibrated, apple/grape answer only ~26-32% of test images at the 50%
  threshold, at 52.8% / 33.3% answered accuracy. Pepper (binary) uses a 55%
  margin. Probabilities are screening scores, not certainty.
- Maize abstention at 50%: answers 95.8% of TOM2024 at 78.7% (n=778/812).
  Potato: answers 100% at 62.7% (n=110) — its probabilities never trigger abstention.

## Honest limits

- Apple/grape/pepper are EXPERIMENTAL: wrong more than a third (pepper) to more
  than half (apple/grape) of field images. Apple black_rot and grape
  esca/leaf_blight have NO PlantDoc field images (n=0), so those classes are
  unmeasured in the field; grape esca/leaf_blight are measured only via
  FieldVitis (esca 76.0%, n=200; leaf_blight 16.5%, n=158; healthy 3.2%, n=158).
- Cross-source transfer is weak everywhere: training on PlantDoc grape and
  testing on FieldVitis gave 22.8% (n=535); training on FieldVitis and testing
  on PlantDoc grape gave 54.1% overall but only 18.8% on black_rot (n=64).
  Same-source numbers (e.g. apple 73.5% on PlantDoc test split after training
  on PlantDoc train+val, n=136) are NOT evidence for a new farm.
- Tomato 45.9% carries documented selection bias (ensemble chosen after seeing
  phase8/9 tests) and still needs a fresh source for confirmation. The Pakistan
  (10.17632/3mbnb82mxd.2) and Rachin (10.17632/jttrv2w27r.2) CC BY 4.0 field
  datasets could not be downloaded from the build VM (Mendeley file host:
  HTTP 403 Cloudflare challenge, verified 2026-12-28); no confirmation yet.
- Varshaveda was trained on PlantDoc: its PlantDoc numbers are contaminated and
  not claimed. OCDF maize drops to 36.2% on PlantDoc maize (streak confusion);
  its clean number is TOM2024. No Tunisian field validation exists yet.
- Only maize, potato, tomato, apple, grape and bell pepper are covered. The
  other CropGuide crops are explicitly `not_covered`.

## Speed and size (measured 2026-12-28, this CPU, median of 30 warm calls)

Package 35.0MB. With interpreter caching (phase10), warm `predict()` median:
maize 23ms, pepper 39ms, grape 51ms, tomato clean 68ms, apple 490ms
(large source image in the smoke test). First call loads models (~1-3s).

## Usage

```python
from cropguide_specialists.predict import predict
predict("leaf.jpg", user_crop="Corn_(maize)")   # user-chosen crop (preferred)
predict("leaf.jpg", user_crop="Apple")          # phase10 experimental
predict("leaf.jpg")                              # router, asks below 70%
predict("leaf.jpg", user_crop="Tomato", tomato_mode="same_source")
```

CLI: `python -m cropguide_specialists.predict leaf.jpg --crop Potato`
Tests: `python tests/test_predict.py` (6 unit tests, model calls stubbed).

Requirements: numpy, Pillow, ai-edge-litert (see requirements.txt).

## Licences and attribution

See LICENSES.md. In short: Varshaveda CC BY 4.0, OCDF CC BY 4.0
(cite DOI 10.5281/zenodo.24546864), Shaq2 MIT, FieldVitis CC BY 4.0
(DOI 10.5281/zenodo.17307846, evaluation only for the shipped grape head —
it was not trained on it). PlantVillage is CC BY-SA 3.0
(Hughes & Salathé) despite some uploaders claiming CC0; derived head weights
carry share-alike caution. PlantDoc and TOM2024 are CC BY 4.0.
