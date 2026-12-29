# CropGuide Specialists (experimental)

Router + per-crop specialists for leaf-disease screening. The user picks the crop
in the UI; a router model confirms it and asks the user when its crop confidence
is below 70%. Uncovered crops are refused (`not_covered`), never guessed.
This is a screening probability list, NOT a definitive diagnosis.

## Measured field accuracy (2026-12-29 phase13, untouched splits unless stated)

| Crop | Specialist | Clean field test | Accuracy | Top-3 |
|---|---|---|---|---|
| Maize | OCDF EfficientNet-B0 TFLite (CC BY 4.0) | TOM2024 maize, n=812 | 76.1% | 95.4% |
| Potato | Shaq2 ChashiBhAI TFLite fp16 (MIT) | PlantDoc potato, n=110 | 62.7% | 100% (3 classes) |
| Tomato (clean, default) | Diverse ensemble 0.6 OCDF 6-head + 0.4 MobileNetV2-crop 3-head (phase13) | PlantDoc tomato test, n=375 | 47.5% EXPERIMENTAL | 74.7% |
| Tomato (clean, default) | same | TOM2024 held-out test, n=234 (3 classes) | 91.9% | 98.7% |
| Tomato (clean, default) | same | Pakistan clean raw held-out test split, n=101 (same source as train split) | 77.2% | 95.0% |
| Tomato (previous phase9 ensemble) | OCDF GAP + 6 heads, NO Pakistan training | Pakistan clean raw ALL, n=497, unseen source | 31.0% | 62.4% |
| Tomato (phase12 diverse, NO Pakistan training) | 0.7 OCDF + 0.3 MobileNetV2-crop | Pakistan clean raw ALL, n=497, unseen source | 38.0% | 67.6% |
| Tomato (same_source) | Varshaveda GAP + logistic head (phase8) | TOM2024 held-out test, n=234 (3 classes) | 94.9% EXPERIMENTAL | 99.6% |
| Apple (phase10) | OCDF GAP + logistic head, PlantVillage-only training | PlantDoc apple ALL, n=273, unseen source | 45.1% EXPERIMENTAL | 85.0% |
| Grape (phase10) | OCDF GAP + logistic head, PlantVillage-only training | PlantDoc grape ALL, n=133, unseen source | 45.1% EXPERIMENTAL | 85.0% |
| Grape (phase10) | same | FieldVitis deduped, n=535, unseen source | 36.6% EXPERIMENTAL | 81.5% |
| Pepper, bell (phase10) | OCDF GAP + logistic head, PlantVillage-only training | PlantDoc pepper ALL, n=132, unseen source | 64.4% EXPERIMENTAL | — (2 classes) |

Router (Varshaveda) on clean TOM2024: crop accuracy 87.0%, asks the user in
9.5% of cases at the 70% threshold.

## Calibration and abstention (phase10)

- Tomato clean (phase13 diverse): temperature 0.44 fitted on field validation
  only (PlantDoc+TOM2024+Pakistan val, n=402). ECE raw -> calibrated:
  PlantDoc test 0.131 -> 0.137 (n=375, no gain there), TOM2024 test
  0.429 -> 0.092 (n=234), Pakistan test split 0.295 -> 0.105 (n=101).
  Abstaining below 50% calibrated top probability answers 62.4% of PlantDoc
  test at 57.3% accuracy, 95.7% of TOM2024 at 93.8%, 90.1% of Pakistan test
  split at 84.6%.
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
- Tomato selection bias is now measured, not hypothetical: the phase9 ensemble
  (45.9% PlantDoc) scored only 31.0% on the clean Pakistan raw set (n=497,
  unseen source, 95% CI 26.8-35.2). The phase12 diverse ensemble scored 38.0%
  there (CI 33.8-42.3), which is why phase13 ships the diverse design retrained
  with Pakistan's train split. Its Pakistan test-split number (77.2%, n=101)
  is same-source and NOT evidence for a new farm; no Tunisian validation yet.
- Pakistan dataset (10.17632/3mbnb82mxd.2, CC BY 4.0) audit (phase13): the zip
  holds 830 raw + 7,200 augmented images. Of the raw, 254 are exact copies of
  PlantDoc images (141 from the PlantDoc TEST split), 31 more are dHash
  near-duplicates of PlantDoc, 42 internal exact duplicates and 6 multi-class
  hash conflicts. Only the remaining 497 clean raw images were used; the
  augmented set (derived copies, splits leak by construction) was not used.
  Rachin (10.17632/jttrv2w27r.2) still not downloaded.
- Varshaveda was trained on PlantDoc: its PlantDoc numbers are contaminated and
  not claimed. OCDF maize drops to 36.2% on PlantDoc maize (streak confusion);
  its clean number is TOM2024. No Tunisian field validation exists yet.
- Only maize, potato, tomato, apple, grape and bell pepper are covered. The
  other CropGuide crops are explicitly `not_covered`.

## Speed and size (measured 2026-12-28, this CPU, median of 30 warm calls)

Package 38MB (phase13 added MobileNetV2 ONNX 2.0MB + 3 heads). Phase10 warm
`predict()` median: maize 23ms, pepper 39ms, grape 51ms, tomato clean 68ms
(pre-phase13 single backbone), apple 490ms. First call loads models (~1-3s).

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

Requirements: numpy, Pillow, ai-edge-litert, onnxruntime (see requirements.txt).

## Licences and attribution

See LICENSES.md. In short: Varshaveda CC BY 4.0, OCDF CC BY 4.0
(cite DOI 10.5281/zenodo.24546864), Shaq2 MIT, FieldVitis CC BY 4.0
(DOI 10.5281/zenodo.17307846, evaluation only for the shipped grape head —
it was not trained on it). PlantVillage is CC BY-SA 3.0
(Hughes & Salathé) despite some uploaders claiming CC0; derived head weights
carry share-alike caution. PlantDoc and TOM2024 are CC BY 4.0.
