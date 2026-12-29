# Licences and attribution

- **Varshaveda** (`models/varshaveda_fp16.tflite`, `models/varshaveda_labels.txt`):
  chanacvg/varshaveda-leaf-disease-v3-litert, CC BY 4.0. Trained on PlantVillage,
  PlantDoc (Singh et al. 2020, CC BY 4.0) and Indian field datasets (CC BY 4.0).
- **OCDF maize** (`models/ocdf_maize.tflite`): devwinner/ocdf-maize, CC BY 4.0.
  Cite the archived release DOI 10.5281/zenodo.24546864. Trained on Tanzanian
  maize field images and PlantVillage maize.
- **Shaq2 potato** (`models/shaq_potato_fp16_320.tflite`):
  Shaq2/chashibhai-potato-disease-cls, MIT.
- **PlantVillage** (Hughes & Salathé, 2015): CC BY-SA 3.0 in the original paper.
  Some mirrors claim CC0; we do not rely on that claim. Weights derived from
  PlantVillage should be shared with attribution and share-alike caution.
- **Evaluation data**: PlantDoc CC BY 4.0; TOM2024 CC BY 4.0. Not redistributed here.
- **Our code** in this package: Apache-2.0.

Redistribution of the bundled model files must keep this file and the
attributions above.

- **Tomato head** (`models/tomato_head.npz`, phase8): logistic regression on
  Varshaveda GAP embeddings, trained by us on PlantVillage tomato
  (CC BY-SA 3.0, share-alike caution applies), PlantDoc train split
  (CC BY 4.0), TOM2024 train split (CC BY 4.0) and PlantDiseaseSet-Tomato
  64 images (CC BY 4.0, Zenodo 24792732). Treat the head weights as
  CC BY-SA 3.0 with attribution to Hughes & Salathé (PlantVillage),
  Singh et al. (PlantDoc) and the TOM2024 authors.

- **Tomato clean heads** (`models/tomato_clean_heads.npz`, phase13): six MLP
  heads (3 seeds trained with TOM2024 down-weighted, 3 seeds without TOM2024)
  on OCDF GAP embeddings (CC BY 4.0 backbone, DOI above), trained by us on
  PlantVillage tomato (CC BY-SA 3.0, share-alike caution), PlantDoc train
  split (CC BY 4.0), TOM2024 train split (CC BY 4.0, down-weighted heads only),
  PlantDiseaseSet-Tomato 64 images (CC BY 4.0, Zenodo 24792732) and the
  deduped Pakistan tomato raw train split (297 images, CC BY 4.0,
  DOI 10.17632/3mbnb82mxd.2; PlantDoc-copy contamination excluded, see
  README). Treat the head weights as CC BY-SA 3.0 with attribution as above.
- **Tomato MobileNet heads + backbone** (`models/tomato_mnv_heads.npz`,
  `models/mobilenetv2_a035_128.onnx`, phase13): three MLP heads on
  MobileNetV2 alpha=0.35 ImageNet GAP embeddings (Keras applications weights,
  Apache-2.0), leaf-crop view, trained by us on PlantVillage tomato
  (CC BY-SA 3.0, share-alike caution), domain-augmented PlantVillage,
  PlantDoc train split, TOM2024 train split, PlantDiseaseSet-Tomato 64
  images and the deduped Pakistan raw train split (all CC BY 4.0 except
  PlantVillage). Treat head weights as CC BY-SA 3.0 with attribution.

- **Apple/Grape/Pepper heads** (`models/apple_head.npz`, `models/grape_head.npz`,
  `models/pepper_head.npz`, phase10): logistic regression on OCDF GAP embeddings
  (CC BY 4.0 backbone, DOI above), trained by us on PlantVillage only
  (CC BY-SA 3.0, share-alike caution, attribution Hughes & Salathé).
  Temperature scalars fitted on PlantDoc train+val splits (CC BY 4.0,
  Singh et al.). Treat head weights as CC BY-SA 3.0 with attribution.
- **FieldVitis** (grape evaluation only, not redistributed, shipped grape head
  not trained on it): CC BY 4.0, DOI 10.5281/zenodo.17307846. It integrates
  ESCA-dataset, PlantDoc and Grape Disease samples (all CC BY 4.0 per its
  record); 20 of its 555 images are exact copies of PlantDoc images
  (sha256-verified phase10) and were excluded from deduped evaluation (n=535).
- **Pakistan tomato dataset** (10.17632/3mbnb82mxd.2): CC BY 4.0 per Mendeley
  public API and the archive's own License.txt (verified 2026-12-29).
  Downloaded by the project owner; only the deduped clean raw subset
  (497 of 830 raw images; 254 exact PlantDoc copies excluded) was used,
  train split for the phase13 tomato heads, held-out splits for evaluation.
  Not redistributed here. **Rachin** (10.17632/jttrv2w27r.2): CC BY 4.0,
  not downloaded, not used.
