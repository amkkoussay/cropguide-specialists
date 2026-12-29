"""CropGuide specialists: user-chosen crop + router confirmation + trimmed specialists.

Honest scope (measured 2026-12-28, see README):
- maize: OCDF specialist, 76.1% on clean TOM2024 field maize (n=812)
- potato: Shaq2 specialist, 62.7% on PlantDoc field potato (n=110)
- tomato clean mode (default, phase9): OCDF GAP + 6-head ensemble (3 seeds x
  TOM-downweighted + 3 seeds x no-TOM), backbone never trained on tomato/
  PlantDoc/TOM2024. PlantDoc tomato test 45.9% (n=375), TOM2024 held-out
  test 86.3% (n=234). EXPERIMENTAL screening list.
- tomato same_source mode (phase8): Varshaveda GAP + logistic head, 94.9% on
  held-out TOM2024 split (n=234, 3 classes, same source); PlantDoc number
  contaminated via backbone, not claimed.
- apple/grape/pepper (phase10, EXPERIMENTAL): OCDF GAP + logistic head trained on
  PlantVillage only (backbone/head never trained on PlantDoc/FieldVitis), temperature
  calibrated on PlantDoc train+val splits. Unseen-source PlantDoc: apple 45.1% (n=273),
  grape 45.1% (n=133; FieldVitis deduped 36.6%, n=535), pepper 64.4% (n=132).
- every other crop: NOT field-covered. The router may name it, we refuse diagnosis.
This is a probability list for screening, never a definitive diagnosis.
"""
import pathlib, re
import numpy as np
from PIL import Image

HERE = pathlib.Path(__file__).parent
MODELS = HERE / "models"
ASK_THRESHOLD = 0.70      # router crop confidence below this -> ask the user
ABSTAIN_THRESHOLD = 0.50  # specialist top prob below this -> abstain

CLASSES38 = [
 "Apple___Apple_scab","Apple___Black_rot","Apple___Cedar_apple_rust","Apple___healthy",
 "Blueberry___healthy","Cherry_(including_sour)___Powdery_mildew","Cherry_(including_sour)___healthy",
 "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot","Corn_(maize)___Common_rust_",
 "Corn_(maize)___Northern_Leaf_Blight","Corn_(maize)___healthy","Grape___Black_rot",
 "Grape___Esca_(Black_Measles)","Grape___Leaf_blight_(Isariopsis_Leaf_Spot)","Grape___healthy",
 "Orange___Haunglongbing_(Citrus_greening)","Peach___Bacterial_spot","Peach___healthy",
 "Pepper,_bell___Bacterial_spot","Pepper,_bell___healthy","Potato___Early_blight",
 "Potato___Late_blight","Potato___healthy","Raspberry___healthy","Soybean___healthy",
 "Squash___Powdery_mildew","Strawberry___Leaf_scorch","Strawberry___healthy",
 "Tomato___Bacterial_spot","Tomato___Early_blight","Tomato___Late_blight","Tomato___Leaf_Mold",
 "Tomato___Septoria_leaf_spot","Tomato___Spider_mites Two-spotted_spider_mite","Tomato___Target_Spot",
 "Tomato___Tomato_Yellow_Leaf_Curl_Virus","Tomato___Tomato_mosaic_virus","Tomato___healthy"]
CROP = [c.split("___")[0] for c in CLASSES38]
COVERED = {"Corn_(maize)": "field-measured", "Potato": "field-measured", "Tomato": "experimental",
           "Apple": "experimental", "Grape": "experimental", "Pepper,_bell": "experimental"}
# per-crop abstention thresholds: 0.50 safety floor (phase7); pepper is binary
# (max prob >= 0.50 by construction) so it uses a 0.55 margin.
ABSTAIN_BY_CROP = {"Pepper,_bell": 0.55}
TOMATO_TEMPERATURE = 0.85  # fitted on PlantDoc tomato val split only (n=74, phase10)
_HEAD_FILES = {"Apple": "apple_head.npz", "Grape": "grape_head.npz", "Pepper,_bell": "pepper_head.npz"}

def _norm(s):
    s = s.lower().replace("___", " ").replace("_", " ").replace("(", " ").replace(")", " ").replace(",", " ")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", " ", s)).strip()

_MANUAL = {"cherry healthy": "Cherry_(including_sour)___healthy",
 "cherry powdery mildew": "Cherry_(including_sour)___Powdery_mildew",
 "corn cercospora leaf spot gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
 "corn common rust": "Corn_(maize)___Common_rust_", "corn healthy": "Corn_(maize)___healthy",
 "corn northern leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
 "orange haunglongbing citrus greening": "Orange___Haunglongbing_(Citrus_greening)",
 "pepper bell bacterial spot": "Pepper,_bell___Bacterial_spot",
 "pepper bell healthy": "Pepper,_bell___healthy",
 "tomato spider mites two spotted spider mite": "Tomato___Spider_mites Two-spotted_spider_mite"}

def _label_map():
    labels = [l.strip() for l in open(MODELS / "varshaveda_labels.txt") if l.strip()]
    norm2 = {_norm(c): i for i, c in enumerate(CLASSES38)}
    out = {}
    for li, l in enumerate(labels):
        if l in _MANUAL: out[li] = CLASSES38.index(_MANUAL[l])
        elif _norm(l) in norm2: out[li] = norm2[_norm(l)]
    return out

_INTERPRETERS = {}
def _run_tflite(path, x, gap_index=None):
    key = (str(path), gap_index)
    if key not in _INTERPRETERS:
        from ai_edge_litert.interpreter import Interpreter
        it = Interpreter(model_path=str(path), num_threads=2,
                         experimental_preserve_all_tensors=gap_index is not None)
        it.allocate_tensors()
        inp0 = it.get_input_details()[0]
        it.resize_tensor_input(inp0["index"], x.shape); it.allocate_tensors()
        _INTERPRETERS[key] = it
    it = _INTERPRETERS[key]
    inp, outp = it.get_input_details()[0], it.get_output_details()[0]
    it.set_tensor(inp["index"], x); it.invoke()
    if gap_index is not None:
        return (it.get_tensor(outp["index"])[0].astype(np.float64),
                it.get_tensor(gap_index)[0].astype(np.float64))
    return it.get_tensor(outp["index"])[0].astype(np.float64)

def _img(path, size, pad=False):
    im = Image.open(path).convert("RGB")
    if pad:
        im.thumbnail((size, size)); canvas = Image.new("RGB", (size, size), (0, 0, 0))
        canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2)); im = canvas
    else:
        im = im.resize((size, size))
    return np.asarray(im, dtype=np.float32)[None]

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def router_crop_probs(image_path):
    """Varshaveda as router: crop probability = sum of its 38 mapped class probs.
    Also returns GAP embedding for the phase8 tomato head."""
    x = (_img(image_path, 224) / 255.0 - _MEAN) / _STD
    p69, gap = _run_tflite(MODELS / "varshaveda_fp16.tflite", x, gap_index=706)
    p38 = np.zeros(38)
    for li, ci in _label_map().items(): p38[ci] += p69[li]
    crops = sorted(set(CROP))
    cp = {cr: float(p38[[i for i, c in enumerate(CROP) if c == cr]].sum()) for cr in crops}
    total = sum(cp.values()) or 1.0
    return {k: v / total for k, v in cp.items()}, (p38, gap)

def _tomato_clean(image_path):
    """OCDF GAP (tensor 652, pad-to-square, raw 0-255) + 6 fp16 MLP heads."""
    x = _img(image_path, 224, pad=True)
    _, gap = _run_tflite(MODELS / "ocdf_maize.tflite", x, gap_index=652)
    h = np.load(MODELS / "tomato_clean_heads.npz")
    ps = []
    for i in range(6):
        mu, sd = h[f"h{i}_mu"].astype(np.float32), h[f"h{i}_sd"].astype(np.float32)
        z = ((gap - mu) / sd) @ h[f"h{i}_W1"].astype(np.float32) + h[f"h{i}_b1"].astype(np.float32)
        z = np.maximum(z, 0) @ h[f"h{i}_W2"].astype(np.float32) + h[f"h{i}_b2"].astype(np.float32)
        z = z - z.max(); e = np.exp(z); ps.append(e / e.sum())
    q = np.mean(ps, axis=0)
    q = np.exp(np.log(np.clip(q, 1e-12, 1)) / TOMATO_TEMPERATURE); q /= q.sum()
    return list(h["classes"]), q

def _ocdf_head(image_path, crop):
    """OCDF GAP + phase10 logistic head (PlantVillage-trained) + temperature."""
    x = _img(image_path, 224, pad=True)
    _, gap = _run_tflite(MODELS / "ocdf_maize.tflite", x, gap_index=652)
    h = np.load(MODELS / _HEAD_FILES[crop])
    z = ((gap - h["mu"].astype(np.float32)) / h["sd"].astype(np.float32)) @ h["coef"].astype(np.float32).T \
        + h["intercept"].astype(np.float32)
    T = float(h["temperature"][0]) if "temperature" in h else 1.0
    z = z / T; z = z - z.max(); e = np.exp(z)
    return list(h["classes"]), e / e.sum()

def _specialist(image_path, crop, router_out, tomato_mode="clean"):
    p38, gap = router_out
    if crop == "Corn_(maize)":  # OCDF, logits, temperature 0.8557, streak class trimmed out
        logits = _run_tflite(MODELS / "ocdf_maize.tflite", _img(image_path, 224, pad=True))
        p = np.exp(logits / 0.8557); p /= p.sum()
        q = np.array([p[2], p[3], p[1], p[4]]); q /= q.sum()
        return ["Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Corn_(maize)___Common_rust_",
                "Corn_(maize)___Northern_Leaf_Blight", "Corn_(maize)___healthy"], q
    if crop == "Potato":  # Shaq2, names [Early, Healthy, Late], /255 measured best
        p = _run_tflite(MODELS / "shaq_potato_fp16_320.tflite", _img(image_path, 320) / 255.0)
        return ["Potato___Early_blight", "Potato___Late_blight", "Potato___healthy"], \
               np.array([p[0], p[2], p[1]])
    if crop == "Tomato" and tomato_mode == "clean":
        return _tomato_clean(image_path)
    if crop == "Tomato":  # phase8 same_source: Varshaveda GAP + logistic head trained on
        # PV tomato (cap 800/class) + PlantDoc train + TOM2024 train split + extra64
        h = np.load(MODELS / "tomato_head.npz")
        z = ((gap - h["mu"]) / h["sd"]) @ h["coef"].T + h["intercept"]
        q = np.exp(z - z.max()); q = q / q.sum()
        return list(h["classes"]), q
    if crop in _HEAD_FILES:
        return _ocdf_head(image_path, crop)
    cols = [i for i, c in enumerate(CROP) if c == crop]
    q = p38[cols].copy(); q = q / (q.sum() or 1.0)
    return [CLASSES38[i] for i in cols], q

def predict(image_path, user_crop=None, tomato_mode="clean"):
    """user_crop: crop chosen by the user in the UI (always preferred).
    Without it, the router decides only at >=70% confidence, else we ask."""
    crop_probs, router_out = router_crop_probs(image_path)
    router_crop = max(crop_probs, key=crop_probs.get)
    router_conf = crop_probs[router_crop]
    if user_crop is None and router_conf < ASK_THRESHOLD:
        return {"status": "ask_user_crop", "router_crop": router_crop,
                "router_confidence": round(router_conf, 4),
                "crop_probabilities": {k: round(v, 4) for k, v in sorted(crop_probs.items(), key=lambda kv: -kv[1])[:3]}}
    crop = user_crop or router_crop
    if crop not in COVERED:
        return {"status": "not_covered", "crop": crop, "router_crop": router_crop,
                "router_confidence": round(router_conf, 4),
                "note": "No field-measured specialist for this crop; refusing to diagnose."}
    names, q = _specialist(image_path, crop, router_out, tomato_mode)
    order = np.argsort(-q)
    top3 = [{"label": names[i], "probability": round(float(q[i]), 4)} for i in order[:3]]
    return {"status": "abstain" if q.max() < ABSTAIN_BY_CROP.get(crop, ABSTAIN_THRESHOLD) else "ok",
            "crop": crop, "coverage": COVERED[crop], "router_crop": router_crop,
            "router_confidence": round(router_conf, 4),
            "router_agrees_with_user": (router_crop == crop) if user_crop else None,
            "tomato_mode": tomato_mode if crop == "Tomato" else None,
            "top3": top3,
            "warning": "Screening probability list only, not a definitive diagnosis."}

if __name__ == "__main__":
    import argparse, json
    ap = argparse.ArgumentParser(); ap.add_argument("image"); ap.add_argument("--crop", default=None); ap.add_argument("--tomato-mode", default="clean", choices=["clean", "same_source"])
    a = ap.parse_args(); print(json.dumps(predict(a.image, a.crop, a.tomato_mode), indent=1, ensure_ascii=False))
