"""Unit tests for predict/router/not_covered/abstain logic (model calls stubbed)."""
import sys, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
import importlib
P = importlib.import_module('cropguide_specialists.predict')

def stub_router(monkeypatch, crop_probs):
    monkeypatch.setattr(P, "router_crop_probs",
                        lambda img: (crop_probs, (np.zeros(38), np.zeros(1280))))

def test_not_covered(monkeypatch):
    stub_router(monkeypatch, {"Orange": 0.9, "Tomato": 0.1})
    r = P.predict("x.jpg", user_crop="Orange")
    assert r["status"] == "not_covered" and r["crop"] == "Orange"

def test_router_asks_below_70(monkeypatch):
    stub_router(monkeypatch, {"Tomato": 0.6, "Apple": 0.4})
    r = P.predict("x.jpg")
    assert r["status"] == "ask_user_crop" and r["router_crop"] == "Tomato"

def test_router_decides_above_70(monkeypatch):
    stub_router(monkeypatch, {"Apple": 0.8, "Tomato": 0.2})
    monkeypatch.setattr(P, "_specialist",
                        lambda img, crop, out, mode="clean": (["Apple___healthy", "Apple___Apple_scab"],
                                                              np.array([0.9, 0.1])))
    r = P.predict("x.jpg")
    assert r["status"] == "ok" and r["crop"] == "Apple" and r["top3"][0]["label"] == "Apple___healthy"

def test_abstain_below_threshold(monkeypatch):
    stub_router(monkeypatch, {"Grape": 0.9})
    monkeypatch.setattr(P, "_specialist",
                        lambda img, crop, out, mode="clean": (["Grape___healthy", "Grape___Black_rot"],
                                                              np.array([0.4, 0.35])))
    r = P.predict("x.jpg", user_crop="Grape")
    assert r["status"] == "abstain" and len(r["top3"]) == 2

def test_pepper_binary_margin(monkeypatch):
    stub_router(monkeypatch, {"Pepper,_bell": 0.9})
    monkeypatch.setattr(P, "_specialist",
                        lambda img, crop, out, mode="clean": (["Pepper,_bell___healthy",
                                                               "Pepper,_bell___Bacterial_spot"],
                                                              np.array([0.52, 0.48])))
    r = P.predict("x.jpg", user_crop="Pepper,_bell")
    assert r["status"] == "abstain"  # 0.52 < 0.55 binary margin

def test_covered_set():
    assert set(P.COVERED) == {"Corn_(maize)", "Potato", "Tomato", "Apple", "Grape", "Pepper,_bell"}
    assert P.COVERED["Apple"] == "experimental"

class _MP:
    def __init__(self): self._undo=[]
    def setattr(self,obj,name,val):
        self._undo.append((obj,name,getattr(obj,name))); setattr(obj,name,val)
    def undo(self):
        for obj,name,val in reversed(self._undo): setattr(obj,name,val)

if __name__ == "__main__":
    tests=[v for k,v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        mp=_MP()
        try:
            t(mp) if t.__code__.co_argcount else t()
            print("PASS",t.__name__)
        finally: mp.undo()
    print(f"{len(tests)} tests passed")
