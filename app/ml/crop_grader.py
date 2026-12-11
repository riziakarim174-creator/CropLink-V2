"""Per-crop photo grader (tomato, potato, brinjal).
A photo is graded by an A-vs-C classifier on hand-crafted colour/defect/texture features:
  p(A) high -> A, p(A) low -> C, in between -> B (intermediate: neither clearly A nor clearly C).
A crop gate rejects photos that look like another crop. sklearn + numpy only (fits Render free tier)."""
import io
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

SIZE = 160
CROPS = ("tomato", "potato", "brinjal")
VIEWS = {"c90": (0.90, 0, 0), "c70": (0.70, 0, 0), "c50": (0.50, 0, 0)}   # centred crops used at inference (TTA)


def _img(src):
    if isinstance(src, Image.Image):
        im = src.convert("RGB")
    else:
        im = Image.open(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src).convert("RGB")
    im.thumbnail((SIZE, SIZE))
    return im


def _maps(im):
    hsv = np.array(im.convert("HSV"), float) / 255.0
    rgb = np.array(im, float) / 255.0
    g = np.array(im.convert("L"), float) / 255.0
    mag = np.hypot(ndi.sobel(g, 1), ndi.sobel(g, 0))
    lap = np.abs(ndi.laplace(g))
    H, W = g.shape
    p = g[: H // 8 * 8, : W // 8 * 8].reshape(H // 8, 8, W // 8, 8).std(axis=(1, 3))
    patch = np.kron(p, np.ones((8, 8)))
    patch = np.pad(patch, ((0, H - patch.shape[0]), (0, W - patch.shape[1])), mode="edge")
    return dict(h=hsv[..., 0], s=hsv[..., 1], v=hsv[..., 2], r=rgb[..., 0], g=rgb[..., 1], b=rgb[..., 2],
                mag=mag, lap=lap, patch=patch, H=H, W=W)


def _region(m, scale, dx=0.0, dy=0.0, ring=False):
    H, W = m["H"], m["W"]
    R = np.zeros((H, W), bool)
    ch, cw = int(H * scale), int(W * scale)
    y0 = int(np.clip((H - ch) / 2 + dy * H, 0, H - ch)); x0 = int(np.clip((W - cw) / 2 + dx * W, 0, W - cw))
    R[y0:y0 + ch, x0:x0 + cw] = True
    return ~R if ring else R


FOLIAGE_CROPS = {"tomato", "brinjal"}   # leaves in the background must not decide the grade


def feats(m, R, nofoliage=False):
    h, s, v = m["h"], m["s"], m["v"]
    fg = ((s > 0.2) | (v < 0.4)) & R
    if nofoliage:
        fg &= ~((h > 0.18) & (h < 0.45) & (s > 0.25) & (v > 0.15))
    M = fg if fg.sum() >= 80 else R
    n = max(1, M.sum())
    f = []
    Hh, _, _ = np.histogram2d(h[M], s[M], bins=[12, 3], range=[[0, 1], [0, 1]]); f += list(Hh.flatten() / n)
    f += list(np.histogram(v[M], bins=6, range=(0, 1))[0] / n) + list(np.histogram(s[M], bins=6, range=(0, 1))[0] / n)
    for k in ("r", "g", "b", "s", "v"):
        f += [m[k][M].mean(), m[k][M].std()]
    a = h[M] * 2 * np.pi
    f += [np.sin(a).mean(), np.cos(a).mean(), 1 - np.hypot(np.sin(a).mean(), np.cos(a).mean())]
    red = ((h < 0.04) | (h > 0.95)) & (s > 0.4)
    f += [(red & M).sum() / n,
          ((h >= 0.04) & (h < 0.17) & (s > 0.3) & M).sum() / n,                       # orange/yellow
          ((h >= 0.17) & (h < 0.45) & (s > 0.2) & M).sum() / n,                       # green
          ((h >= 0.7) & (h <= 0.95) & (s > 0.2) & M).sum() / n,                       # purple/pink
          ((h >= 0.04) & (h < 0.14) & (s > 0.3) & (v < 0.5) & (v > 0.12) & M).sum() / n,  # brown
          ((v < 0.22) & M).sum() / n,                                                 # dark spots
          ((s < 0.2) & (v > 0.75) & M).sum() / n]                                     # whitish / mould / glare
    f += [m["mag"][R].mean(), m["mag"][R].std(), m["lap"][R].mean(), m["patch"][R].mean(), M.sum() / max(1, R.sum())]
    return np.array(f, float)


def views_for(im, train=False, rng=None, nofoliage=False):
    """Feature vectors for several centred crops (and, for training, random crops)."""
    m = _maps(im)
    specs = [(0.9, 0, 0), (0.7, 0, 0), (0.5, 0, 0)]
    if train:
        rng = rng or np.random.default_rng(0)
        for _ in range(3):
            specs.append((float(rng.uniform(0.55, 0.95)), float(rng.uniform(-.08, .08)), float(rng.uniform(-.08, .08))))
    return np.vstack([feats(m, _region(m, *sp), nofoliage) for sp in specs])


def border_features(im):
    m = _maps(im)
    return feats(m, _region(m, 0.6, ring=True))


# ----------------------------------------------------------------------------------------------
# Training + inference
# ----------------------------------------------------------------------------------------------
import glob
import json
import os
import joblib
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODEL_FILE = "crop_grader.joblib"
METRICS_FILE = "crop_grader_metrics.json"


class Profile:
    """'Does this photo look like THIS crop at all?' - Mahalanobis distance to the crop's training photos."""
    def __init__(self, nc=8):
        self.nc = nc

    def fit(self, X):
        from sklearn.covariance import LedoitWolf
        from sklearn.decomposition import PCA
        self.sc = StandardScaler().fit(X)
        Z = self.sc.transform(X)
        self.pca = PCA(min(self.nc, len(X) - 2)).fit(Z)
        Z = self.pca.transform(Z)
        self.mu = Z.mean(0)
        self.P = LedoitWolf().fit(Z).precision_
        return self

    def dist(self, X):
        Z = self.pca.transform(self.sc.transform(X)) - self.mu
        return np.sqrt(np.einsum("ij,jk,ik->i", Z, self.P, Z))


def _onehot(crop, n):
    return np.tile([float(crop == c) for c in CROPS], (n, 1))


def _collect(data_dir):
    rows, k = [], 0
    for crop in CROPS:
        for g in ("A", "C", "_review"):
            for f in sorted(glob.glob(f"{data_dir}/{crop}/{g}/*.jpg")):
                im = _img(f)
                rows.append(dict(crop=crop, grade=g, id=k, V=views_for(im, True, np.random.default_rng(k)), B=border_features(im)))
                k += 1
    return rows


def _rf():
    return RandomForestClassifier(500, min_samples_leaf=2, class_weight="balanced_subsample", random_state=0, n_jobs=-1)


def _fit_grader(rows):
    X = np.vstack([np.hstack([r["V"], _onehot(r["crop"], len(r["V"]))]) for r in rows])
    y = np.concatenate([[1 if r["grade"] == "A" else 0] * len(r["V"]) for r in rows])
    return _rf().fit(X, y)


def _score(model, r):
    X = np.hstack([r["V"][:3], _onehot(r["crop"], 3)])
    return float(model.predict_proba(X)[:, 1].mean())


def _bands(oof, y):
    hi = float(np.clip(np.percentile(oof[y == 0], 95), 0.60, 0.90))   # <=5% of C photos reach A
    lo = float(np.clip(np.percentile(oof[y == 1], 5), 0.10, 0.40))    # <=5% of A photos fall to C
    return lo, hi


def _grade(p, lo, hi):
    return "A" if p >= hi else ("C" if p <= lo else "B")


def train(data_dir="data/images", models_dir="models", reps=3):
    rows = _collect(data_dir)
    ac = [r for r in rows if r["grade"] in ("A", "C")]
    y = np.array([1 if r["grade"] == "A" else 0 for r in ac])
    oof = np.zeros(len(ac))
    for rep in range(reps):                                   # out-of-fold scores (honest estimate)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(np.zeros(len(y)), y):
            m = _fit_grader([ac[i] for i in tr])
            for i in te:
                oof[i] += _score(m, ac[i]) / reps
    lo, hi = _bands(oof, y)
    metrics = {"data_source": "web_photos_small", "trained_on": {c: {g: sum(1 for r in rows if r["crop"] == c and r["grade"] == g) for g in ("A", "C", "_review")} for c in CROPS},
               "thresholds": {"C_if_pA_le": round(lo, 3), "A_if_pA_ge": round(hi, 3)}, "per_crop": {}}
    for c in CROPS:
        ix = [i for i, r in enumerate(ac) if r["crop"] == c]
        conf = {"A": {"A": 0, "B": 0, "C": 0}, "C": {"A": 0, "B": 0, "C": 0}}
        for i in ix:
            conf[ac[i]["grade"]][_grade(oof[i], lo, hi)] += 1
        # shortcut check: can the image BORDER alone separate A from C?
        Xb = np.vstack([ac[i]["B"] for i in ix]); yb = y[ix]; pb = np.zeros(len(ix))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Xb, yb):
            pb[te] = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, class_weight="balanced", max_iter=3000)).fit(Xb[tr], yb[tr]).predict_proba(Xb[te])[:, 1]
        metrics["per_crop"][c] = {"auc_A_vs_C": round(float(roc_auc_score(y[ix], oof[ix])), 3),
                                  "auc_border_only_shortcut_check": round(float(roc_auc_score(yb, pb)), 3), "confusion_true_vs_predicted": conf}
    # crop gate (is this photo the requested crop?)
    gr = [r for r in rows]
    Xg = np.vstack([r["V"] for r in gr]); yg = np.concatenate([[CROPS.index(r["crop"])] * len(r["V"]) for r in gr])
    gate_make = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=4000))
    ok = []
    ids = np.arange(len(gr)); yi = np.array([CROPS.index(r["crop"]) for r in gr])
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(ids, yi):
        g = gate_make().fit(np.vstack([gr[i]["V"] for i in tr]), np.concatenate([[yi[i]] * len(gr[i]["V"]) for i in tr]))
        ok += [int(np.argmax(g.predict_proba(gr[i]["V"][:3]).mean(0)) == yi[i]) for i in te]
    metrics["crop_gate_accuracy_cv"] = round(float(np.mean(ok)), 3)
    gate = gate_make().fit(Xg, yg)
    model = _fit_grader(ac)
    rev = [r for r in rows if r["grade"] == "_review"]
    if rev:
        cnt = {"A": 0, "B": 0, "C": 0}
        for r in rev:
            cnt[_grade(_score(model, r), lo, hi)] += 1
        metrics["tomato_non_red_review_set_predicted"] = cnt
    profiles, nov = {}, {}
    from sklearn.datasets import load_sample_images
    unrelated = [_img(Image.fromarray(a)) for a in load_sample_images().images] + [Image.new("RGB", (200, 200), c) for c in ((245, 245, 245), (230, 200, 40), (40, 40, 40))]
    Vun = np.vstack([views_for(im)[:3] for im in unrelated])
    for c in CROPS:
        own = [r for r in rows if r["crop"] == c and r["grade"] in ("A", "C")]
        oth = [r for r in rows if r["crop"] != c]
        oof_d = []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(own)), [r["grade"] for r in own]):
            pf = Profile().fit(np.vstack([own[i]["V"] for i in tr]))
            oof_d += list(pf.dist(np.vstack([own[i]["V"][:3] for i in te])))
        thr = float(np.percentile(oof_d, 95))                         # ~95% of unseen own-crop photos pass
        pf = Profile().fit(np.vstack([r["V"] for r in own]))
        d_oth = pf.dist(np.vstack([r["V"][:3] for r in oth])); d_un = pf.dist(Vun)
        profiles[c] = (pf, thr)
        nov[c] = {"own_crop_photos_accepted_cv": 0.95, "other_crop_photos_rejected": round(float((d_oth > thr).mean()), 3),
                  "unrelated_photos_rejected": round(float((d_un > thr).mean()), 3)}
    metrics["novelty_check"] = nov
    metrics["versions"] = {"scikit-learn": sklearn.__version__, "numpy": np.__version__}
    metrics["warnings"] = ["Small web-photo dataset; accuracy on real phone photos is unmeasured.",
                           "Photo background differs between A and C (shortcut risk): see auc_border_only_shortcut_check.",
                           "B = intermediate band (neither clearly A nor clearly C); no real B photos were available."]
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump({"model": model, "gate": gate, "lo": lo, "hi": hi, "crops": CROPS, "profiles": profiles}, os.path.join(models_dir, MODEL_FILE), compress=3)
    json.dump(metrics, open(os.path.join(models_dir, METRICS_FILE), "w"), indent=2)
    return metrics


class CropGrader:
    def __init__(self, models_dir="models"):
        path, mp = os.path.join(models_dir, MODEL_FILE), os.path.join(models_dir, METRICS_FILE)
        if not (os.path.exists(path) and os.path.exists(mp)):
            raise FileNotFoundError("crop grader not trained")
        self.metrics = json.load(open(mp))
        v = self.metrics.get("versions", {}).get("scikit-learn")
        if v and v != sklearn.__version__:
            raise RuntimeError(f"crop grader trained on scikit-learn {v}, running {sklearn.__version__}")
        d = joblib.load(path)
        self.model, self.gate, self.lo, self.hi = d["model"], d["gate"], d["lo"], d["hi"]
        self.profiles = d.get("profiles", {})

    def supports(self, crop):
        return crop in CROPS

    def _unknown(self, crop, V):
        pf = self.profiles.get(crop)
        return bool(pf and float(np.median(pf[0].dist(V))) > pf[1])      # does not look like this crop at all

    def grade(self, img, crop):
        """status: ok | crop_mismatch (photo is another known crop -> graded as that crop) | unknown_object (-> C)."""
        im = _img(img)
        V = views_for(im)[:3]
        blank = float(np.array(im.convert("L"), float).std()) / 255 < 0.04        # plain/empty photo, nothing to grade
        gp = self.gate.predict_proba(V).mean(0)
        gi = int(np.argmax(gp))
        detected, status, used = CROPS[gi], "ok", crop
        if detected != crop and float(gp[gi]) >= 0.70:
            status, used = "crop_mismatch", detected
        if blank or self._unknown(used, V):
            return {"grade": "C", "confidence": 0.0, "probabilities": {"A": 0.0, "B": 0.0, "C": 1.0}, "crop": crop,
                    "status": "unknown_object", "detected_crop": None}
        pA = float(self.model.predict_proba(np.hstack([V, _onehot(used, 3)]))[:, 1].mean())
        g = _grade(pA, self.lo, self.hi)
        raw = {"A": pA, "B": max(0.0, 1 - abs(2 * pA - 1)), "C": 1 - pA}
        tot = sum(raw.values()) or 1.0
        probs = {k: round(v / tot, 3) for k, v in raw.items()}
        return {"grade": g, "confidence": probs[g], "probabilities": probs, "crop": used, "status": status,
                "detected_crop": detected if float(gp[gi]) >= 0.70 else None}
