# %% [markdown]
# # Part B – Images | Notebook 1: Data loading, preprocessing, feature extraction, split (by variety)
# Dataset: Fruits-360 original-size – https://github.com/fruits-360/fruits-360-original-size
# 5 fruit classes: Apple, Cucumber, Orange, Raspberry and Blackberry. Each class has multiple
# source varieties (for example, "Apple 5", "Apple 6" ...), which lets us test on varieties unseen in training.
#
# **Why we split by variety:** every variety was filmed and the images are frames of that video, so images of the same
# variety are almost identical. The dataset's own Training/Validation/Test folders contain the SAME varieties, so using
# them directly (or splitting images randomly) would put near-identical images in train and test (data leakage).
# So we pool everything and give each VARIETY entirely to ONE split (train, validation or test).

# %%
import sys, glob, os, json
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import joblib
sys.path.insert(0, os.getcwd())      # run from inside part_b_images/ so that features.py is found
import features as F

SEED = 42
# Self-contained submission layout: run this script from part_b_images/ and it reads
# ../data/fruits-360-original-size/{Training,Validation,Test}.  DATA_ROOT can still
# override the location when the dataset is stored elsewhere.
ROOT = os.environ.get("DATA_ROOT", "raw/data/fruits-360-original-size")
OUT = "outputs"; MODELS = "../models"
os.makedirs(OUT, exist_ok=True); os.makedirs(MODELS, exist_ok=True)

# These are deliberately exact folder names rather than a "first word" rule.  In particular,
# "Orange peeled 1" is excluded: peeled oranges are not representative of the ordinary Orange class.
CLASS_VARIETIES = {
    "Apple": ["Apple 10", "Apple 11", "Apple 12", "Apple 13", "Apple 14", "Apple 17", "Apple 18",
              "Apple 19", "Apple 20", "Apple 21", "Apple 22", "Apple 23", "Apple 5", "Apple 6",
              "Apple 7", "Apple 8", "Apple 9", "Apple Braeburn 1", "Apple Red Yellow 2"],
    "Cucumber": ["Cucumber 1", "Cucumber 10", "Cucumber 11", "Cucumber 3", "Cucumber 4", "Cucumber 5",
                 "Cucumber 6", "Cucumber 7", "Cucumber 8", "Cucumber 9"],
    "Orange": ["Orange 2", "Orange 3", "Orange 4", "Orange 5"],
    "Raspberry": ["Raspberry 2", "Raspberry 3", "Raspberry 4", "Raspberry 5", "Raspberry 6"],
    "Blackberry": ["Blackberry 1", "Blackberry 2", "Blackberry 3", "Blackberry 4", "Blackberry 5"],
}
FRUITS = list(CLASS_VARIETIES)
QUOTA = {"train": int(os.environ.get("TRAIN_Q", 300)),   # images per class in each split: 300 / 64 / 64
         "val": int(os.environ.get("VAL_Q", 64)),
         "test": int(os.environ.get("TEST_Q", 64))}
MIN_PER_VARIETY = int(os.environ.get("MIN_VARIETY", 40))   # ignore varieties with too few images
names = FRUITS

# %% [markdown]
# ## 1. Pool the raw data from the original Training + Validation + Test folders
# File names `r0_156.jpg`, `r1_156.jpg`, `r2_156.jpg`: r1/r2 are rotated copies of the r0 image -> we keep only `r0_*`.

# %%
pool = {f: {v: [] for v in vs} for f, vs in CLASS_VARIETIES.items()}  # fruit -> variety -> r0 paths
raw_counts = {f: 0 for f in FRUITS}     # all image files found for the fruit (before filtering)
for split_dir in ["Training", "Validation", "Test"]:
    base = os.path.join(ROOT, split_dir)
    if not os.path.isdir(base):
        continue
    for fruit, allowed_varieties in CLASS_VARIETIES.items():
        for variety in allowed_varieties:
            imgs = glob.glob(os.path.join(base, variety, "*.jpg"))
            raw_counts[fruit] += len(imgs)
            pool[fruit][variety].extend(sorted(p for p in imgs if os.path.basename(p).startswith("r0_")))
for f in FRUITS:
    sizes = {v: len(p) for v, p in pool[f].items()}
    print(f"{f}: {len(sizes)} varieties, {sum(sizes.values())} r0 images, files in download: {raw_counts[f]}")
missing = {f: [v for v, paths in pool[f].items() if not paths] for f in FRUITS}
assert not any(missing.values()), f"some selected varieties were not found: {missing}"

# %% [markdown]
# ## 2. Assign whole varieties to train / validation / test (~70 / 15 / 15), then balance the classes
# * every class gets at least 1 variety in validation and in test (so every class is in every split)
# * then the same number of images is sampled per class and split (300 / 64 / 64) -> classes are balanced

# %%
rng = np.random.RandomState(SEED)
files, labels, varieties, split_of = [], [], [], []
assignment = {}
for ci, fruit in enumerate(FRUITS):
    vs = sorted(v for v, p in pool[fruit].items() if len(p) >= MIN_PER_VARIETY)
    rng.shuffle(vs)
    n_te = max(1, round(0.15 * len(vs))); n_va = max(1, round(0.15 * len(vs)))
    groups = {"test": vs[:n_te], "val": vs[n_te:n_te + n_va], "train": vs[n_te + n_va:]}
    assert len(vs) >= 3, f"{fruit} needs at least 3 varieties"
    assignment[fruit] = groups
    for sp, vlist in groups.items():
        sizes = [len(pool[fruit][v]) for v in vlist]
        assert sum(sizes) >= QUOTA[sp], f"{fruit}/{sp}: only {sum(sizes)} images, lower the quota"
        take, left = [0] * len(vlist), QUOTA[sp]
        while left > 0:                                   # round-robin so that every variety contributes
            for i in range(len(vlist)):
                if left > 0 and take[i] < sizes[i]:
                    take[i] += 1; left -= 1
        for v, k in zip(vlist, take):
            pick = np.sort(rng.choice(len(pool[fruit][v]), k, replace=False))
            for j in pick:
                files.append(pool[fruit][v][j]); labels.append(ci); varieties.append(v); split_of.append(sp)
y = np.array(labels); varieties = np.array(varieties); split_of = np.array(split_of)
tr, va, te = (np.where(split_of == s)[0] for s in ["train", "val", "test"])
for fruit in FRUITS:
    print(fruit, {sp: vl for sp, vl in assignment[fruit].items()})
print("train/val/test:", len(tr), len(va), len(te), "| total", len(y))
for nm, ii in [("train", tr), ("val", va), ("test", te)]:
    print(nm, dict(zip(names, np.bincount(y[ii], minlength=len(names)))))
orig_sizes = [Image.open(f).size for f in files]
w, h = np.array(orig_sizes).T
print(f"original size: width {w.min()}-{w.max()} (mean {w.mean():.0f}), height {h.min()}-{h.max()} (mean {h.mean():.0f})")

# %%
fig, ax = plt.subplots(len(names), 6, figsize=(12, 2 * len(names)))
for ci, n in enumerate(names):
    for j, idx in enumerate(rng.choice(np.where(y == ci)[0], 6, replace=False)):
        ax[ci, j].imshow(Image.open(files[idx])); ax[ci, j].axis("off"); ax[ci, j].set_title(varieties[idx], fontsize=6)
    ax[ci, 0].text(-0.1, 0.5, n, transform=ax[ci, 0].transAxes, ha="right", va="center", fontsize=9)
plt.tight_layout(); plt.savefig(f"{OUT}/samples.png", dpi=110); plt.close()

plt.figure(figsize=(6, 3)); x = np.arange(len(names))
for k, (nm, ii) in enumerate([("train", tr), ("val", va), ("test", te)]):
    plt.bar(x + (k - 1) * 0.27, np.bincount(y[ii], minlength=len(names)), 0.27, label=nm)
plt.xticks(x, names, rotation=20); plt.ylabel("images"); plt.legend(); plt.title("Images per class and split")
plt.tight_layout(); plt.savefig(f"{OUT}/class_balance.png", dpi=110); plt.close()

# %% [markdown]
# ## 3. Resize + normalize + feature extraction
# Every image -> 64x64, pixels / 255, then HOG (shape) + HSV color histogram (color) = 1812 features.

# %%
imgs = np.stack([F.load_and_resize(f) for f in files])          # (N,64,64,3) in [0,1]
X_hog = np.stack([F.hog_features(a) for a in imgs])
X_col = np.stack([F.color_hist_features(a) for a in imgs])
X_raw = imgs.reshape(len(imgs), -1)                              # raw flattened pixels (12288)
X_final = np.hstack([X_hog, X_col])
print("raw pixels", X_raw.shape, "| HOG", X_hog.shape, "| color hist", X_col.shape, "| HOG+color", X_final.shape)

# %% [markdown]
# ## 4. Scaler + PCA – fitted on the TRAIN set only

# %%
scaler = StandardScaler().fit(X_final[tr])
pca = PCA(n_components=0.95, random_state=SEED).fit(scaler.transform(X_final[tr]))
print("PCA components kept:", pca.n_components_, "of", X_final.shape[1])
Z = pca.transform(scaler.transform(X_final))                     # same transform applied to val and test

plt.figure(figsize=(5, 3)); plt.plot(np.cumsum(pca.explained_variance_ratio_))
plt.axhline(.95, ls="--", c="r"); plt.xlabel("components"); plt.ylabel("cumulative variance")
plt.title("PCA (fit on train)"); plt.tight_layout(); plt.savefig(f"{OUT}/pca_variance.png", dpi=110); plt.close()

# %%
joblib.dump(scaler, f"{MODELS}/img_scaler.joblib")
joblib.dump(pca, f"{MODELS}/img_pca.joblib")
np.savez_compressed(f"{OUT}/data.npz", X_raw=X_raw, X_hog=X_hog, X_col=X_col, X_final=X_final, Z=Z,
                    y=y, tr=tr, va=va, te=te, files=np.array(files), varieties=varieties, split_of=split_of)
json.dump(dict(names=names, class_varieties=CLASS_VARIETIES, split_unit="variety", raw_counts=raw_counts, n_used=len(y), orig_w=[int(w.min()), int(w.max()), float(w.mean())],
               orig_h=[int(h.min()), int(h.max()), float(h.mean())], n_features=int(X_final.shape[1]),
               n_pca=int(pca.n_components_), split=[len(tr), len(va), len(te)], quota=QUOTA,
               n_varieties_total={f: len(pool[f]) for f in FRUITS}, assignment=assignment),
          open(f"{OUT}/info.json", "w"), indent=1)
