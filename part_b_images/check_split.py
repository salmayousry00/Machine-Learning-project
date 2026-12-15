"""Sanity checks for the split. Run from inside part_b_images/ after 01_preprocess_and_split:
(1) every class is in train/val/test, (2) no image is in two splits, (3) no VARIETY is in two splits,
(4) no exact duplicate images, (5) near-duplicate check: nearest train image of each test image."""
import hashlib, os, json, numpy as np
from sklearn.metrics import pairwise_distances

d = np.load("outputs/data.npz"); names = json.load(open("outputs/info.json"))["names"]
y, files, var = d["y"], d["files"], d["varieties"]; S = {"train": d["tr"], "val": d["va"], "test": d["te"]}
ok = True

print("== 1) Class counts per split")
print(f"{'class':12s}" + "".join(f"{k:>8s}" for k in S))
for c, n in enumerate(names):
    print(f"{n:12s}" + "".join(f"{(y[v] == c).sum():8d}" for v in S.values()))
if all(len(np.unique(y[v])) == len(names) for v in S.values()):
    print("OK: all", len(names), "classes appear in train, val and test")
else:
    ok = False; print("PROBLEM: a class is missing in a split")

print("\n== 2) Image overlap between splits")
for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    n = len(set(S[a]) & set(S[b])); ok &= n == 0
    print(f"{a} & {b} -> {n} shared images")

print("\n== 3) Varieties per split (a variety must live in ONE split only)")
where = {}
for k, v in S.items():
    for name in set(var[v]):
        where.setdefault(name, set()).add(k)
bad = {k: v for k, v in where.items() if len(v) > 1}
ok &= not bad
print("varieties used:", len(where), "| varieties in more than one split:", len(bad), bad if bad else "")
for k, v in S.items():
    print(f"  {k:5s}:", ", ".join(sorted(set(var[v]))))

print("\n== 4) Exact duplicate files (same bytes / MD5) and identical resized images")
h = {}
for i, f in enumerate(files):
    h.setdefault(hashlib.md5(open(str(f), "rb").read()).hexdigest(), []).append(i)
n_dup = sum(len(v) > 1 for v in h.values()); ok &= n_dup == 0
print("groups of identical files:", n_dup)
X = d["X_raw"]; hp = {}
for i in range(len(X)): hp.setdefault(X[i].tobytes(), []).append(i)
n_dup2 = sum(len(v) > 1 for v in hp.values()); ok &= n_dup2 == 0
print("groups of identical 64x64 images:", n_dup2)

print("\n== 5) Near-duplicates: distance from each test image to its nearest TRAIN image (raw pixels, 64x64)")
tr, te = S["train"], S["test"]
D = pairwise_distances(X[te], X[tr]); nn = D.min(axis=1)
Dtt = pairwise_distances(X[tr]); np.fill_diagonal(Dtt, np.inf); nn_tr = Dtt.min(axis=1)
print(f"test->train   nearest distance: min={nn.min():.2f} median={np.median(nn):.2f}")
print(f"train->train  nearest distance: min={nn_tr.min():.2f} median={np.median(nn_tr):.2f}")
print("   (if test->train is much LARGER than train->train, the split removed the near-duplicates)")
for j in np.argsort(nn)[:5]:
    t = tr[D[j].argmin()]
    print(f"  test {var[te[j]]}/{os.path.basename(str(files[te[j]]))} closest to train {var[t]}/{os.path.basename(str(files[t]))} dist={nn[j]:.2f}")
print("\nRESULT:", "all checks passed" if ok else "SOME CHECKS FAILED - see above")
