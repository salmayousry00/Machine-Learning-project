# %% [markdown]
# # Part B – Images | Notebook 2: feature comparison, tuning, K-Means, final test evaluation
# Rule: all choices are made on the VALIDATION set. The TEST set is used once, at the very end.

# %%
import os, json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns, joblib
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.ensemble import VotingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, confusion_matrix, classification_report, silhouette_score)
from sklearn.model_selection import cross_val_score, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

SEED = 42; OUT = "outputs"; MODELS = "../models"
d = np.load(f"{OUT}/data.npz"); info = json.load(open(f"{OUT}/info.json"))
names = info["names"]; y = d["y"]; tr, va, te = d["tr"], d["va"], d["te"]
varieties = d["varieties"]
Z = d["Z"]                                   # HOG+color -> StandardScaler -> PCA(95%), fit on train only
print("train/val/test", len(tr), len(va), len(te), "| final dimension", Z.shape[1])

# %% [markdown]
# ## 1. Why these features? Compare alternatives on the validation set
# Same classifier (Logistic Regression, default C) for every feature set; scaler + PCA fitted on train only.

# %%
def val_acc(X, use_pca=True):
    sc = StandardScaler().fit(X[tr]); A = sc.transform(X)
    if use_pca:
        A = PCA(n_components=0.95, random_state=SEED).fit(A[tr]).transform(A)
    m = LogisticRegression(max_iter=3000, random_state=SEED).fit(A[tr], y[tr])
    return accuracy_score(y[va], m.predict(A[va])), A.shape[1]

comp = {}
for nm, X, p in [("Raw pixels (64x64x3) + PCA", d["X_raw"], True), ("Color histogram only", d["X_col"], False),
                 ("HOG only", d["X_hog"], True), ("HOG + Color histogram + PCA (chosen)", d["X_final"], True)]:
    acc, dim = val_acc(X, p); comp[nm] = (acc, dim); print(f"{nm:42s} val acc={acc:.3f}  dim={dim}")
json.dump({k: [float(v[0]), int(v[1])] for k, v in comp.items()}, open(f"{OUT}/feature_comparison.json", "w"), indent=1)

# %% [markdown]
# ## 2. Tune Logistic Regression (C) and KNN (k, weights, metric) on the validation set

# %%
lr_res = {}
for C in [0.001, 0.01, 0.1, 1, 10, 100]:
    m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced", random_state=SEED).fit(Z[tr], y[tr])
    lr_res[C] = accuracy_score(y[va], m.predict(Z[va])); print("LR C=%g val acc=%.3f" % (C, lr_res[C]))
best_C = max(lr_res, key=lambda c: (lr_res[c], -abs(np.log10(c))))   # ties -> the C closest to 1
print("best C:", best_C)

knn_res = {}
for k in [1, 3, 5, 7, 9, 11, 15]:
    for wt in ["uniform", "distance"]:
        for met in ["euclidean", "manhattan"]:
            m = KNeighborsClassifier(n_neighbors=k, weights=wt, metric=met).fit(Z[tr], y[tr])
            knn_res[(k, wt, met)] = accuracy_score(y[va], m.predict(Z[va]))
best_knn = max(knn_res, key=lambda t: (knn_res[t], t[0]))             # ties -> larger k (smoother)
print("best KNN (k, weights, metric):", best_knn, "val acc=%.3f" % knn_res[best_knn])

ks = [1, 3, 5, 7, 9, 11, 15]
plt.figure(figsize=(9, 3.2))
plt.subplot(1, 2, 1); plt.semilogx(list(lr_res), list(lr_res.values()), "o-"); plt.xlabel("C"); plt.ylabel("val accuracy"); plt.title("Logistic Regression")
plt.subplot(1, 2, 2)
for wt in ["uniform", "distance"]:
    for met in ["euclidean", "manhattan"]:
        plt.plot(ks, [knn_res[(k, wt, met)] for k in ks], "o-", label=f"{wt}/{met}")
plt.xlabel("k"); plt.title("KNN"); plt.legend(fontsize=7); plt.tight_layout()
plt.savefig(f"{OUT}/tuning.png", dpi=110); plt.close()

# %% [markdown]
# ## 3. K-Means (unsupervised): fit on train features WITHOUT labels, then map clusters -> majority label

# %%
km = KMeans(n_clusters=5, n_init=20, random_state=SEED).fit(Z[tr])      # labels are NOT used here
mapping = {}
for c in range(5):
    members = y[tr][km.labels_ == c]
    mapping[c] = int(np.bincount(members, minlength=5).argmax())        # labels used only to NAME the clusters
print("cluster -> label:", {c: names[l] for c, l in mapping.items()})
def km_predict(Zs): return np.array([mapping[c] for c in km.predict(Zs)])
sil_train = silhouette_score(Z[tr], km.labels_)
tab = np.zeros((5, 5), int)
for c, t in zip(km.labels_, y[tr]): tab[c, t] += 1
km_val_acc = accuracy_score(y[va], km_predict(Z[va]))
print("K-Means train acc=%.3f val acc=%.3f silhouette(train)=%.3f" % (accuracy_score(y[tr], km_predict(Z[tr])), km_val_acc, sil_train))

# %% [markdown]
# ## 4. Final models (train set only) + voting ensemble (bonus)

# %%
lr = LogisticRegression(C=best_C, max_iter=3000, class_weight="balanced", random_state=SEED).fit(Z[tr], y[tr])
k, wt, met = best_knn
knn = KNeighborsClassifier(n_neighbors=k, weights=wt, metric=met).fit(Z[tr], y[tr])
vote = VotingClassifier([("lr", lr), ("knn", knn)], voting="soft").fit(Z[tr], y[tr])
print("ensemble val acc=%.3f" % accuracy_score(y[va], vote.predict(Z[va])))
joblib.dump(lr, f"{MODELS}/img_logreg.joblib"); joblib.dump(knn, f"{MODELS}/img_knn.joblib")
joblib.dump(dict(kmeans=km, mapping=mapping), f"{MODELS}/img_kmeans.joblib"); joblib.dump(vote, f"{MODELS}/img_voting.joblib")
json.dump(names, open(f"{MODELS}/img_classes.json", "w"))

# %% [markdown]
# ## 5. TEST SET – evaluated once, at the very end

# %%
results = {}
predictors = {"Logistic Regression": lr.predict, "KNN": knn.predict,
              "K-Means (cluster->label)": km_predict, "Voting (LR+KNN)": vote.predict}
preds = {nm: fn(Z[te]) for nm, fn in predictors.items()}
fig, axs = plt.subplots(1, 4, figsize=(18, 4))
for ax, (nm, p) in zip(axs, preds.items()):
    cm = confusion_matrix(y[te], p); acc = accuracy_score(y[te], p)
    rep = classification_report(y[te], p, target_names=names, output_dict=True, zero_division=0)
    # train / validation accuracy next to the test accuracy -> overfitting check
    results[nm] = dict(acc=acc, cm=cm.tolist(), report=rep, acc_train=accuracy_score(y[tr], predictors[nm](Z[tr])),
                       acc_val=accuracy_score(y[va], predictors[nm](Z[va])))
    print(f"\n=== {nm}: test accuracy = {acc:.3f}"); print(classification_report(y[te], p, target_names=names, digits=3, zero_division=0))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=names, yticklabels=names, ax=ax, cbar=False)
    ax.set_title(f"{nm}\nacc={acc:.3f}", fontsize=10); ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.tick_params(axis="x", rotation=30)
plt.tight_layout(); plt.savefig(f"{OUT}/confusion_matrices.png", dpi=110); plt.close()
# A random image-level CV would be optimistic because frames from the same variety would appear
# in both folds.  Keep each variety intact here too. Orange has two train varieties, so 2 folds
# is the greatest valid number for every class.
group_cv = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=SEED)
cv_model = make_pipeline(StandardScaler(), PCA(n_components=0.95, random_state=SEED),
                         LogisticRegression(C=best_C, max_iter=3000, class_weight="balanced", random_state=SEED))
cv = cross_val_score(cv_model, d["X_final"][tr], y[tr], groups=varieties[tr], cv=group_cv)
results["group_cv_lr"] = dict(n_splits=2, split_unit="variety", scores=cv.tolist(), mean=float(cv.mean()), std=float(cv.std()))
print("LR 2-fold group CV by variety: %.3f +- %.3f" % (cv.mean(), cv.std()))
results["kmeans_extra"] = dict(silhouette_train=float(sil_train), silhouette_test=float(silhouette_score(Z[te], km.predict(Z[te]))),
                               cluster_table=tab.tolist(), mapping={int(c): names[l] for c, l in mapping.items()}, val_acc=float(km_val_acc))
results["tuning"] = dict(best_C=best_C, lr_val={str(c): v for c, v in lr_res.items()}, best_knn=list(best_knn),
                         knn_val_best=float(knn_res[best_knn]), knn_val_all={"|".join(map(str, kk)): v for kk, v in knn_res.items()})
json.dump(results, open(f"{OUT}/results.json", "w"), indent=1)

# %%
# K-Means clusters in 2D (PCA of the already-reduced features, for visualization only)
from sklearn.decomposition import PCA as P2
v = P2(2, random_state=SEED).fit(Z[tr]).transform(Z[tr])
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].scatter(v[:, 0], v[:, 1], c=km.labels_, cmap="tab10", s=10); ax[0].set_title("K-Means clusters (train)")
ax[1].scatter(v[:, 0], v[:, 1], c=y[tr], cmap="tab10", s=10); ax[1].set_title("True labels (train)")
plt.tight_layout(); plt.savefig(f"{OUT}/kmeans_2d.png", dpi=110); plt.close()
