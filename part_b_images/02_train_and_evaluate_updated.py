# %% [markdown]
# # Part B – Images | Notebook 2: feature comparison, tuning, K-Means, final test evaluation
# All model/feature choices are made using the validation set.
# The test set is evaluated only after the choices are finalized.

# %%
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.ensemble import VotingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    silhouette_score,
)
from sklearn.model_selection import cross_val_score, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline


# %%
SEED = 42

# Build paths from this script's location, so the script works whether it is
# launched from the project root or from the part_b_images folder.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(PROJECT_ROOT, "outputs")
MODELS = os.path.join(PROJECT_ROOT, "models")

os.makedirs(OUT, exist_ok=True)
os.makedirs(MODELS, exist_ok=True)

data_path = os.path.join(OUT, "data.npz")
info_path = os.path.join(OUT, "info.json")

if not os.path.exists(data_path) or not os.path.exists(info_path):
    raise FileNotFoundError(
        "Could not find outputs/data.npz or outputs/info.json. "
        "Run 01_preprocess_and_split.py first from the Part B project."
    )

d = np.load(data_path)
with open(info_path, "r", encoding="utf-8") as f:
    info = json.load(f)

names = info["names"]
y = d["y"]
tr, va, te = d["tr"], d["va"], d["te"]
varieties = d["varieties"]

print("train/val/test:", len(tr), len(va), len(te))


# %% [markdown]
# ## 1. Compare feature representations fairly
# Every feature set uses the same preprocessing approach and the same
# Logistic Regression settings (class_weight='balanced').
# Scaling and PCA are fitted on the training data only.
# The best C for each feature set is selected using validation accuracy.

# %%
C_VALUES = [0.001, 0.01, 0.1, 1, 10, 100]

feature_sets = [
    ("Raw pixels + PCA", "X_raw", True),
    ("Color histogram", "X_col", False),
    ("HOG + PCA", "X_hog", True),
    ("HOG + Color + PCA", "X_final", True),
]

feature_results = {}
prepared_features = {}

for feature_name, data_key, use_pca in feature_sets:
    X = d[data_key]

    scaler = StandardScaler()
    X_scaled = scaler.fit(X[tr]).transform(X)

    if use_pca:
        pca = PCA(n_components=0.95, random_state=SEED)
        X_ready = pca.fit(X_scaled[tr]).transform(X_scaled)
    else:
        pca = None
        X_ready = X_scaled

    prepared_features[feature_name] = {
        "X": X_ready,
        "scaler": scaler,
        "pca": pca,
        "data_key": data_key,
        "use_pca": use_pca,
    }

    scores_for_C = {}
    for C in C_VALUES:
        model = LogisticRegression(
            C=C,
            max_iter=5000,
            class_weight="balanced",
            random_state=SEED,
        )
        model.fit(X_ready[tr], y[tr])
        scores_for_C[C] = accuracy_score(y[va], model.predict(X_ready[va]))

    best_feature_C = max(
        scores_for_C,
        key=lambda c: (scores_for_C[c], -abs(np.log10(c))),
    )
    best_score = scores_for_C[best_feature_C]

    feature_results[feature_name] = {
        "data_key": data_key,
        "use_pca": use_pca,
        "dimension": int(X_ready.shape[1]),
        "best_C": float(best_feature_C),
        "best_validation_accuracy": float(best_score),
        "validation_accuracy_by_C": {
            str(c): float(score) for c, score in scores_for_C.items()
        },
    }

    print(
        f"{feature_name:24s} "
        f"best val acc={best_score:.3f} | "
        f"C={best_feature_C:g} | dim={X_ready.shape[1]}"
    )

# Select the feature representation using validation accuracy only.
selected_feature_name = max(
    feature_results,
    key=lambda name: (
        feature_results[name]["best_validation_accuracy"],
        -feature_results[name]["dimension"],
    ),
)
selected = prepared_features[selected_feature_name]
Z = selected["X"]
best_C = feature_results[selected_feature_name]["best_C"]

print("\nSelected features:", selected_feature_name)
print("Selected Logistic Regression C:", best_C)
print("Final feature dimension:", Z.shape[1])

with open(os.path.join(OUT, "feature_comparison.json"), "w", encoding="utf-8") as f:
    json.dump(
        {
            "selected_feature_set": selected_feature_name,
            "results": feature_results,
        },
        f,
        indent=2,
    )


# %% [markdown]
# ## 2. Tune KNN on the validation set

# %%
knn_res = {}

for k in [1, 3, 5, 7, 9, 11, 15]:
    for weights in ["uniform", "distance"]:
        for metric in ["euclidean", "manhattan"]:
            model = KNeighborsClassifier(
                n_neighbors=k,
                weights=weights,
                metric=metric,
            )
            model.fit(Z[tr], y[tr])
            score = accuracy_score(y[va], model.predict(Z[va]))
            knn_res[(k, weights, metric)] = score

best_knn = max(
    knn_res,
    key=lambda params: (knn_res[params], params[0]),
)
print(
    "Best KNN (k, weights, metric):",
    best_knn,
    "| validation accuracy=%.3f" % knn_res[best_knn],
)

# Plot feature comparison and KNN tuning.
fig, axs = plt.subplots(1, 2, figsize=(14, 4.5))

feature_names = list(feature_results.keys())
feature_scores = [
    feature_results[name]["best_validation_accuracy"] for name in feature_names
]
axs[0].bar(range(len(feature_names)), feature_scores)
axs[0].set_xticks(range(len(feature_names)))
axs[0].set_xticklabels(feature_names, rotation=25, ha="right")
axs[0].set_ylabel("Best validation accuracy")
axs[0].set_title("Feature comparison")

ks = [1, 3, 5, 7, 9, 11, 15]
for weights in ["uniform", "distance"]:
    for metric in ["euclidean", "manhattan"]:
        axs[1].plot(
            ks,
            [knn_res[(k, weights, metric)] for k in ks],
            marker="o",
            label=f"{weights}/{metric}",
        )
axs[1].set_xlabel("k")
axs[1].set_ylabel("Validation accuracy")
axs[1].set_title("KNN tuning")
axs[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "tuning.png"), dpi=120)
plt.close()


# %% [markdown]
# ## 3. K-Means (unsupervised)
# K-Means is fitted on training features without using labels.
# Training labels are used afterward only to assign a class name to each cluster.

# %%
km = KMeans(n_clusters=len(names), n_init=20, random_state=SEED)
km.fit(Z[tr])

mapping = {}
cluster_table = np.zeros((len(names), len(names)), dtype=int)

for cluster_id in range(len(names)):
    members = y[tr][km.labels_ == cluster_id]
    if len(members) == 0:
        # An empty cluster has no majority class; use the most frequent
        # training class as a fallback so prediction remains defined.
        mapping[cluster_id] = int(np.bincount(y[tr], minlength=len(names)).argmax())
    else:
        mapping[cluster_id] = int(
            np.bincount(members, minlength=len(names)).argmax()
        )

for cluster_id, true_label in zip(km.labels_, y[tr]):
    cluster_table[cluster_id, true_label] += 1

def km_predict(features):
    cluster_ids = km.predict(features)
    return np.array([mapping[int(cluster_id)] for cluster_id in cluster_ids])

km_train_acc = accuracy_score(y[tr], km_predict(Z[tr]))
km_val_acc = accuracy_score(y[va], km_predict(Z[va]))
sil_train = silhouette_score(Z[tr], km.labels_)

print(
    "K-Means train acc=%.3f | validation acc=%.3f | train silhouette=%.3f"
    % (km_train_acc, km_val_acc, sil_train)
)
print("Cluster -> class:", {c: names[label] for c, label in mapping.items()})


# %% [markdown]
# ## 4. Train final supervised models on the training set

# %%
lr = LogisticRegression(
    C=best_C,
    max_iter=5000,
    class_weight="balanced",
    random_state=SEED,
)
lr.fit(Z[tr], y[tr])

k, weights, metric = best_knn
knn = KNeighborsClassifier(
    n_neighbors=k,
    weights=weights,
    metric=metric,
)
knn.fit(Z[tr], y[tr])

vote = VotingClassifier(
    estimators=[("lr", lr), ("knn", knn)],
    voting="soft",
)
vote.fit(Z[tr], y[tr])

print(
    "Final validation accuracies | LR: %.3f | KNN: %.3f | Voting: %.3f"
    % (
        accuracy_score(y[va], lr.predict(Z[va])),
        accuracy_score(y[va], knn.predict(Z[va])),
        accuracy_score(y[va], vote.predict(Z[va])),
    )
)

# Save models inside the project's models folder.
joblib.dump(lr, os.path.join(MODELS, "img_logreg.joblib"))
joblib.dump(knn, os.path.join(MODELS, "img_knn.joblib"))
joblib.dump(
    {"kmeans": km, "mapping": mapping},
    os.path.join(MODELS, "img_kmeans.joblib"),
)
joblib.dump(vote, os.path.join(MODELS, "img_voting.joblib"))
with open(os.path.join(MODELS, "img_classes.json"), "w", encoding="utf-8") as f:
    json.dump(names, f)

# Save the selected preprocessing information so the GUI can reproduce it.
joblib.dump(
    {
        "feature_set": selected_feature_name,
        "data_key": selected["data_key"],
        "use_pca": selected["use_pca"],
        "scaler": selected["scaler"],
        "pca": selected["pca"],
    },
    os.path.join(MODELS, "img_preprocessing.joblib"),
)


# %% [markdown]
# ## 5. Final test evaluation
# The test set is evaluated only after feature/model choices are complete.

# %%
results = {}
predictors = {
    "Logistic Regression": lr.predict,
    "KNN": knn.predict,
    "K-Means (cluster -> label)": km_predict,
    "Voting (LR + KNN)": vote.predict,
}

predictions = {name: predict(Z[te]) for name, predict in predictors.items()}

fig, axs = plt.subplots(1, len(predictors), figsize=(18, 4.5))

for ax, (model_name, prediction) in zip(axs, predictions.items()):
    cm = confusion_matrix(y[te], prediction, labels=np.arange(len(names)))
    test_accuracy = accuracy_score(y[te], prediction)
    report = classification_report(
        y[te],
        prediction,
        labels=np.arange(len(names)),
        target_names=names,
        output_dict=True,
        zero_division=0,
    )

    results[model_name] = {
        "acc": float(test_accuracy),
        "cm": cm.tolist(),
        "report": report,
        "acc_train": float(accuracy_score(y[tr], predictors[model_name](Z[tr]))),
        "acc_val": float(accuracy_score(y[va], predictors[model_name](Z[va]))),
    }

    print(f"\n=== {model_name}: test accuracy = {test_accuracy:.3f}")
    print(
        classification_report(
            y[te],
            prediction,
            labels=np.arange(len(names)),
            target_names=names,
            digits=3,
            zero_division=0,
        )
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=names,
        yticklabels=names,
        ax=ax,
        cbar=False,
    )
    ax.set_title(f"{model_name}\nacc={test_accuracy:.3f}", fontsize=9)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.tick_params(axis="x", rotation=35)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "confusion_matrices.png"), dpi=120)
plt.close()


# %% [markdown]
# ## 6. Group cross-validation by variety
# Keeping each variety intact helps estimate performance on unseen varieties.
# This is an additional generalization check, not a replacement for the held-out test set.

# %%
group_cv = StratifiedGroupKFold(
    n_splits=2,
    shuffle=True,
    random_state=SEED,
)

cv_steps = [("scaler", StandardScaler())]
if selected["use_pca"]:
    cv_steps.append(("pca", PCA(n_components=0.95, random_state=SEED)))
cv_steps.append(
    (
        "logisticregression",
        LogisticRegression(
            C=best_C,
            max_iter=5000,
            class_weight="balanced",
            random_state=SEED,
        ),
    )
)

cv_model = make_pipeline(*[step[1] for step in cv_steps])
cv_scores = cross_val_score(
    cv_model,
    d[selected["data_key"]][tr],
    y[tr],
    groups=varieties[tr],
    cv=group_cv,
)

results["group_cv_lr"] = {
    "n_splits": 2,
    "split_unit": "variety",
    "scores": cv_scores.tolist(),
    "mean": float(cv_scores.mean()),
    "std": float(cv_scores.std()),
}
print(
    "LR 2-fold group CV by variety: %.3f +/- %.3f"
    % (cv_scores.mean(), cv_scores.std())
)

# K-Means diagnostics. Test silhouette is reported as a diagnostic only;
# it is not used to select or tune any model.
results["kmeans_extra"] = {
    "silhouette_train": float(sil_train),
    "silhouette_test": float(silhouette_score(Z[te], km.predict(Z[te]))),
    "cluster_table": cluster_table.tolist(),
    "mapping": {int(cluster_id): names[label] for cluster_id, label in mapping.items()},
    "train_acc": float(km_train_acc),
    "val_acc": float(km_val_acc),
}

results["feature_selection"] = {
    "selected_feature_set": selected_feature_name,
    "selected_data_key": selected["data_key"],
    "selected_use_pca": bool(selected["use_pca"]),
    "selected_dimension": int(Z.shape[1]),
    "comparison": feature_results,
}

results["tuning"] = {
    "best_C": float(best_C),
    "best_knn": list(best_knn),
    "knn_val_best": float(knn_res[best_knn]),
    "knn_val_all": {
        "|".join(map(str, params)): float(score)
        for params, score in knn_res.items()
    },
}

with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)


# %% [markdown]
# ## 7. K-Means visualization (2D PCA for visualization only)

# %%
visual_pca = PCA(n_components=2, random_state=SEED)
visual_train = visual_pca.fit_transform(Z[tr])

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].scatter(
    visual_train[:, 0],
    visual_train[:, 1],
    c=km.labels_,
    cmap="tab10",
    s=10,
)
ax[0].set_title("K-Means clusters (train)")

ax[1].scatter(
    visual_train[:, 0],
    visual_train[:, 1],
    c=y[tr],
    cmap="tab10",
    s=10,
)
ax[1].set_title("True labels (train)")

plt.tight_layout()
plt.savefig(os.path.join(OUT, "kmeans_2d.png"), dpi=120)
plt.close()

print("\nFinished successfully.")
print("Results saved to:", OUT)
print("Models saved to:", MODELS)
