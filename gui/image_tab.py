"""Image tab for the team Streamlit app (Pair 2). Loads SAVED models only - nothing is trained here."""
import os, sys, json
import numpy as np, joblib, streamlit as st
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "part_b_images"))
import features as F                      # same preprocessing code used in training
M = os.path.join(ROOT, "models")


@st.cache_resource
def load_artifacts():
    return dict(scaler=joblib.load(f"{M}/img_scaler.joblib"), pca=joblib.load(f"{M}/img_pca.joblib"),
                lr=joblib.load(f"{M}/img_logreg.joblib"), knn=joblib.load(f"{M}/img_knn.joblib"),
                km=joblib.load(f"{M}/img_kmeans.joblib"), vote=joblib.load(f"{M}/img_voting.joblib"),
                names=json.load(open(f"{M}/img_classes.json")))


def predict_image(img, a):
    """PIL image -> dict model name -> (label, probabilities or None). Same steps as training."""
    arr = F.load_and_resize(img)                                  # resize 64x64 + /255
    z = a["pca"].transform(a["scaler"].transform(F.extract_features(arr)[None]))
    names, out = a["names"], {}
    for key, title in [("lr", "Logistic Regression"), ("knn", "KNN"), ("vote", "Voting (LR+KNN)")]:
        p = a[key].predict_proba(z)[0]
        out[title] = (names[int(p.argmax())], p)
    c = int(a["km"]["kmeans"].predict(z)[0])
    out["K-Means (cluster->label)"] = (names[a["km"]["mapping"][c]], None)
    return out


def render_image_tab():
    st.header("Fruit image classification")
    a = load_artifacts()
    st.caption("Classes: " + ", ".join(a["names"]) + ". Works best on a single fruit on a plain/white background (like Fruits-360).")
    up = st.file_uploader("Upload a fruit image", type=["jpg", "jpeg", "png"], key="img_upload")
    if up is None:
        return
    img = Image.open(up)
    c1, c2 = st.columns([1, 2])
    c1.image(img, caption="Uploaded image", width="stretch",
             alt="Fruit photo selected for classification")
    res = predict_image(img, a)
    with c2:
        for title, (label, p) in res.items():
            st.markdown(f"**{title}** → `{label}`" + (f"  (confidence {p.max():.1%})" if p is not None else ""))
        st.markdown("**Class probabilities (Logistic Regression)**")
        st.bar_chart(dict(zip(a["names"], res["Logistic Regression"][1])),
                     alt="Logistic Regression confidence for each fruit class")
