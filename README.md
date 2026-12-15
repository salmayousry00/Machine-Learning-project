# Part B - Image classification handoff

This is the self-contained submission version for the Image Classification part of the team project. It contains the final source code, ready-to-use trained models, the Streamlit Image tab, and only the selected original-size data used by this project. It does not contain the other Fruits-360 branches, notebooks, generated figures, report, archive, or virtual environment.

## Current model

Classes: Apple, Cucumber, Orange, Raspberry, Blackberry.

The split is by source variety, not by individual image. Each variety is present in only one of train, validation, or test. Exact-image and variety-overlap checks passed.

Final test accuracy:

- Logistic Regression: 68.8%
- KNN: 73.1%
- K-Means: 43.8%
- Soft-voting ensemble: 76.2%

## Run the GUI

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run gui/app.py
```

Open the **Image** tab. Upload one Apple, Cucumber, Orange, Raspberry, or Blackberry photo. It works best for one fruit against a plain background, similar to Fruits-360 images.

## Reproduce the training (optional)

The GUI works immediately from the saved models. The selected dataset is already included at:

```text
data\fruits-360-original-size\Training
data\fruits-360-original-size\Validation
data\fruits-360-original-size\Test
```

It contains only the 43 varieties used by this project and only `r0` images. No Kaggle download is needed.

They only need an external dataset if they intentionally want to use more fruit classes or retrain with different data. The original source is [Kaggle - Fruits-360](https://www.kaggle.com/datasets/moltean/fruits), but its full archive is not required for this submission.

From `part_b_images`:

```powershell
python 01_preprocess_and_split.py
python 02_train_and_evaluate.py
python check_split.py
```

The training scripts use the included `../data/fruits-360-original-size` path by default. They keep every variety entirely in one split, regenerate `outputs/`, and replace the saved models in `models/`.

## Files

- `gui/`: Streamlit team app and the Image tab.
- `part_b_images/features.py`: shared image preprocessing and feature extraction.
- `part_b_images/01_preprocess_and_split.py`: dataset loading, variety-aware split, scaling, and PCA.
- `part_b_images/02_train_and_evaluate.py`: validation tuning, models, and final test evaluation.
- `part_b_images/check_split.py`: leakage and duplicate checks.
- `models/`: trained artifacts required by the GUI.
