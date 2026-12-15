"""Shared preprocessing + feature extraction for Part B (images).
Used by the training notebooks AND by the Streamlit GUI so both apply EXACTLY the same steps."""
import numpy as np
from PIL import Image
from skimage.feature import hog
from skimage.color import rgb2gray, rgb2hsv

IMG_SIZE = (64, 64)          # all images are resized to 64x64 (width, height)
HSV_BINS = 16                # bins per HSV channel in the color histogram


def load_and_resize(img):
    """PIL image (or path) -> RGB float32 array 64x64x3 with values in [0, 1]."""
    if not isinstance(img, Image.Image):
        img = Image.open(img)
    img = img.convert("RGB").resize(IMG_SIZE, Image.BILINEAR)   # fixed size
    return np.asarray(img, dtype=np.float32) / 255.0            # normalize /255


def hog_features(arr):
    """HOG on the grayscale image -> shape/edge information."""
    return hog(rgb2gray(arr), orientations=9, pixels_per_cell=(8, 8),
               cells_per_block=(2, 2), block_norm="L2-Hys")


def color_hist_features(arr):
    """HSV histogram (16 bins x 3 channels, each normalised to sum 1) -> color information."""
    hsv = rgb2hsv(arr)
    feats = [np.histogram(hsv[..., c], bins=HSV_BINS, range=(0, 1))[0] for c in range(3)]
    feats = np.concatenate(feats).astype(np.float32)
    return feats / feats.reshape(3, -1).sum(axis=1).repeat(HSV_BINS).clip(1e-9)


def extract_features(arr):
    """Final feature vector = HOG (1764) + HSV color histogram (48) = 1812 numbers."""
    return np.concatenate([hog_features(arr), color_hist_features(arr)]).astype(np.float32)
