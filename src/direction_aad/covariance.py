"""Filter-bank covariance baseline for independent two-second EEG windows."""

import numpy as np
from scipy.signal import butter, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.Encoder_NODE.config import CHANNELS, EEG_FS
from src.direction_aad.data import LEFT, RIGHT
from src.direction_aad.train import BANDS, metrics


# The right projection mirrors the same electrode groups on the left.
REGIONS = (("FP", "AF"), ("F",), ("FT", "T", "TP"), ("FC",),
           ("C",), ("CP",), ("P",), ("PO", "CB", "O"))
SHRINKAGE = 0.1


def region_projection():
    prefixes = [CHANNELS[i].rstrip("123456789") for i in LEFT]
    projection = np.zeros((2 * len(REGIONS), len(CHANNELS)), dtype=np.float32)
    for i, region in enumerate(REGIONS):
        members = np.array([prefix in region for prefix in prefixes])
        for row, channels in ((i, LEFT), (i + len(REGIONS), RIGHT)):
            projection[row, np.asarray(channels)[members]] = 1 / members.sum()
    return projection


def window_covariances(eeg, projection):
    """Return one shrinkage covariance per band. Each filter sees only its own window."""
    n_regions = len(projection)
    bank = [butter(4, bounds, btype="bandpass", fs=EEG_FS, output="sos").astype(np.float32) for bounds in BANDS]
    identity = np.eye(n_regions, dtype=np.float32)
    result = np.empty((len(eeg), len(bank), n_regions, n_regions), np.float32)
    for start in range(0, len(eeg), 256):
        chunk = slice(start, start + 256)
        regions = projection @ eeg[chunk].astype(np.float32)
        for band, sos in enumerate(bank):
            filtered = sosfiltfilt(sos, regions, axis=-1)
            filtered -= filtered.mean(axis=-1, keepdims=True)
            covariance = (filtered @ filtered.swapaxes(-1, -2)) / (filtered.shape[-1] - 1)
            power = covariance.trace(axis1=-2, axis2=-1) / n_regions
            result[chunk, band] = ((1 - SHRINKAGE) * covariance
                                   + (SHRINKAGE * power + 1e-8)[:, None, None] * identity)
    return result


def symmetric_matrix_function(matrices, operation):
    eigenvalues, eigenvectors = np.linalg.eigh(matrices)
    return (eigenvectors * operation(np.maximum(eigenvalues, 1e-8))[..., None, :]) @ eigenvectors.swapaxes(-1, -2)


def tangent_features(covariances, reference):
    n_regions = covariances.shape[-1]
    i, j = np.triu_indices(n_regions)
    weights = np.where(i == j, 1, np.sqrt(2)).astype(np.float32)
    whitened = reference @ covariances @ reference
    tangent = symmetric_matrix_function(whitened, np.log)
    return (tangent[..., i, j] * weights).reshape(len(tangent), -1)


def fit(eeg, windows):
    projection = region_projection()
    covariances = {split: window_covariances(eeg[split], projection) for split in ("train", "val")}
    n_regions = len(projection)
    mirror = np.roll(np.arange(n_regions), n_regions // 2)
    mirrored = covariances["train"][:, :, mirror, :][:, :, :, mirror]
    training_cov = np.concatenate((covariances["train"], mirrored))
    reference = symmetric_matrix_function(training_cov.mean(axis=0, dtype=np.float64),
                                          lambda values: values ** -0.5).astype(np.float32)
    train = tangent_features(training_cov, reference)
    validation = tangent_features(covariances["val"], reference)
    labels = np.concatenate((windows["train"].labels, 1 - windows["train"].labels))
    best, model, history = -1, None, []
    for strength in (0.01, 0.1, 1.0):
        candidate = make_pipeline(StandardScaler(), LogisticRegression(C=strength, class_weight="balanced",
                                                                        max_iter=250))
        candidate.fit(train, labels)
        val = metrics(candidate.predict(validation), windows["val"].labels)
        history.append(dict(C=strength, val=val))
        if val["balanced_accuracy"] > best:
            best, model = val["balanced_accuracy"], candidate
    return (projection, reference, model), history


def predict(model, eeg):
    projection, reference, classifier = model
    features = tangent_features(window_covariances(eeg, projection), reference)
    return classifier.predict(features)
