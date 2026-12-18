"""Frozen feature transforms, k-means centroids and explicit abstention."""

from __future__ import annotations

import io
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics.pairwise import euclidean_distances

from .annotation import lexical
from .bundle import digest
from .encoder import MiniLM, versions
from .storage import atomic, load_json, save_json
from .vectors import cached_vectors, fingerprint


def features(
    method: str, config: dict, cleaning: str, path: Path, train: list[str], pilot: dict
):
    cfg = config["method"][method]
    descriptor = {
        "method": method,
        "settings": cfg,
        "cleaning": cleaning,
        "versions": versions(),
        "feature_version": 1,
    }
    if method == "tfidf":
        vectorizer = lexical(config).fit(train)
        buf = io.BytesIO()
        joblib.dump(vectorizer, buf, compress=3)
        atomic(path / "tfidf.joblib", buf.getvalue())
        descriptor.update(
            width=len(vectorizer.vocabulary_), sha256=digest(path / "tfidf.joblib")
        )
    elif method == "minilm":
        if pilot["settings"] != cfg or descriptor["versions"] != pilot["versions"]:
            raise ValueError("Re-run pilot on the selected encoder")
        descriptor.update(width=384, files=pilot["files"], batch=pilot["chosen"])
    else:
        raise ValueError("Unsupported method")
    save_json(path / "features.json", descriptor)
    return descriptor


class Transform:
    """Load only local trusted files. A complete cache hit never loads the model."""

    def __init__(
        self, root: Path, models: Path, folder: Path, descriptor: dict, device="cuda"
    ):
        if descriptor["versions"] != versions():
            raise ValueError("Use the recorded package versions or create a new model")
        self.root = root
        self.models = models
        self.folder = folder
        self.spec = descriptor
        self.device = device
        self._encoder = None

    def encode(self, strings):
        method = self.spec["method"]
        if self._encoder is None:
            if method == "tfidf":
                file = self.folder / "tfidf.joblib"
                if digest(file) != self.spec["sha256"]:
                    raise ValueError("Fitted vocabulary changed")
                self._encoder = joblib.load(file)
            elif method == "minilm":
                cfg = self.spec["settings"]
                self._encoder = MiniLM(
                    self.models / cfg["revision"],
                    cfg,
                    self.spec["batch"],
                    self.spec["files"],
                    self.device,
                )
            else:
                raise ValueError("Unknown feature method")
        if method == "tfidf":
            return self._encoder.transform(strings)
        return self._encoder.encode(strings)

    def vectors(self, texts, callback=None):
        return cached_vectors(
            self.root,
            self.spec,
            texts,
            self.encode,
            self.spec["settings"].get("vector_chunk", 4096),
            after_commit=callback,
        )


def nonempty(matrix):
    if sparse.issparse(matrix):
        return np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel() > 0
    return np.any(matrix != 0, axis=1)


def fit_centers(matrix, k: int, seed: int, cfg: dict):
    if cfg["distance"] != "euclidean":
        raise ValueError("KMeans uses Euclidean distance")
    accepted = nonempty(matrix)
    estimator = KMeans(
        n_clusters=k,
        random_state=seed,
        n_init=cfg["n_init"],
        max_iter=cfg["max_iter"],
        algorithm="lloyd",
    ).fit(matrix[accepted])
    return estimator.cluster_centers_, {
        "iterations": int(estimator.n_iter_),
        "fit_rows": int(accepted.sum()),
        "class": "sklearn.cluster.KMeans",
        "inertia": float(estimator.inertia_),
    }


def nearest(matrix, centers):
    if matrix.shape[1] != centers.shape[1] or not np.isfinite(centers).all():
        raise ValueError("Invalid centroids")
    distances = euclidean_distances(matrix, centers)
    labels = distances.argmin(axis=1)
    closest = distances[np.arange(len(labels)), labels]
    if not np.isfinite(closest).all():
        raise ValueError("Non-finite distance")
    return labels, closest, nonempty(matrix)


def calibrate(measured, quantile):
    _, distance, valid = measured
    return float(np.quantile(distance[valid & (distance > 0)], quantile))


def assign(measured, limit):
    labels, distance, valid = measured
    if not np.isfinite(limit) or limit < 0:
        raise ValueError("Invalid distance threshold")
    return np.where(valid & (distance <= limit), labels, -1)


def statistics(primary, replica):
    assigned = primary >= 0
    joint = assigned & (replica >= 0)
    coverage = float(assigned.mean())
    ari = (
        float(adjusted_rand_score(primary[joint], replica[joint]))
        if int(joint.sum()) >= 2
        else 0.0
    )
    return {
        "rows": len(primary),
        "assigned": int(assigned.sum()),
        "joint": int(joint.sum()),
        "coverage": coverage,
        "rejected": int((~assigned).sum()),
        "refusal": 1.0 - coverage,
        "ari": ari,
        "score": ari * coverage,
        "sizes": np.bincount(primary[assigned]).tolist(),
    }


def save_model(folder: Path, spec: dict, centers, limit: float, seed: int, sample: str):
    k = len(centers)
    buf = io.BytesIO()
    np.save(buf, centers, allow_pickle=False)
    stem = f"model-{k}-{seed}"
    array = folder / f"{stem}.npy"
    atomic(array, buf.getvalue())
    metadata = {
        "features": spec,
        "metric": "euclidean",
        "limit": limit,
        "centers": array.name,
        "centers_sha256": digest(array),
        "k": k,
        "seed": seed,
        "fit_sample": sample,
        "cluster_ids": [f"t{i:02}" for i in range(k)],
    }
    version = fingerprint(metadata)
    save_json(folder / f"{stem}.json", {**metadata, "model_id": version})
    return {"file": f"{stem}.json", "id": version}


def load_model(folder: Path, record: dict):
    data = load_json(folder / record["file"])
    version = data.pop("model_id")
    if (
        version != record["id"]
        or fingerprint(data) != version
        or data["metric"] != "euclidean"
    ):
        raise ValueError("Model version mismatch")
    file = folder / data["centers"]
    if digest(file) != data["centers_sha256"]:
        raise ValueError("Damaged centroids")
    array = np.load(file, allow_pickle=False)
    if array.shape != (data["k"], data["features"]["width"]):
        raise ValueError("Wrong centroid shape")
    return {**data, "model_id": version}, array
