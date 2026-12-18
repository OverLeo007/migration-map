"""Offline encoder, integrity checks and training-only throughput pilot."""

from __future__ import annotations

import importlib.metadata
import os
import statistics
import time
from pathlib import Path

import numpy as np

from .bundle import digest


def versions():
    return {
        p: importlib.metadata.version(p)
        for p in (
            "numpy",
            "scipy",
            "scikit-learn",
            "sentence-transformers",
            "torch",
            "transformers",
            "safetensors",
            "joblib",
        )
    }


def model_files(directory: Path) -> dict[str, str]:
    if not directory.is_dir() or directory.is_symlink():
        raise ValueError("Provide the local safetensors model directory")
    result = {}
    for file in sorted(directory.rglob("*")):
        if file.is_symlink() or not file.resolve().is_relative_to(directory.resolve()):
            raise ValueError("Invalid model path")
        if file.is_file():
            if file.suffix not in {".json", ".safetensors", ".model", ".txt"}:
                raise ValueError("Unexpected file in offline model directory")
            result[file.relative_to(directory).as_posix()] = digest(file)
    if not {"model.safetensors", "modules.json", "tokenizer.json"}.issubset(result):
        raise ValueError("Incomplete checkpoint")
    return result


class MiniLM:
    def __init__(
        self, path: Path, cfg: dict, batch: int, checksums: dict, device: str = "cuda"
    ):
        if path.name != cfg["revision"] or model_files(path) != checksums:
            raise ValueError("Model revision or checksum changed")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        import torch
        from sentence_transformers import SentenceTransformer

        if cfg["precision"] != "float32" or not cfg["normalize_embeddings"]:
            raise ValueError("Expected normalized float32 embeddings")
        self.device = device
        self.batch = batch
        self.shrinks = 0
        self.model = SentenceTransformer(
            str(path.resolve()),
            local_files_only=True,
            trust_remote_code=False,
            device=device,
            model_kwargs={"use_safetensors": True},
        )
        self.model.max_seq_length = cfg["max_seq_length"]
        self.model.eval()
        self.torch = torch

    def encode(self, texts: list[str]) -> np.ndarray:
        while True:
            try:
                result = self.model.encode(
                    texts,
                    batch_size=self.batch,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    precision="float32",
                    device=self.device,
                )
                if result.shape != (len(texts), 384) or not np.isfinite(result).all():
                    raise ValueError("Invalid sentence vectors")
                return result
            except self.torch.cuda.OutOfMemoryError:
                if self.batch == 1:
                    raise
                self.batch = max(1, self.batch // 2)
                self.shrinks += 1
            self.torch.cuda.empty_cache()


def pilot(path: Path, cfg: dict, texts: list[str], checksums: dict, device="cuda"):
    engine = MiniLM(path, cfg, min(cfg["batch_candidates"]), checksums, device)
    cuda = engine.torch.cuda if device == "cuda" else None
    engine.encode(texts[: max(cfg["batch_candidates"])])
    if cuda:
        cuda.synchronize()
    stats = []
    for batch in cfg["batch_candidates"]:
        times = []
        engine.batch = batch
        if cuda:
            cuda.empty_cache()
            cuda.reset_peak_memory_stats()
        for _ in range(3):
            start = time.perf_counter()
            engine.encode(texts)
            if cuda:
                cuda.synchronize()
            times.append(time.perf_counter() - start)
        stats.append(
            {
                "requested": batch,
                "effective": engine.batch,
                "seconds": times,
                "rows_per_second": len(texts) / statistics.median(times),
                "vram_bytes": cuda.max_memory_allocated() if cuda else 0,
            }
        )
    chosen = max(stats, key=lambda s: (s["rows_per_second"], -s["vram_bytes"]))
    return {
        "rows": len(texts),
        "device": cuda.get_device_name() if cuda else "cpu",
        "settings": cfg,
        "versions": versions(),
        "files": checksums,
        "stats": stats,
        "chosen": chosen["effective"],
    }
