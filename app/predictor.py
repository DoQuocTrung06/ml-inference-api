import json
import time
from pathlib import Path

import joblib
import numpy as np
import torch

from app.model_def import MLP
from app.schemas import DryBeanFeatures, PredictionResponse

DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"


class DryBeanPredictor:
    def __init__(self, artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.metadata: dict = {}
        self.model_version: str = ""
        self.class_names: list[str] = []
        self.feature_names: list[str] = []
        self.scaler = None
        self.model: MLP | None = None
        self.device = torch.device("cpu")

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.scaler is not None

    def load(self) -> None:
        metadata_path = self.artifacts_dir / "metadata.json"
        scaler_path = self.artifacts_dir / "scaler.joblib"
        weights_path = self.artifacts_dir / "model.pt"

        with metadata_path.open("r", encoding="utf-8") as fh:
            self.metadata = json.load(fh)

        arch = self.metadata["architecture"]
        self.model_version = self.metadata["model_version"]
        self.class_names = list(self.metadata["class_names"])
        self.feature_names = list(self.metadata["feature_names"])

        self.scaler = joblib.load(scaler_path)

        model = MLP(
            in_dim=int(arch["in_dim"]),
            hidden_dims=[int(h) for h in arch["hidden_dims"]],
            out_dim=int(arch["out_dim"]),
            dropout_rate=float(arch.get("dropout_rate", 0.0)),
        )
        state_dict = torch.load(weights_path, map_location=self.device, weights_only=True)
        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()
        self.model = model

    def predict(self, features: DryBeanFeatures) -> PredictionResponse:
        if not self.is_loaded or self.model is None or self.scaler is None:
            raise RuntimeError("Predictor artifacts are not loaded. Call load() first.")

        started_at = time.perf_counter()

        raw = np.asarray([features.to_feature_list()], dtype=np.float32)
        scaled = self.scaler.transform(raw)
        tensor = torch.from_numpy(scaled.astype(np.float32)).to(self.device)

        with torch.inference_mode():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        latency_ms = round((time.perf_counter() - started_at) * 1000.0, 3)

        best_idx = int(np.argmax(probs))
        probabilities = {
            name: round(float(prob), 6)
            for name, prob in zip(self.class_names, probs)
        }

        return PredictionResponse(
            predicted_label=self.class_names[best_idx],
            confidence=round(float(probs[best_idx]), 6),
            probabilities=probabilities,
            model_version=self.model_version,
            latency_ms=latency_ms,
        )
