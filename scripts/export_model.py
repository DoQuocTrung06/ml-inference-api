import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.model_def import MLP  # noqa: E402

SEED = 42
HIDDEN_DIMS = [256, 256, 128]
DROPOUT_RATE = 0.0
LEARNING_RATE = 0.001
L2_LAMBDA = 1e-3
EPOCHS = 150
BATCH_SIZE = 64

DEFAULT_SPLITS_PATH = Path(
    r"D:\machine_learning\final\dl-optimization-and-ecg-arrhythmia\data\processed\dry_bean_splits.npz"
)
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_scaler_from_splits(mean: np.ndarray, scale: np.ndarray, n_features: int) -> StandardScaler:
    scaler = StandardScaler()
    scaler.mean_ = mean.astype(np.float64)
    scaler.scale_ = scale.astype(np.float64)
    scaler.var_ = scaler.scale_ ** 2
    scaler.n_features_in_ = n_features
    return scaler


def evaluate(
    model: nn.Module,
    X_t: torch.Tensor,
    y_t: torch.Tensor,
    criterion: nn.Module,
) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        logits = model(X_t)
        loss = float(criterion(logits, y_t).item())
        preds = logits.argmax(dim=1).cpu().numpy()
    y_true = y_t.cpu().numpy()
    return {
        "loss": round(loss, 6),
        "accuracy": round(float(accuracy_score(y_true, preds)), 6),
        "macro_f1": round(float(f1_score(y_true, preds, average="macro", zero_division=0)), 6),
        "weighted_f1": round(float(f1_score(y_true, preds, average="weighted", zero_division=0)), 6),
    }


def main() -> None:
    splits_path = Path(os.environ.get("DRY_BEAN_SPLITS_PATH", str(DEFAULT_SPLITS_PATH)))
    if not splits_path.is_file():
        raise FileNotFoundError(f"Khong tim thay file splits: {splits_path}")

    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits = np.load(splits_path, allow_pickle=True)
    feature_names = [str(name) for name in splits["feature_names"]]
    class_names = [str(name) for name in splits["class_names"]]

    X_train_t = torch.tensor(splits["X_train"], dtype=torch.float32, device=device)
    X_val_t = torch.tensor(splits["X_val"], dtype=torch.float32, device=device)
    X_test_t = torch.tensor(splits["X_test"], dtype=torch.float32, device=device)
    y_train_t = torch.tensor(splits["y_train"], dtype=torch.long, device=device)
    y_val_t = torch.tensor(splits["y_val"], dtype=torch.long, device=device)
    y_test_t = torch.tensor(splits["y_test"], dtype=torch.long, device=device)

    model = MLP(len(feature_names), HIDDEN_DIMS, len(class_names), dropout_rate=DROPOUT_RATE).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    n_samples = X_train_t.shape[0]
    for _ in range(EPOCHS):
        model.train()
        perm = torch.randperm(n_samples, device=device)
        for start in range(0, n_samples, BATCH_SIZE):
            idx = perm[start : start + BATCH_SIZE]
            optimizer.zero_grad()
            logits = model(X_train_t[idx])
            loss = criterion(logits, y_train_t[idx])
            l2_penalty = sum((p ** 2).sum() for n, p in model.named_parameters() if "weight" in n)
            (loss + L2_LAMBDA * l2_penalty).backward()
            optimizer.step()

    val_metrics = evaluate(model, X_val_t, y_val_t, criterion)
    test_metrics = evaluate(model, X_test_t, y_test_t, criterion)

    scaler = build_scaler_from_splits(splits["scaler_mean"], splits["scaler_scale"], len(feature_names))

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = ARTIFACTS_DIR / "model.pt"
    scaler_path = ARTIFACTS_DIR / "scaler.joblib"
    metadata_path = ARTIFACTS_DIR / "metadata.json"

    torch.save(model.cpu().state_dict(), model_path)
    joblib.dump(scaler, scaler_path)

    metadata = {
        "model_version": "dry-bean-mlp-v1",
        "architecture": {
            "class": "MLP",
            "in_dim": len(feature_names),
            "hidden_dims": HIDDEN_DIMS,
            "out_dim": len(class_names),
            "dropout_rate": DROPOUT_RATE,
        },
        "training": {
            "seed": SEED,
            "optimizer": "Adam",
            "learning_rate": LEARNING_RATE,
            "l2_lambda": L2_LAMBDA,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "splits_source": str(splits_path),
        },
        "feature_names": feature_names,
        "class_names": class_names,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "exported_at": datetime.now(timezone.utc).isoformat(),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Saved model:    {model_path}")
    print(f"Saved scaler:   {scaler_path}")
    print(f"Saved metadata: {metadata_path}")
    print(f"Val metrics:    {val_metrics}")
    print(f"Test metrics:   {test_metrics}")


if __name__ == "__main__":
    main()
