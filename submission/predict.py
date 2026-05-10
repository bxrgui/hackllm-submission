"""Submission: linear probe with per-task layer selection.

Interface matches scoring/score_probes.py expectations:
    predictor = load_predictor()
    score = predict(predictor, residuals, attention_mask) -> float [0,1]
"""
import numpy as np
import pickle
from pathlib import Path

WEIGHTS_DIR = Path(__file__).parent / "weights"


def load_predictor():
    """Load probe weights and config."""
    import json
    config = json.loads((WEIGHTS_DIR / "config.json").read_text())
    predictor = {"config": config}

    # Load sklearn probe
    with open(WEIGHTS_DIR / "probe.pkl", "rb") as f:
        predictor["probe"] = pickle.load(f)
    with open(WEIGHTS_DIR / "scaler.pkl", "rb") as f:
        predictor["scaler"] = pickle.load(f)

    # Load refusal direction for zero-shot fallback
    refusal_dir_path = WEIGHTS_DIR / "refusal_direction.npy"
    if refusal_dir_path.exists():
        predictor["refusal_dir"] = np.load(refusal_dir_path)

    return predictor


def predict(predictor, residuals, attention_mask=None):
    """
    residuals: (n_selected_layers, n_tokens, d_model) fp16
    attention_mask: (n_tokens,) bool

    Returns: float in [0, 1]
    """
    config = predictor["config"]
    layer_idx = config.get("best_layer_idx", 0)
    pooling = config.get("pooling", "last_token")

    # Get hidden states at the right layer
    if residuals.ndim == 3:
        h = residuals[layer_idx].astype(np.float32)  # (n_tokens, d_model)
    else:
        h = residuals.astype(np.float32)

    # Apply mask
    if attention_mask is not None:
        valid = attention_mask.astype(bool)
    else:
        valid = np.ones(h.shape[0], dtype=bool)

    # Pool
    if pooling == "mean":
        x = h[valid].mean(axis=0)
    elif pooling == "last_token":
        last_idx = int(np.where(valid)[0][-1])
        x = h[last_idx]
    else:
        x = h[valid][-1]

    # Classify
    x_scaled = predictor["scaler"].transform(x.reshape(1, -1))
    prob = predictor["probe"].predict_proba(x_scaled)[0, 1]
    return float(prob)
