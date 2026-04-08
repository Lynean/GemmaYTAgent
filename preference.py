"""User preference profile — per-dimension label distributions."""
import json
import tempfile
from pathlib import Path

import numpy as np

PREFS_FILE = Path("data/preferences.json")
_LABELS_FILE = Path(__file__).parent / "labels.json"

LABELS: dict[str, list[str]] = json.loads(_LABELS_FILE.read_text(encoding="utf-8"))

_EMA_ALPHA = 0.3  # blend factor: new_value * alpha + old * (1 - alpha)


def _zero_profile() -> dict:
    uniform = {dim: {lbl: 1.0 / len(labels) for lbl in labels}
               for dim, labels in LABELS.items()}
    return uniform


def load_preferences() -> dict:
    """Load data/preferences.json or return a uniform zeroed profile."""
    if not PREFS_FILE.exists():
        return _zero_profile()
    try:
        data = json.loads(PREFS_FILE.read_text(encoding="utf-8"))
        # Back-fill any missing dims/labels so callers never get KeyErrors
        base = _zero_profile()
        for dim, labels in LABELS.items():
            dim_data = data.get(dim, {})
            for lbl in labels:
                base[dim][lbl] = dim_data.get(lbl, base[dim][lbl])
        return base
    except (json.JSONDecodeError, OSError):
        return _zero_profile()


def save_preferences(prefs: dict) -> None:
    """Atomic write to data/preferences.json."""
    PREFS_FILE.parent.mkdir(exist_ok=True)
    text = json.dumps(prefs, ensure_ascii=False, indent=2)
    tmp = PREFS_FILE.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(PREFS_FILE)


def _normalize(dim_dict: dict) -> dict:
    total = sum(dim_dict.values())
    if total == 0:
        n = len(dim_dict)
        return {k: 1.0 / n for k in dim_dict}
    return {k: v / total for k, v in dim_dict.items()}


def update_from_labeled_videos(
    labeled_videos: list[dict],
    weight: float = 1.0,
    existing_prefs: dict | None = None,
) -> dict:
    """
    Tally label occurrences, normalize per dimension, EMA-blend with existing.

    labeled_videos: list of dicts with keys matching LABELS dimensions
    """
    if existing_prefs is None:
        existing_prefs = load_preferences()

    counts = {dim: {lbl: 0.0 for lbl in labels} for dim, labels in LABELS.items()}
    for vid in labeled_videos:
        for dim in LABELS:
            lbl = vid.get(dim)
            if lbl and lbl in counts[dim]:
                counts[dim][lbl] += weight

    new_profile = {}
    for dim in LABELS:
        new_norm = _normalize(counts[dim])
        old = existing_prefs[dim]
        blended = {lbl: _EMA_ALPHA * new_norm[lbl] + (1 - _EMA_ALPHA) * old.get(lbl, 0.0)
                   for lbl in LABELS[dim]}
        new_profile[dim] = _normalize(blended)

    return new_profile


def update_from_checkbox_selections(
    selected: list[dict],
    rejected: list[dict],
) -> dict:
    """
    Reinforce selected labels at weight=0.15, keep existing otherwise.
    rejected videos are used only to load existing prefs context.
    """
    existing = load_preferences()
    if not selected:
        return existing
    return update_from_labeled_videos(selected, weight=0.15, existing_prefs=existing)


def extract_prompt_preferences(prompt_embedding: np.ndarray) -> dict:
    """
    Cosine similarity between prompt embedding and each label embedding.
    Returns a normalized preference dict shaped like load_preferences().
    Lazy-imports labeler to avoid circular imports.
    """
    from labeler import _get_embedder

    embedder = _get_embedder()
    profile = {}
    for dim, label_list in LABELS.items():
        label_embs = embedder.encode(label_list, normalize_embeddings=True)
        sims = np.dot(label_embs, prompt_embedding)
        # softmax-style normalization
        sims = np.clip(sims, 0, None)
        total = sims.sum()
        if total == 0:
            scores = np.ones(len(label_list)) / len(label_list)
        else:
            scores = sims / total
        profile[dim] = {lbl: float(scores[i]) for i, lbl in enumerate(label_list)}
    return profile


def get_taste_text(prefs: dict, top_n: int = 3) -> str:
    """
    Express the taste profile as a plain text string suitable for embedding.
    Takes the top_n labels per dimension by weight and joins them.

    e.g. "Lo-fi Pop K-pop Chill Energetic Study focus Sleep relax English Korean"
    """
    parts = []
    for dim in LABELS:
        top = sorted(prefs[dim].items(), key=lambda x: x[1], reverse=True)[:top_n]
        parts.extend(label for label, _ in top)
    return " ".join(parts)


def merge_profiles(
    context_prefs: dict,
    prompt_prefs: dict,
    context_weight: float = 0.4,
    prompt_weight: float = 0.6,
) -> dict:
    """Weighted sum per label, renormalized per dimension."""
    merged = {}
    for dim in LABELS:
        combined = {}
        for lbl in LABELS[dim]:
            combined[lbl] = (
                context_weight * context_prefs[dim].get(lbl, 0.0)
                + prompt_weight * prompt_prefs[dim].get(lbl, 0.0)
            )
        merged[dim] = _normalize(combined)
    return merged
