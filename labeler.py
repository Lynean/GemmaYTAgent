"""Video embedder — stores title+channel embeddings in a numpy archive."""
import numpy as np
from pathlib import Path

MODEL_NAME = "all-MiniLM-L6-v2"
EMBED_FILE = Path("data/embeddings.npz")

_embedder = None


def _get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(MODEL_NAME)
    return _embedder


def load_store() -> tuple[list[str], np.ndarray]:
    """Load (ids, vecs) from disk. Returns empty structures if no file."""
    if not EMBED_FILE.exists():
        return [], np.empty((0, 384), dtype=np.float32)
    data = np.load(str(EMBED_FILE), allow_pickle=True)
    return data["ids"].tolist(), data["vecs"].astype(np.float32)


def save_store(ids: list[str], vecs: np.ndarray) -> None:
    EMBED_FILE.parent.mkdir(exist_ok=True)
    np.savez(str(EMBED_FILE), ids=np.array(ids, dtype=object), vecs=vecs.astype(np.float32))


def get_embeddings(video_ids: list[str]) -> tuple[list[str], np.ndarray]:
    """Return (ids, vecs) for requested video_ids. Missing ones are omitted."""
    all_ids, all_vecs = load_store()
    if not all_ids:
        return [], np.empty((0, 384), dtype=np.float32)
    id_to_idx = {vid: i for i, vid in enumerate(all_ids)}
    found_ids, found_vecs = [], []
    for vid in video_ids:
        if vid in id_to_idx:
            found_ids.append(vid)
            found_vecs.append(all_vecs[id_to_idx[vid]])
    if not found_vecs:
        return [], np.empty((0, all_vecs.shape[1]), dtype=np.float32)
    return found_ids, np.array(found_vecs, dtype=np.float32)


def embed_videos_batch(videos: list[dict]) -> list[dict]:
    """Embed uncached videos and store. Returns videos unchanged."""
    all_ids, all_vecs = load_store()
    cached = set(all_ids)
    to_embed = [v for v in videos if v.get("videoId", "") not in cached]

    if to_embed:
        embedder = _get_embedder()
        texts = [f"{v['title']} {v.get('channel', '')}".strip() for v in to_embed]
        new_vecs = embedder.encode(texts, normalize_embeddings=True).astype(np.float32)
        new_ids = [v["videoId"] for v in to_embed]

        if all_ids:
            all_ids = all_ids + new_ids
            all_vecs = np.vstack([all_vecs, new_vecs])
        else:
            all_ids = new_ids
            all_vecs = new_vecs

        save_store(all_ids, all_vecs)

    return videos
