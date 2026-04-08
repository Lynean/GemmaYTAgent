"""Score, rank, and update video embeddings."""
from pathlib import Path

import numpy as np

TASTE_FILE = Path("data/taste_vector.npy")


def load_taste_vector() -> np.ndarray | None:
    """Load the user taste vector from disk, or None if not yet initialized."""
    if not TASTE_FILE.exists():
        return None
    return np.load(str(TASTE_FILE)).astype(np.float32)


def save_taste_vector(vec: np.ndarray) -> None:
    TASTE_FILE.parent.mkdir(exist_ok=True)
    np.save(str(TASTE_FILE), vec.astype(np.float32))


def update_taste_vector(
    selected_ids: list[str],
    rejected_ids: list[str] = (),
    theme_emb=None,
    lr: float = 0.05,
    deterioration_rate: float = 2.0,
) -> None:
    """Update taste vector: += avg(selected)*lr + theme*lr - avg(rejected)*lr/deterioration_rate."""
    from labeler import get_embeddings

    taste = load_taste_vector()
    if taste is None:
        return

    _, sel_vecs = get_embeddings(list(selected_ids))
    if sel_vecs.shape[0] > 0:
        taste = taste + sel_vecs.mean(axis=0) * lr

    if theme_emb is not None:
        taste = taste + theme_emb * lr

    if rejected_ids:
        _, rej_vecs = get_embeddings(list(rejected_ids))
        if rej_vecs.shape[0] > 0:
            taste = taste - rej_vecs.mean(axis=0) * lr / deterioration_rate

    norm = np.linalg.norm(taste)
    taste = taste / norm if norm > 0 else taste
    save_taste_vector(taste)
    print(f"[taste] updated taste vector (lr={lr})")


def rank_candidates(candidates: list[dict], query_emb, top_k: int = 30) -> list[dict]:
    """Rank candidates by cosine similarity to query_emb."""
    from labeler import get_embeddings

    video_ids = [c.get("videoId", "") for c in candidates]
    found_ids, vecs = get_embeddings(video_ids)

    if query_emb is None or not found_ids:
        return [{**c, "score": 0.0} for c in candidates][:top_k]

    scores = np.dot(vecs, query_emb)  # (N,)
    id_to_cand = {c["videoId"]: c for c in candidates}
    scored_ids = set(found_ids)
    scored = [
        {**id_to_cand[vid], "score": float(scores[i])}
        for i, vid in enumerate(found_ids)
        if vid in id_to_cand
    ] + [
        {**c, "score": 0.0}
        for c in candidates if c.get("videoId") not in scored_ids
    ]
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


def update_embeddings(selected_ids: list[str], theme_emb, lr: float = 0.05) -> None:
    """Pull all stored embeddings toward avg(selected) + theme, then renormalize."""
    from labeler import load_store, save_store, get_embeddings

    all_ids, E = load_store()
    if not all_ids:
        return

    _, sel_vecs = get_embeddings(selected_ids)
    if sel_vecs.shape[0] == 0:
        return

    avg_selected = sel_vecs.mean(axis=0)          # (D,)
    delta = avg_selected * lr
    if theme_emb is not None:
        delta = delta + theme_emb * lr

    E = E + delta[np.newaxis, :]                  # (N, D) broadcast
    norms = np.linalg.norm(E, axis=1, keepdims=True)
    E = E / np.where(norms > 0, norms, 1.0)

    save_store(all_ids, E)
    print(f"[learn] updated {len(all_ids)} embeddings (lr={lr})")


def gather_candidates(
    youtube,
    search_query: str,
    n_liked: int = 30,
    n_history: int = 30,
    n_search: int = 20,
) -> list[dict]:
    """Pool candidates from liked songs, local history, and YouTube search."""
    from local_history import load_history

    seen: set[str] = set()
    pool: list[dict] = []

    def _add(video_id: str, title: str, channel: str):
        if video_id and video_id not in seen:
            seen.add(video_id)
            pool.append({"videoId": video_id, "title": title, "channel": channel})

    if n_liked > 0:
        try:
            for playlist_id in ("LM", "LL"):
                try:
                    resp = youtube.playlistItems().list(
                        part="snippet",
                        playlistId=playlist_id,
                        maxResults=min(50, n_liked),
                    ).execute()
                    for item in resp.get("items", []):
                        s = item["snippet"]
                        vid = s.get("resourceId", {}).get("videoId", "")
                        _add(vid, s.get("title", ""), s.get("videoOwnerChannelTitle", ""))
                    break
                except Exception:
                    continue
        except Exception:
            pass

    if n_history > 0:
        for entry in load_history(limit=n_history):
            _add(entry.get("videoId", ""), entry.get("title", ""), entry.get("channel", ""))

    if n_search > 0:
        try:
            resp = youtube.search().list(
                part="snippet",
                q=search_query,
                type="video",
                videoCategoryId="10",
                maxResults=min(50, n_search),
            ).execute()
            for item in resp.get("items", []):
                vid = item.get("id", {}).get("videoId", "")
                s = item["snippet"]
                _add(vid, s.get("title", ""), s.get("channelTitle", ""))
        except Exception:
            pass

    return pool
