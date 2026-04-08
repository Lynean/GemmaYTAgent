import re
import webbrowser
from pathlib import Path

import numpy as np
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from transformers import AutoProcessor, AutoModelForCausalLM

# --- Config ---
GEMMA_MODEL_ID = "google/functiongemma-270m-it"
CLIENT_SECRETS_FILE = "client_secrets.json"
TOKEN_FILE = "token.json"
SCOPES = [
    "https://www.googleapis.com/auth/youtube.readonly",
    "https://www.googleapis.com/auth/youtube.force-ssl",  # needed for playlist creation
]

# Stores the last fetched list so open_item(number) can reference it
_last_results: list[dict] = []


# --- YouTube Data API v3 client ---
def _build_youtube():
    creds = None
    if Path(TOKEN_FILE).exists():
        creds = Credentials.from_authorized_user_file(TOKEN_FILE, SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(CLIENT_SECRETS_FILE, SCOPES)
            creds = flow.run_local_server(port=0)
        Path(TOKEN_FILE).write_text(creds.to_json())
    return build("youtube", "v3", credentials=creds)


youtube = _build_youtube()


# --- Helper ---
def _fetch_playlist_items(playlist_id: str, limit: int) -> list[dict]:
    """Fetch up to `limit` items from a playlist, handling pagination."""
    items = []
    page_token = None
    while len(items) < limit:
        resp = youtube.playlistItems().list(
            part="snippet",
            playlistId=playlist_id,
            maxResults=min(50, limit - len(items)),
            pageToken=page_token,
        ).execute()
        items.extend(resp.get("items", []))
        page_token = resp.get("nextPageToken")
        if not page_token:
            break
    return items


# --- Private helpers (not exposed to FunctionGemma) ---

_prompt_embedder = None


def _embed_prompt(prompt: str) -> np.ndarray:
    """Lazy-load the sentence-transformer embedder and return a normalized embedding."""
    global _prompt_embedder
    if _prompt_embedder is None:
        from labeler import _get_embedder
        _prompt_embedder = _get_embedder()
    emb = _prompt_embedder.encode([prompt], normalize_embeddings=True)[0]
    return emb


def _fetch_top_scored_playlist_videos(
    query_emb,
    max_playlists: int = 3,
    per_playlist: int = 20,
) -> list[dict]:
    """Score playlists by cosine similarity to query_emb, return videos from top matches."""
    from labeler import _get_embedder
    import numpy as np

    try:
        resp = youtube.playlists().list(
            part="snippet,id", mine=True, maxResults=50
        ).execute()
        playlists = resp.get("items", [])
    except Exception:
        return []

    if not playlists:
        return []

    embedder = _get_embedder()
    titles = [p["snippet"]["title"] for p in playlists]
    title_embs = embedder.encode(titles, normalize_embeddings=True)

    scored_playlists = []
    for i, p in enumerate(playlists):
        score = float(np.dot(query_emb, title_embs[i])) if query_emb is not None else 0.0
        scored_playlists.append((score, p))

    scored_playlists.sort(key=lambda x: x[0], reverse=True)
    top = scored_playlists[:max_playlists]
    print("  Top playlists: " + ", ".join(
        f"{p['snippet']['title']} ({s:.3f})" for s, p in top
    ))

    videos = []
    seen: set[str] = set()
    for _, pl in top:
        try:
            items = _fetch_playlist_items(pl["id"], per_playlist)
            for item in items:
                s = item["snippet"]
                vid = s.get("resourceId", {}).get("videoId", "")
                if vid and vid not in seen:
                    seen.add(vid)
                    videos.append({
                        "videoId": vid,
                        "title": s.get("title", ""),
                        "channel": s.get("videoOwnerChannelTitle", ""),
                    })
        except Exception:
            continue
    return videos


def _api_create_playlist(name: str, description: str = "") -> str:
    """Create a new YouTube playlist and return its playlist_id."""
    resp = youtube.playlists().insert(
        part="snippet,status",
        body={
            "snippet": {"title": name, "description": description},
            "status": {"privacyStatus": "private"},
        },
    ).execute()
    return resp["id"]


def _api_add_to_playlist(playlist_id: str, video_id: str) -> None:
    """Add a video to a playlist, silently skip on error."""
    try:
        youtube.playlistItems().insert(
            part="snippet",
            body={
                "snippet": {
                    "playlistId": playlist_id,
                    "resourceId": {"kind": "youtube#video", "videoId": video_id},
                }
            },
        ).execute()
    except Exception:
        pass


def _top_labels_query(prefs: dict) -> str:
    """Build a YouTube search query from the user's top genre, mood, and language labels."""
    parts = []
    for dim in ("genre", "mood", "language"):
        if dim in prefs:
            top = max(prefs[dim], key=prefs[dim].get)
            parts.append(top)
    return " ".join(parts) + " music"


def _ensure_taste_vector() -> None:
    """Initialize taste_vector.npy from liked songs + playlists + history if it doesn't exist."""
    from recommender import load_taste_vector, save_taste_vector
    from labeler import embed_videos_batch, get_embeddings
    from local_history import load_history

    if load_taste_vector() is not None:
        return

    print("[taste] Initializing taste vector from your library...")
    videos: list[dict] = []
    seen: set[str] = set()

    def _add(vid, title, channel):
        if vid and vid not in seen:
            seen.add(vid)
            videos.append({"videoId": vid, "title": title, "channel": channel})

    # Liked songs
    for playlist_id in ("LM", "LL"):
        try:
            items = _fetch_playlist_items(playlist_id, 50)
            for item in items:
                s = item["snippet"]
                _add(s.get("resourceId", {}).get("videoId", ""),
                     s.get("title", ""), s.get("videoOwnerChannelTitle", ""))
            break
        except Exception:
            continue

    # All user playlists
    try:
        resp = youtube.playlists().list(part="snippet,id", mine=True, maxResults=50).execute()
        for pl in resp.get("items", []):
            try:
                for item in _fetch_playlist_items(pl["id"], 30):
                    s = item["snippet"]
                    _add(s.get("resourceId", {}).get("videoId", ""),
                         s.get("title", ""), s.get("videoOwnerChannelTitle", ""))
            except Exception:
                continue
    except Exception:
        pass

    # Local history
    for entry in load_history(limit=100):
        _add(entry.get("videoId", ""), entry.get("title", ""), entry.get("channel", ""))

    if not videos:
        print("[taste] No videos found for initialization.")
        return

    embed_videos_batch(videos)
    _, vecs = get_embeddings([v["videoId"] for v in videos])
    if vecs.shape[0] == 0:
        return

    taste = vecs.mean(axis=0)
    norm = np.linalg.norm(taste)
    taste = taste / norm if norm > 0 else taste
    save_taste_vector(taste)
    print(f"[taste] Initialized from {vecs.shape[0]} videos.")


def _run_selection_ui(ranked: list[dict], prompt: str, theme_emb=None) -> str:
    """Shared checkbox + action UI for all recommendation functions."""
    import questionary
    from local_history import log_video

    choices = [
        questionary.Choice(
            title=f"[{v['score']:.3f}] {v['title']}  —  {v['channel']}",
            value=v,
        )
        for v in ranked
    ]
    selected = questionary.checkbox(
        "Pick videos (space = select, enter = confirm):", choices=choices
    ).ask()
    if selected is None or not selected:
        return "Cancelled." if selected is None else "No videos selected."

    action = questionary.select(
        f"What do you want to do with {len(selected)} selected video(s)?",
        choices=[
            questionary.Choice("Create a new playlist  (saved to YouTube)", value="new_playlist"),
            questionary.Choice("Open as temporary queue  (no API quota used)", value="temp_queue"),
            questionary.Choice("Add to an existing playlist", value="add_existing"),
        ],
    ).ask()
    if action is None:
        return "Cancelled."

    for v in selected:
        log_video(v["videoId"], v["title"], v["channel"])

    selected_ids = [v["videoId"] for v in selected]
    ranked_ids = {v["videoId"] for v in ranked}
    rejected_ids = [vid for vid in ranked_ids if vid not in set(selected_ids)]

    from recommender import update_embeddings, update_taste_vector
    update_embeddings(selected_ids, theme_emb)
    update_taste_vector(selected_ids, rejected_ids, theme_emb)

    if action == "new_playlist":
        playlist_name = questionary.text("Playlist name:").ask()
        if not playlist_name:
            return "Playlist creation cancelled."
        print("Creating playlist on YouTube...")
        desc = f"Generated for: {prompt}" if prompt else "Generated from taste profile"
        playlist_id = _api_create_playlist(playlist_name, description=desc)
        for v in selected:
            _api_add_to_playlist(playlist_id, v["videoId"])
        url = f"https://music.youtube.com/playlist?list={playlist_id}"
        webbrowser.open(url)
        return f"Created playlist '{playlist_name}' with {len(selected)} videos: {url}"

    elif action == "temp_queue":
        video_ids = ",".join(v["videoId"] for v in selected)
        url = f"https://www.youtube.com/watch_videos?video_ids={video_ids}"
        webbrowser.open(url)
        return f"Opened {len(selected)} videos as a temporary queue."

    elif action == "add_existing":
        try:
            resp = youtube.playlists().list(
                part="snippet,id", mine=True, maxResults=50
            ).execute()
            playlists = resp.get("items", [])
        except Exception as e:
            return f"Could not fetch playlists: {e}"
        if not playlists:
            return "No playlists found on your account."
        pl_choices = [
            questionary.Choice(title=p["snippet"]["title"], value=p["id"])
            for p in playlists
        ]
        playlist_id = questionary.select("Choose a playlist to add to:", choices=pl_choices).ask()
        if not playlist_id:
            return "Cancelled."
        for v in selected:
            _api_add_to_playlist(playlist_id, v["videoId"])
        url = f"https://music.youtube.com/playlist?list={playlist_id}"
        webbrowser.open(url)
        pl_title = next(p["snippet"]["title"] for p in playlists if p["id"] == playlist_id)
        return f"Added {len(selected)} videos to '{pl_title}': {url}"

    return "Done."


# --- Tool functions (exposed to FunctionGemma) ---

def open_liked_songs():
    """
    Opens the liked songs playlist on YouTube Music in the browser.
    """
    url = "https://music.youtube.com/playlist?list=LM"
    webbrowser.open(url)
    return f"Opened liked songs: {url}"


def list_liked_songs(limit: int = 50):
    """
    Lists the user's liked songs with their titles and artists. Shows a numbered list.

    Args:
        limit: How many liked songs to show (default 50).
    """
    global _last_results
    for playlist_id in ("LM", "LL"):
        try:
            raw_items = _fetch_playlist_items(playlist_id, limit)
            break
        except Exception:
            raw_items = []

    if not raw_items:
        return "Could not fetch liked songs. Check your OAuth credentials."

    _last_results = []
    lines = []
    for i, item in enumerate(raw_items, 1):
        snippet = item["snippet"]
        title = snippet.get("title", "Unknown")
        channel = snippet.get("videoOwnerChannelTitle", snippet.get("channelTitle", ""))
        video_id = snippet.get("resourceId", {}).get("videoId", "")
        _last_results.append({"title": title, "channel": channel, "videoId": video_id})
        lines.append(f"{i:2}. {title}  —  {channel}")

    return "\n".join(lines)


def open_history():
    """
    Opens the user's listening history on YouTube Music in the browser.
    Note: The YouTube Data API does not expose watch history, so the page is opened directly.
    """
    url = "https://music.youtube.com/history"
    webbrowser.open(url)
    return f"Opened history: {url}"


def open_playlist(name: str):
    """
    Finds and opens one of the user's playlists by name on YouTube Music in the browser.

    Args:
        name: The name or partial name of the playlist to open.
    """
    response = youtube.playlists().list(
        part="snippet,id",
        mine=True,
        maxResults=50,
    ).execute()

    items = response.get("items", [])
    name_lower = name.lower()
    match = next(
        (p for p in items if name_lower in p["snippet"]["title"].lower()),
        None,
    )
    if match:
        playlist_id = match["id"]
        title = match["snippet"]["title"]
        url = f"https://music.youtube.com/playlist?list={playlist_id}"
        webbrowser.open(url)
        return f"Opened playlist '{title}': {url}"

    available = [p["snippet"]["title"] for p in items[:10]]
    return f"No playlist matching '{name}'. Available: {', '.join(available)}"


def search_and_open(query: str):
    """
    Searches YouTube for a song or artist and opens the top result on YouTube Music in the browser.

    Args:
        query: The song name, artist, or search terms to look up.
    """
    response = youtube.search().list(
        part="snippet,id",
        q=query,
        type="video",
        videoCategoryId="10",
        maxResults=5,
    ).execute()

    items = response.get("items", [])
    if items:
        first = items[0]
        video_id = first["id"]["videoId"]
        title = first["snippet"]["title"]
        channel = first["snippet"]["channelTitle"]
        url = f"https://music.youtube.com/watch?v={video_id}"
        webbrowser.open(url)
        from local_history import log_video
        from recommender import update_taste_vector
        log_video(video_id, title, channel)
        update_taste_vector([video_id], [], theme_emb=None)
        return f"Opened: '{title}' by {channel} ({url})"

    return f"No results found for '{query}'"


def open_item(number: int):
    """
    Opens the song at position number from the last displayed list in YouTube Music.

    Args:
        number: The position number shown in the last list (1-based).
    """
    if not _last_results:
        return "No list available yet. Try 'list my liked songs' first."

    idx = number - 1
    if idx < 0 or idx >= len(_last_results):
        return f"Invalid number. Choose between 1 and {len(_last_results)}."

    item = _last_results[idx]
    video_id = item.get("videoId", "")
    if not video_id:
        return f"No video ID for item {number}."

    url = f"https://music.youtube.com/watch?v={video_id}"
    webbrowser.open(url)
    return f"Opened #{number}: '{item['title']}' — {item['channel']} ({url})"


def recommend_videos(prompt: str = "", k: int = 20):
    """
    Recommends and suggests music videos for the user to pick from.
    Use this for ALL recommend, suggest, create playlist, find music, give me songs requests.
    Examples: 'recommend me Justin Bieber songs', 'suggest chill music', 'find me BTS tracks',
    'create a lo-fi playlist', 'give me something relaxing', 'recommend me something'.

    Args:
        prompt: The full request theme — mood, genre, artist, or any description
                (e.g. 'relaxing Ed Sheeran songs', 'chill lo-fi', 'Justin Bieber').
                Leave empty only if the user gives absolutely no theme or mood.
        k: Number of candidates to show (default 20).
    """
    from labeler import embed_videos_batch
    from recommender import gather_candidates, rank_candidates, load_taste_vector

    _ensure_taste_vector()

    # Step 1: Build query embedding
    if prompt:
        query_emb = _embed_prompt(prompt)
    else:
        query_emb = load_taste_vector()

    # Step 2: YouTube search for ~30% of final results using prompt as query
    n_search = max(1, round(k * 0.3))
    seen_ids: set[str] = set()
    search_results: list[dict] = []
    if prompt:
        print(f"Searching YouTube for: {prompt!r}")
        for v in gather_candidates(youtube, prompt, n_liked=0, n_history=0, n_search=n_search):
            if v["videoId"] not in seen_ids:
                search_results.append(v)
                seen_ids.add(v["videoId"])

    # Step 3: Gather library candidates
    candidates = gather_candidates(youtube, "", n_liked=30, n_history=30, n_search=0)
    lib_ids = {c["videoId"] for c in candidates}
    for v in search_results:
        if v["videoId"] not in lib_ids:
            candidates.append(v)

    print("Ranking your playlists...")
    playlist_videos = _fetch_top_scored_playlist_videos(query_emb, max_playlists=3, per_playlist=20)
    all_ids = {c["videoId"] for c in candidates}
    for v in playlist_videos:
        if v["videoId"] not in all_ids:
            candidates.append(v)

    print(f"Embedding {len(candidates)} candidates...")
    labeled = embed_videos_batch(candidates)
    ranked = rank_candidates(labeled, query_emb, top_k=k)
    if not ranked:
        return "No candidates found."
    return _run_selection_ui(ranked, prompt, theme_emb=query_emb)


# --- Tool registry ---
TOOLS = [
    open_liked_songs, list_liked_songs, open_history, open_playlist,
    search_and_open, open_item,
    recommend_videos,
]
TOOL_MAP = {fn.__name__: fn for fn in TOOLS}


# --- Parser (from FunctionGemmaFunctionCalling.md) ---
def extract_tool_calls(text):
    def cast(v):
        try:
            return int(v)
        except ValueError:
            try:
                return float(v)
            except ValueError:
                return {"true": True, "false": False}.get(v.lower(), v.strip("'\""))

    return [
        {
            "name": name,
            "arguments": {
                k: cast((v1 or v2).strip())
                for k, v1, v2 in re.findall(r"(\w+):(?:<escape>(.*?)<escape>|([^,}]*))", args)
            },
        }
        for name, args in re.findall(
            r"<start_function_call>call:(\w+)\{(.*?)\}<end_function_call>", text, re.DOTALL
        )
    ]


# --- FunctionGemma inference ---
def ask_model(processor, model, user_prompt):
    messages = [
        {
            "role": "developer",
            "content": (
                "You are a model that can do function calling with the following functions. "
                "For any request containing words like recommend, suggest, find, give me, create playlist, "
                "or asking for songs/music, always call recommend_videos — never list_liked_songs. "
                "Set prompt to the full theme, mood, or artist from the user query. "
                "Only call list_liked_songs when the user explicitly asks to see or list their liked songs."
            ),
        },
        {"role": "user", "content": user_prompt},
    ]
    inputs = processor.apply_chat_template(
        messages,
        tools=TOOLS,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    out = model.generate(
        **inputs.to(model.device),
        pad_token_id=processor.eos_token_id,
        max_new_tokens=128,
    )
    generated_tokens = out[0][len(inputs["input_ids"][0]):]
    return processor.decode(generated_tokens, skip_special_tokens=True)


# --- Main REPL ---
def main():
    Path("data").mkdir(exist_ok=True)
    print("Loading FunctionGemma model...")
    processor = AutoProcessor.from_pretrained(GEMMA_MODEL_ID, device_map="auto")
    model = AutoModelForCausalLM.from_pretrained(GEMMA_MODEL_ID, dtype="auto", device_map="auto")
    print("Ready. Type 'exit' to quit.\n")
    print("Examples:")
    print("  list my liked songs")
    print("  open item 3                      (after listing)")
    print("  open my liked songs              (opens the full playlist)")
    print("  open my history")
    print("  open playlist <name>")
    print("  search <song or artist>")
    print("  recommend me relaxing music")
    print("  create a playlist of chill lo-fi      (same as recommend — pick from checklist)")
    print()
    print("Note: watch history listing is not available via the YouTube Data API.")
    print("Note: First recommend/create call downloads ~90MB sentence-transformers model.")
    print()

    while True:
        try:
            user_input = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        raw = ask_model(processor, model, user_input)
        calls = extract_tool_calls(raw)

        if not calls:
            print("Could not determine action. Try rephrasing, e.g.:")
            print("  'list liked songs', 'open item 5', 'search Daft Punk', 'open playlist Jazz'")
            print("  'recommend me chill music', 'create a workout playlist'")
            continue

        for call in calls:
            # Fuzzy match: tolerate trailing 's' hallucinated by the model
            name = call["name"]
            if name not in TOOL_MAP and name.endswith("s"):
                name = name[:-1]
            fn = TOOL_MAP.get(name)
            if fn:
                try:
                    args = call["arguments"]
                    args_str = ", ".join(f"{k}={v!r}" for k, v in args.items())
                    print(f"[call] {name}({args_str})")
                    print(fn(**args))
                except Exception as e:
                    print(f"Error in {call['name']}: {e}")
            else:
                print(f"Unknown function: {call['name']}")


if __name__ == "__main__":
    main()
