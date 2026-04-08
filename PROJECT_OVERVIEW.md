# Project Overview: Gemma YTMusic Assistant

## What Is This Project?

A natural-language YouTube Music assistant powered by **FunctionGemma** — a 270M-parameter Gemma 3 model fine-tuned exclusively for structured function calling. You type plain English; the model decides which tool to call; the tool runs against the YouTube Data API v3 and opens your browser (or returns a list).

The project is split into two layers:

| Layer | File | Purpose |
|---|---|---|
| AI dispatch | `ytmusic_assistant.py` | REPL, model inference, tool definitions |
| Recommendation engine | `recommender.py`, `labeler.py`, `preference.py`, `local_history.py` | Candidate gathering, labeling, scoring, preference learning |
| Demo / scratch | `main.py` | Minimal weather demo showing the basic 4-stage cycle |

---

## How the AI Dispatch Works (FunctionGemma)

The model operates on a fixed **4-stage cycle** every time you send a message:

```
User prompt
    │
    ▼
1. Build messages with tool schemas
   (processor.apply_chat_template + tools=TOOLS)
    │
    ▼
2. model.generate() → structured token output
   <start_function_call>call:function_name{param:<escape>value<escape>}<end_function_call>
    │
    ▼
3. Parse + execute the matched Python function
   (extract_tool_calls regex → TOOL_MAP lookup → fn(**args))
    │
    ▼
4. Print result to terminal / open browser
```

**Critical requirement:** The `role: "developer"` system message `"You are a model that can do function calling with the following functions"` must be present — it activates the model's function-calling behavior.

**Model limitations:**
- Single-turn only — it sees one user message and picks one (or more parallel) tool call(s)
- No chaining, no multi-step reasoning, no RAG
- Does not produce free-form natural language answers

---

## The 9 Available Tools

| Tool | What it does |
|---|---|
| `open_liked_songs()` | Opens `music.youtube.com/playlist?list=LM` |
| `list_liked_songs(limit)` | Fetches liked songs via API, prints numbered list |
| `open_history()` | Opens `music.youtube.com/history` directly |
| `open_playlist(name)` | Fuzzy-matches a playlist by name, opens it |
| `search_and_open(query)` | YouTube search (music category), opens first hit |
| `open_item(number)` | Opens item N from the last printed list |
| `recommend_videos_from_taste(k)` | Taste-only recommendation (no theme) |
| `recommend_videos_from_theme(prompt, k)` | Themed recommendation from your library |
| `recommend_videos_with_search_query(query, k)` | Artist/entity search + recommendation |

---

## How Video Recommendation Works

There are three recommendation modes. All three share the same pipeline — they differ only in where candidates come from and how the scoring weights are set.

### Candidate Gathering (`recommender.gather_candidates`)

Every recommendation call builds a **candidate pool** from up to 3 sources:

1. **Liked songs** — fetches up to 30 items from `playlistItems.list` (playlist ID `LM` or `LL`)
2. **Local history** — last N entries from `data/history.json` (written every time you open a video)
3. **YouTube search** — `search.list` with `videoCategoryId=10` (music), up to 50 results

Additionally, for all three modes, the **top-scored playlists** are mined:
- All user playlists are fetched and scored against the current preference profile
- The top 3 playlists are expanded (up to 20 videos each) and merged into the candidate pool

---

### Labeling (`labeler.label_video`)

Each candidate video title is embedded with **`all-MiniLM-L6-v2`** (sentence-transformers). The embedding is cosine-compared against pre-embedded label lists across 5 dimensions:

| Dimension | Example labels |
|---|---|
| `content_type` | Original studio track, Live performance, Remix, Instrumental … |
| `genre` | Pop, Lo-fi, K-pop, Jazz, Vietnamese pop, Electronic EDM … |
| `mood` | Chill, Energetic, Melancholic sad, Dreamy, Aggressive … |
| `use_case` | Study focus, Workout gym, Sleep relax, Party dancing … |
| `language` | English, Vietnamese, Korean, Japanese … |

The label with the **highest cosine similarity** per dimension wins. Results are cached in `data/labels.csv` so videos are never re-labeled.

---

### Scoring Formula (`recommender.score_candidate`)

```
score = alpha * cosine_sim(prompt_embedding, title_embedding)
      + beta  * mean(preference_profile[dim][label] for each labeled dim)
```

- **Semantic term** (`alpha`): how closely the video title matches the user's prompt/query text
- **Preference term** (`beta`): how well the video's labels match the stored taste profile

The `alpha`/`beta` weights differ per mode:

| Mode | alpha | beta | Meaning |
|---|---|---|---|
| `recommend_from_taste` | 0.0 | 1.0 | Pure preference, no semantic signal |
| `recommend_from_theme` | 0.55 | 0.45 | Balanced: prompt theme + taste |
| `recommend_with_search_query` | 0.8 | 0.2 | Heavily semantic (artist match first) |

---

### Preference Profile (`preference.py`)

The preference profile is a JSON file (`data/preferences.json`) that stores a **normalized weight per label per dimension**, e.g.:

```json
{
  "genre": { "Lo-fi": 0.42, "K-pop": 0.18, "Pop": 0.12, ... },
  "mood":  { "Chill": 0.51, "Energetic": 0.20, ... },
  ...
}
```

**How it's built and updated:**

1. **Initial state** — uniform distribution (all labels equally likely)
2. **Checkbox selection** — after every recommendation, you see a checklist. Videos you check = selected; unchecked = rejected. Selected videos' labels are EMA-blended into the profile (`_EMA_ALPHA = 0.3`, weight = 0.15):
   ```
   new[dim][lbl] = 0.3 * selected_freq[lbl] + 0.7 * old[dim][lbl]
   ```
3. **Prompt extraction** — for themed/search modes, the prompt text is embedded and cosine-compared to each label to produce a `prompt_prefs` dict, then merged with the stored profile:
   ```
   merged = 0.3 * context_prefs + 0.7 * prompt_prefs   (theme mode)
   merged = 0.3 * context_prefs + 0.7 * prompt_prefs   (search mode)
   ```

Over time the profile drifts toward what you actually select, reinforcing genres/moods/languages you keep choosing.

---

### Full Recommendation Pipeline (step by step)

```
User: "recommend me some lo-fi to study"
        │
        ▼
FunctionGemma → recommend_videos_from_theme(prompt="lo-fi to study")
        │
        ▼
1. Load preference profile  (data/preferences.json)
2. Embed prompt "lo-fi to study" → prompt_emb  (MiniLM)
3. Extract prompt_prefs from prompt_emb  (cosine vs label list)
4. Merge: merged_prefs = 0.3*context + 0.7*prompt
        │
        ▼
5. gather_candidates()
   ├── liked songs (30)
   ├── local history (30)
   └── no YouTube search (n_search=0 in theme mode)
        │
        ▼
6. Score all user playlists → top 3 by score
   Add their videos to candidate pool
        │
        ▼
7. label_videos_batch()
   → embed each title, assign best label per dimension
   → cache new labels to data/labels.csv
        │
        ▼
8. rank_candidates()
   → for each candidate:
       score = 0.55 * cosine(prompt_emb, title_emb)
             + 0.45 * mean(merged_prefs[dim][label])
   → sort descending, return top 20
        │
        ▼
9. Checkbox UI  (questionary)
   User picks videos they want
        │
        ▼
10. update_from_checkbox_selections()
    → EMA-update preference profile with selected labels
    → save to data/preferences.json
        │
        ▼
11. Action menu:
    ├── Create new YouTube playlist  → youtube.playlists.insert + playlistItems.insert
    ├── Open as temp queue           → youtube.com/watch_videos?video_ids=...
    └── Add to existing playlist     → youtube.playlists.list + playlistItems.insert
```

---

## Local Data Files

| File | Contents |
|---|---|
| `data/preferences.json` | Per-label weights per dimension, updated on every selection |
| `data/history.json` | Every video opened via `search_and_open` or selected in checklist |
| `data/labels.csv` | Cache of title embeddings → label assignments (avoids re-computing) |
| `labels.json` | Master label vocabulary (all 5 dimensions) |
| `token.json` | OAuth2 token for YouTube Data API (auto-refreshed) |
| `client_secrets.json` | Google Cloud OAuth credentials (not committed) |

---

## Authentication

- **YouTube Data API v3** — OAuth2 via `google-auth-oauthlib`. Scopes: `youtube.readonly` + `youtube.force-ssl` (needed for playlist creation). On first run a browser tab opens for Google login; `token.json` is written and auto-refreshed thereafter.
- **Hugging Face** — `hf_login.py` reads `GemmaToken.txt` and calls `huggingface_hub.login()` once to download the model weights.
