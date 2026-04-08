"""Fetch artist tags via Last.fm API."""

import re

import requests

API_KEY = "5e0e031c9e0ae9999e3fac617ca82f9b"
API_BASE = "http://ws.audioscrobbler.com/2.0/"
_BUNCH = re.compile(r'\s*[|()\-/\u2014\u2013]+\s*')


def clean_title(title: str, max_len: int = 50) -> str:
    """Cut at the 2nd bunch of special chars to strip trailing junk.
    If still over max_len, cut at the latest space within that limit.
    """
    bunches = list(_BUNCH.finditer(title))
    result = title[:bunches[1].start()].strip() if len(bunches) >= 2 else title.strip()
    if len(result) > max_len:
        cut = result[:max_len].rfind(" ")
        result = result[:cut] if cut != -1 else result[:max_len]
    return result


def song_name(title: str, max_len: int = 50) -> str:
    """Extract just the song name — cut at the 1st bunch of special chars.
    If still over max_len, cut at the latest space within that limit.
    """
    bunches = list(_BUNCH.finditer(title))
    result = title[:bunches[0].start()].strip() if bunches else title.strip()
    if len(result) > max_len:
        cut = result[:max_len].rfind(" ")
        result = result[:cut] if cut != -1 else result[:max_len]
    return result


def search_artist(artist_query: str) -> str | None:
    """Search Last.fm for an artist, return the canonical name or None."""
    try:
        resp = requests.get(API_BASE, params={
            "method": "artist.search",
            "artist": artist_query,
            "api_key": API_KEY,
            "format": "json",
            "limit": 1,
        }, timeout=10)
        resp.raise_for_status()
    except Exception:
        return None
    matches = resp.json().get("results", {}).get("artistmatches", {}).get("artist", [])
    return matches[0]["name"] if matches else None


def get_artist_top_tags(artist_query: str, limit: int = 10) -> dict | None:
    """Search for an artist, return their top tags via artist.getTopTags API."""
    canonical = search_artist(artist_query)
    if not canonical:
        return None
    tags = get_tags_for_artist(canonical, limit)
    return {"artist": canonical, "track": "", "tags": tags} if tags else None


def search_track(title: str, artist: str = "") -> tuple[str, str] | None:
    """Search for a track by title within an artist's catalogue if artist is given,
    otherwise do a plain track search."""
    params = {
        "method": "track.search",
        "track": title,
        "api_key": API_KEY,
        "format": "json",
        "limit": 1,
    }
    if artist:
        params["artist"] = artist
    try:
        resp = requests.get(API_BASE, params=params, timeout=10)
        resp.raise_for_status()
    except Exception:
        return None
    matches = resp.json().get("results", {}).get("trackmatches", {}).get("track", [])
    if not matches:
        return None
    top = matches[0]
    return top["artist"], top["name"]


def get_tags_for_artist(artist: str, limit: int = 10) -> list[str]:
    """Get top tags for an artist via artist.getTopTags API."""
    try:
        resp = requests.get(API_BASE, params={
            "method": "artist.getTopTags",
            "artist": artist,
            "autocorrect": 1,
            "api_key": API_KEY,
            "format": "json",
        }, timeout=10)
        resp.raise_for_status()
        return [t["name"] for t in resp.json().get("toptags", {}).get("tag", [])[:limit]]
    except Exception:
        return []


def search_and_get_tags(query: str, limit: int = 10) -> dict | None:
    """Search for an artist by query, return their top tags via artist.getTopTags."""
    canonical = search_artist(query)
    if not canonical:
        return None
    tags = get_tags_for_artist(canonical, limit)
    return {"artist": canonical, "track": "", "tags": tags}


if __name__ == "__main__":
    print("Last.fm Tag Lookup")
    print("------------------")
    query = input("Search: ").strip()

    if not query:
        print("Query is required.")
    else:
        result = search_and_get_tags(query)
        if result:
            print(f"\nMatched: '{result['track']}' by {result['artist']}")
            if result["tags"]:
                print("Tags:")
                for i, tag in enumerate(result["tags"], 1):
                    print(f"  {i:2}. {tag}")
            else:
                print("No tags found for this track.")
        else:
            print("No results found.")
