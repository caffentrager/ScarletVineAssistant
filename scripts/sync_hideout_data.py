"""Sync Scarlet Gambit structured game data from Hideout Guides.

Usage:
    python scripts/sync_hideout_data.py
    python scripts/sync_hideout_data.py --download-assets
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE_URL = "https://www.hideoutgacha.com"
PAGE_URL = f"{BASE_URL}/games/silver-palace/mini-games"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "src" / "scarlet_vine" / "data" / "scarlet_gambit.json"
DEFAULT_ASSETS_DIR = REPO_ROOT / "assets" / "hideout"

_JS_ESCAPE_RE = re.compile(r"\\(x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|.)")
_CHUNK_RE = re.compile(
    r'src="(/_next/static/chunks/app/games/silver-palace/mini-games/page-[^"]+\.js)"'
)
_JSON_PARSE_RE = re.compile(r"JSON\.parse\('((?:[^'\\]|\\.)*)'\)")


def _fetch_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.read()


def _unescape_js_single_quoted(raw: str) -> str:
    def _replace(match: re.Match[str]) -> str:
        seq = match.group(1)
        if seq == "'":
            return "'"
        if seq == '"':
            return '"'
        if seq == "\\":
            return "\\"
        if seq == "n":
            return "\n"
        if seq == "r":
            return "\r"
        if seq == "t":
            return "\t"
        if seq.startswith(("x", "u")):
            return chr(int(seq[1:], 16))
        return seq

    return _JS_ESCAPE_RE.sub(_replace, raw)


def fetch_scarlet_gambit_payload() -> dict:
    html = _fetch_bytes(PAGE_URL).decode("utf-8")
    chunk_match = _CHUNK_RE.search(html)
    if not chunk_match:
        raise RuntimeError(f"Could not find mini-games page chunk URL in {PAGE_URL}")

    chunk_url = f"{BASE_URL}{chunk_match.group(1)}"
    chunk_js = _fetch_bytes(chunk_url).decode("utf-8")
    json_match = _JSON_PARSE_RE.search(chunk_js)
    if not json_match:
        raise RuntimeError(f"Could not locate JSON.parse payload in {chunk_url}")

    decoded = _unescape_js_single_quoted(json_match.group(1))
    full_data = json.loads(decoded)
    if "gambit" not in full_data:
        raise RuntimeError("Parsed payload does not contain 'gambit' key")

    return {
        "source_url": PAGE_URL,
        "source_chunk": chunk_match.group(1),
        "source_version": full_data.get("version"),
        "fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gambit": full_data["gambit"],
    }


def download_card_and_icon_assets(payload: dict, assets_dir: Path) -> int:
    gambit = payload["gambit"]
    rel_urls: set[str] = set()

    for url in gambit.get("deck", {}).values():
        if url:
            rel_urls.add(url)
    for item in gambit.get("suits", []):
        if item.get("img"):
            rel_urls.add(item["img"])
    for item in gambit.get("insignias", []):
        if item.get("img"):
            rel_urls.add(item["img"])
    for item in gambit.get("hands", []):
        if item.get("img"):
            rel_urls.add(item["img"])
    for item in gambit.get("confidants", []):
        if item.get("img"):
            rel_urls.add(item["img"])
    for item in gambit.get("lagers", []):
        if item.get("img"):
            rel_urls.add(item["img"])
    for item in gambit.get("seals", []):
        if item.get("img"):
            rel_urls.add(item["img"])

    assets_dir.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    for rel_url in sorted(rel_urls):
        filename = Path(rel_url).name
        dest = assets_dir / filename
        if dest.exists() and dest.stat().st_size > 0:
            continue
        data = _fetch_bytes(f"{BASE_URL}{rel_url}")
        dest.write_bytes(data)
        downloaded += 1
    return downloaded


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync Scarlet Gambit data from Hideout Guides.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--download-assets", action="store_true")
    parser.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS_DIR)
    args = parser.parse_args()

    payload = fetch_scarlet_gambit_payload()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    gambit = payload["gambit"]
    print(
        f"Saved {args.output} (version={payload['source_version']}, "
        f"hands={len(gambit['hands'])}, confidants={len(gambit['confidants'])}, "
        f"lagers={len(gambit['lagers'])}, seals={len(gambit['seals'])}, "
        f"insignias={len(gambit['insignias'])}, halls={len(gambit['halls'])})"
    )

    if args.download_assets:
        count = download_card_and_icon_assets(payload, args.assets_dir)
        print(f"Downloaded {count} new assets to {args.assets_dir}")


if __name__ == "__main__":
    main()
