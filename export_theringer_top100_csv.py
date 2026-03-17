#!/usr/bin/env python3

import csv
import json
import re
import sys
from collections.abc import Mapping
from datetime import datetime, timezone
from html import unescape
from pathlib import Path
from urllib.request import Request, urlopen


SOURCE_URL = "https://nbarankings.theringer.com/"
OUTPUT_PATH = Path("theringer_top_100_nba_player_rankings.csv")
USER_AGENT = "Mozilla/5.0 (Codex)"


def fetch_html(url: str) -> str:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request) as response:
        return response.read().decode("utf-8")


def extract_next_data(html: str) -> dict:
    match = re.search(
        r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>',
        html,
    )
    if not match:
        raise RuntimeError("Unable to locate __NEXT_DATA__ payload in page HTML.")
    return json.loads(unescape(match.group(1)))


def flatten_mapping(value: Mapping, prefix: str = "") -> dict:
    flattened = {}
    for key, nested_value in value.items():
        key = str(key).strip().replace(" ", "_")
        next_prefix = f"{prefix}.{key}" if prefix else key
        if isinstance(nested_value, Mapping):
            flattened.update(flatten_mapping(nested_value, next_prefix))
        elif isinstance(nested_value, list):
            flattened[next_prefix] = json.dumps(
                nested_value,
                ensure_ascii=False,
                separators=(",", ":"),
            )
        else:
            flattened[next_prefix] = nested_value
    return flattened


def build_rows(payload: dict) -> list[dict]:
    page_props = payload["props"]["pageProps"]
    content = page_props["content"]
    rankings_seo = page_props["seo"]["rankings"]
    site_settings = page_props["settings"]
    players = content["processedPlayers"]["playerData"]

    extracted_at = datetime.now(timezone.utc).isoformat()
    rows = []

    for player in players.values():
        order = player.get("order")
        if not isinstance(order, int) or order > 100:
            continue

        row = {
            "source_url": SOURCE_URL,
            "source_page_title": rankings_seo["title"],
            "source_page_description": rankings_seo["description"],
            "source_site_title": site_settings["title"],
            "source_site_description": site_settings["description"],
            "source_extracted_at_utc": extracted_at,
        }
        row.update(flatten_mapping(player))
        rows.append(row)

    rows.sort(key=lambda row: (row["order"], row.get("title", "")))
    return rows


def write_csv(rows: list[dict], output_path: Path) -> None:
    if not rows:
        raise RuntimeError("No ranking rows were found in the page payload.")

    fieldnames = sorted({key for row in rows for key in row.keys()})
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    output_path = Path(sys.argv[1]) if len(sys.argv) > 1 else OUTPUT_PATH
    html = fetch_html(SOURCE_URL)
    payload = extract_next_data(html)
    rows = build_rows(payload)
    write_csv(rows, output_path)
    print(f"Wrote {len(rows)} rows to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
