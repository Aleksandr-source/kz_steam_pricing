"""Keyless seed SteamID64 collector from public Kazakhstan Steam groups."""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from typing import Iterable

import requests


def fetch_group_member_steamids(
    group_slugs: Iterable[str],
    max_pages_per_group: int = 5,
    sleep_sec: float = 1.0,
    timeout_sec: float = 15.0,
) -> list[str]:
    """Fetch public SteamID64 members from Steam community group XML feeds (no API key required)."""
    session = requests.Session()
    session.headers.update({"User-Agent": "kz-steam-pricing-research/0.1"})
    seen: dict[str, None] = {}

    for slug in group_slugs:
        next_url: str | None = (
            f"https://steamcommunity.com/groups/{slug}/memberslistxml/?xml=1&p=1"
        )
        page = 0
        before = len(seen)
        while next_url and page < max_pages_per_group:
            try:
                resp = session.get(next_url, timeout=timeout_sec)
                resp.raise_for_status()
                root = ET.fromstring(resp.text)
            except Exception as exc:
                print(f"[groups] Skipping {slug} page {page + 1}: {exc}", flush=True)
                break
            for node in root.findall("./members/steamID64"):
                if node.text:
                    seen[node.text.strip()] = None
            next_node = root.find("./nextPageLink")
            next_url = next_node.text.strip() if next_node is not None and next_node.text else None
            page += 1
            time.sleep(sleep_sec)
        print(f"[groups] {slug}: +{len(seen) - before} unique IDs ({page} pages)", flush=True)

    return list(seen.keys())
