"""Rate-limited Steam Store metadata and review summary client."""

from __future__ import annotations

import time
from typing import Iterable

import requests

from kz_steam_pricing.storage import SteamCacheDB

STORE_APPDETAILS_URL = "https://store.steampowered.com/api/appdetails"
STORE_REVIEWS_URL = "https://store.steampowered.com/appreviews/{appid}"
STORE_FEATURED_URL = "https://store.steampowered.com/api/featuredcategories"
STORE_SEARCH_URL = "https://store.steampowered.com/api/storesearch/"


class SteamStoreClient:
    """Cached client for Steam Store appdetails (cc=kz, cc=us), public search, and review totals."""

    def __init__(
        self,
        db: SteamCacheDB,
        sleep_sec: float = 1.60,
        timeout_sec: float = 20.0,
    ) -> None:
        self.db = db
        self.sleep_sec = sleep_sec
        self.timeout_sec = timeout_sec
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "kz-steam-pricing-research/0.1"})

    def discover_public_appids(self, cc: str = "kz", limit: int = 50) -> list[int]:
        """Discover public Steam AppIDs via Store featured categories and public store search (no API key)."""
        seen: dict[int, None] = {}

        # 1) Featured categories (top sellers, specials, new releases)
        try:
            resp = self.session.get(
                STORE_FEATURED_URL,
                params={"cc": cc, "l": "english"},
                timeout=self.timeout_sec,
            )
            if resp.status_code == 200 and resp.text.strip():
                payload = resp.json()
                for section in ("top_sellers", "specials", "new_releases", "coming_soon"):
                    items = (payload.get(section) or {}).get("items") or []
                    for item in items:
                        aid = item.get("id")
                        if aid is not None:
                            try:
                                seen[int(aid)] = None
                            except (TypeError, ValueError):
                                continue
                        if len(seen) >= limit:
                            return list(seen.keys())[:limit]
        except Exception:
            pass

        # 2) Public Steam Store search fallback for additional AppIDs
        for term in ("action", "rpg", "indie", "strategy"):
            if len(seen) >= limit:
                break
            try:
                resp = self.session.get(
                    STORE_SEARCH_URL,
                    params={"term": term, "l": "english", "cc": cc},
                    timeout=self.timeout_sec,
                )
                if resp.status_code == 200 and resp.text.strip():
                    for item in resp.json().get("items") or []:
                        aid = item.get("id")
                        if aid is not None:
                            try:
                                seen[int(aid)] = None
                            except (TypeError, ValueError):
                                continue
                time.sleep(min(self.sleep_sec, 1.0))
            except Exception:
                continue

        return list(seen.keys())[:limit]

    def fetch_app_basic_info(self, appid: int, max_retries: int = 3) -> dict | None:
        """Fetch basic metadata (including official name) via appdetails?appids=<id>&filters=basic."""
        for attempt in range(max_retries):
            try:
                resp = self.session.get(
                    STORE_APPDETAILS_URL,
                    params={"appids": int(appid), "filters": "basic"},
                    timeout=self.timeout_sec,
                )
            except requests.RequestException:
                if attempt + 1 < max_retries:
                    time.sleep(2.0 * (attempt + 1))
                continue
            if resp.status_code == 429:
                time.sleep(30.0 * (attempt + 1))
                continue
            if resp.status_code >= 500:
                time.sleep(2.0 * (attempt + 1))
                continue
            if resp.status_code != 200 or not resp.text.strip():
                return None
            try:
                payload = resp.json()
            except ValueError:
                return None
            if isinstance(payload, dict):
                entry = payload.get(str(int(appid)))
                if isinstance(entry, dict) and entry.get("success") and isinstance(entry.get("data"), dict):
                    return entry["data"]
                return None
        return None

    def fetch_appdetails(self, appids: Iterable[int], regions: tuple[str, ...] = ("kz", "us")) -> int:
        """Fetch store metadata for each (appid, cc) pair not yet cached."""
        fetched = 0
        for raw_id in appids:
            appid = int(raw_id)
            for cc in regions:
                if self.db.has_store_app(appid, cc):
                    continue
                payload = self._request_appdetails(appid, cc)
                self.db.upsert_store_app(appid, cc, payload)
                fetched += 1
                time.sleep(self.sleep_sec)
        return fetched

    def fetch_prices_batch(self, appids: Iterable[int], cc: str = "us", batch_size: int = 50) -> int:
        """Fetch price_overview in batches (filters=price_overview supports multi-appid requests)."""
        missing = [int(aid) for aid in appids if not self.db.has_store_app(int(aid), cc)]
        fetched = 0
        for start in range(0, len(missing), batch_size):
            chunk = missing[start : start + batch_size]
            payload_map: dict | None = None
            for attempt in range(4):
                try:
                    resp = self.session.get(
                        STORE_APPDETAILS_URL,
                        params={
                            "appids": ",".join(str(a) for a in chunk),
                            "cc": cc,
                            "filters": "price_overview",
                        },
                        timeout=self.timeout_sec,
                    )
                except requests.RequestException:
                    time.sleep(3.0 * (attempt + 1))
                    continue
                if resp.status_code == 429:
                    time.sleep(30.0 * (attempt + 1))
                    continue
                if resp.status_code == 200 and resp.text.strip():
                    try:
                        parsed = resp.json()
                    except ValueError:
                        time.sleep(2.0 * (attempt + 1))
                        continue
                    if isinstance(parsed, dict):
                        payload_map = parsed
                        break
                time.sleep(2.0 * (attempt + 1))

            if payload_map:
                for aid in chunk:
                    item = payload_map.get(str(aid))
                    # Steam returns {"success": True, "data": []} for free/unpriced apps with filters=price_overview.
                    if isinstance(item, dict) and isinstance(item.get("data"), list):
                        item = {"success": item.get("success", False), "data": {}}
                    self.db.upsert_store_app(aid, cc, item if isinstance(item, dict) else None)
                    fetched += 1
            time.sleep(self.sleep_sec)
        return fetched

    def _request_appdetails(self, appid: int, cc: str, max_retries: int = 4) -> dict | None:
        for attempt in range(max_retries):
            try:
                resp = self.session.get(
                    STORE_APPDETAILS_URL,
                    params={"appids": appid, "cc": cc, "l": "english"},
                    timeout=self.timeout_sec,
                )
            except requests.RequestException:
                time.sleep(3.0 * (attempt + 1))
                continue
            if resp.status_code == 429:
                # Store endpoint enforces ~200 req / 5 min; back off substantially on 429.
                time.sleep(30.0 * (attempt + 1))
                continue
            if resp.status_code >= 500:
                time.sleep(3.0 * (attempt + 1))
                continue
            if resp.status_code != 200 or not resp.text.strip():
                time.sleep(2.0 * (attempt + 1))
                continue
            try:
                data = resp.json()
            except ValueError:
                time.sleep(2.0 * (attempt + 1))
                continue
            if isinstance(data, dict):
                return data.get(str(appid))
        return None

    def fetch_review_summaries(self, appids: Iterable[int]) -> int:
        """Fetch total positive/negative review counts for uncached appids."""
        fetched = 0
        for raw_id in appids:
            appid = int(raw_id)
            exists = self.db.conn.execute(
                "SELECT 1 FROM store_reviews WHERE appid = ?", (appid,)
            ).fetchone()
            if exists:
                continue
            summary: dict | None = None
            for attempt in range(3):
                try:
                    resp = self.session.get(
                        STORE_REVIEWS_URL.format(appid=appid),
                        params={
                            "json": 1,
                            "language": "all",
                            "purchase_type": "all",
                            "num_per_page": 0,
                        },
                        timeout=self.timeout_sec,
                    )
                except requests.RequestException:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                if resp.status_code == 429:
                    time.sleep(15.0 * (attempt + 1))
                    continue
                if resp.status_code == 200 and resp.text.strip():
                    try:
                        payload = resp.json()
                    except ValueError:
                        time.sleep(2.0 * (attempt + 1))
                        continue
                    if isinstance(payload, dict) and payload.get("query_summary"):
                        summary = payload["query_summary"]
                        break
                break
            if summary:
                self.db.upsert_store_reviews(appid, summary)
                fetched += 1
            else:
                # Cache empty marker so unavailable/delisted review endpoints are not re-queried.
                self.db.upsert_store_reviews(
                    appid,
                    {
                        "total_positive": 0,
                        "total_negative": 0,
                        "total_reviews": 0,
                        "review_score_desc": "unavailable",
                    },
                )
            time.sleep(max(0.5, self.sleep_sec * 0.5))
        return fetched
