"""IsThereAnyDeal (ITAD) v2 client for Steam-specific giveaway and bundle auditing."""

from __future__ import annotations

import os
import time
from typing import Any, Iterable

import requests

from kz_steam_pricing.storage import SteamCacheDB

ITAD_API_BASE = "https://api.isthereanydeal.com"


class ITADClient:
    """Queries ITAD strictly for Steam shop historical lows and bundle flags."""

    def __init__(
        self,
        db: SteamCacheDB,
        api_key: str | None = None,
        sleep_sec: float = 0.5,
        timeout_sec: float = 20.0,
    ) -> None:
        self.db = db
        self.api_key = api_key or os.environ.get("ITAD_API_KEY", "")
        if not self.api_key:
            raise ValueError("ITAD_API_KEY is required for ITAD lookups.")
        self.sleep_sec = sleep_sec
        self.timeout_sec = timeout_sec
        self.session = requests.Session()
        self._steam_shop_id: int | None = None

    def get_steam_shop_id(self) -> int:
        """Resolve Steam shop numeric ID dynamically from ITAD /service/shops/v1."""
        if self._steam_shop_id is not None:
            return self._steam_shop_id
        resp = self.session.get(f"{ITAD_API_BASE}/service/shops/v1", timeout=self.timeout_sec)
        resp.raise_for_status()
        for shop in resp.json():
            if str(shop.get("title", "")).strip().lower() == "steam":
                self._steam_shop_id = int(shop["id"])
                return self._steam_shop_id
        raise RuntimeError("Could not resolve Steam shop ID from ITAD /service/shops/v1")

    def lookup_itad_ids(self, appids: Iterable[int]) -> dict[int, str]:
        """Map Steam appids to ITAD game UUIDs via /lookup/id/shop/{shop_id}/v1."""
        shop_id = self.get_steam_shop_id()
        shop_keys = [f"app/{int(aid)}" for aid in appids]
        mapping: dict[int, str] = {}
        for start in range(0, len(shop_keys), 200):
            chunk = shop_keys[start : start + 200]
            resp = self.session.post(
                f"{ITAD_API_BASE}/lookup/id/shop/{shop_id}/v1",
                params={"key": self.api_key},
                json=chunk,
                timeout=self.timeout_sec,
            )
            resp.raise_for_status()
            data: dict[str, str | None] = resp.json()
            for key, itad_id in data.items():
                if itad_id:
                    appid = int(key.split("/", 1)[1])
                    mapping[appid] = itad_id
            time.sleep(self.sleep_sec)
        return mapping

    def fetch_steam_giveaway_and_bundle_flags(self, appids: Iterable[int]) -> int:
        """Fetch Steam-only store low and bundle counts for uncached target appids."""
        uncached = []
        for raw_id in appids:
            aid = int(raw_id)
            row = self.db.conn.execute(
                "SELECT 1 FROM itad_steam_history WHERE appid = ?", (aid,)
            ).fetchone()
            if row is None:
                uncached.append(aid)

        if not uncached:
            return 0

        steam_shop_id = self.get_steam_shop_id()
        id_map = self.lookup_itad_ids(uncached)
        reverse_map = {itad_id: aid for aid, itad_id in id_map.items()}
        itad_ids = list(id_map.values())

        fetched = 0
        for start in range(0, len(itad_ids), 200):
            chunk = itad_ids[start : start + 200]
            resp = self.session.post(
                f"{ITAD_API_BASE}/games/overview/v2",
                params={"key": self.api_key, "shops": str(steam_shop_id)},
                json=chunk,
                timeout=self.timeout_sec,
            )
            resp.raise_for_status()
            payload: dict[str, Any] = resp.json()
            for item in payload.get("prices", []):
                itad_id = item.get("id")
                appid = reverse_map.get(itad_id)
                if appid is None:
                    continue
                lowest = item.get("lowest") or {}
                price_obj = lowest.get("price") or {}
                amount_int = price_obj.get("amountInt")
                cut_val = lowest.get("cut")
                bundled_cnt = int(item.get("bundled") or 0)
                had_zero = (
                    None
                    if amount_int is None and cut_val is None
                    else ((amount_int is not None and int(amount_int) == 0) or cut_val == 100)
                )
                self.db.upsert_itad_history(
                    appid=appid,
                    itad_id=itad_id,
                    steam_hist_low_cents=amount_int,
                    had_steam_zero_low=had_zero,
                    in_bundles=bundled_cnt > 0,
                    bundle_count=bundled_cnt,
                    raw_payload=item,
                )
                fetched += 1
            time.sleep(self.sleep_sec)

        # Record explicit missing marker for appids absent from ITAD lookup so they aren't re-queried.
        for aid in uncached:
            if aid not in id_map:
                self.db.upsert_itad_history(
                    appid=aid,
                    itad_id=None,
                    steam_hist_low_cents=None,
                    had_steam_zero_low=None,
                    in_bundles=None,
                    bundle_count=None,
                    raw_payload={"not_found_in_itad": True},
                )
        return fetched
