"""Resumable Steam Web API client with keyless public XML fallback and rate-limit handling."""

from __future__ import annotations

import os
import time
import xml.etree.ElementTree as ET
from typing import Any, Iterable

import requests

from kz_steam_pricing.storage import SteamCacheDB

STEAM_API_BASE = "https://api.steampowered.com"
STEAM_COMMUNITY_BASE = "https://steamcommunity.com"


def _parse_hours_to_minutes(raw_hours: str | None) -> int:
    if not raw_hours:
        return 0
    cleaned = raw_hours.replace(",", "").strip()
    try:
        return max(0, int(round(float(cleaned) * 60.0)))
    except ValueError:
        return 0


def _infer_country_code_from_location(location: str | None) -> str | None:
    if not location:
        return None
    low = location.strip().lower()
    if "kazakhstan" in low or "казахстан" in low or low == "kz" or low.endswith(", kz"):
        return "KZ"
    return None


class SteamWebClient:
    """Client for GetPlayerSummaries, GetOwnedGames, and GetFriendList with public XML fallback."""

    def __init__(
        self,
        db: SteamCacheDB,
        api_key: str | None = None,
        sleep_sec: float = 0.25,
        timeout_sec: float = 15.0,
    ) -> None:
        self.db = db
        resolved_key = api_key if api_key is not None else os.environ.get("STEAM_API_KEY", "")
        self.api_key = str(resolved_key).strip()
        self.public_mode = not bool(self.api_key)
        self.sleep_sec = sleep_sec
        self.timeout_sec = timeout_sec
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "kz-steam-pricing-research/0.1"})
        if self.public_mode:
            print(
                "[INFO] STEAM_API_KEY не задан — сбор выполняется в публичном режиме без ключа",
                flush=True,
            )

    def _get(self, path: str, params: dict[str, Any], max_retries: int = 3) -> requests.Response:
        query = {**params, "key": self.api_key}
        url = f"{STEAM_API_BASE}{path}"
        resp: requests.Response | None = None
        for attempt in range(max_retries):
            resp = self.session.get(url, params=query, timeout=self.timeout_sec)
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(max(self.sleep_sec, 1.0) * (2**attempt))
                continue
            return resp
        assert resp is not None
        return resp

    def _fetch_public_profile_summary(self, steamid: str) -> dict[str, Any] | None:
        """Fetch public profile metadata via Steam Community XML feed without API key."""
        url = f"{STEAM_COMMUNITY_BASE}/profiles/{steamid}/?xml=1"
        try:
            resp = self.session.get(url, timeout=self.timeout_sec)
            if resp.status_code != 200 or not resp.text.strip():
                return None
            root = ET.fromstring(resp.text)
        except Exception:
            return None

        if root.find("./error") is not None:
            return None

        privacy = (root.findtext("./privacyState") or "").strip().lower()
        location = (root.findtext("./location") or "").strip()
        personaname = (root.findtext("./steamID") or "").strip()
        vis_state = 3 if privacy == "public" else 1
        country_code = _infer_country_code_from_location(location)

        return {
            "steamid": str(steamid),
            "personaname": personaname,
            "communityvisibilitystate": vis_state,
            "loccountrycode": country_code,
            "locstatecode": None,
            "loccityid": 1 if (country_code == "KZ" and "," in location) else None,
            "location": location,
            "source": "public_xml",
        }

    def fetch_player_summaries(self, steamids: Iterable[str], batch_size: int = 100) -> int:
        """Fetch uncached player summaries via Steam Web API or public XML feeds."""
        unique_ids = list(dict.fromkeys(str(sid) for sid in steamids))
        cached = self.db.existing_summary_ids(unique_ids)
        missing = [sid for sid in unique_ids if sid not in cached]

        if self.public_mode:
            fetched_count = 0
            profiles_batch: list[dict[str, Any]] = []
            for sid in missing:
                profile = self._fetch_public_profile_summary(sid)
                if profile is not None:
                    profiles_batch.append(profile)
                    fetched_count += 1
                    if len(profiles_batch) >= 20:
                        self.db.upsert_player_summaries(profiles_batch)
                        profiles_batch.clear()
                time.sleep(max(self.sleep_sec, 0.5))
            if profiles_batch:
                self.db.upsert_player_summaries(profiles_batch)
            return fetched_count

        fetched_count = 0
        for start in range(0, len(missing), batch_size):
            batch = missing[start : start + batch_size]
            resp = self._get(
                "/ISteamUser/GetPlayerSummaries/v0002/",
                {"steamids": ",".join(batch)},
            )
            resp.raise_for_status()
            players = resp.json().get("response", {}).get("players", [])
            if players:
                self.db.upsert_player_summaries(players)
                fetched_count += len(players)
            time.sleep(self.sleep_sec)
        return fetched_count

    def _fetch_owned_games_public(self, steamid: str) -> bool:
        """Fetch public owned games list via Steam Community XML feed without API key."""
        url = f"{STEAM_COMMUNITY_BASE}/profiles/{steamid}/games"
        try:
            resp = self.session.get(
                url,
                params={"tab": "all", "xml": 1},
                timeout=self.timeout_sec,
            )
            if resp.status_code != 200 or not resp.text.strip():
                self.db.upsert_owned_games(steamid, is_accessible=False, games=[])
                return False
            root = ET.fromstring(resp.text)
        except Exception:
            self.db.upsert_owned_games(steamid, is_accessible=False, games=[])
            return False

        if root.find("./error") is not None:
            self.db.upsert_owned_games(steamid, is_accessible=False, games=[])
            return False

        game_nodes = root.findall("./games/game")
        if not game_nodes:
            self.db.upsert_owned_games(steamid, is_accessible=False, games=[])
            return False

        games: list[dict[str, Any]] = []
        for node in game_nodes:
            raw_aid = node.findtext("./appID")
            if not raw_aid or not raw_aid.strip().isdigit():
                continue
            games.append(
                {
                    "appid": int(raw_aid.strip()),
                    "playtime_forever": _parse_hours_to_minutes(node.findtext("./hoursOnRecord")),
                }
            )

        if not games:
            self.db.upsert_owned_games(steamid, is_accessible=False, games=[])
            return False

        self.db.upsert_owned_games(steamid, is_accessible=True, games=games)
        time.sleep(max(self.sleep_sec, 0.5))
        return True

    def fetch_owned_games(self, steamid: str, include_played_free_games: bool = True) -> bool:
        """Fetch owned games for a single profile; returns True if library is accessible."""
        if self.db.has_owned_games_status(steamid):
            row = self.db.conn.execute(
                "SELECT is_accessible FROM owned_games_status WHERE steamid = ?", (steamid,)
            ).fetchone()
            return bool(row and row["is_accessible"])

        if self.public_mode:
            return self._fetch_owned_games_public(steamid)

        resp = self._get(
            "/IPlayerService/GetOwnedGames/v0001/",
            {
                "steamid": steamid,
                "include_appinfo": 0,
                "include_played_free_games": int(include_played_free_games),
                "format": "json",
            },
        )
        if resp.status_code in (401, 403):
            self.db.upsert_owned_games(steamid, is_accessible=False, games=[])
            return False
        resp.raise_for_status()
        body = resp.json().get("response", {})
        games = body.get("games")
        if games is None:
            # Steam returns empty response dict for private game details.
            self.db.upsert_owned_games(steamid, is_accessible=False, games=[])
            return False
        self.db.upsert_owned_games(steamid, is_accessible=True, games=games)
        time.sleep(self.sleep_sec)
        return True

    def fetch_friend_list(self, steamid: str) -> list[str]:
        """Fetch public friend list (1-hop); returns empty list if private, cached empty, or public mode."""
        if self.db.has_friend_status(steamid):
            rows = self.db.conn.execute(
                "SELECT friend_steamid FROM friend_edges WHERE steamid = ?", (steamid,)
            ).fetchall()
            return [r["friend_steamid"] for r in rows]

        if self.public_mode:
            self.db.upsert_friends(steamid, is_accessible=False, friend_ids=[])
            return []

        resp = self._get(
            "/ISteamUser/GetFriendList/v0001/",
            {"steamid": steamid, "relationship": "friend"},
        )
        if resp.status_code in (401, 403, 404):
            self.db.upsert_friends(steamid, is_accessible=False, friend_ids=[])
            return []
        resp.raise_for_status()
        friends = resp.json().get("friendslist", {}).get("friends", [])
        friend_ids = [str(f["steamid"]) for f in friends]
        self.db.upsert_friends(steamid, is_accessible=True, friend_ids=friend_ids)
        time.sleep(self.sleep_sec)
        return friend_ids
