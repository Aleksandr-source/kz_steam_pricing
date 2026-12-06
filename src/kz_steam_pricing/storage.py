"""SQLite caching layer for resumable, quota-safe Steam and ITAD collection."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Iterable

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS player_summaries (
    steamid TEXT PRIMARY KEY,
    communityvisibilitystate INTEGER,
    loccountrycode TEXT,
    locstatecode TEXT,
    loccityid INTEGER,
    raw_json TEXT NOT NULL,
    fetched_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS owned_games_status (
    steamid TEXT PRIMARY KEY,
    is_accessible INTEGER NOT NULL,
    game_count INTEGER NOT NULL DEFAULT 0,
    fetched_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS owned_games (
    steamid TEXT NOT NULL,
    appid INTEGER NOT NULL,
    playtime_forever INTEGER NOT NULL,
    PRIMARY KEY (steamid, appid)
);

CREATE TABLE IF NOT EXISTS friend_edges (
    steamid TEXT NOT NULL,
    friend_steamid TEXT NOT NULL,
    PRIMARY KEY (steamid, friend_steamid)
);

CREATE TABLE IF NOT EXISTS friend_list_status (
    steamid TEXT PRIMARY KEY,
    is_accessible INTEGER NOT NULL,
    friend_count INTEGER NOT NULL DEFAULT 0,
    fetched_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS store_apps (
    appid INTEGER NOT NULL,
    cc TEXT NOT NULL,
    success INTEGER NOT NULL,
    is_free INTEGER,
    currency TEXT,
    initial_cents INTEGER,
    final_cents INTEGER,
    discount_percent INTEGER,
    release_date TEXT,
    raw_json TEXT NOT NULL,
    fetched_at TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (appid, cc)
);

CREATE TABLE IF NOT EXISTS store_reviews (
    appid INTEGER PRIMARY KEY,
    total_positive INTEGER,
    total_negative INTEGER,
    total_reviews INTEGER,
    review_score_desc TEXT,
    fetched_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS itad_steam_history (
    appid INTEGER PRIMARY KEY,
    itad_id TEXT,
    steam_hist_low_cents INTEGER,
    had_steam_zero_low INTEGER,
    in_bundles INTEGER,
    bundle_count INTEGER,
    raw_json TEXT NOT NULL,
    fetched_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_owned_games_appid ON owned_games(appid);
CREATE INDEX IF NOT EXISTS idx_player_country ON player_summaries(loccountrycode);
"""


class SteamCacheDB:
    """Thin SQLite wrapper ensuring idempotent caching of API responses."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> SteamCacheDB:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def existing_summary_ids(self, steamids: Iterable[str]) -> set[str]:
        ids = list(steamids)
        if not ids:
            return set()
        found: set[str] = set()
        for start in range(0, len(ids), 500):
            chunk = ids[start : start + 500]
            placeholders = ",".join("?" for _ in chunk)
            rows = self.conn.execute(
                f"SELECT steamid FROM player_summaries WHERE steamid IN ({placeholders})",
                chunk,
            ).fetchall()
            found.update(row["steamid"] for row in rows)
        return found

    def upsert_player_summaries(self, profiles: list[dict[str, Any]]) -> None:
        records = [
            (
                str(p["steamid"]),
                p.get("communityvisibilitystate"),
                p.get("loccountrycode"),
                p.get("locstatecode"),
                p.get("loccityid"),
                json.dumps(p, ensure_ascii=False),
            )
            for p in profiles
        ]
        self.conn.executemany(
            """
            INSERT OR REPLACE INTO player_summaries (
                steamid, communityvisibilitystate, loccountrycode,
                locstatecode, loccityid, raw_json
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            records,
        )
        self.conn.commit()

    def has_owned_games_status(self, steamid: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM owned_games_status WHERE steamid = ?", (steamid,)
        ).fetchone()
        return row is not None

    def upsert_owned_games(
        self, steamid: str, is_accessible: bool, games: list[dict[str, Any]]
    ) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO owned_games_status (steamid, is_accessible, game_count)
            VALUES (?, ?, ?)
            """,
            (steamid, int(is_accessible), len(games)),
        )
        if is_accessible and games:
            rows = [
                (steamid, int(g["appid"]), int(g.get("playtime_forever", 0)))
                for g in games
            ]
            self.conn.executemany(
                """
                INSERT OR REPLACE INTO owned_games (steamid, appid, playtime_forever)
                VALUES (?, ?, ?)
                """,
                rows,
            )
        self.conn.commit()

    def has_friend_status(self, steamid: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM friend_list_status WHERE steamid = ?", (steamid,)
        ).fetchone()
        return row is not None

    def upsert_friends(
        self, steamid: str, is_accessible: bool, friend_ids: list[str]
    ) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO friend_list_status (steamid, is_accessible, friend_count)
            VALUES (?, ?, ?)
            """,
            (steamid, int(is_accessible), len(friend_ids)),
        )
        if is_accessible and friend_ids:
            self.conn.executemany(
                "INSERT OR IGNORE INTO friend_edges (steamid, friend_steamid) VALUES (?, ?)",
                [(steamid, fid) for fid in friend_ids],
            )
        self.conn.commit()

    def has_store_app(self, appid: int, cc: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM store_apps WHERE appid = ? AND cc = ?", (appid, cc)
        ).fetchone()
        return row is not None

    def upsert_store_app(self, appid: int, cc: str, payload: dict[str, Any] | None) -> None:
        if not payload or not payload.get("success"):
            self.conn.execute(
                """
                INSERT OR REPLACE INTO store_apps (
                    appid, cc, success, raw_json
                ) VALUES (?, ?, 0, ?)
                """,
                (appid, cc, json.dumps(payload or {}, ensure_ascii=False)),
            )
            self.conn.commit()
            return

        data = payload.get("data", {})
        price = data.get("price_overview") or {}
        release = data.get("release_date") or {}
        self.conn.execute(
            """
            INSERT OR REPLACE INTO store_apps (
                appid, cc, success, is_free, currency,
                initial_cents, final_cents, discount_percent,
                release_date, raw_json
            ) VALUES (?, ?, 1, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                appid,
                cc,
                int(bool(data.get("is_free", False))),
                price.get("currency"),
                price.get("initial"),
                price.get("final"),
                price.get("discount_percent"),
                release.get("date"),
                json.dumps(data, ensure_ascii=False),
            ),
        )
        self.conn.commit()

    def upsert_store_reviews(self, appid: int, summary: dict[str, Any]) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO store_reviews (
                appid, total_positive, total_negative, total_reviews, review_score_desc
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                appid,
                summary.get("total_positive"),
                summary.get("total_negative"),
                summary.get("total_reviews"),
                summary.get("review_score_desc"),
            ),
        )
        self.conn.commit()

    def upsert_itad_history(
        self,
        appid: int,
        itad_id: str | None,
        steam_hist_low_cents: int | None,
        had_steam_zero_low: bool | None,
        in_bundles: bool | None,
        bundle_count: int | None,
        raw_payload: Any,
    ) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO itad_steam_history (
                appid, itad_id, steam_hist_low_cents, had_steam_zero_low,
                in_bundles, bundle_count, raw_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                appid,
                itad_id,
                steam_hist_low_cents,
                None if had_steam_zero_low is None else int(had_steam_zero_low),
                None if in_bundles is None else int(in_bundles),
                bundle_count,
                json.dumps(raw_payload, ensure_ascii=False),
            ),
        )
        self.conn.commit()
