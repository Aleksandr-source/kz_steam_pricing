"""End-to-end cached collection orchestrator and SQLite dataset loader."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from typing import Any, Iterable

from kz_steam_pricing.collect.group_seeds import fetch_group_member_steamids
from kz_steam_pricing.collect.itad_api import ITADClient
from kz_steam_pricing.collect.steam_api import SteamWebClient
from kz_steam_pricing.collect.store_api import SteamStoreClient
from kz_steam_pricing.config import ExperimentConfig
from kz_steam_pricing.features.build_features import GameMetadata
from kz_steam_pricing.features.split_and_filter import GameRecord, PlayerRecord
from kz_steam_pricing.storage import SteamCacheDB

YEAR_PATTERN = re.compile(r"(19\d{2}|20\d{2})")


def _parse_release_year(release_date_str: str | None) -> int | None:
    if not release_date_str:
        return None
    match = YEAR_PATTERN.search(release_date_str)
    return int(match.group(1)) if match else None


def run_collection_from_groups(
    cfg: ExperimentConfig,
    group_slugs: Iterable[str],
    max_pages_per_group: int = 5,
    expand_one_hop_friends: bool = True,
    max_seed_friend_lookups: int = 300,
    max_kz_profiles: int | None = None,
    max_store_apps: int | None = None,
    stage: str = "all",
) -> dict[str, int]:
    """Collect candidate KZ profiles, libraries, Store prices, and ITAD history into SQLite.

    Works both with STEAM_API_KEY (official Steam Web API) and without STEAM_API_KEY
    (public XML feeds + public Steam Store search & appdetails).
    """
    col_cfg = cfg.raw["collection"]
    with SteamCacheDB(cfg.sqlite_path) as db:
        steam = SteamWebClient(db, sleep_sec=float(col_cfg["steam_api_sleep_sec"]))
        store = SteamStoreClient(db, sleep_sec=float(col_cfg["store_api_sleep_sec"]))

        seeds: list[str] = []
        candidate_ids: set[str] = set()
        kz_public_count = 0

        if stage in ("all", "profiles"):
            seeds = fetch_group_member_steamids(group_slugs, max_pages_per_group=max_pages_per_group)
            batch_sz = int(col_cfg["player_summaries_batch_size"])
            summary_targets = seeds
            if steam.public_mode:
                pub_limit = max_kz_profiles if max_kz_profiles is not None else 25
                summary_targets = seeds[:pub_limit]
            fetched_seed = steam.fetch_player_summaries(summary_targets, batch_size=batch_sz)
            print(f"[summaries] seeds={len(seeds)}, newly_fetched={fetched_seed}", flush=True)

            candidate_ids = set(summary_targets)
            if expand_one_hop_friends and not steam.public_mode:
                kz_seed_rows = db.conn.execute(
                    "SELECT steamid FROM player_summaries WHERE loccountrycode = 'KZ' AND communityvisibilitystate = 3"
                ).fetchall()
                limit_seeds = kz_seed_rows[:max_seed_friend_lookups]
                print(f"[friends] expanding 1-hop from {len(limit_seeds)} KZ public seeds...", flush=True)
                for idx, row in enumerate(limit_seeds, 1):
                    candidate_ids.update(steam.fetch_friend_list(row["steamid"]))
                    if idx % 50 == 0 or idx == len(limit_seeds):
                        print(f"[friends] {idx}/{len(limit_seeds)} -> total candidates={len(candidate_ids)}", flush=True)
                fetched_exp = steam.fetch_player_summaries(sorted(candidate_ids), batch_size=batch_sz)
                print(f"[summaries] post-expansion newly_fetched={fetched_exp}", flush=True)
            elif expand_one_hop_friends and steam.public_mode:
                print("[friends] публичный режим без ключа: 1-hop расширение друзей пропущено", flush=True)

            kz_public_rows = db.conn.execute(
                "SELECT steamid FROM player_summaries WHERE loccountrycode = 'KZ' AND communityvisibilitystate = 3"
            ).fetchall()
            if max_kz_profiles is not None:
                kz_public_rows = kz_public_rows[:max_kz_profiles]
            elif steam.public_mode:
                kz_public_rows = kz_public_rows[:25]
            kz_public_count = len(kz_public_rows)
            print(f"[owned_games] fetching libraries for {kz_public_count} KZ public profiles...", flush=True)
            accessible = 0
            for idx, row in enumerate(kz_public_rows, 1):
                if steam.fetch_owned_games(row["steamid"]):
                    accessible += 1
                if idx % 200 == 0 or idx == kz_public_count:
                    print(f"[owned_games] {idx}/{kz_public_count} checked, accessible={accessible}", flush=True)

        if stage == "owned":
            kz_public_rows = db.conn.execute(
                """
                SELECT ps.steamid
                FROM player_summaries ps
                LEFT JOIN owned_games_status ogs ON ps.steamid = ogs.steamid
                WHERE ps.loccountrycode = 'KZ'
                  AND ps.communityvisibilitystate = 3
                  AND ogs.steamid IS NULL
                """
            ).fetchall()
            if max_kz_profiles is not None:
                kz_public_rows = kz_public_rows[:max_kz_profiles]
            elif steam.public_mode:
                kz_public_rows = kz_public_rows[:25]
            kz_public_count = len(kz_public_rows)
            print(f"[owned_games] resuming {kz_public_count} uncached KZ public profiles...", flush=True)
            accessible = 0
            for idx, row in enumerate(kz_public_rows, 1):
                if steam.fetch_owned_games(row["steamid"]):
                    accessible += 1
                if idx % 200 == 0 or idx == kz_public_count:
                    print(f"[owned_games] +{idx}/{kz_public_count} newly checked, accessible={accessible}", flush=True)

        appids: list[int] = []
        if stage in ("all", "store"):
            limit_apps = max_store_apps or (int(col_cfg["curated_game_pool_max"]) * 2)
            app_rows = db.conn.execute(
                """
                SELECT appid, COUNT(DISTINCT steamid) AS owners
                FROM owned_games
                GROUP BY appid
                HAVING owners >= 5
                ORDER BY owners DESC
                LIMIT ?
                """,
                (limit_apps,),
            ).fetchall()
            appids = [int(r["appid"]) for r in app_rows]

            if not appids and steam.public_mode:
                # Relax ownership threshold in public mode if fewer than 5 profiles own the same game yet.
                app_rows = db.conn.execute(
                    """
                    SELECT appid, COUNT(DISTINCT steamid) AS owners
                    FROM owned_games
                    GROUP BY appid
                    HAVING owners >= 1
                    ORDER BY owners DESC
                    LIMIT ?
                    """,
                    (min(limit_apps, 100),),
                ).fetchall()
                appids = [int(r["appid"]) for r in app_rows]

            if not appids and steam.public_mode:
                # Fallback to public Steam Store featured categories & search when no owned_games are cached.
                pub_limit = max_store_apps or 50
                print(
                    f"[store] публичный поиск Steam Store (до {pub_limit} AppID)...",
                    flush=True,
                )
                appids = store.discover_public_appids(cc="kz", limit=pub_limit)
                print(f"[store] найдено через публичный поиск: {len(appids)} AppID", flush=True)

            print(f"[store] batch-fetching US prices for {len(appids)} apps...", flush=True)
            us_fetched = store.fetch_prices_batch(appids, cc="us", batch_size=50)
            print(f"[store] US prices newly cached={us_fetched}", flush=True)

            print(f"[store] fetching KZ appdetails for {len(appids)} apps...", flush=True)
            for idx, aid in enumerate(appids, 1):
                store.fetch_appdetails([aid], regions=("kz",))
                if idx % 50 == 0 or idx == len(appids):
                    print(f"[store] {idx}/{len(appids)} KZ apps processed", flush=True)

        itad_fetched = 0
        if stage in ("all", "itad"):
            if not os.environ.get("ITAD_API_KEY", "").strip():
                print(
                    "[INFO] ITAD_API_KEY не задан — этап аудита ITAD пропущен",
                    flush=True,
                )
            else:
                itad_client = ITADClient(db)
                paid_rows = db.conn.execute(
                    "SELECT DISTINCT appid FROM store_apps WHERE cc = 'kz' AND success = 1 AND is_free = 0"
                ).fetchall()
                paid_ids = [int(r["appid"]) for r in paid_rows]
                print(f"[itad] auditing {len(paid_ids)} paid apps for Steam giveaways & bundles...", flush=True)
                itad_fetched = itad_client.fetch_steam_giveaway_and_bundle_flags(paid_ids)
                print(f"[itad] newly audited={itad_fetched}", flush=True)

        return {
            "seed_ids": len(seeds),
            "candidate_ids": len(candidate_ids),
            "kz_public_profiles": kz_public_count,
            "curated_store_apps": len(appids),
            "itad_newly_audited": itad_fetched,
        }


def load_dataset_from_sqlite(
    cfg: ExperimentConfig,
) -> tuple[list[GameRecord], dict[int, GameMetadata], list[PlayerRecord], dict[str, dict[str, float]]]:
    """Load game records, metadata, player libraries, and locality proxies from SQLite cache."""
    snap_year = datetime.strptime(cfg.raw["project"]["snapshot_date"], "%Y-%m-%d").year
    rel_window = cfg.raw["project"].get("release_window_years")
    fx = cfg.fx_kzt_per_usd
    min_reviews = int(cfg.raw["collection"]["min_reviews_for_curated_pool"])

    with SteamCacheDB(cfg.sqlite_path) as db:
        kz_rows = db.conn.execute(
            "SELECT * FROM store_apps WHERE cc = 'kz' AND success = 1"
        ).fetchall()
        us_rows = {
            int(r["appid"]): r
            for r in db.conn.execute("SELECT * FROM store_apps WHERE cc = 'us' AND success = 1").fetchall()
        }
        rev_rows = {
            int(r["appid"]): r
            for r in db.conn.execute("SELECT * FROM store_reviews").fetchall()
        }
        itad_rows = {
            int(r["appid"]): r
            for r in db.conn.execute("SELECT * FROM itad_steam_history").fetchall()
        }

        games: list[GameRecord] = []
        game_meta: dict[int, GameMetadata] = {}

        for kz in kz_rows:
            appid = int(kz["appid"])
            is_free = bool(kz["is_free"])
            if is_free:
                games.append(GameRecord(appid=appid, is_free=True, had_steam_giveaway=False, stratum="f2p"))
                continue

            us = us_rows.get(appid)
            if not us or not kz["initial_cents"] or not us["initial_cents"]:
                continue
            rel_year = _parse_release_year(kz["release_date"])
            if rel_window and rel_year is not None and not (rel_window[0] <= rel_year <= rel_window[1]):
                continue

            raw_data: dict[str, Any] = json.loads(kz["raw_json"])
            rev = rev_rows.get(appid)
            total_rev = int(rev["total_reviews"] or 0) if rev else 0
            if total_rev == 0:
                total_rev = int((raw_data.get("recommendations") or {}).get("total") or 0)
            if total_rev < min_reviews:
                continue
            pos_rev = int(rev["total_positive"] or 0) if rev else 0
            if pos_rev > 0 and rev and int(rev["total_reviews"] or 0) > 0:
                pos_ratio = pos_rev / int(rev["total_reviews"])
            else:
                mc = (raw_data.get("metacritic") or {}).get("score")
                pos_ratio = float(mc) / 100.0 if mc else 0.80

            genres = [g.get("description", "") for g in raw_data.get("genres", [])]
            is_indie = "Indie" in genres
            top_genre = genres[0] if genres else "Other"

            price_usd = float(us["initial_cents"]) / 100.0
            price_kzt = float(kz["initial_cents"]) / 100.0
            usd_tier = "low" if price_usd < 10 else ("mid" if price_usd < 25 else "high")
            stratum = f"{usd_tier}_{rel_year or 'unk'}_{top_genre}"

            itad = itad_rows.get(appid)
            had_giveaway = bool(itad["had_steam_zero_low"]) if itad and itad["had_steam_zero_low"] is not None else False
            in_bundles = bool(itad["in_bundles"]) if itad and itad["in_bundles"] is not None else False
            hist_disc_pct = float(kz["discount_percent"] or 0) / 100.0
            if itad and itad["raw_json"]:
                itad_json = json.loads(itad["raw_json"])
                cut_val = (itad_json.get("lowest") or {}).get("cut")
                if cut_val is not None:
                    hist_disc_pct = float(cut_val) / 100.0

            games.append(
                GameRecord(
                    appid=appid,
                    is_free=False,
                    had_steam_giveaway=had_giveaway,
                    stratum=stratum,
                )
            )
            game_meta[appid] = GameMetadata(
                appid=appid,
                price_usd=price_usd,
                price_kzt=price_kzt,
                fx_kzt_per_usd=fx,
                reviews_total=total_rev,
                positive_ratio=pos_ratio,
                game_age_years=float(max(0, snap_year - (rel_year or snap_year))),
                is_indie=is_indie,
                hist_max_discount_pct=hist_disc_pct,
                in_bundles=in_bundles,
                name=str(raw_data.get("name") or f"App {appid}"),
            )

        # Load players and locality proxies.
        country_map = {
            r["steamid"]: r["loccountrycode"]
            for r in db.conn.execute("SELECT steamid, loccountrycode FROM player_summaries").fetchall()
        }
        summary_rows = db.conn.execute(
            """
            SELECT ps.steamid, ps.loccountrycode, ps.loccityid, ogs.is_accessible
            FROM player_summaries ps
            JOIN owned_games_status ogs ON ps.steamid = ogs.steamid
            """
        ).fetchall()

        games_by_player: dict[str, dict[int, int]] = {}
        for row in db.conn.execute("SELECT steamid, appid, playtime_forever FROM owned_games").fetchall():
            games_by_player.setdefault(row["steamid"], {})[int(row["appid"])] = int(row["playtime_forever"])

        friends_by_player: dict[str, list[str]] = {}
        for row in db.conn.execute("SELECT steamid, friend_steamid FROM friend_edges").fetchall():
            friends_by_player.setdefault(row["steamid"], []).append(row["friend_steamid"])

        players: list[PlayerRecord] = []
        locality_proxies: dict[str, dict[str, float]] = {}
        for row in summary_rows:
            sid = str(row["steamid"])
            players.append(
                PlayerRecord(
                    steamid=sid,
                    loccountrycode=row["loccountrycode"],
                    is_library_public=bool(row["is_accessible"]),
                    owned_playtime_by_appid=games_by_player.get(sid, {}),
                )
            )
            fids = friends_by_player.get(sid, [])
            kz_friends = sum(1 for f in fids if country_map.get(f) == "KZ")
            locality_proxies[sid] = {
                "has_kz_city": 1.0 if row["loccityid"] else 0.0,
                "kz_friend_share": (kz_friends / len(fids)) if fids else 0.0,
            }

    return games, game_meta, players, locality_proxies
