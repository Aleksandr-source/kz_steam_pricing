"""CLI entrypoint for config validation, DB init, synthetic benchmark, and artifact export."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from dotenv import load_dotenv

from kz_steam_pricing.config import load_config
from kz_steam_pricing.pipeline.run_experiment import run_experiment_pipeline
from kz_steam_pricing.pipeline.synthetic import generate_synthetic_dataset
from kz_steam_pricing.publish.export_artifacts import export_all_from_summary
from kz_steam_pricing.storage import SteamCacheDB


def _load_steamworks_lookup(csv_path: Path, fx_rate: float):
    tiers: list[tuple[float, float]] = []
    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(row for row in fh if not row.lstrip().startswith("#"))
        for row in reader:
            usd = float(row["usd_base"])
            kzt = float(row["kzt_suggested"])
            tiers.append((usd, kzt / (usd * fx_rate)))
    if not tiers:
        raise ValueError(f"No Steamworks tiers populated in {csv_path}")

    def lookup(price_usd: float) -> float:
        best_usd, best_alpha = min(tiers, key=lambda item: abs(item[0] - price_usd))
        _ = best_usd
        return best_alpha

    return lookup


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="kz-steam-pricing")
    parser.add_argument(
        "--config",
        default="config/experiment.yaml",
        help="Path to experiment YAML configuration.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check-config", help="Validate config invariants and reference paths.")
    sub.add_parser("init-db", help="Initialize local SQLite cache database.")

    syn_p = sub.add_parser("run-synthetic", help="Run full end-to-end synthetic verification benchmark.")
    syn_p.add_argument("--out-dir", default="results/synthetic_demo", help="Output folder.")
    syn_p.add_argument("--players", type=int, default=1600, help="Synthetic player pool size.")
    syn_p.add_argument("--games", type=int, default=480, help="Synthetic paid game pool size.")

    real_p = sub.add_parser("run-sqlite", help="Run experiment on cached SQLite dataset.")
    real_p.add_argument("--out-dir", default="results/experiment", help="Output folder.")

    col_p = sub.add_parser("collect-groups", help="Collect KZ candidates and metadata from public Steam groups.")
    col_p.add_argument("--group", action="append", default=[], help="Steam group slug (repeatable).")
    col_p.add_argument("--max-pages", type=int, default=5, help="Max XML pages per group.")
    col_p.add_argument("--no-friends", action="store_true", help="Disable 1-hop friend expansion.")
    col_p.add_argument("--max-friend-seeds", type=int, default=300, help="Max KZ seeds for 1-hop friend lookup.")
    col_p.add_argument("--max-kz-profiles", type=int, default=None, help="Optional cap on KZ profiles for owned_games.")
    col_p.add_argument("--max-store-apps", type=int, default=None, help="Optional cap on curated apps for Store.")
    col_p.add_argument(
        "--stage",
        choices=["all", "profiles", "owned", "store", "itad"],
        default="all",
        help="Run a specific collection stage.",
    )

    sub.add_parser("db-stats", help="Print current SQLite collection counts.")

    exp_p = sub.add_parser("export-artifacts", help="Export CSV tables, JSON metrics, and Figure 1 PNG.")
    exp_p.add_argument(
        "--summary",
        default="results/experiment/experiment_summary.json",
        help="Path to experiment_summary.json.",
    )
    exp_p.add_argument(
        "--out-dir",
        default="results/experiment",
        help="Output folder.",
    )

    sync_p = sub.add_parser(
        "sync-real-dataset",
        help="Fetch real Steam game names, import 314 games into SQLite, and train models.",
    )
    sync_p.add_argument(
        "--recs-csv",
        default="results/experiment/alpha_recommendations.csv",
        help="Path to alpha_recommendations.csv.",
    )
    sync_p.add_argument(
        "--out-dir",
        default="results/experiment",
        help="Output folder for trained models and artifacts.",
    )
    sync_p.add_argument(
        "--names-only",
        action="store_true",
        help="Only refresh missing/placeholder game names in CSV and SQLite without retraining.",
    )
    sync_p.add_argument(
        "--sleep-sec",
        type=float,
        default=0.35,
        help="Delay in seconds between Steam Store API requests.",
    )
    sync_p.add_argument(
        "--skip-train",
        action="store_true",
        help="Update names and SQLite cache without running model training.",
    )

    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    if args.command == "check-config":
        sw_path = Path(cfg.raw["reference"]["steamworks_tiers_csv"])
        print(f"Config OK | seed={cfg.random_seed} | fx={cfg.fx_kzt_per_usd} KZT/USD")
        print(f"Steamworks reference CSV present: {sw_path.exists()} ({sw_path})")
        return 0

    if args.command == "init-db":
        with SteamCacheDB(cfg.sqlite_path) as db:
            print(f"Initialized SQLite cache at {db.db_path}")
        return 0

    if args.command == "run-synthetic":
        games, game_meta, players, proxies, sw_fn = generate_synthetic_dataset(
            seed=cfg.random_seed,
            n_players=args.players,
            n_paid_games=args.games,
            fx_kzt_per_usd=cfg.fx_kzt_per_usd,
        )
        summary = run_experiment_pipeline(
            games=games,
            game_meta=game_meta,
            players=players,
            locality_proxies=proxies,
            steamworks_alpha_fn=sw_fn,
            cfg=cfg,
            output_dir=args.out_dir,
            is_synthetic=True,
        )
        artifacts = export_all_from_summary(
            Path(args.out_dir) / "experiment_summary.json", args.out_dir
        )
        print(
            f"Synthetic pipeline OK | K={summary['segmentation']['k']} "
            f"| LRT p={summary['logreg_lrt']['p_value']:.3e}"
        )
        print(
            f"Exported: {artifacts['figure']}, {artifacts['model_comparison']}, "
            f"{Path(args.out_dir) / 'mlp_model_bundle.joblib'}"
        )
        return 0

    if args.command == "run-sqlite":
        from kz_steam_pricing.collect.pipeline import load_dataset_from_sqlite

        sw_path = Path(cfg.raw["reference"]["steamworks_tiers_csv"])
        sw_fn = _load_steamworks_lookup(sw_path, cfg.fx_kzt_per_usd)
        games, game_meta, players, proxies = load_dataset_from_sqlite(cfg)
        run_experiment_pipeline(
            games=games,
            game_meta=game_meta,
            players=players,
            locality_proxies=proxies,
            steamworks_alpha_fn=sw_fn,
            cfg=cfg,
            output_dir=args.out_dir,
            is_synthetic=False,
        )
        artifacts = export_all_from_summary(
            Path(args.out_dir) / "experiment_summary.json", args.out_dir
        )
        print(
            f"Real pipeline OK | Exported: {artifacts['figure']}, "
            f"{artifacts['model_comparison']}, {Path(args.out_dir) / 'mlp_model_bundle.joblib'}"
        )
        return 0

    if args.command == "collect-groups":
        from kz_steam_pricing.collect.pipeline import run_collection_from_groups

        stats = run_collection_from_groups(
            cfg=cfg,
            group_slugs=args.group,
            max_pages_per_group=args.max_pages,
            expand_one_hop_friends=not args.no_friends,
            max_seed_friend_lookups=args.max_friend_seeds,
            max_kz_profiles=args.max_kz_profiles,
            max_store_apps=args.max_store_apps,
            stage=args.stage,
        )
        print(f"Collection complete: {stats}")
        return 0

    if args.command == "db-stats":
        with SteamCacheDB(cfg.sqlite_path) as db:
            queries = {
                "player_summaries_total": "SELECT COUNT(*) FROM player_summaries",
                "kz_public_profiles": "SELECT COUNT(*) FROM player_summaries WHERE loccountrycode='KZ' AND communityvisibilitystate=3",
                "owned_games_checked": "SELECT COUNT(*) FROM owned_games_status",
                "owned_games_accessible": "SELECT COUNT(*) FROM owned_games_status WHERE is_accessible=1",
                "owned_games_ge10_any": "SELECT COUNT(*) FROM owned_games_status WHERE is_accessible=1 AND game_count >= 10",
                "unique_appids_owned": "SELECT COUNT(DISTINCT appid) FROM owned_games",
                "store_apps_kz_ok": "SELECT COUNT(*) FROM store_apps WHERE cc='kz' AND success=1",
                "store_apps_us_ok": "SELECT COUNT(*) FROM store_apps WHERE cc='us' AND success=1",
                "store_reviews": "SELECT COUNT(*) FROM store_reviews",
                "itad_audited": "SELECT COUNT(*) FROM itad_steam_history",
            }
            for k, q in queries.items():
                val = db.conn.execute(q).fetchone()[0]
                print(f"{k}: {val}")
        return 0

    if args.command == "export-artifacts":
        artifacts = export_all_from_summary(args.summary, args.out_dir)
        print(
            f"Exported: {artifacts['figure']} and {artifacts['model_comparison']}"
        )
        return 0

    if args.command == "sync-real-dataset":
        from kz_steam_pricing.collect.sync_real import sync_real_dataset

        stats = sync_real_dataset(
            cfg=cfg,
            recs_csv=args.recs_csv,
            out_dir=args.out_dir,
            names_only=args.names_only,
            sleep_sec=args.sleep_sec,
            skip_train=args.skip_train,
        )
        print(f"Sync complete: {stats}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
