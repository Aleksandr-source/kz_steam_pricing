"""Tests for keyless Steam collection, real dataset sync helpers, and Streamlit AppTest UI checks."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

from kz_steam_pricing.collect.steam_api import (
    SteamWebClient,
    _infer_country_code_from_location,
    _parse_hours_to_minutes,
)
from kz_steam_pricing.collect.sync_real import (
    is_placeholder_name,
    update_alpha_recommendations_names,
)
from kz_steam_pricing.storage import SteamCacheDB


def test_steam_web_client_keyless_public_mode(capsys) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "cache.sqlite"
        with patch.dict(os.environ, {"STEAM_API_KEY": ""}, clear=False):
            with SteamCacheDB(db_path) as db:
                client = SteamWebClient(db, sleep_sec=0.0)
                assert client.public_mode is True
                captured = capsys.readouterr().out
                assert "[INFO] STEAM_API_KEY не задан — сбор выполняется в публичном режиме без ключа" in captured

                # Mock public profile XML response
                profile_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
                <profile>
                    <steamID64>76561198000000001</steamID64>
                    <steamID><![CDATA[KZPlayer]]></steamID>
                    <privacyState>public</privacyState>
                    <location>Almaty, Kazakhstan</location>
                </profile>"""
                mock_prof_resp = MagicMock(status_code=200, text=profile_xml)
                client.session.get = MagicMock(return_value=mock_prof_resp)
                fetched = client.fetch_player_summaries(["76561198000000001"])
                assert fetched == 1
                row = db.conn.execute(
                    "SELECT loccountrycode, communityvisibilitystate FROM player_summaries WHERE steamid = ?",
                    ("76561198000000001",),
                ).fetchone()
                assert row["loccountrycode"] == "KZ"
                assert row["communityvisibilitystate"] == 3

                # Mock public owned games XML response
                games_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
                <gamesList>
                    <games>
                        <game><appID>220</appID><hoursOnRecord>12.5</hoursOnRecord></game>
                        <game><appID>400</appID><hoursOnRecord>3.0</hoursOnRecord></game>
                    </games>
                </gamesList>"""
                mock_games_resp = MagicMock(status_code=200, text=games_xml)
                client.session.get = MagicMock(return_value=mock_games_resp)
                ok = client.fetch_owned_games("76561198000000001")
                assert ok is True
                owned = db.conn.execute(
                    "SELECT appid, playtime_forever FROM owned_games WHERE steamid = ? ORDER BY appid",
                    ("76561198000000001",),
                ).fetchall()
                assert [(r["appid"], r["playtime_forever"]) for r in owned] == [(220, 750), (400, 180)]

                # Friend list degrades cleanly in public mode
                assert client.fetch_friend_list("76561198000000001") == []


def test_steam_web_client_with_api_key_uses_official_mode(capsys) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "cache.sqlite"
        with SteamCacheDB(db_path) as db:
            client = SteamWebClient(db, api_key="TEST_KEY_123", sleep_sec=0.0)
            assert client.public_mode is False
            assert "публичном режиме" not in capsys.readouterr().out


def test_public_xml_parsing_helpers() -> None:
    assert _parse_hours_to_minutes("1,234.5") == 74070
    assert _parse_hours_to_minutes("") == 0
    assert _infer_country_code_from_location("Astana, Kazakhstan") == "KZ"
    assert _infer_country_code_from_location("Berlin, Germany") is None


def test_update_alpha_recommendations_preserves_calculated_columns() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = Path(tmpdir) / "alpha_recommendations.csv"
        orig = pd.DataFrame(
            [
                {"appid": 220, "price_usd": 9.99, "alpha_obs": 0.63, "alpha_mid": 0.75},
                {"appid": 400, "price_usd": 9.99, "alpha_obs": 0.63, "alpha_mid": 0.75},
            ]
        )
        orig.to_csv(csv_path, index=False)

        assert is_placeholder_name("App 220") is True
        assert is_placeholder_name("Half-Life 2") is False

        updated_df, n_updated = update_alpha_recommendations_names(
            csv_path,
            {220: {"name": "Half-Life 2"}, 400: {"name": "Portal"}},
        )
        assert n_updated == 2
        assert list(updated_df.columns) == ["appid", "name", "price_usd", "alpha_obs", "alpha_mid"]
        assert updated_df.loc[updated_df["appid"] == 220, "name"].iloc[0] == "Half-Life 2"
        assert updated_df.loc[updated_df["appid"] == 400, "name"].iloc[0] == "Portal"
        assert float(updated_df.loc[updated_df["appid"] == 220, "alpha_mid"].iloc[0]) == 0.75


def test_streamlit_app_renders_cleanly_with_apptest() -> None:
    from streamlit.testing.v1 import AppTest

    repo_root = Path(__file__).resolve().parents[1]
    at = AppTest.from_file(str(repo_root / "app.py"), default_timeout=30)
    at.run()

    assert not at.exception, f"AppTest raised exception: {at.exception}"

    # Verify sidebar button for updating Steam game names exists
    sidebar_labels = [btn.label for btn in at.sidebar.button]
    assert "Обновить названия игр из Steam" in sidebar_labels

    # Verify header markdown contains clean unindented HTML (no 4+ leading spaces triggering code blocks)
    all_md = [m.value for m in at.markdown]
    for md_txt in all_md:
        if "<div" in md_txt or "<style>" in md_txt:
            for line in md_txt.splitlines():
                assert not line.startswith("    "), f"Indented HTML line could render as code block: {line!r}"

    header_blocks = [txt for txt in all_md if '<div class="app-header">' in txt]
    assert header_blocks, "Header HTML block missing"
    assert "KZ Steam Pricing AI" in header_blocks[0]
    assert "app-subtitle-pill" in header_blocks[0]

    # Verify CSS contains white-space: nowrap on title and 1.35rem on compact MLPClassifier card
    css_blocks = [txt for txt in all_md if "<style>" in txt]
    assert css_blocks
    assert "white-space: nowrap" in css_blocks[0]
    assert "1.35rem" in css_blocks[0]
    assert any("metric-value-compact" in txt and "MLPClassifier" in txt for txt in all_md)
