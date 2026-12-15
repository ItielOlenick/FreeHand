"""The terminal picker offers other connections only before a conversation starts."""
from __future__ import annotations

import json
import threading

import pytest

from freehand import connections, session, ui
from freehand.runtime import copilot
from fake_providers import FakeChat
from repl_driver import Driver, wait_until


def saved_connections():
    session.write_settings({
        "provider": "openai-responses", "auth": "none", "model": "shared",
        "gateway": {"api_base": "https://gateway.example/v1", "api_key_env": "SOURCE_KEY"},
        "request_extra": {"temperature": 0.4}, "max_output_tokens": 800,
        "context_window": 32000, "reasoning_effort": "high",
    })
    cid = connections.mutate({
        "name": "Work service",
        "config": {"provider": "openai-chat", "api_base": "https://work.example/v1", "auth": "none",
                   "model": "work-default", "reasoning_effort": "low",
                   "model_options": {"work-only": {"context_window": 123456}}},
    })["id"]
    connections.mutate({"operation": "models", "id": "current", "models": ["shared", "source-only"]})
    connections.mutate({"operation": "models", "id": cid, "models": ["work-only", "shared"]})
    return cid


def choose(drv, keys):
    drv.send("/model\r")
    wait_until(lambda: drv.app.asking == "Model", timeout=3, what="model picker")
    drv.send(keys)
    wait_until(lambda: drv.app.asking is None and drv.app.prompt.app.is_running,
               timeout=3, what="model choice")


@pytest.mark.parametrize("keys, model", [("work-only\r", "work-only"),
                                        ("Work service\r", "work-only"),
                                        ("shared\x1b[B\r", "shared")])
def test_pick_other_connection_by_model_or_connection_name(tmp_path, monkeypatch, keys, model):
    cid = saved_connections()
    monkeypatch.setattr(ui, "_fetch_models", lambda cfg: pytest.fail("saved lists must not discover"))
    overrides = {"provider": "openai-responses", "api_base": "https://override.example/v1",
                 "model": "shared", "reasoning_effort": "high", "request_extra": {"temperature": 0.9},
                 "context_window": 32000, "bash_timeout_s": 42}
    before = session.create(tmp_path, interactive=True, overrides=overrides)
    drv = Driver(before, tmp_path)
    drv.app.overrides = overrides.copy()
    try:
        # The source override differs from its saved profile: keep the test's source list offline too.
        monkeypatch.setattr(drv.app, "models", lambda: ["shared", "source-only"])
        choose(drv, keys)
        cfg = drv.app.agent.cfg
        assert cfg["connection_id"] == cid and cfg["model"] == model
        assert cfg["provider"] == "openai-chat" and cfg["api_base"] == "https://work.example/v1"
        assert cfg["gateway"] is None and cfg["request_extra"] is None
        assert cfg["reasoning_effort"] == "low" and cfg["max_output_tokens"] is None
        assert cfg["api_key_env"] != "SOURCE_KEY"
        assert cfg["context_window"] == (123456 if model == "work-only" else session.context_window(model))
        assert cfg["bash_timeout_s"] == 42
        assert drv.app.overrides == {"bash_timeout_s": 42}
        assert drv.app.dir != before and not before.exists() and not drv.app.agent.items
        assert json.loads((drv.app.dir / "config.json").read_text())["connection_id"] == cid
        assert session.read_settings()["active_connection"] == cid
        assert session.read_settings()["connections"]["current"]["config"]["model"] == "shared"
        drv.send("/new\r")
        wait_until(lambda: "New session" in drv.out, timeout=3)
        assert drv.app.agent.cfg["connection_id"] == cid and drv.app.agent.cfg["model"] == model
        assert drv.app.agent.cfg["api_base"] == "https://work.example/v1"
    finally:
        drv.quit()


def test_cancel_and_typing_a_model_keep_the_current_connection(tmp_path, monkeypatch):
    saved_connections()
    monkeypatch.setattr(ui, "_fetch_models", lambda cfg: pytest.fail("saved lists must not discover"))
    before = session.create(tmp_path, interactive=True)
    drv = Driver(before, tmp_path)
    try:
        settings = session.settings_path().read_bytes()
        choose(drv, "\x1b")
        assert drv.app.dir == before and session.settings_path().read_bytes() == settings
        choose(drv, "my-unlisted-model\r")
        assert drv.app.dir == before and drv.app.agent.cfg["connection_id"] == "current"
        assert drv.app.agent.cfg["model"] == "my-unlisted-model"
    finally:
        drv.quit()


def test_existing_conversation_never_offers_or_switches_other_connections(tmp_path, monkeypatch):
    cid = saved_connections()
    before = session.create(tmp_path, interactive=True)
    drv = Driver(before, tmp_path)
    try:
        drv.app.agent.items = [{"role": "user", "content": "keep this conversation"}]
        monkeypatch.setattr(drv.app, "other_connection_models", lambda: pytest.fail("session already used"))
        rows = []
        monkeypatch.setattr(drv.app, "select", lambda title, offered, **kw: rows.extend(offered))
        drv.app.command("/model")
        assert [m for m, _ in rows] == ["shared", "source-only"]
        settings = session.settings_path().read_bytes()
        drv.app.switch_connection(cid, "work-only")
        assert drv.app.dir == before and before.exists()
        assert session.settings_path().read_bytes() == settings
    finally:
        drv.quit()


def test_discovery_runs_in_parallel_and_skips_failed_or_unsigned_connections(tmp_path, monkeypatch):
    saved_connections()
    ids = []
    for name in ("First", "Broken", "Last"):
        ids.append(connections.mutate({"name": name, "config": {
            "provider": "openai-chat", "auth": "api_key", "api_base": f"https://{name.lower()}.example/v1",
        }})["id"])
    unsigned = connections.mutate({"name": "Unsigned", "config": {
        "provider": "anthropic", "api_base": "https://api.anthropic.com",
    }})["id"]
    barrier = threading.Barrier(3, timeout=3)
    seen = []

    def discover(cfg):
        assert cfg["connection_id"] != unsigned
        seen.append(cfg.copy())
        barrier.wait()
        if cfg["connection_id"] == ids[1]:
            raise RuntimeError("untrusted service response containing a secret")
        return ["discovered"]

    monkeypatch.setattr(ui, "_fetch_models", discover)
    drv = Driver(session.create(tmp_path, interactive=True), tmp_path)
    try:
        settings = session.settings_path().read_bytes()
        rows = drv.app.other_connection_models()
        assert [(name, model) for _, name, model in rows] == [
            ("Work service", "work-only"), ("Work service", "shared"),
            ("First", "discovered"), ("Last", "discovered"),
        ]
        assert {c["connection_id"] for c in seen} == set(ids)
        assert all(c["gateway"] is None and c["api_key_env"] != "SOURCE_KEY" for c in seen)
        assert session.settings_path().read_bytes() == settings
        assert "secret" not in drv.out
    finally:
        drv.quit()


def test_deleted_connection_is_reported_without_replacing_the_session(tmp_path):
    cid = saved_connections()
    before = session.create(tmp_path, interactive=True)
    drv = Driver(before, tmp_path)
    try:
        connections.mutate({"operation": "delete", "id": cid, "confirm": True})
        drv.app.switch_connection(cid, "work-only")
        assert "Connection not found" in drv.out
        assert drv.app.dir == before and before.exists()
        assert session.read_settings()["active_connection"] == "current"
    finally:
        drv.quit()


def test_signed_in_copilot_is_offered_even_when_current_discovery_returns_nothing(tmp_path, monkeypatch):
    saved_connections()
    monkeypatch.setattr(copilot, "ready", lambda: True)
    monkeypatch.setattr(copilot, "available", lambda: True)
    cid = connections.mutate({"name": "GitHub Copilot", "config": {"provider": "copilot"}})["id"]
    connections.mutate({"operation": "models", "id": cid, "models": ["copilot-only"]})
    drv = Driver(session.create(tmp_path, interactive=True), tmp_path)
    try:
        monkeypatch.setattr(drv.app, "models", lambda: [])
        choose(drv, "copilot-only\r")
        cfg = drv.app.agent.cfg
        assert cfg["connection_id"] == cid and cfg["provider"] == "copilot"
        assert cfg["model"] == "copilot-only" and cfg["auth"] == "auto"
        assert cfg["gateway"] is None and cfg["request_extra"] is None and cfg["max_output_tokens"] is None
    finally:
        drv.quit()


def test_first_message_uses_picked_model_endpoint_and_credential(tmp_path):
    saved_connections()
    srv = FakeChat([{"content": "reply from the selected connection"}])
    drv = None
    try:
        cid = connections.mutate({"name": "Local work", "key": "fake-work-key", "config": {
            "provider": "openai-chat", "api_base": srv.url + "/v1", "auth": "api_key",
        }})["id"]
        connections.mutate({"operation": "models", "id": cid, "models": ["local-work-only"]})
        drv = Driver(session.create(tmp_path, interactive=True), tmp_path)
        choose(drv, "local-work-only\r")
        assert drv.app.agent.cfg["connection_id"] == cid
        drv.turn("hello from the terminal")
        assert "reply from the selected connection" in drv.out
        assert len(srv.requests) == 1 and srv.requests[0]["model"] == "local-work-only"
        assert srv.paths == ["/v1/chat/completions"]
        assert srv.headers[0]["authorization"] == "Bearer fake-work-key"
        assert session.read_settings()["connections"][cid]["config"]["model"] == "local-work-only"
    finally:
        if drv:
            drv.quit()
        srv.close()
