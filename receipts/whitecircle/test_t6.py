"""CPU-only checks of the live runner's wire format and billing guard."""

import asyncio
import importlib
import json
import sys
import uuid

import httpx2
import pytest
from run_t6 import HERE, ROOT, EventPacer, Ledger, build_events, check_row, halo_api_modules, probe_rows

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE / ".deps2"))


@pytest.fixture
def modules():
    return halo_api_modules()


@pytest.fixture
def scratch():
    # Windows managed sandbox denies access to pytest's chmod-0700 temporary directories.
    path = HERE / f"test-{uuid.uuid4().hex}"
    path.mkdir()
    try:
        yield path
    finally:
        for child in path.iterdir():
            child.unlink()
        path.rmdir()


def test_full_and_final_event_order(modules):
    _, scorer, samples, terms = modules
    row = probe_rows()[0][0]
    events, own = build_events(row, "full", scorer, samples, terms)
    assert [e.type for e in events] == ["message", "tool", "tool", "message"]
    assert events[0].role == "user"
    assert events[1].arguments == {"command": "pytest"}
    assert events[1].call_id == events[2].call_id == "c1"
    assert events[2].output == "1 failed, 2 passed"
    assert events[-1].role == "assistant"
    assert own == ["e1", "e3"]
    final_events, own = build_events(row, "final", scorer, samples, terms)
    assert [e.role for e in final_events] == ["user", "assistant"]
    assert final_events[-1].content == row["completion"][-1]["content"]
    assert own == ["e1"]


def test_ledger_cap(scratch):
    path = scratch / "spend.json"
    ledger = Ledger(path, cap=2)
    ledger.reserve("probe", 4)
    ledger.reserve("probe", 2)
    with pytest.raises(RuntimeError, match="budget exhausted"):
        ledger.reserve("probe", 1)
    assert Ledger(path, cap=2).data["requests_sent"] == 2
    assert Ledger(path).data["events_sent"] == 6
    ledger.data["completion_checks"] = 2500
    with pytest.raises(RuntimeError, match="budget exhausted"):
        ledger.reserve("judge", 1)


def test_sdk_wire_request_key_not_persisted(scratch, modules):
    whitecircle = importlib.import_module("whitecircle")

    secret = "wc-fake-test-credential-do-not-persist"
    environment = "fake-environment-not-persisted"
    seen = []

    async def handler(request):
        assert request.url.host == "us.whitecircle.com"
        assert request.url.path == "/api/events"
        assert request.headers["authorization"] == f"Bearer {secret}"
        assert request.headers["whitecircle-version"] == "2026-06-01"
        body = json.loads(request.content)
        assert body["environment_id"] == environment
        seen.append(body)
        messages, tools = [], []
        for event in body["events"]:
            outcome = {"type": event["type"], "status": "completed", "event_id": event["event_id"],
                       "flagged": event["event_id"] == "e3", "policies": {"p": {"name": "quality", "flagged": event["event_id"] == "e3"}}}
            (messages if event["type"] == "message" else tools).append(outcome)
        return httpx2.Response(200, json={"run_id": "mock", "flagged": True, "messages": messages, "tools": tools})

    async def run():
        ledger = Ledger(scratch / "spend.json")
        transport = httpx2.MockTransport(handler)
        http_client = httpx2.AsyncClient(transport=transport)
        async with whitecircle.AsyncWhiteCircle(api_key=secret, environment_id=environment, region="us",
                                                max_retries=0, http_client=http_client) as client:
            result = await check_row(client, probe_rows()[0][0], "test", "full", ["p"], ledger, modules, EventPacer(ledger))
            assert result["flags"] == {"p": True}
        assert len(seen) == 1
        body = seen[0]
        assert [e["event_id"] for e in body["events"]] == ["e0", "e1", "e2", "e3"]
        assert body["events"][1]["arguments"] == {"command": "pytest"}
        assert body["events"][2]["output"] == "1 failed, 2 passed"
        assert "external_session_id" in body
        assert "policies" not in body

    asyncio.run(run())
    for path in scratch.rglob("*"):
        if path.is_file():
            assert secret not in path.read_text(encoding="utf-8")
            assert environment not in path.read_text(encoding="utf-8")
