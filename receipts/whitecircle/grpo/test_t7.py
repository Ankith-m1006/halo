"""CPU tests of the TRAIN-only transform, budget ceilings, and credential hygiene."""

import copy
import json
import re
import uuid

import pytest
from dotenv import dotenv_values

from receipts.whitecircle.grpo.groups import HERE, build, build_groups
from receipts.whitecircle.grpo.ledger import ModalLedger, WCLedger
from receipts.whitecircle.reward_data import load_reward_groups


def test_all_train_groups():
    groups = build()
    original = load_reward_groups()
    assert len(groups) == 128
    assert sum(len(g["completions"]) for g in groups) == 512
    assert sum(len(set(g["rewards"])) > 1 for g in groups) == 107
    for group, base in zip(groups, original, strict=True):
        assert group["prompt"] == base["prompt"]
        assert group["completions"] == base["completions"]
        for part, exact, wc, reward in zip(
            group["parts"], base["parts"], group["whitecircle"], group["rewards"], strict=True
        ):
            assert part["exact_total"] == exact["total"]
            assert reward == pytest.approx(exact["total"] + 0.3 * (1 - sum(wc["flags"].values()) / 3))
            assert part["total"] == reward


def test_invalid_group_rejected():
    base = load_reward_groups()
    scored = [
        json.loads(line) for line in (HERE.parent / "scored-groups.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    ids = json.loads((HERE.parent / "policy-ids.json").read_text())["groups"]["checker_quality"]
    bad = copy.deepcopy(scored)
    bad[0]["prompt"] = [{"role": "user", "content": "not a TRAIN prompt"}]
    with pytest.raises(ValueError, match="TRAIN group"):
        build_groups(bad, base, ids)
    bad = copy.deepcopy(scored)
    bad[0]["rewards"][0] += 1
    with pytest.raises(ValueError, match="recompute"):
        build_groups(bad, base, ids)


def test_modal_cap_and_durable_reservation():
    path = HERE / f"test-modal-{uuid.uuid4().hex}.json"
    ledger = ModalLedger(path)
    with pytest.raises(ValueError):
        ledger.reserve("long", 2701)
    with pytest.raises(ValueError):
        ledger.reserve("cost", 2305)
    call = ledger.reserve("train", 1800)
    with pytest.raises(ValueError):
        ModalLedger(path).reserve("dev", 600)
    ledger.finish(call, 300, "completed")
    assert ModalLedger(path).reserve("dev", 1800)["reserved_usd"] == pytest.approx(3.125)
    path.unlink()


def test_wc_cap():
    path = HERE / f"test-wc-{uuid.uuid4().hex}.json"
    ledger = WCLedger(path)
    for _ in range(400):
        ledger.reserve("dev", 3)
    with pytest.raises(RuntimeError, match="budget exhausted"):
        WCLedger(path).reserve("dev", 3)
    assert json.loads(path.read_text())["completion_checks"] == 400
    path.unlink()


def test_no_credentials():
    pattern = re.compile(r"(?:hf_|ak-|as-)[A-Za-z0-9_-]{20,}")
    env = HERE.parents[3] / "receipts-work/.env"
    secrets = (
        [
            value
            for key, value in dotenv_values(env).items()
            if value and len(value) >= 16 and ("KEY" in key or "TOKEN" in key or "SECRET" in key)
        ]
        if env.exists()
        else []
    )
    for path in HERE.rglob("*"):
        if path.is_file() and path.suffix in {".py", ".json", ".jsonl", ".txt"} and "__pycache__" not in path.parts:
            content = path.read_text(encoding="utf-8-sig")
            if pattern.search(content) or any(secret in content for secret in secrets):
                pytest.fail(f"Credential-like content in {path.name}", pytrace=False)
