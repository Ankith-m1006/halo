"""T7-only durable GPU reservations and completion-check ledger."""

import json
import time
from pathlib import Path

from receipts.whitecircle.run_t6 import Ledger, save_json

HERE = Path(__file__).resolve().parent
PRICE = 6.25
CAP = 4.0
WC_CAP = 400


class ModalLedger:
    def __init__(self, path=HERE / "spend.json"):
        self.path = path
        self.data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"cap_usd": CAP, "calls": []}

    def reserve(self, run, timeout):
        if not 1 <= timeout <= 2700:
            raise ValueError("Timeout must be 1..2700 s")
        spent = sum(c.get("estimated_usd", c["reserved_usd"]) for c in self.data["calls"])
        reserved = timeout * PRICE / 3600
        if spent + reserved > CAP:
            raise ValueError("T7 reservation exceeds cap")
        call = {
            "run": run,
            "timeout_seconds": timeout,
            "reserved_usd": reserved,
            "status": "running",
            "started_at_unix": time.time(),
        }
        self.data["calls"].append(call)
        save_json(self.path, self.data)
        return call

    def finish(self, call, elapsed, status):
        call.update(elapsed_wall_seconds=elapsed, estimated_usd=elapsed * PRICE / 3600, status=status)
        save_json(self.path, self.data)


class WCLedger(Ledger):
    def __init__(self, path=HERE / "wc-spend.json"):
        super().__init__(path, cap=WC_CAP)
        self.data["cap"] = WC_CAP
