"""Budgeted provider client; never emit request/response errors or credentials."""
import json
import os
import threading
import time
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "r2"
CAPS = {"baseten": 35., "mistral": 10., "openrouter": 4.}
ENDPOINTS = {"baseten": "https://inference.baseten.co/v1", "mistral": "https://api.mistral.ai/v1",
             "openrouter": "https://openrouter.ai/api/v1"}
# Published standard USD per million tokens; charge all input at uncached price.
PRICES = {
    "deepseek-ai/DeepSeek-V4.1-Flash": ("baseten", .30, 1.20),
    "zai-org/GLM-5.3-Flash": ("baseten", .15, .50),
    "zai-org/GLM-5.4": ("baseten", 1.40, 4.40),
    "openai/gpt-oss-120b": ("baseten", .10, .50),
    "moonshotai/Kimi-K3": ("baseten", 3., 15.),
    "devstral-small-latest": ("mistral", .10, .30),
    "devstral-small-2512": ("mistral", .10, .30),
    "devstral-2512": ("mistral", .40, 2.),
    "mistral-medium-latest": ("mistral", 1.50, 7.50),
    "mistral-small-latest": ("mistral", .15, .60),
    "zai-glm-5-3-flash": ("mistral", .15, .50),
    "deepseek-v4-1-flash-1017": ("mistral", .30, 1.20),
    "google/gemma-4-26b-a4b-it": ("openrouter", .09, .30),
}
class ProviderError(Exception):
    pass

def load_keys():
    keys = {}
    env_path = Path(os.environ.get("RECEIPTS_ENV_FILE", ROOT.parents[2] / "receipts-work/.env"))
    if not env_path.exists():
        return keys
    for line in env_path.read_text(encoding="utf-8-sig").splitlines():
        name, sep, value = line.partition("=")
        for provider in CAPS:
            if sep and name.strip().removeprefix("export ") == provider.upper() + "_API_KEY":
                keys[provider] = value.strip().strip('"').strip("'")
    return keys

def safe(value, keys):
    return not any(k and k in value for k in keys.values())

class Client:
    def __init__(self, *, out=None, caps=None, baseten_concurrency=3):
        self.out = OUT if out is None else out
        self.caps = CAPS if caps is None else caps
        self.legacy_ledger = out is None
        self.keys = load_keys()
        self.lock = threading.Lock()
        self.limits = {p: threading.BoundedSemaphore(baseten_concurrency if p=="baseten" else 6) for p in CAPS}
        self.transport_streak=dict.fromkeys(CAPS,0)
        self.open_circuits=set()
        self.out.mkdir(parents=True, exist_ok=True)
        self.path = self.out / "spend.json"
        self.spend = json.loads(self.path.read_text()) if self.path.exists() else {
            p: {"usd": 0., "prompt_tokens": 0, "completion_tokens": 0, "calls": 0,
                "uncertain_usd": 0.} for p in CAPS}
        for p in CAPS:
            entry=self.spend[p]
            # A crashed process may have consumed any in-flight request budget.
            entry["uncertain_usd"] += entry.pop("pending_usd",0.)
            entry["pending_usd"]=0.
        self.reserved = dict.fromkeys(CAPS, 0.)
        self.persist()

    def persist(self):
        raw = json.dumps(self.spend, indent=2)
        for path in ((self.path, ROOT / "out" / "spend.json") if self.legacy_ledger else (self.path,)):
            temp = path.with_suffix(".tmp")
            temp.write_text(raw, encoding="utf-8")
            for attempt in range(4):
                try:
                    temp.replace(path)
                    break
                except PermissionError:
                    if attempt==3:raise
                    time.sleep(.05*(attempt+1))

    def request(self, provider, path, payload=None, uncertain=None):
        if not self.keys.get(provider):
            raise ProviderError(provider + ": missing key")
        req = Request(ENDPOINTS[provider] + path,
                      data=None if payload is None else json.dumps(payload).encode(),
                      headers={"Authorization": "Bearer " + self.keys[provider],
                               "Content-Type": "application/json"})
        for attempt in range(5):
            try:
                with urlopen(req, timeout=45) as response:
                    data=json.loads(response.read())
                with self.lock:
                    self.transport_streak[provider]=0
                return data
            except HTTPError as e:
                status = e.code
                if 500 <= status < 600 and uncertain is not None: uncertain()
                if status != 429 and not 500 <= status < 600:
                    raise ProviderError(f"{provider}: HTTP {status}") from None
                if attempt == 4:
                    raise ProviderError(f"{provider}: HTTP {status} after retries") from None
            except (URLError, TimeoutError, OSError, ValueError):
                if uncertain is not None: uncertain()
                with self.lock:
                    self.transport_streak[provider]+=1
                    if self.transport_streak[provider]>=3:
                        self.open_circuits.add(provider)
                # Unknown outcome: don't retry a potentially billed completion.
                raise ProviderError(provider + ": transport or response failure") from None
            time.sleep(min(30, 3 * 2 ** attempt))
        raise ProviderError(provider + ": retry limit")

    def models(self, provider):
        return [x["id"] for x in self.request(provider, "/models")["data"]]

    def chat(self, model, messages, max_tokens=1500):
        provider, pin, pout = PRICES[model]
        if not safe(json.dumps(messages), self.keys):
            raise ProviderError("credential detected in payload")
        # UTF-8 byte count is a conservative bound for ordinary text tokenization.
        reserve = ((len(json.dumps(messages, ensure_ascii=False).encode()) + 256) * pin
                   + max_tokens * pout) / 1e6
        maximum = 5 * reserve
        with self.lock:
            s = self.spend[provider]
            if provider in self.open_circuits:
                raise ProviderError(provider + ": transport circuit open")
            if s["usd"] + s["uncertain_usd"] + self.reserved[provider] + maximum > self.caps[provider]:
                raise ProviderError(provider + ": budget exhausted")
            self.reserved[provider] += maximum
            s["pending_usd"] = self.reserved[provider]
            self.persist()
        charged = False
        uncertain_attempts = 0
        def mark_uncertain():
            nonlocal uncertain_attempts
            uncertain_attempts += 1
        try:
            payload = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.2}
            if model == "openai/gpt-oss-120b":
                payload["reasoning_effort"] = "low"
            if provider == "openrouter":
                payload["provider"] = {"sort":"throughput","max_price": {"prompt": pin, "completion": pout}}
            with self.limits[provider]:
                with self.lock:
                    if provider in self.open_circuits:
                        raise ProviderError(provider + ": transport circuit open")
                result = self.request(provider, "/chat/completions", payload, mark_uncertain)
            usage = result["usage"]
            a, b = int(usage["prompt_tokens"]), int(usage["completion_tokens"])
            with self.lock:
                s["usd"] += (a * pin + b * pout) / 1e6
                s["prompt_tokens"] += a
                s["completion_tokens"] += b
                s["calls"] += 1
                charged = True
            content = result["choices"][0]["message"]["content"]
            if isinstance(content,list):
                content="".join(x.get("text","") for x in content if isinstance(x,dict) and x.get("type")=="text" and isinstance(x.get("text"),str))
            if not isinstance(content, str) or not content.strip() or not safe(content, self.keys):
                raise ProviderError("invalid or unsafe content")
            return content
        except (KeyError, IndexError, TypeError, ValueError):
            raise ProviderError(provider + ": malformed completion") from None
        finally:
            with self.lock:
                self.reserved[provider] = max(0., self.reserved[provider] - maximum)
                s["pending_usd"] = self.reserved[provider]
                s["uncertain_usd"] += reserve * min(5,uncertain_attempts + (not charged))
                self.persist()
