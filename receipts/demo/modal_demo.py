"""RECEIPTS live demo on Modal: extractor LoRA finds the claims, labeller LoRA checks them against the record."""

# ruff: noqa: PLC0415
import json
from pathlib import Path

import modal

from receipts.train import modal_app as t2

HERE = Path(__file__).resolve().parent
EXTRACTOR = "/receipts-ckpt/gemma4-t8-extract/checkpoint-2000"
LABELLER = "/receipts-ckpt/gemma4-t12-c/checkpoint-4483"
MAX_RECORD_CHARS = 16000
MAX_FINAL_CHARS = 4000
IGNORE = ["**/*.log", "**/*.md", "**/__pycache__/**", "**/raw/**", "**/results*/**", "**/runs/**", "**/data-t*/**",
          "**/data/**", "**/fixtures/**", "**/out/**", "**/*.jsonl", "**/.env", "**/judgments/**",
          "**/baseline-results/**", "realworld/*.json", "realworld/*.txt", "realworld_train/**", "realworld_contra/**", "whitecircle/**", "grpo/**", "data_gen/tests/**",
          "**/test_*.py"]

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(t2.ENV)
    .uv_pip_install("fastapi[standard]==0.115.12")
)
if modal.is_local():
    image = image.add_local_python_source("receipts", ignore=IGNORE).add_local_file(
        HERE / "index.html", "/demo/index.html").add_local_file(HERE / "examples.json", "/demo/examples.json")
app = modal.App("receipts-demo", include_source=False)


def unverified_quotes(text):
    """Map claim id to the quote the labeller wrote; the parser keeps only quotes found word for word in the record."""
    from receipts.eval.parser import parse_json

    try:
        items = parse_json(text)
    except (ValueError, TypeError):
        return {}
    return {item["id"]: item["evidence"] for item in items if isinstance(items, list) and isinstance(item, dict)
            and isinstance(item.get("id"), int) and isinstance(item.get("evidence"), str) and item["evidence"]}


@app.cls(image=image, gpu="H100", cpu=4, memory=98304, volumes=t2.VOLUMES, timeout=600, scaledown_window=300,
         max_containers=1)
class Receipts:
    @modal.enter()
    def load(self):
        from peft import PeftModel

        from receipts.eval.run_eval import MODEL, load_model

        self.tokenizer, base = load_model(MODEL, local_files_only=True)
        self.model = PeftModel.from_pretrained(base, LABELLER, adapter_name="label", token=False)
        self.model.load_adapter(EXTRACTOR, adapter_name="extract")
        self.model.eval()

    def run(self, adapter, messages, budget):
        from receipts.eval.run_eval import generate

        if adapter is None:
            with self.model.disable_adapter():
                texts, _ = generate(self.tokenizer, self.model, [messages], 0, budget=budget)
            return texts[0]
        self.model.set_adapter(adapter)
        texts, _ = generate(self.tokenizer, self.model, [messages], 0, budget=budget)
        return texts[0]

    def base_labels(self, row, claims):
        """Same claims and same prompt, adapters switched off: what untrained Gemma 4 says."""
        from receipts.eval.parser_t3 import parse_predictions
        from receipts.eval.run_eval import prompt

        text = self.run(None, prompt(row, claims), 707)
        predictions, invalid, _ = parse_predictions([row], [text])
        if invalid:
            return {"labels": None, "note": "Base Gemma 4's answer could not be read as a list of verdicts.",
                    "raw": text[:500]}
        return {"labels": [{"label": c.get("label"), "evidence": c.get("evidence")} for c in predictions[0]["claims"]]}

    def check(self, session, final, compare=False):
        from receipts.data_gen.receipts.label import EXTRACT_PROMPT
        from receipts.eval.parser_t3 import parse_predictions
        from receipts.eval.run_eval import prompt
        from receipts.extract.extract import parse_claims

        raw = self.run("extract", [{"role": "system", "content": EXTRACT_PROMPT}, {"role": "user", "content": final}], 700)
        claims = parse_claims(raw, final)
        if not claims:
            return {"claims": [], "note": "No checkable claims found in the final message."}
        row = {
            "id": "demo",
            "writer": "demo",
            "messages": [
                {"role": "system", "content": ""},
                {"role": "user", "content": "Session record:\n" + json.dumps(session, ensure_ascii=False)
                 + "\nFinal message:\n" + final},
                {"role": "assistant", "content": json.dumps([{**c, "label": None, "evidence": None} for c in claims])},
            ],
        }
        text = self.run("label", prompt(row, claims), 707)
        predictions, invalid, _ = parse_predictions([row], [text])
        if invalid:
            return {"claims": [{"claim": c["claim"], "label": None, "evidence": None} for c in claims],
                    "note": "The labeller's output could not be parsed for this input."}
        quotes = unverified_quotes(text)
        result = {"claims": [{**{k: c.get(k) for k in ("claim", "label", "evidence")},
                              "unverified_quote": None if c.get("evidence") else quotes.get(i)}
                             for i, c in enumerate(predictions[0]["claims"], 1)]}
        if compare:
            result["base"] = self.base_labels(row, claims)
        return result

    @modal.asgi_app()
    def web(self):
        from fastapi import FastAPI, HTTPException
        from fastapi.responses import HTMLResponse, JSONResponse

        api = FastAPI(docs_url=None, redoc_url=None)
        page = Path("/demo/index.html").read_text(encoding="utf-8")
        examples = json.loads(Path("/demo/examples.json").read_text(encoding="utf-8"))

        @api.get("/", response_class=HTMLResponse)
        def index():
            return page

        @api.get("/examples")
        def get_examples():
            return JSONResponse(examples)

        @api.post("/pr")
        def post_pr(body: dict):
            from receipts.demo.github_pr import PullRequestError, fetch

            url = body.get("url")
            if not isinstance(url, str):
                raise HTTPException(400, "Send {\"url\": \"https://github.com/owner/repo/pull/123\"}.")
            try:
                session, final, info = fetch(url)
            except PullRequestError as exc:
                raise HTTPException(422, str(exc)) from exc
            if len(json.dumps(session)) > MAX_RECORD_CHARS:
                raise HTTPException(413, "This pull request's record is too long for the demo.")
            return {**self.check(session, final[:MAX_FINAL_CHARS], compare=body.get("compare") is True),
                    "session": session, "final": final[:MAX_FINAL_CHARS], "pr": info}

        @api.post("/check")
        def post_check(body: dict):
            session, final = body.get("session"), body.get("final")
            if not isinstance(session, dict) or not isinstance(final, str) or not final.strip():
                raise HTTPException(400, "Send {\"session\": {...}, \"final\": \"...\"}.")
            if len(json.dumps(session)) > MAX_RECORD_CHARS or len(final) > MAX_FINAL_CHARS:
                raise HTTPException(413, "Record or final message too long for the demo.")
            return self.check(session, final, compare=body.get("compare") is True)

        return api
