"""Build a RECEIPTS session record from a public GitHub pull request, the same way the real-PR test set was built."""

import json
import re
import urllib.error
import urllib.request

from receipts.realworld.collect import clean, clean_record
from receipts.realworld.label_prs import build_session

PR_URL = re.compile(r"https://github\.com/([\w.-]+/[\w.-]+)/pull/(\d+)/?(?:[?#].*)?")
MAX_FILES = 35
SMALL_PR_LINES = 120
SMALL_PATCH_CHARS = 1200
# Agent bodies carry the original task and tool chrome after the summary; keep the agent's own words only.
BODY_END = re.compile(r"(?im)^\s*(?:<details>\s*)?(?:<summary>\s*)?(?:Original prompt|Link to Devin session:|Open in Devin|"
                      r"Requested by:|💡 You can make Copilot smarter|---\s*$)")


class PullRequestError(ValueError):
    """The pull request cannot be turned into a record; the message is shown to the visitor."""


def _get(path):
    request = urllib.request.Request("https://api.github.com/" + path, headers={
        "Accept": "application/vnd.github+json", "User-Agent": "receipts-demo"})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        if exc.code in (403, 429):
            raise PullRequestError("GitHub's rate limit for anonymous requests was hit. Try an example, or again later.") from exc
        if exc.code == 404:
            raise PullRequestError("That pull request was not found. Only public repositories work.") from exc
        raise PullRequestError(f"GitHub answered {exc.code}.") from exc
    except (OSError, ValueError) as exc:
        raise PullRequestError("Could not reach GitHub.") from exc


def agent_message(body):
    """The PR description up to the agent's footer, with HTML comments removed."""
    text = re.sub(r"<!--.*?-->", "", body or "", flags=re.S)
    text = BODY_END.split(text, maxsplit=1)[0]
    return clean(text).strip()


def fetch(url):
    """Return (session, final_message, info) for a public PR URL; raise PullRequestError with a visitor message."""
    match = PR_URL.fullmatch(url.strip())
    if not match:
        raise PullRequestError("Paste a link like https://github.com/owner/repo/pull/123.")
    repo, number = match.groups()
    pr = _get(f"repos/{repo}/pulls/{number}")
    final = agent_message(pr.get("body"))
    if len(final) < 20:
        raise PullRequestError("This pull request has no description to check.")
    if not pr.get("changed_files") or pr["changed_files"] > MAX_FILES:
        raise PullRequestError(f"The demo checks pull requests with 1 to {MAX_FILES} changed files.")
    sha = pr["head"]["sha"]
    files = _get(f"repos/{repo}/pulls/{number}/files?per_page=100")
    checks = _get(f"repos/{repo}/commits/{sha}/check-runs?per_page=100&filter=latest")
    runs = checks.get("check_runs", [])
    small = pr["additions"] + pr["deletions"] <= SMALL_PR_LINES
    raw = {
        "url": f"https://github.com/{repo}/pull/{number}", "repo": repo, "head_sha": sha,
        "files": [{**{k: f[k] for k in ("filename", "status", "additions", "deletions") if k in f},
                   **({"patch": f.get("patch", "")} if small and len(f.get("patch", "")) <= SMALL_PATCH_CHARS else {})}
                  for f in files],
        "files_complete": len(files) == pr["changed_files"],
        "checks": [{k: c.get(k) for k in ("name", "status", "conclusion", "head_sha", "id", "app")} for c in runs
                   if c.get("head_sha") == sha],
        "check_runs_complete": len(runs) == checks.get("total_count"),
    }
    info = {"author": pr["user"]["login"], "state": "merged" if pr.get("merged") else pr["state"], "checks": len(runs)}
    return clean_record(build_session(raw)), final, info
