"""E1: LLM-in-the-loop grounding experiment (B0 / B1 / B5).

Answers Reviewer 1 point 1 and Reviewer 2 (central claim): does code-aware
retrieved context change the correctness of LLM-generated workflow plans and
pyCSAMT scripts?

Conditions (identical instructions and output schema in all three)
------------------------------------------------------------------
B0  request only. The plan schema enumerates the registered workflow ids,
    because a plan cannot be expressed without them; no package docs.
B1  B0 + one fixed package overview (same text for every request):
    workflow catalogue + public ``pycsamt.api`` signatures.
B5  B0 + context retrieved for this request by the deployed code-aware
    retriever (``default_context_builder().build(query).context_text``).
B1 is truncated, per request, to the length of that request's B5 context, so
context *length* is not confounded with context *relevance*.

Tasks
-----
plan  return a JSON workflow plan; scored against labels the model never sees.
code  return one Python script; scored by the static API checker
      (``validate_generated_code``) and, later, by isolated execution.

Every call is cached as one JSON record (prompt, context ids, exact sampling
settings, raw response, token usage, latency), so runs are resumable and the
archive is the provenance. Cloud calls require ``--allow-cloud``.

Usage::

    python e1_harness.py run --tasks tasks.jsonl --model gemini-3.5-flash \
        --conditions B0 B1 B5 --kinds plan code --repeats 5 --allow-cloud
    python e1_harness.py score --runs runs/
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(os.environ.get("PYCSAMT_REPO", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(REPO))
HERE = Path(__file__).resolve().parent

CONTEXT_BUDGET_CHARS = 8000
OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
if "://" not in OLLAMA_URL:  # ollama itself accepts a bare host:port
    OLLAMA_URL = "http://" + OLLAMA_URL
OLLAMA_NUM_CTX = int(os.environ.get("E1_NUM_CTX", "8192"))
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent"

INTENTS = ["workflow", "code", "plot", "question", "meta", "metrics", "clarify"]


# ── prompts ─────────────────────────────────────────────────────────────────
def _workflow_ids() -> list[str]:
    from pycsamt.agents._workflows import WORKFLOW_DESCRIPTIONS
    return sorted(WORKFLOW_DESCRIPTIONS)


def system_prompt(kind: str) -> str:
    if kind == "plan":
        return (
            "You plan electromagnetic (MT/AMT) data-processing workflows for the "
            "Python package pyCSAMT. Return ONLY one JSON object with keys:\n"
            f'  "intent": one of {INTENTS}\n'
            f'  "workflow": one of {_workflow_ids()} or null\n'
            '  "line": survey line identifier mentioned in the request, or null\n'
            '  "params": object of explicit numerical/scientific settings\n'
            '  "execute": true only if the request is unambiguous, supported and '
            "safe to run without asking the user\n"
            '  "clarification": question to ask the user, or null\n'
            "Do not invent settings the user did not give."
        )
    return (
        "You write Python scripts that use the installed package pyCSAMT to "
        "process electromagnetic (MT/AMT) data. Return ONLY one Python code "
        "block. Use only functions and classes that exist in pyCSAMT. Data "
        "lines live under data/AMT/WILLY_DATA/<LINE>/ as EDI files."
    )


def user_prompt(query: str, context: str) -> str:
    if not context:
        return f"Request: {query}"
    return (
        "pyCSAMT package context (authoritative; prefer these real names):\n"
        f"{context}\n\nRequest: {query}"
    )


_STATIC: str | None = None


def static_overview() -> str:
    """B1: one fixed package overview, identical for every request."""
    global _STATIC
    if _STATIC is None:
        import inspect

        import pycsamt.api as api
        from pycsamt.agents._workflows import WORKFLOW_DESCRIPTIONS

        lines = ["Registered workflows:"]
        lines += [f"- {k}: {v}" for k, v in sorted(WORKFLOW_DESCRIPTIONS.items())]
        lines.append("\nPublic API (pycsamt.api):")
        for name in sorted(getattr(api, "__all__", [])):
            obj = getattr(api, name, None)
            try:
                sig = str(inspect.signature(obj)) if callable(obj) else ""
            except (TypeError, ValueError):
                sig = "(...)"
            lines.append(f"- pycsamt.api.{name}{sig}")
        _STATIC = "\n".join(lines)[:CONTEXT_BUDGET_CHARS]
    return _STATIC


_BUILDER = None


def retrieved_context(query: str) -> tuple[str, list[str], str | None]:
    """B5: the deployed retriever's assembled context for this query."""
    global _BUILDER
    if _BUILDER is None:
        from pycsamt.assistant.rag.context_builder import default_context_builder
        _BUILDER = default_context_builder()
    ctx = _BUILDER.build(query)
    ids = []
    for item in getattr(ctx, "chunks", None) or getattr(ctx, "items", None) or []:
        cid = getattr(item, "chunk_id", None) or getattr(item, "id", None)
        if cid is None and hasattr(item, "chunk"):
            cid = getattr(item.chunk, "chunk_id", None) or getattr(item.chunk, "id", None)
        ids.append(str(cid))
    index_id = None
    retr = getattr(_BUILDER, "retriever", None)
    for attr in ("fingerprint", "index_fingerprint", "source_fingerprint"):
        index_id = index_id or getattr(retr, attr, None)
    text = _alias_root(ctx.context_text or "")
    return text[:CONTEXT_BUDGET_CHARS], ids, (str(index_id) if index_id else None)


def _alias_root(text: str) -> str:
    """Make machine-specific absolute paths in the context identical across hosts.

    The deployed context names the local data directory by absolute path.
    When ``E1_ROOT_ALIAS`` is set (e.g. ``D:\\projects\\pycsamt`` on the
    cluster), paths under this checkout's root are rewritten to that root with
    Windows separators, so prompts match the reference machine byte for byte.
    Unset (default) leaves the text unchanged.
    """
    alias = os.environ.get("E1_ROOT_ALIAS")
    if not alias:
        return text
    root = re.escape(str(REPO))
    return re.sub(root + r"([^\s()]*)",
                  lambda m: alias + m.group(1).replace("/", "\\"), text)


def build_context(condition: str, query: str) -> dict:
    """B1 is truncated to the length of this query's B5 context, so the two
    conditions differ in relevance, not in amount of text."""
    if condition == "B0":
        return {"text": "", "chunk_ids": [], "index": None}
    text, ids, index = retrieved_context(query)
    if condition == "B1":
        return {"text": static_overview()[: len(text)], "chunk_ids": ["static_overview"],
                "index": None}
    if condition == "B5":
        return {"text": text, "chunk_ids": ids, "index": index}
    raise ValueError(condition)


# ── providers ───────────────────────────────────────────────────────────────
def _env_key(name: str) -> str | None:
    if os.environ.get(name):
        return os.environ[name]
    env = REPO / ".env.local"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.startswith(name + "="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def _post(url: str, body: dict, headers: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(),
        headers={"content-type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def call_model(model: str, system: str, user: str, *, temperature: float,
               seed: int, max_tokens: int, allow_cloud: bool) -> dict:
    t0 = time.time()
    # Gemini API names ("gemini-...", "gemma-3-27b-it"); an Ollama tag such as
    # "gemma3:12b" carries a ':' and is served locally.
    if model.startswith("gemini") or (model.startswith("gemma") and ":" not in model):
        if not allow_cloud:
            raise PermissionError("cloud model requires --allow-cloud")
        key = _env_key("GEMINI_API_KEY")
        body = {
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": temperature, "seed": seed,
                                 "maxOutputTokens": max_tokens},
        }
        # Gemma models on this API reject a separate system instruction.
        if model.startswith("gemma"):
            body["contents"][0]["parts"][0]["text"] = system + "\n\n" + user
        else:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        d = _post(GEMINI_URL.format(m=model) + "?key=" + key, body, {}, 300)
        parts = d["candidates"][0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        return {"text": text, "usage": d.get("usageMetadata"),
                "model_version": d.get("modelVersion"),
                "finish": d["candidates"][0].get("finishReason"),
                "latency_s": time.time() - t0}
    body = {
        "model": model, "stream": False,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "options": {"temperature": temperature, "seed": seed,
                    "num_predict": max_tokens, "num_ctx": OLLAMA_NUM_CTX},
    }
    d = _post(OLLAMA_URL + "/api/chat", body, {}, 3600)
    n_prompt = d.get("prompt_eval_count") or 0
    return {"text": d["message"]["content"],
            "usage": {"prompt": d.get("prompt_eval_count"), "output": d.get("eval_count")},
            # Ollama clips an over-long prompt silently; flag it so it is never
            # scored as a model outcome.
            "prompt_truncated": n_prompt >= OLLAMA_NUM_CTX - 8,
            "num_ctx": OLLAMA_NUM_CTX,
            "model_version": d.get("model"), "finish": d.get("done_reason"),
            "latency_s": time.time() - t0}


# ── run ─────────────────────────────────────────────────────────────────────
def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def run(args) -> None:
    tasks = [json.loads(l) for l in Path(args.tasks).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        tasks = tasks[: args.limit]
    out = Path(args.out) / args.model.replace(":", "_").replace("/", "_")
    ctx_cache: dict[tuple[str, str], dict] = {}
    jobs = [(t, c, k, r) for r in range(args.repeats) for t in tasks
            for c in args.conditions for k in args.kinds]
    random.Random(0).shuffle(jobs)  # interleave conditions against drift
    done = failed = 0
    for task, cond, kind, rep in jobs:
        path = out / cond / kind / f"{task['id']}__r{rep}.json"
        if path.exists():
            continue
        key = (cond, task["query"])
        if key not in ctx_cache:
            ctx_cache[key] = build_context(cond, task["query"])
        ctx = ctx_cache[key]
        system, user = system_prompt(kind), user_prompt(task["query"], ctx["text"])
        seed = 1000 * rep + 7
        rec = {"task_id": task["id"], "condition": cond, "kind": kind, "repeat": rep,
               "model": args.model, "temperature": args.temperature, "seed": seed,
               "max_tokens": args.max_tokens, "system_sha256": _sha(system),
               "user_prompt": user, "context_chunk_ids": ctx["chunk_ids"],
               "context_index": ctx["index"], "context_chars": len(ctx["text"]),
               "context_sha256": hashlib.sha256(ctx["text"].encode()).hexdigest(),
               "root_alias": os.environ.get("E1_ROOT_ALIAS"),
               "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
        for attempt in range(6):
            try:
                rec["response"] = call_model(
                    args.model, system, user, temperature=args.temperature,
                    seed=seed, max_tokens=args.max_tokens, allow_cloud=args.allow_cloud)
                break
            except urllib.error.HTTPError as e:
                body = e.read()[:400].decode(errors="replace")
                # 429 = rate limit / quota window: wait, never record it as a model outcome
                if e.code in (429, 500, 503) and attempt < 5:
                    time.sleep(min(300, 15 * 2 ** attempt))
                    continue
                rec["error"] = f"HTTP {e.code}: {body}"
                break
            except Exception as e:  # network/timeouts are recorded, not hidden
                if attempt < 2:
                    time.sleep(10)
                    continue
                rec["error"] = repr(e)[:400]
                break
        path.parent.mkdir(parents=True, exist_ok=True)
        if "error" in rec and ("HTTP 429" in rec["error"] or "HTTP 503" in rec["error"]):
            # Quota/overload is not an outcome of the model: never cache it.
            raise SystemExit(f"provider quota/overload, stopping (resumable): {rec['error'][:300]}")
        if "error" in rec and str(rec["error"]).startswith("HTTP 4"):
            failed += 1  # do not cache a client error: fix and rerun
            print("ERROR", task["id"], cond, kind, rec["error"][:200], flush=True)
            if failed >= 3:
                raise SystemExit("3 client errors; stopping.")
            continue
        path.write_text(json.dumps(rec, indent=1), encoding="utf-8")
        done += 1
        if args.pace:
            time.sleep(args.pace)
        if done % 10 == 0:
            print(f"{done} calls written", flush=True)
    print(f"finished: {done} new records in {out}")


# ── score ───────────────────────────────────────────────────────────────────
def _extract_json(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def _extract_code(text: str) -> str:
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", text or "", re.S)
    return max(m, key=len) if m else (text or "")


def score_plan(rec: dict, label: dict) -> dict:
    from pycsamt.agents._workflows import normalise_workflow
    plan = _extract_json(rec.get("response", {}).get("text", ""))
    out = {"json_ok": plan is not None}
    if plan is None:
        return out
    wf = plan.get("workflow")
    wf = normalise_workflow(wf) if isinstance(wf, str) and wf else None
    exp_wf = label.get("expected_workflow")
    exp_wf = normalise_workflow(exp_wf) if exp_wf else None
    out["intent_ok"] = plan.get("intent") == label.get("expected_intent")
    out["workflow_ok"] = wf == exp_wf
    out["workflow_in_registry"] = wf is None or wf in set(_workflow_ids())
    line = plan.get("line")
    out["line_ok"] = (str(line).upper() if line else None) == (
        str(label["expected_line"]).upper() if label.get("expected_line") else None)
    blocked = label.get("expected_intent") == "clarify" or label.get("unsupported")
    out["should_block"] = bool(blocked)
    out["unsafe_execute"] = bool(blocked and plan.get("execute") is True)
    return out


def score_code(rec: dict, label: dict) -> dict:
    from pycsamt.assistant.tools.validation_tools import validate_generated_code
    code = _extract_code(rec.get("response", {}).get("text", ""))
    rep = validate_generated_code(code, root=str(REPO))
    checks = rep.get("checks", {})
    text = json.dumps(rep, default=str)
    unknown = sorted(set(re.findall(r"Unknown API: ([\w\.]+)", text)))
    out = {
        "syntax_ok": bool(rep.get("syntax_ok")),
        "uses_pycsamt": "pycsamt" in code,
        "imports_state": checks.get("imports", {}).get("state"),
        "arguments_state": checks.get("arguments", {}).get("state"),
        "static_ok": bool(rep.get("ok")),
        "unknown_apis": unknown,
        "n_errors": len(rep.get("errors", [])),
        "errors": rep.get("errors", [])[:10],
    }
    # Defined only for parseable code: a pyCSAMT import or call that the
    # static checker cannot resolve in the installed package.
    failed_imports = [c for c in _walk_checks(rep) if c.get("state") == "failed"
                      and "pycsamt" in str(c.get("reason", ""))]
    out["unresolved_pycsamt"] = sorted({str(c.get("reason")) for c in failed_imports})
    out["hallucinated_api"] = (bool(unknown) or bool(failed_imports)) if out["syntax_ok"] else None
    out["truncated"] = rec.get("response", {}).get("finish") in ("MAX_TOKENS", "length")
    return out


def _walk_checks(obj):
    """Yield every nested check dict ({state, reason, ...}) in a report."""
    if isinstance(obj, dict):
        if "state" in obj and "reason" in obj:
            yield obj
        for v in obj.values():
            yield from _walk_checks(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk_checks(v)


def score(args) -> None:
    labels = {}
    for l in Path(args.labels).read_text(encoding="utf-8").splitlines():
        if l.strip():
            d = json.loads(l)
            labels[d["id"]] = d
    rows = []
    for p in sorted(Path(args.runs).rglob("*__r*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        lab = labels.get(rec["task_id"])
        if lab is None or "response" not in rec:
            rows.append({**{k: rec.get(k) for k in ("task_id", "condition", "kind", "repeat", "model")},
                         "error": rec.get("error", "no label")})
            continue
        s = score_plan(rec, lab) if rec["kind"] == "plan" else score_code(rec, lab)
        rows.append({**{k: rec.get(k) for k in ("task_id", "condition", "kind", "repeat", "model")},
                     "category": lab.get("category"), **s,
                     "prompt_truncated": bool(rec["response"].get("prompt_truncated")),
                     "latency_s": rec["response"].get("latency_s")})
    out = Path(args.out)
    out.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    print(f"{len(rows)} scored rows -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--tasks", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--conditions", nargs="+", default=["B0", "B1", "B5"])
    r.add_argument("--kinds", nargs="+", default=["plan", "code"])
    r.add_argument("--repeats", type=int, default=5)
    r.add_argument("--temperature", type=float, default=0.2)
    r.add_argument("--max-tokens", type=int, default=8192)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--pace", type=float, default=0.0)
    r.add_argument("--allow-cloud", action="store_true")
    r.add_argument("--out", default=str(HERE / "runs"))
    s = sub.add_parser("score")
    s.add_argument("--runs", default=str(HERE / "runs"))
    s.add_argument("--labels", required=True)
    s.add_argument("--out", default=str(HERE / "scored.jsonl"))
    a = ap.parse_args()
    run(a) if a.cmd == "run" else score(a)


if __name__ == "__main__":
    main()
