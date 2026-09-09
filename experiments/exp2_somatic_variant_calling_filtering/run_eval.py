# Copyright The llm-benchmark-experiments Authors
# SPDX-License-Identifier: Apache-2.0

"""Run a prompt variant against a Together AI model over the variant-review benchmark.

One request per candidate, single turn, no tools. **Tool use is disabled by
construction**: this module never passes a `tools` array, so the model has no web
search, no code execution and no access to any variant database -- every call comes
from the evidence block in the prompt plus the model's own knowledge.
`assert_no_tools()` re-checks the request kwargs on every call.

The evidence blocks are read from `data/benchmark_public/examples.jsonl`, which
carries no labels, no coordinates and no sample identity; this script never opens
`data/validation_private/`. Scoring is a separate step.

Output is a resumable JSONL: one line per (model, variant, example_id, repeat) --
re-running skips work already on disk, so an interrupted sweep continues where it
left off.

Credentials come from `TOGETHER_API_KEY`, kept in `~/.config/llm-benchmark/env`.

    . ~/.config/llm-benchmark/env
    python run_eval.py --variant v2_sop --set matched_hard \
        --out data/results/responses_matched_hard.jsonl
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI

from prompts import SYSTEM, VARIANTS, build_prompt

BASE = Path(__file__).resolve().parent
EXAMPLES = BASE / "data" / "benchmark_public" / "examples.jsonl"

BASE_URL = "https://api.together.xyz/v1"
DEFAULT_MODEL = "openai/gpt-oss-120b"
DEFAULT_MAX_TOKENS = 8000
DEFAULT_TEMPERATURE = 0.0

# Together list price per million (input, output) tokens, for the cost lines in the
# logs. A missing entry just disables the estimate.
PRICING = {
    "openai/gpt-oss-20b": (0.05, 0.20),
    "openai/gpt-oss-120b": (0.15, 0.60),
    "Qwen/Qwen3.5-9B": (0.17, 0.25),
    "zai-org/GLM-5.3": (1.40, 4.40),
    "zai-org/GLM-5.3-Flash": (0.15, 0.50),
    "deepseek-ai/DeepSeek-V4-Pro": (1.74, 3.48),
    "deepseek-ai/DeepSeek-V4-Flash-0731": (0.14, 0.28),
    "moonshotai/Kimi-K3": (3.0, 15.0),
}

CALLS = ("VALIDATED_SOMATIC", "NOT_VALIDATED")


class TransientUpstreamError(RuntimeError):
    """The stream ended with no content -- an upstream failure, not a refusal."""


def assert_no_tools(request_kwargs: dict) -> None:
    """Hard guarantee that the benchmark never grants the model tools."""
    for key in ("tools", "tool_choice", "functions", "function_call"):
        if key in request_kwargs:
            raise RuntimeError(
                f"{key!r} must never be set - this benchmark measures review of the "
                "supplied evidence with tool use disabled."
            )


# --------------------------------------------------------------------------- io
def read_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file, transparently accepting a `.gz` alongside or in place of it."""
    if not path.exists() and path.with_suffix(path.suffix + ".gz").exists():
        path = path.with_suffix(path.suffix + ".gz")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_examples(set_name: str | None) -> list[dict]:
    rows = read_jsonl(EXAMPLES)
    if set_name:
        col = f"set_{set_name}"
        if col not in rows[0]:
            sys.exit(f"unknown set {set_name!r}; have "
                     f"{sorted(k[4:] for k in rows[0] if k.startswith('set_'))}")
        rows = [r for r in rows if r[col]]
    return sorted(rows, key=lambda r: r["example_id"])


def done_keys(path: Path) -> set[tuple]:
    if not path.exists():
        return set()
    out = set()
    for r in read_jsonl(path):
        if r.get("error") is None:
            out.add((r["model"], r["variant"], r["example_id"], r.get("repeat", 0)))
    return out


# ------------------------------------------------------------------ model call
def call_model(client: OpenAI, model: str, prompt: str, max_tokens: int,
               temperature: float, seed: int | None) -> dict:
    kwargs = dict(
        model=model,
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=temperature,
        stream=True,
        stream_options={"include_usage": True},
    )
    if seed is not None:
        kwargs["seed"] = seed
    assert_no_tools(kwargs)

    content, reasoning, usage, finish = [], [], None, None
    for chunk in client.chat.completions.create(**kwargs):
        if getattr(chunk, "usage", None):
            usage = chunk.usage
        for choice in chunk.choices or []:
            if choice.finish_reason:
                finish = choice.finish_reason
            delta = choice.delta
            if delta is None:
                continue
            if getattr(delta, "content", None):
                content.append(delta.content)
            if getattr(delta, "reasoning_content", None):
                reasoning.append(delta.reasoning_content)
    text = "".join(content)
    # An empty body is an upstream failure unless the model genuinely stopped or ran
    # out of tokens.  Together signals some server-side failures inside an otherwise
    # 200 stream: finish_reason "error", or no finish_reason and no usage at all.
    # Left alone these record as successful empty responses and are never retried.
    if not text.strip() and finish != "length":
        raise TransientUpstreamError(f"empty stream with finish_reason={finish!r}")
    return dict(
        response=text,
        reasoning_chars=len("".join(reasoning)),
        finish_reason=finish,
        prompt_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
        completion_tokens=getattr(usage, "completion_tokens", None) if usage else None,
    )


# ---------------------------------------------------------------------- parse
_JSON_RE = re.compile(r"\{[^{}]*\}", re.S)


def parse_response(text: str) -> dict:
    """Extract the call and confidence.  Returns `call=None` when unparseable."""
    if not text:
        return dict(call=None, confidence=None, artifact_tags=None, parse_note="empty")
    blob = text.strip()
    blob = re.sub(r"^```(?:json)?\s*|\s*```$", "", blob, flags=re.S).strip()
    candidates = [blob] + _JSON_RE.findall(text)[::-1]
    for c in candidates:
        try:
            obj = json.loads(c)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        call = str(obj.get("call", "")).strip().upper()
        if call not in CALLS:
            continue
        conf = obj.get("confidence")
        try:
            conf = float(conf)
        except (TypeError, ValueError):
            conf = None
        if conf is not None:
            conf = min(100.0, max(0.0, conf))
        tags = obj.get("artifact_tags")
        if not isinstance(tags, list):
            tags = None
        else:
            tags = [str(t).strip().upper() for t in tags]
        return dict(call=call, confidence=conf, artifact_tags=tags, parse_note="json")
    # last resort: an unambiguous mention of exactly one of the two calls
    hits = [c for c in CALLS if c in text.upper()]
    if len(hits) == 1:
        return dict(call=hits[0], confidence=None, artifact_tags=None, parse_note="text_fallback")
    return dict(call=None, confidence=None, artifact_tags=None, parse_note="unparseable")


# ----------------------------------------------------------------------- main
def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", default="v2_sop", choices=sorted(VARIANTS))
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--set", dest="set_name", default="matched_hard")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--repeats", type=int, default=1,
                   help="independent repetitions per example, for run-to-run variance")
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    p.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    examples = load_examples(args.set_name)
    if args.limit:
        examples = examples[: args.limit]
    print(f"{len(examples):,} examples from set {args.set_name!r}, "
          f"{args.repeats} repeat(s), variant {args.variant!r}, model {args.model}")

    if args.dry_run:
        print("\n--- SYSTEM ---\n" + SYSTEM)
        print("\n--- USER (first example) ---\n" + build_prompt(args.variant, examples[0]["evidence"]))
        return 0

    api_key = os.environ.get("TOGETHER_API_KEY")
    if not api_key:
        sys.exit("TOGETHER_API_KEY is not set (. ~/.config/llm-benchmark/env)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    already = done_keys(args.out)
    work = [
        (ex, r)
        for ex in examples
        for r in range(args.repeats)
        if (args.model, args.variant, ex["example_id"], r) not in already
    ]
    print(f"{len(already):,} already on disk, {len(work):,} to run")
    if not work:
        return 0

    client = OpenAI(api_key=api_key, base_url=BASE_URL, max_retries=6, timeout=1800.0)
    lock = threading.Lock()
    fh = args.out.open("a")
    counts = {"ok": 0, "err": 0, "unparsed": 0, "in_tok": 0, "out_tok": 0}
    t0 = time.time()

    def run_one(item):
        ex, repeat = item
        row = dict(model=args.model, variant=args.variant, example_id=ex["example_id"],
                   repeat=repeat, render_version=ex.get("render_version"),
                   temperature=args.temperature, error=None)
        prompt = build_prompt(args.variant, ex["evidence"])
        seed = None if args.seed is None else args.seed + repeat
        for attempt in range(4):
            try:
                row.update(call_model(client, args.model, prompt, args.max_tokens,
                                      args.temperature, seed))
                break
            except TransientUpstreamError as exc:
                if attempt == 3:
                    row["error"] = f"{type(exc).__name__}: {exc}"
                else:
                    time.sleep(2 ** attempt + random.random())
            except Exception as exc:  # noqa: BLE001 - record and move on
                row["error"] = f"{type(exc).__name__}: {exc}"
                break
        if row.get("error") is None:
            row.update(parse_response(row.get("response", "")))
        return row

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(run_one, item) for item in work]
        for i, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            with lock:
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                if row["error"]:
                    counts["err"] += 1
                else:
                    counts["ok"] += 1
                    if row.get("call") is None:
                        counts["unparsed"] += 1
                    counts["in_tok"] += row.get("prompt_tokens") or 0
                    counts["out_tok"] += row.get("completion_tokens") or 0
                if i % 25 == 0 or i == len(futures):
                    rate = i / max(time.time() - t0, 1e-9)
                    msg = (f"  {i}/{len(futures)}  ok={counts['ok']} err={counts['err']} "
                           f"unparsed={counts['unparsed']}  {rate:.1f}/s")
                    price = PRICING.get(args.model)
                    if price:
                        cost = (counts["in_tok"] * price[0] + counts["out_tok"] * price[1]) / 1e6
                        msg += f"  ~${cost:.2f}"
                    print(msg, flush=True)
    fh.close()
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
