# Copyright The llm-benchmark-experiments Authors
# SPDX-License-Identifier: Apache-2.0

"""Run a prompt variant against a Together AI model over the contact-prediction eval set.

One request per protein, single turn, no tools. **Tool use is disabled by
construction**: this module never passes a `tools` array, so the model has no web
search, no code execution, and no way to run ConFind or a folding model — every
prediction comes from the sequence in the prompt plus the model's own knowledge.
`assert_no_tools()` pins that at import time against accidental regressions.

Together's API is OpenAI-compatible, so any chat model in their catalogue can be
swapped in with `--model` (that is the point of keeping this provider-generic:
Kimi K3 first, other models on the same harness afterwards). Reasoning models
return their chain of thought in a separate `reasoning_content` field; it is
recorded for accounting but never parsed for predictions.

Requests stream (reasoning-heavy responses far exceed a comfortable non-streaming
timeout) and run in a thread pool. Output is a resumable JSONL: one line per
(model, variant, dataset, stem) — re-running skips work already on disk, so an
interrupted sweep continues where it left off.

Credentials come from `TOGETHER_API_KEY`, which lives in
`~/.config/llm-benchmark/env` on this workstation — never in the repo.

    . ~/.config/llm-benchmark/env
    uv run python run_eval.py --variant v4_confind_budget_strategy \
        --out data/responses_dev.jsonl --subset dev
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI

from metrics import MIN_DEG, MIN_SEP
from prompts import SYSTEM, VARIANTS

BASE_URL = "https://api.together.xyz/v1"
DEFAULT_MODEL = "openai/gpt-oss-20b"
DEFAULT_MAX_TOKENS = 32000
# Greedy decoding by default. Together's server-side default temperature is
# nonzero, which made an early run non-reproducible: the *same* prompt on the
# same protein flipped between a genuine prediction and an arithmetic sweep
# across runs (5/15 proteins), so the degeneracy diagnostic was measuring
# sampling noise rather than the prompt. A benchmark needs a fixed decode.
DEFAULT_TEMPERATURE = 0.0

# Together list price per million (input, output) tokens, for the cost lines in
# the logs. Update alongside any new --model; a missing entry just disables the
# cost estimate. Note Qwen3.5-9B-FP8 is not offered serverless (dedicated
# endpoints only), so the unquantised Qwen3.5-9B build is used in its place.
PRICING = {
    "openai/gpt-oss-20b": (0.05, 0.20),
    "openai/gpt-oss-120b": (0.15, 0.60),
    "Qwen/Qwen3.5-9B": (0.17, 0.25),
    "Qwen/Qwen3.5-397B-A17B": (0.60, 3.60),
    "moonshotai/Kimi-K3": (3.0, 15.0),
}

# Number of proteins in the stratified dev subset used for the prompt sweep.
DEV_SIZE = 16
DEV_SEED = 20260730


class TransientUpstreamError(RuntimeError):
    """The stream ended without content — an upstream failure, not a refusal.

    Together signals some server-side failures inside an otherwise-200 stream:
    the final chunk carries `finish_reason="error"` with no content and no usage,
    and the OpenAI client raises nothing. Left alone this records as a successful
    empty response and silently deflates the model's score, so it is promoted to
    an exception here and retried.
    """


class ReasoningBudgetExhausted(RuntimeError):
    """The model spent all of `max_tokens` on reasoning and emitted no answer.

    Signalled by `finish_reason="length"` with empty content. This is a *deterministic*
    property of (model, prompt, max_tokens), not a transient failure — retrying burns
    another full budget and fails identically. Qwen3.5-9B does this on longer proteins,
    where four pointless retries cost ~160k tokens and ~20 minutes each. Kept as its own
    exception so it is never retried, and reported as the distinct capability limit it
    is: the model could not finish thinking inside the budget every model here was given.
    """


def assert_no_tools(request_kwargs: dict) -> None:
    """Hard guarantee that the benchmark never grants the model tools."""
    for key in ("tools", "tool_choice", "functions", "function_call"):
        if key in request_kwargs:
            raise RuntimeError(
                f"{key!r} must never be set — this benchmark measures sequence-only "
                "prediction with tool use disabled."
            )


def load_eval_set(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as fh:
        return [json.loads(line) for line in fh]


def n_true_contacts(rec: dict) -> int:
    """The protein's ground-truth contact count under the scoring criterion.

    Same filter as `metrics.true_matrix` (degree >= 0.001, separation >= 6) over the
    aggregate `all` range. The exact-count prompt variants hand this number to the
    model, which is why it is computed here rather than only at scoring time.
    """
    return sum(1 for i, j, d in rec["contacts"] if d >= MIN_DEG and (j - i) >= MIN_SEP)


def dev_subset(records: list[dict], n: int = DEV_SIZE, seed: int = DEV_SEED) -> list[dict]:
    """A small length-stratified sample: n/4 proteins from each length quartile.

    Stratifying by length keeps the sweep honest — short proteins are much easier,
    so an unstratified sample of 16 would be dominated by whatever the draw gave.
    """
    ordered = sorted(records, key=lambda r: (r["L"], r["dataset"], r["stem"]))
    rng = random.Random(seed)
    per = max(1, n // 4)
    chunk = len(ordered) / 4
    picked: list[dict] = []
    for q in range(4):
        lo, hi = int(q * chunk), int((q + 1) * chunk)
        picked += rng.sample(ordered[lo:hi], min(per, hi - lo))
    return sorted(picked, key=lambda r: (r["dataset"], r["stem"]))


def key_of(rec: dict, model: str, variant: str, effort: str, temperature: float) -> str:
    return f"{model}|{effort}|t{temperature}|{variant}|{rec['dataset']}|{rec['stem']}"


def load_done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done = set()
    with path.open() as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("error") is None and row.get("response_text"):
                done.add(row["key"])
    return done


def call_model(
    client: OpenAI,
    *,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float = DEFAULT_TEMPERATURE,
    reasoning_effort: str | None = None,
) -> dict:
    """One streamed chat completion. Returns text, reasoning, usage, latency."""
    kwargs = dict(
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
        stream=True,
        stream_options={"include_usage": True},
    )
    # gpt-oss exposes a real reasoning knob; models that ignore it are unaffected.
    if reasoning_effort:
        kwargs["reasoning_effort"] = reasoning_effort
    assert_no_tools(kwargs)

    t0 = time.time()
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish_reason = None
    usage = None
    for chunk in client.chat.completions.create(**kwargs):
        if chunk.usage is not None:
            usage = chunk.usage
        for choice in chunk.choices or []:
            delta = choice.delta
            if delta is not None:
                if getattr(delta, "content", None):
                    text_parts.append(delta.content)
                if getattr(delta, "reasoning_content", None):
                    reasoning_parts.append(delta.reasoning_content)
            if choice.finish_reason:
                finish_reason = choice.finish_reason
    elapsed = time.time() - t0

    text = "".join(text_parts)
    if not text.strip() and finish_reason == "length":
        raise ReasoningBudgetExhausted(
            f"max_tokens={max_tokens} consumed with no answer emitted "
            f"({sum(len(p) for p in reasoning_parts)} chars of reasoning, "
            f"{elapsed:.0f}s)"
        )
    if finish_reason == "error" or not text.strip():
        raise TransientUpstreamError(
            f"stream ended with finish_reason={finish_reason!r} and "
            f"{len(text)} chars of content after {elapsed:.0f}s"
        )

    details = getattr(usage, "completion_tokens_details", None)
    prompt_details = getattr(usage, "prompt_tokens_details", None)
    return dict(
        response_text=text,
        reasoning_chars=sum(len(p) for p in reasoning_parts),
        stop_reason=finish_reason,
        input_tokens=getattr(usage, "prompt_tokens", None),
        output_tokens=getattr(usage, "completion_tokens", None),
        reasoning_tokens=getattr(details, "reasoning_tokens", None) if details else None,
        cached_input_tokens=getattr(prompt_details, "cached_tokens", None)
        if prompt_details
        else None,
        elapsed_s=round(elapsed, 2),
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--eval-set", type=Path, default=Path("data/eval_set.jsonl.gz"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help="Together model id, e.g. moonshotai/Kimi-K3.")
    ap.add_argument("--variant", action="append", default=[],
                    help="Prompt variant name (repeatable). Default: all variants.")
    ap.add_argument("--subset", choices=["dev", "all"], default="all")
    ap.add_argument("--limit", type=int, default=None, help="First N proteins only.")
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    ap.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE,
                    help="Decoding temperature; 0.0 (greedy) for reproducibility.")
    ap.add_argument("--reasoning-effort", default=None,
                    choices=["low", "medium", "high"],
                    help="Passed through when the model supports it (gpt-oss does).")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--stream-retries", type=int, default=4,
                    help="Retries for streams that end empty / finish_reason=error.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Build prompts and report token estimates; make no API calls.")
    args = ap.parse_args()

    variants = args.variant or list(VARIANTS)
    for v in variants:
        if v not in VARIANTS:
            print(f"unknown variant {v!r}; known: {sorted(VARIANTS)}", file=sys.stderr)
            return 2

    records = load_eval_set(args.eval_set)
    if args.subset == "dev":
        records = dev_subset(records)
    if args.limit:
        records = records[: args.limit]
    print(f"[run] {args.model}: {len(records)} proteins x {len(variants)} variant(s)")

    jobs = [(v, r) for v in variants for r in records]
    price_in, price_out = PRICING.get(args.model, (None, None))

    if args.dry_run:
        est_in = sum(
            len(VARIANTS[v].build(
                r["seq"],
                n_contacts=n_true_contacts(r) if VARIANTS[v].needs_n_contacts else None))
            for v, r in jobs) / 3.5
        est_out = sum(1.5 * r["L"] * 6 + 6000 for _, r in jobs)
        line = (f"[dry-run] {len(jobs)} requests, ~{est_in/1e3:.0f}k input tokens, "
                f"~{est_out/1e3:.0f}k output tokens (incl. a 6k-token reasoning guess)")
        if price_in:
            line += (f"\n[dry-run] rough cost at ${price_in}/${price_out} per Mtok: "
                     f"${est_in/1e6*price_in + est_out/1e6*price_out:.2f}")
        print(line)
        return 0

    api_key = os.environ.get("TOGETHER_API_KEY")
    if not api_key:
        print("TOGETHER_API_KEY is not set. Run:\n"
              "  . ~/.config/llm-benchmark/env", file=sys.stderr)
        return 2

    effort_label = args.reasoning_effort or "default"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(args.out)
    jobs = [(v, r) for v, r in jobs
            if key_of(r, args.model, v, effort_label, args.temperature) not in done]
    print(f"[run] {len(done)} already on disk; {len(jobs)} to do")
    if not jobs:
        return 0

    client = OpenAI(api_key=api_key, base_url=BASE_URL, max_retries=6, timeout=1800.0)
    write_lock = threading.Lock()
    totals = {"ok": 0, "err": 0, "in": 0, "out": 0}

    def work(variant: str, rec: dict) -> dict:
        pv = VARIANTS[variant]
        n_true = n_true_contacts(rec) if pv.needs_n_contacts else None
        prompt = pv.build(rec["seq"], n_contacts=n_true)
        row = dict(
            key=key_of(rec, args.model, variant, effort_label, args.temperature),
            model=args.model,
            variant=variant,
            effort=effort_label,
            dataset=rec["dataset"],
            stem=rec["stem"],
            L=rec["L"],
            target_budget=(n_true if n_true is not None
                           else pv.target_budget(rec["L"])),
            n_true_contacts=n_true,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            error=None,
        )
        # The OpenAI client retries HTTP-level failures itself; empty-stream
        # failures surface as TransientUpstreamError and are retried here.
        for attempt in range(args.stream_retries + 1):
            try:
                row.update(call_model(client, model=args.model, prompt=prompt,
                                      max_tokens=args.max_tokens,
                                      temperature=args.temperature,
                                      reasoning_effort=args.reasoning_effort))
                row["error"] = None
                break
            except ReasoningBudgetExhausted as e:
                # Deterministic: another attempt spends another full budget for
                # the same outcome. Record it and move on.
                row["error"] = f"{type(e).__name__}: {e}"
                break
            except TransientUpstreamError as e:
                row["error"] = f"{type(e).__name__}: {e}"
                if attempt < args.stream_retries:
                    time.sleep(2 ** attempt + random.random())
            except Exception as e:  # noqa: BLE001 — one bad protein must not kill the run
                row["error"] = f"{type(e).__name__}: {e}"
                break
        return row

    t_start = time.time()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool, \
            args.out.open("a") as out_fh:
        futures = {pool.submit(work, v, r): (v, r) for v, r in jobs}
        for n, fut in enumerate(as_completed(futures), start=1):
            row = fut.result()
            with write_lock:
                out_fh.write(json.dumps(row) + "\n")
                out_fh.flush()
            if row["error"]:
                totals["err"] += 1
                print(f"[{n}/{len(jobs)}] {row['stem']} ({row['variant']}): "
                      f"ERROR {row['error'][:140]}")
            else:
                totals["ok"] += 1
                totals["in"] += row.get("input_tokens") or 0
                totals["out"] += row.get("output_tokens") or 0
                print(f"[{n}/{len(jobs)}] {row['stem']} ({row['variant']}) "
                      f"L={row['L']} out={row['output_tokens']}tok "
                      f"(think {row['reasoning_tokens']}) "
                      f"{row['elapsed_s']}s stop={row['stop_reason']}")

    mins = (time.time() - t_start) / 60
    msg = (f"[run] done in {mins:.1f} min: {totals['ok']} ok, {totals['err']} errors; "
           f"{totals['in']/1e3:.0f}k in / {totals['out']/1e3:.0f}k out tokens")
    if price_in:
        msg += (f"; cost ~${totals['in']/1e6*price_in + totals['out']/1e6*price_out:.2f}")
    print(msg + f" -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
