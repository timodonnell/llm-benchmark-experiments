# Copyright The llm-benchmark-experiments Authors
# SPDX-License-Identifier: Apache-2.0

"""Run a prompt variant against a chat model over the ligand-contact eval set.

One request per structure, single turn, no tools. **Tool use is disabled by
construction**: this module never passes a `tools` array, and `assert_no_tools()`
raises if one ever appears. That constraint matters more here than it did in exp1 —
the answer is fully determined by the coordinates in the prompt, so a code interpreter
would solve the task exactly and there would be nothing left to measure. Tools off
*is* the experiment.

Provider-generic by design: any OpenAI-compatible endpoint works via `--provider` or
an explicit `--base-url`, so the same harness runs on Together, OpenRouter, Fireworks
or DeepInfra without a code change.

This keeps the three failure modes exp1 paid for:

* `TransientUpstreamError` — Together signals some server-side failures *inside* an
  otherwise-200 stream (final chunk `finish_reason="error"`, no content, no usage, no
  SDK exception). Left alone these record as successful empty responses and silently
  deflate a model's score.
* `ReasoningBudgetExhausted` — `finish_reason="length"` with empty content means the
  whole budget went on reasoning. That is deterministic in (model, prompt, max_tokens),
  so retrying spends another full budget to fail identically. Never retried; reported
  as its own outcome.
* Temperature in the resume key, so two different decodes cannot merge into one file.

Output is a resumable JSONL, one line per (model, effort, temperature, variant,
pdb_id): re-running skips what is already on disk.

    . ~/.config/llm-benchmark/env
    uv run python run_eval.py --variant v3_criterion_exactN \\
        --out data/responses_dev.jsonl --subset dev
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI

from prompts import MAX_PAYLOAD_TOKENS, SYSTEM, VARIANTS, applicable

# OpenAI-compatible endpoints. `--base-url` / `--api-key-env` override any of these.
PROVIDERS = {
    "together": ("https://api.together.xyz/v1", "TOGETHER_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "fireworks": ("https://api.fireworks.ai/inference/v1", "FIREWORKS_API_KEY"),
    "deepinfra": ("https://api.deepinfra.com/v1/openai", "DEEPINFRA_API_KEY"),
}

DEFAULT_MODEL = "openai/gpt-oss-20b"
DEFAULT_MAX_TOKENS = 32000
# Greedy by default. exp1 established that the provider's nonzero default made runs
# non-reproducible in a way that changed the *diagnostic*, not just the score.
DEFAULT_TEMPERATURE = 0.0

# List price per million (input, output) tokens, for the cost lines. Input dominates
# here — prompts are ~40k tokens and answers are a short residue list — which is the
# opposite of exp1 and the reason --dry-run reports measured rather than estimated
# input tokens. A missing entry just disables the estimate.
PRICING = {
    "openai/gpt-oss-20b": (0.05, 0.20),
    "openai/gpt-oss-120b": (0.15, 0.60),
    "Qwen/Qwen3.5-9B": (0.17, 0.25),
    "Qwen/Qwen3.5-397B-A17B": (0.60, 3.60),
    "moonshotai/Kimi-K3": (3.0, 15.0),
}

DEV_SIZE = 16
DEV_SEED = 20260807


class TransientUpstreamError(RuntimeError):
    """The stream ended without content — an upstream failure, not a refusal."""


class ReasoningBudgetExhausted(RuntimeError):
    """All of `max_tokens` went on reasoning; no answer emitted. Never retried."""


def assert_no_tools(request_kwargs: dict) -> None:
    """Hard guarantee that the benchmark never grants the model tools."""
    for key in ("tools", "tool_choice", "functions", "function_call"):
        if key in request_kwargs:
            raise RuntimeError(
                f"{key!r} must never be set — this benchmark measures in-context "
                "geometric reasoning with tool use disabled. A code interpreter "
                "solves this task exactly and would measure nothing."
            )


def load_eval_set(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as fh:
        return [json.loads(line) for line in fh]


def dev_subset(records: list[dict], n: int = DEV_SIZE, seed: int = DEV_SEED) -> list[dict]:
    """A size-stratified sample: n/4 structures from each prompt-token quartile.

    Stratifying by prompt size keeps the sweep honest — a small structure is a much
    easier geometry problem, so an unstratified 16 would be dominated by the draw.
    """
    ordered = sorted(records, key=lambda r: (r["tok_pdb_coords"], r["pdb_id"]))
    rng = random.Random(seed)
    per = max(1, n // 4)
    chunk = len(ordered) / 4
    picked: list[dict] = []
    for q in range(4):
        lo, hi = int(q * chunk), int((q + 1) * chunk)
        picked += rng.sample(ordered[lo:hi], min(per, hi - lo))
    return sorted(picked, key=lambda r: r["pdb_id"])


def prompt_fingerprint(prompt: str) -> str:
    """Short digest of the exact prompt sent.

    In the resume key so that editing a prompt cannot silently merge old and new
    responses into one file. This is the same lesson temperature taught exp1: the key
    has to name everything that changes what the model was asked, or a re-run quietly
    scores a mixture. It earned its place immediately — the first dev sweep shipped a
    response-format example the model copied 15% of the time, and without this the
    fixed re-run would have skipped every structure as already done.
    """
    return hashlib.sha256(prompt.encode()).hexdigest()[:8]


def key_of(rec: dict, model: str, variant: str, effort: str, temperature: float,
           fingerprint: str) -> str:
    return f"{model}|{effort}|t{temperature}|{variant}|{fingerprint}|{rec['pdb_id']}"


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
                # Together streams gpt-oss's chain of thought as `reasoning`, while
                # other models on OpenAI-compatible endpoints use `reasoning_content`.
                # Reading only the latter records "0 chars of reasoning" on a response
                # that in fact spent its entire budget thinking — which makes a
                # capability limit look like an empty reply. Both are collected.
                for attr in ("reasoning_content", "reasoning"):
                    part = getattr(delta, attr, None)
                    if part:
                        reasoning_parts.append(part)
                        break
            if choice.finish_reason:
                finish_reason = choice.finish_reason
    elapsed = time.time() - t0

    text = "".join(text_parts)
    if not text.strip() and finish_reason == "length":
        raise ReasoningBudgetExhausted(
            f"max_tokens={max_tokens} consumed with no answer emitted "
            f"({sum(len(p) for p in reasoning_parts)} chars of reasoning, {elapsed:.0f}s)"
        )
    if finish_reason == "error" or not text.strip():
        raise TransientUpstreamError(
            f"stream ended with finish_reason={finish_reason!r} and "
            f"{len(text)} chars of content after {elapsed:.0f}s"
        )

    details = getattr(usage, "completion_tokens_details", None)
    prompt_details = getattr(usage, "prompt_tokens_details", None)
    # Together reports reasoning_tokens=0 for gpt-oss even when the whole completion
    # was chain of thought, so `output_tokens` is the only trustworthy count and
    # reasoning volume is tracked by captured characters instead.
    reasoning_tokens = getattr(details, "reasoning_tokens", None) if details else None
    if not reasoning_tokens:
        reasoning_tokens = getattr(usage, "reasoning_tokens", None) or None
    return dict(
        response_text=text,
        reasoning_chars=sum(len(p) for p in reasoning_parts),
        stop_reason=finish_reason,
        input_tokens=getattr(usage, "prompt_tokens", None),
        output_tokens=getattr(usage, "completion_tokens", None),
        reasoning_tokens=reasoning_tokens,
        cached_input_tokens=getattr(prompt_details, "cached_tokens", None)
        if prompt_details else None,
        elapsed_s=round(elapsed, 2),
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--eval-set", type=Path, default=Path("data/eval_set.jsonl.gz"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--provider", default="together", choices=sorted(PROVIDERS),
                    help="Preset base URL + key env var. Overridden by --base-url.")
    ap.add_argument("--base-url", default=None, help="Any OpenAI-compatible endpoint.")
    ap.add_argument("--api-key-env", default=None,
                    help="Environment variable holding the API key.")
    ap.add_argument("--variant", action="append", default=[],
                    help="Prompt variant (repeatable). Default: all variants.")
    ap.add_argument("--subset", choices=["dev", "all"], default="all")
    ap.add_argument("--limit", type=int, default=None, help="First N structures only.")
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    ap.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    ap.add_argument("--reasoning-effort", default=None,
                    choices=["low", "medium", "high"])
    ap.add_argument("--max-payload-tokens", type=int, default=MAX_PAYLOAD_TOKENS,
                    help="Skip (variant, structure) pairs whose payload exceeds this. "
                         "Set to fit the model's context alongside --max-tokens.")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--stream-retries", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true",
                    help="Build prompts, report measured token counts, make no calls.")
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

    jobs = [(v, r) for v in variants for r in records
            if applicable(v, r, args.max_payload_tokens)]
    print(f"[run] {args.model}: {len(records)} structures x {len(variants)} variant(s) "
          f"= {len(jobs)} requests")
    # Coverage is stated, never implied: say which cells are short and why.
    for v in variants:
        n = sum(1 for vv, _ in jobs if vv == v)
        if n < len(records):
            print(f"[run]   {v}: {n}/{len(records)} structures "
                  f"({len(records) - n} skipped — no displacement, or payload over "
                  f"{args.max_payload_tokens} tokens)")

    price_in, price_out = PRICING.get(args.model, (None, None))

    if args.dry_run:
        # Measured, not estimated: input dominates the cost here and every prompt is
        # already frozen, so there is no reason to guess.
        from structures import count_tokens
        totals: dict[str, tuple[int, int]] = {}
        est_in = 0
        for v, r in jobs:
            n = count_tokens(VARIANTS[v].build(r))
            est_in += n
            c, s = totals.get(v, (0, 0))
            totals[v] = (c + 1, s + n)
        # Answers are short; the budget goes on reasoning, which is the unknown.
        est_out = sum(500 + 6000 for _ in jobs)
        for v in sorted(totals):
            c, s = totals[v]
            print(f"[dry-run] {v:24s} {c:4d} prompts, {s/1e6:5.2f}M tok "
                  f"(mean {s/c/1000:.0f}k)")
        line = (f"[dry-run] total {est_in/1e6:.2f}M input tokens, ~{est_out/1e6:.2f}M "
                f"output (incl. a 6k-token reasoning guess per request)")
        if price_in:
            line += (f"\n[dry-run] rough cost at ${price_in}/${price_out} per Mtok: "
                     f"${est_in/1e6*price_in + est_out/1e6*price_out:.2f}")
        print(line)
        return 0

    base_url, key_env = PROVIDERS[args.provider]
    base_url = args.base_url or base_url
    key_env = args.api_key_env or key_env
    api_key = os.environ.get(key_env)
    if not api_key:
        print(f"{key_env} is not set. Run:\n  . ~/.config/llm-benchmark/env",
              file=sys.stderr)
        return 2
    print(f"[run] endpoint {base_url} (key from {key_env})")

    effort_label = args.reasoning_effort or "default"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(args.out)
    jobs = [(v, r) for v, r in jobs
            if key_of(r, args.model, v, effort_label, args.temperature,
                      prompt_fingerprint(VARIANTS[v].build(r))) not in done]
    print(f"[run] {len(done)} already on disk; {len(jobs)} to do")
    if not jobs:
        return 0

    client = OpenAI(api_key=api_key, base_url=base_url, max_retries=6, timeout=1800.0)
    write_lock = threading.Lock()
    totals = {"ok": 0, "err": 0, "in": 0, "out": 0}

    def work(variant: str, rec: dict) -> dict:
        pv = VARIANTS[variant]
        prompt = pv.build(rec)
        row = dict(
            key=key_of(rec, args.model, variant, effort_label, args.temperature,
                       prompt_fingerprint(prompt)),
            prompt_sha=prompt_fingerprint(prompt),
            model=args.model,
            variant=variant,
            effort=effort_label,
            pdb_id=rec["pdb_id"],
            ccd_id=rec["ccd_id"],
            truth=pv.truth,
            n_true_contacts=pv.n_contacts(rec),
            told_n=pv.needs_n,
            n_protein_residues=rec["n_protein_residues"],
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            error=None,
        )
        for attempt in range(args.stream_retries + 1):
            try:
                row.update(call_model(client, model=args.model, prompt=prompt,
                                      max_tokens=args.max_tokens,
                                      temperature=args.temperature,
                                      reasoning_effort=args.reasoning_effort))
                row["error"] = None
                break
            except ReasoningBudgetExhausted as e:
                row["error"] = f"{type(e).__name__}: {e}"
                break
            except TransientUpstreamError as e:
                row["error"] = f"{type(e).__name__}: {e}"
                if attempt < args.stream_retries:
                    time.sleep(2 ** attempt + random.random())
            except Exception as e:  # noqa: BLE001 — one bad structure must not kill the run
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
                print(f"[{n}/{len(jobs)}] {row['pdb_id']} ({row['variant']}): "
                      f"ERROR {row['error'][:140]}")
            else:
                totals["ok"] += 1
                totals["in"] += row.get("input_tokens") or 0
                totals["out"] += row.get("output_tokens") or 0
                print(f"[{n}/{len(jobs)}] {row['pdb_id']} ({row['variant']}) "
                      f"in={row['input_tokens']}tok out={row['output_tokens']}tok "
                      f"(think {row['reasoning_tokens']}) "
                      f"{row['elapsed_s']}s stop={row['stop_reason']}")

    mins = (time.time() - t_start) / 60
    msg = (f"[run] done in {mins:.1f} min: {totals['ok']} ok, {totals['err']} errors; "
           f"{totals['in']/1e3:.0f}k in / {totals['out']/1e3:.0f}k out tokens")
    if price_in:
        msg += f"; cost ~${totals['in']/1e6*price_in + totals['out']/1e6*price_out:.2f}"
    print(msg + f" -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
