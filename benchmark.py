"""Streaming OpenAI-compatible benchmark, Python 3.10+."""
import argparse
import csv
import json
import os
import statistics
import time
import urllib.request
from pathlib import Path


CASES = [
    {"name": "russian", "prompt": "Назови столицу России. Ответь одним словом.", "expected": "москва"},
    {"name": "reasoning", "prompt": "What is 17 times 23? Answer with the number only.", "expected": "391"},
    {"name": "coding", "prompt": "Return a Python expression for the length of list x. No explanation.", "expected": "len(x)"},
    {"name": "generation", "prompt": "Explain how virtual memory works in detail.", "expected": None},
]


def events(response):
    for line in response:
        line = line.decode("utf-8").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return
        if data:
            yield json.loads(data)


def benchmark(base, model, case, max_tokens=256, timeout=120, usage=True):
    body = {"model": model, "messages": [{"role": "user", "content": case["prompt"]}],
            "stream": True, "temperature": 0, "max_tokens": max_tokens}
    if usage:
        body["stream_options"] = {"include_usage": True}
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    key = os.getenv("OPENAI_API_KEY")
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions",
                                 data=json.dumps(body).encode(), headers=headers)
    start = time.perf_counter()
    first = last = None
    chunks = []
    counts = {}
    timings = {}
    finish = None
    with urllib.request.urlopen(req, timeout=timeout) as response:
        for event in events(response):
            if event.get("error"):
                raise RuntimeError("API returned an error event")
            counts = event.get("usage") or counts
            timings = event.get("timings") or timings
            for choice in event.get("choices", []):
                if choice.get("index", 0) != 0:
                    continue
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta") or {}
                part = delta.get("content") or ""
                if part:
                    now = time.perf_counter()
                    first = now if first is None else first
                    last = now
                    chunks.append(part)
    elapsed = time.perf_counter() - start
    answer = "".join(chunks)
    tokens = counts.get("completion_tokens")
    expected = case.get("expected")
    return {"case": case["name"], "model": model, "latency_s": elapsed,
            "ttft_s": None if first is None else first - start,
            "completion_tokens": tokens, "prompt_tokens": counts.get("prompt_tokens"),
            "end_to_end_tps": tokens / elapsed if tokens is not None and elapsed > 0 else None,
            "server_generation_tps": timings.get("predicted_per_second"),
            "server_prompt_tps": timings.get("prompt_per_second"),
            "finish_reason": finish, "answer": answer,
            "passed": None if expected is None else expected.casefold() in answer.casefold()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--model", required=True)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--timeout", type=float, default=120)
    p.add_argument("--no-usage", action="store_true")
    p.add_argument("--output", type=Path, default=Path("results"))
    a = p.parse_args()
    if min(a.runs, a.max_tokens, a.timeout) <= 0:
        p.error("runs, tokens and timeout must be positive")
    a.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for _ in range(a.runs):
        for case in CASES:
            try:
                row = benchmark(a.base_url, a.model, case, a.max_tokens, a.timeout, not a.no_usage)
            except (OSError, ValueError, RuntimeError) as exc:
                row = {"case": case["name"], "model": a.model, "error": type(exc).__name__}
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    (a.output / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    fields = sorted(set().union(*(row.keys() for row in rows)))
    with (a.output / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for case in CASES:
        group = [r for r in rows if r["case"] == case["name"] and "error" not in r]
        summary[case["name"]] = {"successful": len(group), "errors": a.runs - len(group)}
        for metric in ("ttft_s", "latency_s", "end_to_end_tps", "server_generation_tps", "server_prompt_tps"):
            values = [r[metric] for r in group if r.get(metric) is not None]
            summary[case["name"]][metric + "_median"] = statistics.median(values) if values else None
    (a.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return int(any("error" in row for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
