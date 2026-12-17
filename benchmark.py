"""Streaming OpenAI-compatible benchmark, Python 3.10+."""
import argparse
import csv
import json
import os
import statistics
import threading
import time
import urllib.request
from pathlib import Path


def rss_bytes(pid):
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return None


class MemorySampler:
    def __init__(self, pid):
        self.pid = pid
        self.peak = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        while not self.stop.is_set():
            value = rss_bytes(self.pid)
            if value is not None:
                self.peak = max(self.peak or 0, value)
            self.stop.wait(0.1)

    def __enter__(self):
        if self.pid:
            self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        if self.pid:
            self.thread.join()


CASES = [
    {"name": "russian", "prompt": "Назови столицу России. Ответь одним словом.", "expected": "москва"},
    {"name": "reasoning", "prompt": "What is 17 times 23? Answer with the number only.", "expected": "391"},
    {"name": "coding", "prompt": "Return a Python expression for the length of list x. No explanation.", "expected": "len(x)"},
    {"name": "tool_calling", "prompt": "Call the add tool with a=2 and b=3.", "expected": None,
     "tools": [{"type": "function", "function": {"name": "add", "description": "Add integers",
                "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                               "required": ["a", "b"]}}}]},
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
    if case.get("tools"):
        body["tools"] = case["tools"]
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
    tool_parts = {}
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
                for call in delta.get("tool_calls") or []:
                    item = tool_parts.setdefault(call.get("index", 0), {"name": "", "arguments": ""})
                    fn = call.get("function") or {}
                    item["name"] += fn.get("name") or ""
                    item["arguments"] += fn.get("arguments") or ""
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
    passed = None if expected is None else expected.casefold() in answer.casefold()
    if case.get("tools"):
        try:
            passed = len(tool_parts) == 1 and any(
                x["name"] == "add" and json.loads(x["arguments"]) == {"a": 2, "b": 3}
                for x in tool_parts.values())
        except ValueError:
            passed = False
    return {"case": case["name"], "model": model, "latency_s": elapsed,
            "ttft_s": None if first is None else first - start,
            "completion_tokens": tokens, "prompt_tokens": counts.get("prompt_tokens"),
            "end_to_end_tps": tokens / elapsed if tokens is not None and elapsed > 0 else None,
            "server_generation_tps": timings.get("predicted_per_second"),
            "server_prompt_tps": timings.get("prompt_per_second"),
            "finish_reason": finish, "answer": answer,
            "tool_calls": list(tool_parts.values()), "passed": passed}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    p.add_argument("--model", required=True)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--timeout", type=float, default=120)
    p.add_argument("--no-usage", action="store_true")
    p.add_argument("--pid", type=int, help="Local inference process PID for sampled RSS")
    p.add_argument("--version", action="version", version="0.2.0-beta")
    p.add_argument("--output", type=Path, default=Path("results"))
    a = p.parse_args()
    if min(a.runs, a.max_tokens, a.timeout) <= 0:
        p.error("runs, tokens and timeout must be positive")
    a.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for _ in range(a.runs):
        for case in CASES:
            try:
                with MemorySampler(a.pid) as memory:
                    row = benchmark(a.base_url, a.model, case, a.max_tokens, a.timeout, not a.no_usage)
                row["sampled_peak_rss_bytes"] = memory.peak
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
