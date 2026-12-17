# LLM Benchmark

Dependency-free Python 3.10+ streaming benchmark for llama.cpp and OpenAI-compatible endpoints.

```sh
python benchmark.py --base-url http://127.0.0.1:8080/v1 --model my-model --runs 3 --output results
python -m unittest -v
```

Set OPENAI_API_KEY in the environment only for a trusted endpoint. Use --no-usage for servers that reject stream_options. Output includes JSON, CSV and per-case median summary. TTFT measures first visible content, not hidden reasoning. End-to-end TPS includes prompt processing and network overhead; server TPS is reported only when supplied. Missing usage is null, never estimated from chunks. Quality checks are simple substring smoke tests, not a validated benchmark. Advanced SSE framing and automated model comparison are not implemented yet. Output directory must not exist. API calls may incur charges.

Beta adds --pid for sampled local process RSS (not GPU memory or exact peak) and a streamed add-tool smoke test. No actual tool execution. Multi-model comparison remains manual.
