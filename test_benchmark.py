import io
import unittest
from unittest.mock import patch
from benchmark import events, benchmark


class BenchmarkTests(unittest.TestCase):
    def test_events(self):
        stream = io.BytesIO(b': comment\ndata: {"x":1}\n\ndata: [DONE]\n')
        self.assertEqual(list(events(stream)), [{"x": 1}])

    def test_metrics(self):
        stream = io.BytesIO(
            b'data: {"choices":[{"delta":{"content":"391"}}]}\n'
            b'data: {"choices":[],"usage":{"completion_tokens":2,"prompt_tokens":10}}\n'
            b'data: [DONE]\n'
        )
        with patch("benchmark.urllib.request.urlopen", return_value=stream):
            result = benchmark("http://localhost/v1", "test", {"name":"math","prompt":"17*23","expected":"391"})
        self.assertTrue(result["passed"])
        self.assertEqual(result["completion_tokens"], 2)
        self.assertIsNotNone(result["ttft_s"])

    def test_missing_usage(self):
        with patch("benchmark.urllib.request.urlopen", return_value=io.BytesIO(b'data: [DONE]\n')):
            result = benchmark("http://localhost/v1", "test", {"name":"empty","prompt":"test"})
        self.assertIsNone(result["completion_tokens"])
        self.assertIsNone(result["end_to_end_tps"])

    def test_tool_stream(self):
        stream = io.BytesIO(b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"add","arguments":"{\\"a\\":2,"}}]}}]}\n' b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"b\\":3}"}}]}}]}\n')
        from benchmark import CASES
        case = next(c for c in CASES if c["name"] == "tool_calling")
        with patch("benchmark.urllib.request.urlopen", return_value=stream):
            self.assertTrue(benchmark("http://localhost/v1", "test", case)["passed"])
