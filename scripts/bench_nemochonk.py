"""Measure first and repeated requests to a freshly started local server.

Use a release build with --model-name nemo --ctx 200000 --max-num-seqs 1
--expert-residency stream --expert-slots 512 --spec-k 3 --port 18193.
Cold means the first request after startup, without flushing the OS cache.
Throughput includes prompt processing, generation and HTTP overhead.
"""

import json
import time
import urllib.request


def main():
    request = urllib.request.Request(
        "http://127.0.0.1:18193/v1/chat/completions",
        headers={"Content-Type": "application/json"},
        data=json.dumps({
            "model": "nemo",
            "messages": [{"role": "user", "content": "What is the capital of France?"}],
            "temperature": 0,
            "reasoning_effort": "low",
            "max_tokens": 48,
        }).encode(),
    )
    for phase in ("cold", "warm"):
        start = time.monotonic()
        with urllib.request.urlopen(request, timeout=600) as response:
            result = json.load(response)
        elapsed = time.monotonic() - start
        tokens = result["usage"]["completion_tokens"]
        if not tokens:
            raise ValueError("server returned no completion tokens")
        print(json.dumps({
            "phase": phase,
            "seconds": elapsed,
            "completion_tokens_per_second": tokens / elapsed,
            "usage": result["usage"],
            "choice": result["choices"][0],
        }), flush=True)


if __name__ == "__main__":
    main()
