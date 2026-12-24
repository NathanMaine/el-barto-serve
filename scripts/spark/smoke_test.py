"""Check a running El Barto server that has real weights loaded. Standard library only.

    ELBARTO_API_KEY=<key> python scripts/spark/smoke_test.py [--url http://127.0.0.1:8000]

PASS/FAIL lines are server behaviour and decide the exit code. MEASURE lines
(latency, whether the returned code parses) are model results to read, not gates.
"""

import argparse
import ast
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
PROMPTS = ("Write a binary search in Python. Return only code.",
           "Write a Python function that slugifies a title. Return only code.",
           "Write a Python class for an LRU cache. Return only code.")
failures = []


def call(args, path, body=None, key=True):
    headers = {"Content-Type": "application/json"}
    if key and args.key:
        headers["Authorization"] = f"Bearer {args.key}"
    request = urllib.request.Request(args.url + path, headers=headers,
                                     data=json.dumps(body).encode() if body else None)
    start = time.perf_counter()
    try:
        with OPENER.open(request, timeout=args.timeout) as response:
            status, text, sent = response.status, response.read().decode(), response.headers
    except urllib.error.HTTPError as error:
        status, text, sent = error.code, error.read().decode(), error.headers
    return status, text, time.perf_counter() - start, sent


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}     {name}" + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        failures.append(name)


def chat(prompt, **extra):
    return {"messages": [{"role": "user", "content": prompt}], **extra}


def parses(text):
    """True if the first fenced block, or else the whole reply, is valid Python."""
    fenced = re.search(r"```(?:python)?\n(.*?)```", text, re.DOTALL)
    try:
        ast.parse(fenced.group(1) if fenced else text)
        return True
    except (SyntaxError, ValueError):
        return False


def inspect(label, status, text, sent):
    """Gate one completion. Return (content, completion_tokens), or None if it failed."""
    if status != 200:
        check(f"{label}: request succeeds", False, f"HTTP {status} {text[:200]}")
        return None
    reply = json.loads(text)
    content = reply["choices"][0]["message"]["content"]
    if not content.strip():
        check(f"{label}: reply is not empty", False, "empty content")
        return None
    # Unfilled positions vanish in decoding, so only the server can report them.
    unfilled = sent.get("X-Unfilled-Tokens")
    if unfilled != "0":
        check(f"{label}: no unfilled tokens", False, f"X-Unfilled-Tokens={unfilled}")
        return None
    return content, reply["usage"]["completion_tokens"]


def measure(args, label, **settings):
    good, seconds = 0, []
    for prompt in PROMPTS:
        status, text, elapsed, sent = call(args, "/v1/chat/completions", chat(prompt, **settings))
        result = inspect(label, status, text, sent)
        if result is None:
            return
        good += parses(result[0])
        seconds.append(elapsed)
    check(f"{label}: replies are complete", True)
    print(f"MEASURE  {label:<34} mean {sum(seconds) / len(seconds):6.2f}s   "
          f"parses {good}/{len(PROMPTS)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--allow-cpu", action="store_true", help="rehearsal without a GPU")
    args = parser.parse_args()
    args.key = os.environ.get("ELBARTO_API_KEY", "")

    status, text, _, _ = call(args, "/health")
    health = json.loads(text)
    check("health is ok", status == 200 and health["status"] == "ok", text)
    device = str(health.get("device"))
    if args.allow_cpu and not device.startswith("cuda"):
        print(f"SKIP     model is on the GPU  (--allow-cpu, device={device})")
    else:
        check("model is on the GPU", device.startswith("cuda"), f"device={device}")

    if args.key:
        status = call(args, "/v1/chat/completions", chat("hi"), key=False)[0]
        check("request without a key is refused", status == 401, f"HTTP {status}")
    else:
        check("an API key is set for this test", False, "export ELBARTO_API_KEY")

    for label, settings in (("oversized gen_length", {"gen_length": 2_000_000}),
                            ("negative max_tokens", {"max_tokens": -5})):
        status = call(args, "/v1/chat/completions", chat("hi", **settings))[0]
        check(f"{label} is refused", status == 422, f"HTTP {status}")
    status = call(args, "/v1/chat/completions", chat("word " * 9000))[0]
    check("prompt over the model context is refused", status == 400, f"HTTP {status}")

    status, text, _, _ = call(args, "/v1/chat/completions",
                              chat(PROMPTS[0], stream=True, max_tokens=128))
    check("stream ends with [DONE]", status == 200 and text.strip().endswith("data: [DONE]"),
          f"HTTP {status}")

    # The profiles documented in the README, at the client cap it recommends.
    # An explicit null keeps a server-wide ELBARTO_THRESHOLD out of the step profiles.
    for label, settings in (("steps 512", {"steps": 512, "threshold": None}),
                            ("steps 256 (default)", {"steps": 256, "threshold": None}),
                            ("steps 128", {"steps": 128, "threshold": None}),
                            ("threshold 0.5", {"threshold": 0.5}),
                            ("threshold 0.3", {"threshold": 0.3})):
        measure(args, label, max_tokens=384, **settings)

    # Does a request for the largest accepted length fit in memory? The model may
    # stop early at its end token, so read the token count before trusting this.
    label = "max_tokens 2048"
    status, text, elapsed, sent = call(args, "/v1/chat/completions",
                                       chat(PROMPTS[0], max_tokens=2048))
    result = inspect(label, status, text, sent)
    if result:
        check(f"{label}: request completes", True)
        print(f"MEASURE  {label:<34} {elapsed:6.2f}s   {result[1]} tokens returned")

    print(f"\n{len(failures)} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
