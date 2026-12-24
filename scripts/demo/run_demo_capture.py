"""Record a live walkthrough of the El Barto Serve API into docs/demo/.

Boots server.py on 127.0.0.1, sends real curl requests,
renders command, response and server log into harness.html, and records it with
headless Chromium. Exits non-zero if any expected behaviour is not observed, if
a frame would leak a local identifier, or if ffmpeg fails.

By default the model is a stub and the media goes to docs/demo/. With --model DIR
the real server loads those weights and the media goes to docs/demo-real/.

Run through run_demo_capture.sh, which prepares the environment.
"""

import argparse
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import scan_leaks
from PIL import Image
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TOKEN = "demo_tok_000000"
SIZE = {"width": 1280, "height": 720}
CHAT = "/v1/chat/completions"
SYSTEM = {"role": "system", "content": "You are a coding assistant for Alex Rivera at acme.example."}


def free_port():
    for port in range(45000, 60000):
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise SystemExit("No free port between 45000 and 59999")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, help="local weights directory (default: stub model)")
    parser.add_argument("--server-python", default=str(REPO / ".venv" / "bin" / "python"),
                        help="interpreter that runs server.py with --model (default: .venv)")
    parser.add_argument("--out", type=Path, help="where to publish the media")
    args = parser.parse_args()
    args.real = args.model is not None
    if args.real:
        args.model = args.model.resolve()
        if not (args.model / "config.json").is_file():
            parser.error(f"--model has no config.json: {args.model}")
        args.server_python = os.path.abspath(args.server_python)
        if not os.path.isfile(args.server_python):
            parser.error(f"--server-python not found: {args.server_python}")
    else:
        args.server_python = sys.executable
    args.out = (args.out or REPO / "docs" / ("demo-real" if args.real else "demo")).resolve()
    return args


def sanitize(line, args):
    """Make a log line safe and honest to display."""
    line = line.replace(str(REPO), ".")
    for prefix in (os.path.dirname(os.path.dirname(args.server_python)), sys.prefix):
        line = line.replace(prefix, "<venv>")
    line = re.sub(r"^\d{4}-\d\d-\d\d [\d:,]+ ", "", line)
    if args.real:
        return line
    # Stub timing would read as a performance number, so it is hidden.
    return re.sub(r" in [\d.]+s \([\d.]+ tok/s effective\)", " (timing hidden: stub)", line)


def clip(text, lines=12, width=100):
    """Keep real model output inside the frame, and say when it was cut."""
    rows = text.splitlines() or [""]
    kept = [row[:width] for row in rows[:lines]]
    cut = len(rows) > lines or any(len(row) > width for row in rows[:lines])
    return "\n".join(kept + (["... (truncated for display)"] if cut else []))


class Server:
    """The stub server as a managed child process with an isolated environment."""

    def __init__(self, tmp, port, args):
        self.args = args
        self.port = port
        self.log_path = tmp / "server.log"
        self.offset = 0
        (tmp / "home").mkdir()
        env = {
            "PATH": os.environ["PATH"], "HOME": str(tmp / "home"), "TMPDIR": str(tmp),
            "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1",
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "ELBARTO_MODEL_PATH": "demo/stub-no-weights", "ELBARTO_PORT": str(port),
            "ELBARTO_API_KEY": TOKEN, "ELBARTO_ENV_FILE": "",  # never read a real .env
        }
        script = HERE / "serve_stub.py"
        if args.real:
            # A relative link keeps the real model path out of /health and the log.
            (tmp / "models").mkdir()
            (tmp / "models" / "stable-diffcoder").symlink_to(args.model)
            env["ELBARTO_MODEL_PATH"] = "models/stable-diffcoder"
            env["ELBARTO_HOST"] = "127.0.0.1"
            env.update({k: os.environ[k] for k in ("LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES")
                        if k in os.environ})
            script = REPO / "server.py"
        self.env = env
        with open(self.log_path, "w") as log:
            self.proc = subprocess.Popen([args.server_python, str(script)], cwd=tmp,
                                         env=env, stdout=log, stderr=subprocess.STDOUT)

    def wait_ready(self):
        timeout = 1200 if self.args.real else 90
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise SystemExit("Server exited during startup:\n" + self.log_path.read_text())
            if "Uvicorn running on" in self.log_path.read_text():
                return
            time.sleep(0.2)
        raise SystemExit(f"Server not ready after {timeout}s:\n" + self.log_path.read_text())

    def new_log_lines(self):
        time.sleep(0.15)
        text = self.log_path.read_text()
        fresh, self.offset = text[self.offset:], len(text)
        return [sanitize(line, self.args) for line in fresh.splitlines() if line.strip()]

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=10)


class Demo:
    def __init__(self, page, server, started, shots):
        self.page, self.server, self.started = page, server, started
        self.real = server.args.real
        self.shots = shots
        self.checks, self.transcripts, self.marks = [], {}, {}
        self.rules, self.allow = scan_leaks.build_rules(), scan_leaks.public_allowlist()

    def js(self, call, *args):
        return self.page.evaluate(f"args => window.demo.{call}(...args)", list(args))

    def pause(self, ms=700):
        self.page.wait_for_timeout(ms)

    def scene(self, key, title, caption):
        self.marks[key] = time.time() - self.started
        self.js("scene", title, caption)
        self.pause(600)

    def check(self, name, expected, observed):
        self.checks.append((name, str(expected), str(observed), expected == observed))

    def log(self):
        lines = self.server.new_log_lines()
        self.js("log", lines)
        return lines

    def curl(self, path, body=None, token=None, show=None):
        """Send one real request with curl. Return (status, body_text)."""
        url = f"http://127.0.0.1:{self.server.port}{path}"
        limit = 600 if self.real else 30
        args = ["curl", "-sS", "--noproxy", "*", "--max-time", str(limit), "-w", "\n%{http_code}", url]
        lines = [f"curl -s http://127.0.0.1:$PORT{path}"]
        if token:
            args += ["-H", f"Authorization: Bearer {token}"]
            lines.append(f"-H 'Authorization: Bearer {token}'")
        if body is not None:
            payload = json.dumps(body)
            args += ["-H", "Content-Type: application/json", "-d", payload]
            lines.append("-H 'Content-Type: application/json'")
            lines.append(f"-d {shlex.quote(show or payload)}")
        self.js("type", " \\\n  ".join(lines))
        proc = subprocess.run(args, capture_output=True, text=True, timeout=limit + 10, env=self.server.env, check=False)
        if proc.returncode:
            raise SystemExit(f"curl failed ({proc.returncode}): {proc.stderr}")
        text, _, status = proc.stdout.rpartition("\n")
        return int(status), text

    def shot(self, name):
        """Screenshot, but only after the rendered text passes the leak rules."""
        text = self.page.inner_text("body")
        leaks = scan_leaks.scan_text(name, text, self.rules, self.allow)
        if leaks:
            raise SystemExit(f"Refusing to capture {name}: rules {sorted({l[0] for l in leaks})}")
        overflow = self.js("overflow")
        if overflow > 0:
            raise SystemExit(f"Scene {name} overflows the terminal pane by {overflow}px")
        self.transcripts[name] = text
        self.page.screenshot(path=self.shots / f"{name}.png")


def chat_body(prompt, **extra):
    return {"model": "stable-diffcoder", "messages": [{"role": "user", "content": prompt}], **extra}


def envelope(reply):
    short = json.loads(json.dumps(reply))
    short["choices"][0]["message"]["content"] = "<decoded below>"
    return (f'{{"id": "{short["id"]}", "object": "{short["object"]}", "model": "{short["model"]}",\n'
            f' "choices": {json.dumps(short["choices"])},\n'
            f' "usage": {json.dumps(short["usage"])}}}')


def storyboard(d):
    d.scene("startup", "1. Startup, health and model listing",
            "The lifespan hook loads the model before the first request."
            + ("" if d.real else " Here a zero-parameter stub is loaded."))
    d.log()
    d.pause(900)
    for name, path in (("health", "/health"), ("models", "/v1/models")):
        status, text = d.curl(path)
        d.js("out", f"HTTP {status}\n{text}\n", "res")
        d.js("stages", [0, 1, 6], None)
        d.log()
        d.check(f"GET {path}", 200, status)
        d.pause(900)
    d.shot("01-startup-health")

    d.scene("chat", "2. Chat completion",
            "An OpenAI-style request goes in, one chat.completion object with token usage comes out.")
    body = chat_body("Write a binary search in Python", temperature=0.0)
    body["messages"].insert(0, SYSTEM)
    if d.real:
        body["max_tokens"] = 128
    status, text = d.curl(CHAT, body, TOKEN)
    reply = json.loads(text)
    d.js("stages", [0, 1, 2, 3, 4, 5, 6], None)
    d.log()
    d.pause(500)
    d.js("out", f"HTTP {status}\n{envelope(reply)}\n", "res")
    d.pause(800)
    content = reply["choices"][0]["message"]["content"]
    d.js("out", "# choices[0].message.content", "dim")
    d.js("out", clip(content) if d.real else content, "ok")
    d.check("POST chat completion", 200, status)
    if d.real:
        d.check("content is not empty", True, bool(content.strip()))
    else:
        d.check("content is labelled stub output", True, content.startswith("# STUB OUTPUT"))
    d.pause(2000)
    d.shot("02-chat-completion")

    d.scene("stream", "3. Streaming (Server-Sent Events)",
            "Diffusion fills the whole block at once, so the text arrives as one content chunk, then stop, then [DONE].")
    body = chat_body("Write a slugify helper for Jordan Taylor's blog", stream=True)
    if d.real:
        body["max_tokens"] = 128
    status, text = d.curl(CHAT, body, TOKEN)
    d.js("stages", [0, 1, 2, 3, 4, 5, 6], None)
    d.log()
    d.pause(400)
    events = [line for line in text.splitlines() if line.startswith("data: ")]
    d.js("out", f"HTTP {status}", "res")
    for event in events:
        d.js("out", (clip(event, 1, 300) if d.real else event) + "\n", "res")
        d.pause(800)
    d.check("stream event count", 3, len(events))
    d.check("stream terminator", "data: [DONE]", events[-1])
    d.pause(1600)
    d.shot("03-streaming")

    d.scene("controls", "4. Diffusion controls and parameter normalization",
            "The server rounds gen_length down to a multiple of block_length, and steps to a multiple of the block count.")
    body = chat_body("Write a binary search in Python", steps=100, max_tokens=130, block_length=4)
    status, text = d.curl(CHAT, body, TOKEN)
    d.js("stages", [0, 1, 2, 3, 4, 5, 6], None)
    lines = d.log()
    ran = next((re.search(r"steps=(\d+) gen_length=(\d+) block_length=(\d+)", l)
                for l in lines if "Generating:" in l), None)
    if ran is None:
        raise SystemExit("No 'Generating:' log line for the controls request")
    d.pause(500)
    d.js("out", f"HTTP {status}\n\"usage\": {json.dumps(json.loads(text)['usage'])}\n", "res")
    d.pause(800)
    d.js("out", "parameter      requested   ran (from server log)", "dim")
    d.js("out", f"steps          100         {ran[1]}\n"
                f"max_tokens     130         {ran[2]}   (logged as gen_length)\n"
                f"block_length   4           {ran[3]}", "ok")
    d.check("steps normalized", "96", ran[1])
    d.check("gen_length normalized", "128", ran[2])
    d.pause(3000)
    d.shot("04-diffusion-controls")

    d.scene("guardrails", "5. Guardrails: authentication and request validation",
            "Bad requests are rejected before generation: 401 for a missing or wrong key, 422 for a bad schema.")
    good = chat_body("hi")
    cases = [
        ("no API key", good, None, 401, 2),
        ("wrong API key", good, "demo_wrong", 401, 2),
        ("message without content", {"messages": [{"role": "user"}]}, TOKEN, 422, 3),
        ("threshold is not a number", chat_body("hi", threshold="fast"), TOKEN, 422, 3),
    ]
    rejected(d, cases)
    d.pause(1400)
    d.shot("05-guardrails")

    d.scene("limits", "6. Guardrails: numeric limits",
            "Values that would exhaust memory or make no sense are refused before the model runs.")
    rejected(d, [
        ("oversized gen_length", chat_body("hi", gen_length=2000000), TOKEN, 422, 3),
        ("negative max_tokens", chat_body("hi", max_tokens=-5), TOKEN, 422, 3),
        ("negative block_length", chat_body("hi", block_length=-4), TOKEN, 422, 3),
    ])
    d.pause(1400)
    d.shot("06-limits")

    d.scene("verify", "7. Operational checks and run results",
            "SDPA patch state, published routes, and every expectation checked during this recording.")
    verification(d)


def rejected(d, cases):
    """Send requests that must be refused, and confirm none reached the model."""
    for name, body, token, expected, stop in cases:
        status, text = d.curl(CHAT, body, token)
        detail = json.loads(text)["detail"]
        if isinstance(detail, list):
            detail = f"{'.'.join(map(str, detail[0]['loc']))}: {detail[0]['msg']}"
        d.js("stages", list(range(stop)), stop)
        lines = d.log()
        d.js("out", f"HTTP {status}  {detail}\n", "bad")
        d.check(name, expected, status)
        d.check(f"{name}: no generation", False, any("Generating:" in l for l in lines))
        d.pause(1000)


def verification(d):
    # Read what the running server reported at startup.
    d.js("type", "grep flash_attn server.log")
    found = [sanitize(line, d.server.args)
             for line in d.server.log_path.read_text().splitlines() if "flash_attn imports" in line]
    d.js("out", "\n".join(found), "res")
    d.check("flash_attn blocked", True, any(line.endswith("blocked: True") for line in found))
    _status, text = d.curl("/openapi.json")
    routes = sorted(f"{m.upper()} {p}" for p, ops in json.loads(text)["paths"].items() for m in ops)
    d.log()
    d.js("out", "\n".join(routes) + "\n", "res")
    d.check("published routes", ["GET /health", "GET /v1/models", f"POST {CHAT}"], routes)
    d.pause(900)
    passed = sum(ok for *_, ok in d.checks)
    rows = [f"{'PASS' if ok else 'FAIL'}  {name}" for name, _, _, ok in d.checks]
    half = (len(rows) + 1) // 2
    table = "\n".join(f"{a:<44}{b}" for a, b in zip(rows[:half], rows[half:] + [""]))
    d.js("out", table, "ok" if passed == len(rows) else "bad")
    d.js("out", f"\n{passed}/{len(rows)} checks passed", "ok" if passed == len(rows) else "bad")
    d.js("stages", [0, 1, 6], None)
    d.pause(3500)
    d.shot("07-verification-summary")
    d.marks["end"] = time.time() - d.started


def openapi_screenshot(browser, port, shots):
    """Real Swagger UI served by FastAPI. Its assets come from a public CDN."""
    context = browser.new_context(viewport=SIZE, device_scale_factor=2, color_scheme="light")
    try:
        page = context.new_page()
        page.goto(f"http://127.0.0.1:{port}/docs", wait_until="networkidle", timeout=30000)
        page.wait_for_selector(".opblock", timeout=15000)
        text = page.inner_text("body")
        if scan_leaks.scan_text("docs", text, scan_leaks.build_rules(), scan_leaks.public_allowlist()):
            raise SystemExit("Swagger UI text matched a leak rule")
        page.screenshot(path=shots / "08-openapi-docs.png")
        return text
    finally:
        context.close()


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", *args],
                   check=True, timeout=300)


def encode(webm, marks, stage):
    mp4 = stage / "videos" / "01-hero-walkthrough.mp4"
    start = marks["startup"]
    ffmpeg("-ss", f"{start:.2f}", "-i", str(webm), "-t", f"{marks['end'] - start:.2f}",
           "-c:v", "libx264", "-preset", "slow", "-crf", "22", "-pix_fmt", "yuv420p", "-an",
           "-map_metadata", "-1", "-fflags", "+bitexact", "-flags:v", "+bitexact",
           "-bsf:v", "filter_units=remove_types=6",   # drop the x264 settings SEI
           "-movflags", "+faststart", str(mp4))
    palette = ("fps=12,scale=960:-2:flags=lanczos,split[s0][s1];[s0]palettegen=stats_mode=diff[p];"
               "[s1][p]paletteuse=dither=bayer:bayer_scale=5")
    clips = {
        "01-hero-walkthrough": ("startup", "end"),
        "02-diffusion-controls": ("controls", "guardrails"),
        "03-guardrails": ("guardrails", "verify"),
    }
    for name, (begin, finish) in clips.items():
        ffmpeg("-ss", f"{marks[begin] - start:.2f}", "-t", f"{marks[finish] - marks[begin]:.2f}",
               "-i", str(mp4), "-vf", palette, "-loop", "0", "-map_metadata", "-1",
               str(stage / "gifs" / f"{name}.gif"))


def strip_png_metadata(stage):
    for path in stage.rglob("*.png"):
        with Image.open(path) as image:
            clean = image.convert("RGB")
        clean.save(path, optimize=True)


def check_sizes(stage):
    limits = {".png": 10_000_000, ".gif": 8_000_000, ".mp4": 10_000_000}
    ok = True
    for path in sorted(stage.rglob("*")):
        if path.suffix in limits:
            size = path.stat().st_size
            fits = 5_000 < size < limits[path.suffix]
            ok &= fits
            print(f"  {'ok ' if fits else 'BAD'} {size / 1e6:6.2f} MB  {path.relative_to(stage)}")
    return ok


def capture(tmp, stage, args):
    """Record, encode and screenshot into the staging directory."""
    server = Server(tmp, free_port(), args)
    try:
        server.wait_ready()
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            context = browser.new_context(viewport=SIZE, device_scale_factor=2,
                                          record_video_dir=tmp / "video", record_video_size=SIZE)
            started = time.time()
            page = context.new_page()
            page.goto((HERE / "harness.html").as_uri())
            if args.real:
                page.evaluate("window.demo.realModel('REAL MODEL: Stable-DiffCoder weights loaded')")
            demo = Demo(page, server, started, stage / "screenshots")
            storyboard(demo)
            context.close()
            webm = Path(page.video.path())
            demo.transcripts["swagger-ui"] = openapi_screenshot(browser, server.port,
                                                                stage / "screenshots")
            browser.close()
        encode(webm, demo.marks, stage)
    finally:
        server.stop()
        print(f"Server stopped, exit code {server.proc.returncode}")
    return demo


def interrupted(signum, frame):
    raise SystemExit(f"Interrupted by signal {signum}")


def main():
    args = parse_args()
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg not found on PATH. Install it, then rerun.")
    # Turn signals into exceptions so cleanup runs.
    for signum in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, interrupted)

    with tempfile.TemporaryDirectory(prefix="platform-demo-") as tmp_name:
        tmp = Path(tmp_name)
        stage = tmp / "stage"
        for folder in ("screenshots", "gifs", "videos"):
            (stage / folder).mkdir(parents=True)
        demo = capture(tmp, stage, args)
        strip_png_metadata(stage)

        for name, expected, observed, ok in demo.checks:
            if not ok:
                print(f"  FAIL {name}: expected {expected}, observed {observed}")
        passed = sum(ok for *_, ok in demo.checks)
        print(f"Behaviour checks: {passed}/{len(demo.checks)} passed")
        sizes_ok = check_sizes(stage)
        staged = sorted(p for p in stage.rglob("*") if p.is_file())
        scan_ok = scan_leaks.report(*scan_leaks.scan_repo(demo.transcripts, staged))
        if not (passed == len(demo.checks) and sizes_ok and scan_ok):
            print("Gates failed: nothing published")
            return 1
        for path in staged:
            target = args.out / path.relative_to(stage)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(path, target)
        shown = args.out.relative_to(REPO) if args.out.is_relative_to(REPO) else args.out
        print(f"Published {len(staged)} files to {shown}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
