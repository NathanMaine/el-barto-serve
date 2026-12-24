"""Behaviour tests for server.py over real HTTP, using the stub model.

No weights or GPU needed. Each server runs from a temporary copy of the repo
files, so a real .env next to server.py is never read.

    python -m unittest discover -s tests -v
"""

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
KEY = "demo_tok_000000"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def make_tree(root, env_file_text=None):
    """Copy what the stub server needs, optionally with a .env beside server.py."""
    shutil.copy(REPO / "server.py", root)
    shutil.copytree(REPO / "patches", root / "patches")
    (root / "scripts" / "demo").mkdir(parents=True)
    shutil.copy(REPO / "scripts" / "demo" / "serve_stub.py", root / "scripts" / "demo")
    if env_file_text is not None:
        (root / ".env").write_text(env_file_text, encoding="utf-8")


def clean_env(root, **settings):
    """An environment with no inherited ELBARTO_ settings."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("ELBARTO_")}
    env.update(PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    # The stub disables .env loading unless told which file to read.
    env["ELBARTO_ENV_FILE"] = str(root / ".env") if (root / ".env").exists() else ""
    env.update(settings)
    return env


class Server:
    def __init__(self, env_file_text=None, **settings):
        self.tmp = tempfile.TemporaryDirectory(prefix="elbarto-test-")
        root = Path(self.tmp.name)
        make_tree(root, env_file_text)
        self.port = free_port()
        settings.setdefault("ELBARTO_PORT", str(self.port))
        self.log_path = root / "server.log"
        with open(self.log_path, "w") as log:
            self.proc = subprocess.Popen(
                [sys.executable, str(root / "scripts" / "demo" / "serve_stub.py")],
                cwd=root, env=clean_env(root, **settings), stdout=log, stderr=subprocess.STDOUT)

    def wait_ready(self):
        deadline = time.time() + 120
        while time.time() < deadline:
            if "Uvicorn running on" in self.log():
                return self
            if self.proc.poll() is not None:
                break
            time.sleep(0.2)
        self.stop()
        raise RuntimeError("stub server did not start")

    def log(self):
        return self.log_path.read_text()

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=10)
        self.tmp.cleanup()

    def chat(self, key=None, raw=None, **fields):
        body = {"messages": [{"role": "user", "content": "Write a binary search"}], **fields}
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            data=(raw or json.dumps(body)).encode(), headers=headers)
        try:
            with OPENER.open(request, timeout=30) as response:
                return response.status, response.read().decode()
        except urllib.error.HTTPError as error:
            return error.code, error.read().decode()

    def ran(self, **fields):
        """Send one request and return the parameters the server logged for it."""
        before = len(self.log())
        status, text = self.chat(**fields)
        assert status == 200, (status, text)
        line = next(l for l in self.log()[before:].splitlines() if "Generating:" in l)
        return dict(item.split("=") for item in line.split("Generating: ")[1].split())


class DefaultsTest(unittest.TestCase):
    """No .env and no settings."""

    @classmethod
    def setUpClass(cls):
        cls.server = Server().wait_ready()

    @classmethod
    def tearDownClass(cls):
        cls.server.stop()

    def test_auth_off_is_announced(self):
        self.assertIn("Authentication: OFF", self.server.log())
        self.assertEqual(self.server.chat()[0], 200)

    def test_in_range_values_are_accepted(self):
        for fields in ({"max_tokens": 1}, {"max_tokens": 2048}, {"gen_length": 2048},
                       {"steps": 2048}, {"block_length": 64}, {"temperature": 2},
                       {"threshold": 0}, {"threshold": 1}, {"remasking": "random"}):
            with self.subTest(fields=fields):
                self.assertEqual(self.server.chat(**fields)[0], 200)

    def test_out_of_range_values_are_rejected_before_generation(self):
        cases = [{"max_tokens": 0}, {"max_tokens": -5}, {"max_tokens": 2049},
                 {"gen_length": 2_000_000}, {"block_length": -4}, {"block_length": 0},
                 {"block_length": 65}, {"block_length": 1_000_000}, {"messages": []}, {"steps": 0}, {"steps": 2049},
                 {"temperature": -1}, {"temperature": 2.1}, {"threshold": -0.1},
                 {"threshold": 1.1}, {"remasking": "sideways"}]
        for fields in cases:
            with self.subTest(fields=fields):
                before = self.server.log().count("Generating:")
                self.assertEqual(self.server.chat(**fields)[0], 422)
                self.assertEqual(self.server.log().count("Generating:"), before)

    def test_non_finite_numbers_are_client_errors(self):
        for literal in ("NaN", "Infinity", "-Infinity"):
            for field in ("temperature", "threshold", "max_tokens"):
                with self.subTest(field=field, literal=literal):
                    raw = ('{"messages": [{"role": "user", "content": "hi"}], '
                           f'"{field}": {literal}}}')
                    self.assertEqual(self.server.chat(raw=raw)[0], 422)

    def test_prompt_plus_output_must_fit_the_context(self):
        # About 7,000 of the 8,192 tokens: only the requested length decides.
        prompt = [{"role": "user", "content": "word " * 3500}]
        status, text = self.server.chat(messages=prompt, max_tokens=2048)
        self.assertEqual(status, 400)
        self.assertIn("exceeds the model context", text)
        self.assertEqual(self.server.chat(messages=prompt, max_tokens=16)[0], 200)

    def test_default_length_shrinks_to_fit_the_context(self):
        prompt = [{"role": "user", "content": "word " * 4000}]
        length = int(self.server.ran(messages=prompt)["gen_length"])
        self.assertTrue(0 < length < 512, length)

    def test_output_never_exceeds_max_tokens(self):
        ran = self.server.ran(max_tokens=1)
        self.assertEqual((ran["gen_length"], ran["block_length"]), ("1", "1"))

    def test_unencodable_or_malformed_input_is_a_422(self):
        user = '"messages": [{"role": "user", "content": "hi"}]'
        deep = "[" * 2000 + "]" * 2000
        bodies = ['{"messages": [{"role": "user", "content": "\\ud800"}]}',
                  '{"model": "\\ud800", ' + user + "}",
                  '{"remasking": "\\ud800", ' + user + "}",
                  '{"temperature": "\\ud800", ' + user + "}",
                  '{"temperature": ' + deep + ", " + user + "}"]
        for raw in bodies:
            with self.subTest(raw=raw[:60]):
                self.assertEqual(self.server.chat(raw=raw)[0], 422)

    def test_rejected_values_are_not_echoed(self):
        status, text = self.server.chat(temperature="do-not-repeat-me")
        self.assertEqual(status, 422)
        self.assertNotIn("do-not-repeat-me", text)

    def test_flash_attn_is_blocked_in_the_server(self):
        self.assertIn("flash_attn imports blocked: True", self.server.log())

    def test_stream_has_content_stop_and_done(self):
        status, text = self.server.chat(stream=True)
        events = [line[6:] for line in text.splitlines() if line.startswith("data: ")]
        self.assertEqual((status, len(events), events[-1]), (200, 3, "[DONE]"))
        self.assertEqual(json.loads(events[1])["choices"][0]["finish_reason"], "stop")

    def test_no_threshold_by_default(self):
        self.assertEqual(self.server.ran()["threshold"], "None")

    def test_threshold_allows_one_step_per_token(self):
        plain = self.server.ran(steps=128, max_tokens=512, block_length=4)
        limited = self.server.ran(steps=128, max_tokens=512, block_length=4, threshold=0.5)
        self.assertEqual((plain["steps"], limited["steps"]), ("128", "512"))


class EnvFileTest(unittest.TestCase):
    """Settings that exist only in a .env file, saved with a byte order mark."""

    @classmethod
    def setUpClass(cls):
        cls.server = Server(env_file_text=(
            "\ufeffELBARTO_API_KEY=demo_tok_000000\n"
            "ELBARTO_THRESHOLD=0.5\n"
            "ELBARTO_STEPS=128\n")).wait_ready()

    @classmethod
    def tearDownClass(cls):
        cls.server.stop()

    def test_key_in_env_file_turns_auth_on(self):
        self.assertIn("Authentication: ON", self.server.log())
        self.assertEqual(self.server.chat()[0], 401)
        self.assertEqual(self.server.chat(key="wrong")[0], 401)
        self.assertEqual(self.server.chat(key=KEY)[0], 200)

    def test_part_of_the_key_is_not_enough(self):
        self.assertEqual(self.server.chat(key=KEY[:-1])[0], 401)
        self.assertEqual(self.server.chat(key=KEY + "0")[0], 401)

    def test_server_default_threshold_also_gets_one_step_per_token(self):
        self.assertEqual(self.server.ran(key=KEY, max_tokens=512)["steps"], "512")
        self.assertEqual(
            self.server.ran(key=KEY, max_tokens=512, threshold=None)["steps"], "128")

    def test_key_is_never_logged(self):
        self.assertNotIn(KEY, self.server.log())

    def test_server_threshold_applies_only_when_omitted(self):
        self.assertEqual(self.server.ran(key=KEY)["threshold"], "0.5")
        self.assertEqual(self.server.ran(key=KEY, threshold=0.9)["threshold"], "0.9")
        self.assertEqual(self.server.ran(key=KEY, threshold=None)["threshold"], "None")


class PrecedenceTest(unittest.TestCase):
    def test_environment_wins_over_env_file(self):
        server = Server(env_file_text="ELBARTO_STEPS=128\n", ELBARTO_STEPS="512").wait_ready()
        try:
            self.assertEqual(server.ran(max_tokens=512)["steps"], "512")
        finally:
            server.stop()

    def test_empty_settings_mean_default(self):
        names = ("THRESHOLD", "STEPS", "GEN_LENGTH", "BLOCK_LENGTH", "REMASKING",
                 "MAX_GEN_LENGTH", "MODEL_PATH", "MODEL_REVISION", "HOST")
        server = Server(env_file_text="".join(f"ELBARTO_{n}=\n" for n in names)).wait_ready()
        try:
            ran = server.ran()
            self.assertEqual(
                (ran["threshold"], ran["steps"], ran["gen_length"], ran["block_length"]),
                ("None", "256", "512", "4"))
        finally:
            server.stop()

    def test_lower_ceiling_also_lowers_default_length(self):
        server = Server(ELBARTO_MAX_GEN_LENGTH="128").wait_ready()
        try:
            self.assertEqual(server.ran()["gen_length"], "128")
            self.assertEqual(server.chat(max_tokens=129)[0], 422)
        finally:
            server.stop()


class AuthFailsClosedTest(unittest.TestCase):
    """A key that is written down but not loaded must never mean an open server."""

    def run_stub(self, env_file_text, **settings):
        with tempfile.TemporaryDirectory(prefix="elbarto-test-") as tmp:
            root = Path(tmp)
            make_tree(root, env_file_text)
            return subprocess.run(
                [sys.executable, str(root / "scripts" / "demo" / "serve_stub.py")],
                cwd=root, env=clean_env(root, **settings), capture_output=True, text=True,
                timeout=120, check=False)

    def test_unloadable_key_stops_startup(self):
        cases = {
            "unclosed quote": f'ELBARTO_API_KEY="{KEY}\n',
            "colon": f"ELBARTO_API_KEY: {KEY}\n",
            "lower case": f"elbarto_api_key={KEY}\n",
            "later empty duplicate": f"ELBARTO_API_KEY={KEY}\nELBARTO_API_KEY=\n",
        }
        for name, text in cases.items():
            with self.subTest(name):
                done = self.run_stub(text)
                self.assertNotEqual(done.returncode, 0)
                self.assertIn("no key was loaded", done.stderr)

    def test_dotenv_switched_off_stops_startup(self):
        done = self.run_stub(f"ELBARTO_API_KEY={KEY}\n", PYTHON_DOTENV_DISABLED="1")
        self.assertIn("no key was loaded", done.stderr)

    def test_empty_environment_key_does_not_hide_the_file_key(self):
        server = Server(env_file_text=f"ELBARTO_API_KEY={KEY}\n", ELBARTO_API_KEY="").wait_ready()
        try:
            self.assertEqual(server.chat()[0], 401)
            self.assertEqual(server.chat(key=KEY)[0], 200)
        finally:
            server.stop()

    def test_deliberately_empty_key_lines_start_open(self):
        for text in ("ELBARTO_API_KEY=\n", 'ELBARTO_API_KEY=""\n', "ELBARTO_API_KEY= # off\n",
                     f"# ELBARTO_API_KEY={KEY}\n"):
            with self.subTest(text=text):
                server = Server(env_file_text=text).wait_ready()
                try:
                    self.assertEqual(server.chat()[0], 200)
                finally:
                    server.stop()

    def test_settings_path_that_is_not_a_file(self):
        with tempfile.TemporaryDirectory(prefix="elbarto-test-") as tmp:
            (Path(tmp) / "settings").mkdir()
            done = self.run_stub(None, ELBARTO_ENV_FILE=str(Path(tmp) / "settings"))
        self.assertIn("is not a readable file", done.stderr)


class DefaultEnvFileTest(unittest.TestCase):
    """Without ELBARTO_ENV_FILE, .env beside server.py is read from any working directory."""

    def test_env_file_beside_server_is_loaded(self):
        with tempfile.TemporaryDirectory(prefix="elbarto-test-") as tmp:
            root, elsewhere = Path(tmp) / "repo", Path(tmp) / "elsewhere"
            root.mkdir()
            elsewhere.mkdir()
            make_tree(root, env_file_text=f"ELBARTO_API_KEY={KEY}\n")
            env = clean_env(root)
            del env["ELBARTO_ENV_FILE"]
            code = ("import sys; sys.path.insert(0, sys.argv[1]); import server; "
                    "print(server.API_KEY == sys.argv[2])")
            done = subprocess.run([sys.executable, "-c", code, str(root), KEY], cwd=elsewhere,
                                  env=env, capture_output=True, text=True, timeout=120,
                                  check=False)
        self.assertEqual(done.stdout.strip(), "True", done.stderr)


class StartupErrorTest(unittest.TestCase):
    def start_and_expect_exit(self, message, **settings):
        with tempfile.TemporaryDirectory(prefix="elbarto-test-") as tmp:
            root = Path(tmp)
            make_tree(root)
            done = subprocess.run(
                [sys.executable, str(root / "scripts" / "demo" / "serve_stub.py")],
                cwd=root, env=clean_env(root, **settings), capture_output=True, text=True,
                timeout=120, check=False)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn(message, done.stderr)
        self.assertNotIn("Traceback", done.stderr)

    def test_invalid_settings_stop_startup_with_a_named_reason(self):
        for name, value in (("THRESHOLD", "fast"), ("THRESHOLD", "1.5"), ("THRESHOLD", "nan"),
                            ("STEPS", "-1"), ("GEN_LENGTH", "999999"), ("BLOCK_LENGTH", "0"),
                            ("REMASKING", "sideways"), ("MAX_GEN_LENGTH", "lots")):
            with self.subTest(name=name, value=value):
                self.start_and_expect_exit(f"Invalid ELBARTO_{name}",
                                           **{f"ELBARTO_{name}": value})

    def test_named_env_file_must_exist(self):
        self.start_and_expect_exit("is not a readable file",
                                   ELBARTO_ENV_FILE=str(REPO / "no-such.env"))


if __name__ == "__main__":
    unittest.main()
