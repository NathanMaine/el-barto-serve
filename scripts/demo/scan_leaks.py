"""Leak scan for docs, demo scripts, media and the git diff.

Sensitive local identifiers are collected into memory at run time and never
written out. Findings report the rule name and location, not the matched value.

    python scripts/demo/scan_leaks.py
"""

import getpass
import os
import re
import socket
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MEDIA = {".png", ".gif", ".mp4", ".webm"}
# Exempts only a whole RFC 2606 domain, not one that merely contains it.
NOT_EXAMPLE = (r"(?!(?:[A-Za-z0-9-]+\.)*(?:example\.(?:com|org|net)|example)"
               r"(?![A-Za-z0-9-]|\.[A-Za-z0-9]))")


def _git(*args, ok=(0,)):
    """Run git and fail loudly: a silent failure would drop rules or files."""
    proc = subprocess.run(["git", "--no-pager", *args], cwd=REPO, capture_output=True,
                          text=True, errors="replace", timeout=30, check=False)
    if proc.returncode not in ok:
        raise SystemExit(f"git {args[0]} failed with exit code {proc.returncode}; scan aborted")
    return proc.stdout.strip()


def _computer_names():
    names = [socket.gethostname(), socket.gethostname().split(".")[0]]
    for key in ("ComputerName", "LocalHostName"):
        try:
            proc = subprocess.run(["scutil", "--get", key], capture_output=True, text=True, timeout=10, check=False)
        except FileNotFoundError:    # not macOS
            break
        names.append(proc.stdout.strip())
    return names


def _secret_values():
    """Secret-looking values from the environment and local .env files (memory only)."""
    pairs = list(os.environ.items())
    for env_file in REPO.glob(".env*"):
        if env_file.name.endswith(".example"):
            continue
        for line in env_file.read_text(errors="replace").splitlines():
            key, sep, value = line.partition("=")
            if sep:
                pairs.append((key, re.sub(r"\s+#.*$", "", value).strip().strip("'\"")))
    return [v for k, v in pairs
            if re.search(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL", k, re.IGNORECASE) and len(v) >= 8]


def build_rules():
    """Return [(rule_name, compiled_regex)] including live local identifiers."""
    git_name = _git("config", "user.name", ok=(0, 1))
    literals = {
        "os-username": [getpass.getuser()],
        "home-path": [str(Path.home())],
        "hostname": _computer_names(),
        "repo-parent-path": [str(REPO.parent)],
        "git-user-name": [git_name],
        "git-user-email": [_git("config", "user.email", ok=(0, 1))],
        "env-value": _secret_values(),
    }
    rules = [(name, re.compile(re.escape(v), re.IGNORECASE))
             for name, values in literals.items() for v in values if len(v) >= 4]
    rules += [("git-user-name-part", re.compile(rf"\b{re.escape(w)}\b", re.IGNORECASE))
              for w in git_name.split() if len(w) >= 4]
    patterns = {
        "secret-openai": r"\bsk-[A-Za-z0-9_-]{16,}",
        "secret-github": r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})",
        "secret-huggingface": r"\bhf_[A-Za-z0-9]{20,}",
        "secret-nvidia": r"\bnvapi-[A-Za-z0-9_-]{20,}",
        "secret-google": r"\bAIza[A-Za-z0-9_-]{30,}",
        "secret-slack": r"\bxox[abprs]-[A-Za-z0-9-]{10,}",
        "secret-aws": r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
        "secret-jwt": r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}",
        "secret-bearer": r"Bearer\s+[A-Za-z0-9._-]{12,}",
        "secret-assignment": r"(?i:api[_-]?key|token|secret|password)[\"']?\s*[=:]\s*[\"']?"
                             r"(?!(?i:your)[-_])(?=[A-Za-z_-]*\d)[A-Za-z0-9_-]{16,}",
        "private-key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
        "private-ip": r"\b(?:10(?:\.\d{1,3}){3}|192\.168(?:\.\d{1,3}){2}|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2}"
                      r"|169\.254(?:\.\d{1,3}){2}|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])(?:\.\d{1,3}){2})\b",
        "private-ipv6": r"\b(?:f[cd][0-9a-f]{2}|fe80):[0-9a-f]{0,4}:[0-9a-f:]+",
        "home-directory": r"(?:/Users/|/home/(?!YOUR_USER)|[A-Z]:\\{1,2}Users\\{1,2})[A-Za-z0-9._-]+",
        "email": r"[A-Za-z0-9._%+-]{2,}@" + NOT_EXAMPLE + r"[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
    }
    rules += [(name, re.compile(p)) for name, p in patterns.items()]
    return rules


def public_allowlist():
    """Exact public identifiers only, derived from the git remote and user name."""
    allowed = [r"demo_tok_000000"]
    remote = _git("remote", "get-url", "origin", ok=(0, 2, 128))
    match = re.search(r"github\.com[:/]([^/]+)/", remote)
    if match:
        owner = re.escape(match.group(1))
        allowed += [
            rf"github\.com/{owner}(?![A-Za-z0-9-])",          # repo links
            rf"(?i:{owner})\.github\.io",                     # landing page
            rf"(?<=maintainer=\"){owner}(?=\")",              # Dockerfile label
        ]
        name = re.escape(_git("config", "user.name", ok=(0, 1)))
        if name:
            allowed += [
                rf"(?<=github\.com/{match.group(1)}\">){name}(?=</a>)",   # landing page footer
                rf"(?<=Copyright \(c\) 2026 ){name}",                     # LICENSE
            ]
    return re.compile("|".join(allowed))


def scan_text(label, text, rules, allow):
    findings = []
    for number, line in enumerate(text.splitlines(), 1):
        cleaned = allow.sub("", line)
        findings += [(rule, label, number) for rule, rx in rules if rx.search(cleaned)]
    return findings


# Compressed pixel data can spell email-shaped junk, so inside media files an
# email only counts if it ends in a real-world TLD. Text files keep the strict rule.
MEDIA_EMAIL = re.compile(
    r"[A-Za-z0-9._%+-]{2,}@" + NOT_EXAMPLE + r"[A-Za-z0-9.-]+\."
    r"(?:com|org|net|edu|gov|io|ai|dev|co|us|uk|de|fr|ca|au|jp|nl|se|ch|in|br|it|es|eu|me|info|app|local|lan)\b")


def scan_targets():
    """Every file git would publish: tracked plus untracked, minus ignored."""
    names = _git("ls-files", "-co", "--exclude-standard", "-z").split("\0")
    return sorted(REPO / n for n in set(names) if n and (REPO / n).is_file())


def scan_repo(extra_texts=None, extra_files=()):
    """Scan the repo, the diffs, transcripts and staged files. Return (findings, counts)."""
    rules, allow = build_rules(), public_allowlist()
    media_rules = [(n, MEDIA_EMAIL if n == "email" else rx) for n, rx in rules]
    findings, counts = [], {"text": 0, "media": 0, "transcript": 0}
    for path in [*scan_targets(), *extra_files]:
        label = str(path.relative_to(REPO)) if path.is_relative_to(REPO) else f"staged/{path.name}"
        data = path.read_bytes()
        if path.suffix.lower() in MEDIA:
            counts["media"] += 1
            # printable runs only, so random compressed bytes do not false-positive
            text = "\n".join(s.decode() for s in re.findall(rb"[ -~]{6,}", data))
            findings += scan_text(label, text, media_rules, allow)
        else:
            counts["text"] += 1
            findings += scan_text(label, data.decode(errors="replace"), rules, allow)
    for name, args in (("git diff", ["diff"]), ("git diff --cached", ["diff", "--cached"])):
        findings += scan_text(name, _git(*args), rules, allow)
    for name, text in (extra_texts or {}).items():
        counts["transcript"] += 1
        findings += scan_text(name, text, rules, allow)
    return findings, counts


def report(findings, counts):
    for rule, label, number in findings:
        print(f"  LEAK rule={rule} at {label}:{number}")
    verdict = "PASS" if not findings else f"FAIL ({len(findings)} findings)"
    print(f"Leak scan {verdict}: {counts['text']} text files, {counts['media']} media files, "
          f"{counts['transcript']} transcripts, git diffs. Image pixels are not read (no OCR).")
    return not findings


if __name__ == "__main__":
    sys.exit(0 if report(*scan_repo()) else 1)
