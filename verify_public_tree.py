"""Reject tracked private artifacts and common secret-bearing text patterns."""

import argparse
from io import BytesIO
from pathlib import Path
import re
from subprocess import run
from zipfile import BadZipFile, ZipFile

PERSONAL_EMAIL = re.compile(rb"[a-z0-9._%+-]+@(?:gmail|outlook|yahoo)\.(?:com|in)\b", re.IGNORECASE)
PRIVATE_KEY = re.compile(rb"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----")
GITHUB_TOKEN = re.compile(rb"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{60,})\b")
CLOUD_ACCESS_KEY = re.compile(rb"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")
GOOGLE_API_KEY = re.compile(rb"\bAIza[A-Za-z0-9_-]{35}\b")
PATTERNS = (
    ("personal email address", PERSONAL_EMAIL),
    ("private key", PRIVATE_KEY),
    ("GitHub token", GITHUB_TOKEN),
    ("cloud access key", CLOUD_ACCESS_KEY),
    ("Google API key", GOOGLE_API_KEY),
)
ARCHIVES = {".docx", ".xlsx", ".pptx"}
MAX_SCAN_BYTES = 16_000_000


def git(repo, *args, input_bytes=None):
    result = run(["git", "-C", str(repo), *args], input=input_bytes, capture_output=True)
    if result.returncode not in (0, 1):
        raise RuntimeError(result.stderr.decode(errors="replace"))
    return result


def tracked_paths(repo):
    result = git(repo, "ls-files", "-z")
    return [Path(value.decode()) for value in result.stdout.split(b"\0") if value]


def ignored_tracked_paths(repo, paths):
    payload = b"\0".join(str(path).encode() for path in paths) + b"\0"
    result = git(repo, "check-ignore", "--no-index", "-z", "--stdin", input_bytes=payload)
    return [Path(value.decode()) for value in result.stdout.split(b"\0") if value]


def indexed_bytes(repo, path):
    result = git(repo, "show", f":{path.as_posix()}")
    if result.returncode:
        raise ValueError(f"Cannot read tracked blob from index: {path}")
    return result.stdout


def matching_patterns(path, content):
    payloads = [(str(path), content)]
    if path.suffix.casefold() in ARCHIVES:
        try:
            with ZipFile(BytesIO(content)) as archive:
                payloads.extend((f"{path}:{name}", archive.read(name)) for name in archive.namelist()
                                if name.endswith((".xml", ".rels")))
        except BadZipFile as error:
            raise ValueError(f"Invalid Office archive: {path}") from error
    return [(label, description) for label, payload in payloads for description, pattern in PATTERNS
            if pattern.search(payload)]


def verify(repo):
    repo = repo.resolve()
    paths = tracked_paths(repo)
    ignored = ignored_tracked_paths(repo, paths)
    if ignored:
        raise ValueError("Ignored paths are already tracked: " + ", ".join(map(str, ignored)))
    findings = []
    oversized = []
    for relative in paths:
        content = indexed_bytes(repo, relative)
        if len(content) > MAX_SCAN_BYTES:
            oversized.append(relative)
            continue
        findings.extend(matching_patterns(relative, content))
    if oversized:
        raise ValueError("Tracked files exceed the privacy scan limit: " +
                         ", ".join(map(str, oversized)))
    if findings:
        details = ", ".join(f"{path} ({description})" for path, description in findings)
        raise ValueError("Potential private material in tracked files: " + details)
    print(f"Verified {len(paths)} tracked paths contain no ignored artifacts or private text patterns")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    verify(parser.parse_args().repo)
