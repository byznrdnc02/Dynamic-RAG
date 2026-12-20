"""Verify the allowlisted release, including its archive and frozen source hashes."""
import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "provenance/release_sha256.json"
IGNORED = {".git", ".local", ".venv", "__pycache__", ".pytest_cache"}
ALLOWED = {".py",".md",".csv",".json",".svg",".txt",".lock",".ndjson"}
SECRET = [
    re.compile(rb"sk-(?:or-v1-|proj-)?[A-Za-z0-9_-]{22,}"),
    re.compile(rb"(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[A-Z0-9]{16})"),
    re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(rb"(?im)^\s*(?:OPENROUTER_API_KEY|OPENAI_API_KEY|HF_TOKEN)\s*=\s*['\"]?[A-Za-z0-9_-]{12,}"),
    re.compile(rb"[A-Za-z]:[/\\]+Users[/\\]",re.I),
]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def files(directory):
    for path in sorted(directory.iterdir()):
        if path.name in IGNORED:
            continue
        if path.is_symlink():
            raise ValueError(f"Unexpected symlink: {path.relative_to(ROOT)}")
        if path.is_dir():
            yield from files(path)
        elif path != MANIFEST:
            yield path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal",action="store_true",help="Maintainers only: refresh the checksum manifest")
    args = parser.parse_args()
    inventory = {}
    for path in files(ROOT):
        name = path.relative_to(ROOT).as_posix()
        if path.suffix.lower() not in ALLOWED and name not in {".env.example",".gitignore",".gitattributes"}:
            raise ValueError(f"Unexpected release file type: {name}")
        contents = path.read_bytes()
        if any(rx.search(contents) for rx in SECRET):
            raise ValueError(f"Potential private material in {name}; no match contents printed")
        inventory[name] = sha(contents)
    settings = json.loads((ROOT/"configs/router.json").read_text(encoding="utf8"))
    for file, expected in settings["feature_and_rule_sources"].items():
        if inventory[file] != expected:
            raise ValueError(f"Frozen policy input changed: {file}")
    if args.seal:
        MANIFEST.write_text(json.dumps(inventory,indent=2)+"\n",encoding="utf8")
    elif json.loads(MANIFEST.read_text(encoding="utf8")) != inventory:
        raise ValueError("Release checksum manifest differs from this checkout")
    print(f"Verified {len(inventory)} files, three frozen router sources, and release content scan")


if __name__ == "__main__":
    main()
