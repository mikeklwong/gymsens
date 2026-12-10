#!/usr/bin/env python3
"""Build an isolated Hugging Face Gradio Space and optionally publish it privately.

Requires HF_TOKEN in environment for deploy; NEVER log or commit the token.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SPACE_FILES = {
    "README.md": "spaces/README.md",
    "app.py": "lab_app.py",
    "lab_core.py": "lab_core.py",
    "gym_core.py": "gym_core.py",
    "gym_occupancy.py": "gym_occupancy.py",
    "gymsens_learning.py": "gymsens_learning.py",
    "evaluate.py": "evaluate.py",
    "requirements.txt": "requirements-lab.txt",
}


def build_space(destination: str | Path):
    folder = Path(destination)
    folder.mkdir(parents=True, exist_ok=True)
    for target, src in SPACE_FILES.items():
        source = ROOT / src
        if not source.is_file():
            raise FileNotFoundError(f"Missing source: {src}")
        shutil.copyfile(source, folder / target)
    return folder


def main(argv=None):
    parser = argparse.ArgumentParser(description="Prepare and publish a private gymsens Gradio Space")
    parser.add_argument("--space-id", help="Hugging Face namespace/gymsens-lab")
    parser.add_argument("--dry-run", action="store_true", help="Package into a temporary directory without deployment")
    parser.add_argument("--output", help="Optional local Space staging directory (works with --dry-run)")
    args = parser.parse_args(argv)
    if not args.dry_run and (not args.space_id or not re.fullmatch(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*", args.space_id)):
        parser.error("Provide --space-id like username/gymsens-lab")
    if not args.dry_run and not os.environ.get("HF_TOKEN"):
        parser.error("HF_TOKEN environment variable is missing; add it as a GitHub Actions secret")
    out = Path(args.output) if args.output else Path(tempfile.mkdtemp(prefix="gymsens-space-"))
    try:
        build_space(out)
        if args.dry_run:
            print("Space build verified:")
            for file in sorted(out.iterdir()):
                print(f" - {file.name} ({file.stat().st_size} bytes)")
            return 0
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ["HF_TOKEN"])
        try:
            existing = api.repo_info(repo_id=args.space_id, repo_type="space")
        except Exception as exc:
            # Only a definite 404 means the Space is absent; fail closed on auth errors.
            from huggingface_hub.errors import RepositoryNotFoundError
            if not isinstance(exc, RepositoryNotFoundError):
                raise
            existing = None
        if existing is not None and not existing.private:
            raise RuntimeError("Refusing to upload to a public Space; create a new PRIVATE Space ID")
        api.create_repo(repo_id=args.space_id, repo_type="space", space_sdk="gradio",
                        private=True, exist_ok=True)
        api.upload_folder(folder_path=str(out), repo_id=args.space_id, repo_type="space",
                          commit_message="Deploy gymsens Lab (authorized offline demo)")
        print(f"Published PRIVATE Space: https://huggingface.co/spaces/{args.space_id}")
        return 0
    finally:
        if not args.output:
            shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
