"""Build, tag and push the app images to the local Docker registry (docs/delivery.md).

    python tools/push_images.py                  # backend and frontend, Git version + latest
    python tools/push_images.py --dry-run        # print the docker commands only
    python tools/push_images.py --only backend --registry localhost:5001

Each image gets two tags in the registry (service `registry` of docker-compose.yml,
http://localhost:5001): the Git version of the checkout (`git describe --tags --always`, so
`v6.3.0-monitoring` on a release tag, `v6.3.0-monitoring-2-gabc1234` after it) and `latest`.
Staging and prod (infra/compose) pull an image by its version tag; a rollback is a restart on
the previous tag (docs/delivery.md). A tree with uncommitted changes is refused: its version
tag would not describe what is in the image (`--allow-dirty` tags it `<version>-dirty`).

Only the standard library: the CI job `hooks` tests it with pytest alone
(tools/tests/test_push_images.py). GitHub Actions does not run it: a runner cannot reach this
machine's registry (docs/delivery.md).
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REGISTRY = "localhost:5001"
# A Docker tag: 128 characters at most, letters, digits, `_`, `.` and `-`, not first `.`/`-`.
TAG = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")


@dataclass(frozen=True)
class Image:
    name: str  # repository in the registry
    context: str  # build context, relative to the repository root
    dockerfile: str


# The backend imports the module packages: its context is the root (backend/Dockerfile).
IMAGES = {
    "backend": Image("tujya-backend", ".", "backend/Dockerfile"),
    "frontend": Image("tujya-frontend", "frontend", "frontend/Dockerfile"),
}

Runner = Callable[[Sequence[str]], str]


def run(command: Sequence[str]) -> str:
    """Run a command from the repository root; its output, or exit on failure."""
    # Fixed git and docker commands built by this script: no shell, no outside input.
    done = subprocess.run(  # noqa: S603
        command, cwd=ROOT, capture_output=True, text=True, check=False
    )
    if done.returncode != 0:
        sys.exit(f"{' '.join(command)} failed:\n{done.stderr.strip()}")
    return done.stdout.strip()


def stream(command: Sequence[str]) -> str:
    """Run a docker command from the repository root, its output on the terminal."""
    if subprocess.run(command, cwd=ROOT, check=False).returncode != 0:  # noqa: S603
        sys.exit(f"{' '.join(command)} failed.")
    return ""


def git_version(runner: Runner = run, *, allow_dirty: bool = False) -> tuple[str, str]:
    """(version tag, full commit sha) of the checkout."""
    version = runner(["git", "describe", "--tags", "--always"])
    commit = runner(["git", "rev-parse", "HEAD"])
    if runner(["git", "status", "--porcelain", "--untracked-files=no"]):
        if not allow_dirty:
            sys.exit(
                "Uncommitted changes: commit them first, so the version tag describes the "
                "image (or pass --allow-dirty)."
            )
        version += "-dirty"
    if not TAG.fullmatch(version):
        sys.exit(f"{version!r} is not a valid Docker tag.")
    return version, commit


def commands(image: Image, registry: str, version: str, commit: str) -> list[list[str]]:
    """docker build (with the OCI version labels), tag latest, push both tags."""
    versioned = f"{registry}/{image.name}:{version}"
    latest = f"{registry}/{image.name}:latest"
    return [
        [
            "docker", "build",
            "-f", image.dockerfile,
            "-t", versioned,
            "--label", f"org.opencontainers.image.version={version}",
            "--label", f"org.opencontainers.image.revision={commit}",
            "--label", "org.opencontainers.image.source=https://github.com/melekbouabid/syRX",
            image.context,
        ],
        ["docker", "tag", versioned, latest],
        ["docker", "push", versioned],
        ["docker", "push", latest],
    ]  # fmt: skip


def main(argv: Sequence[str] | None = None, git: Runner = run, docker: Runner = stream) -> int:
    parser = argparse.ArgumentParser(prog="python tools/push_images.py", description=__doc__)
    parser.add_argument("--registry", default=DEFAULT_REGISTRY, help="host:port of the registry")
    parser.add_argument("--only", choices=sorted(IMAGES), action="append", help="one image")
    parser.add_argument("--dry-run", action="store_true", help="print the commands, run none")
    parser.add_argument("--allow-dirty", action="store_true", help="tag <version>-dirty")
    args = parser.parse_args(argv)

    version, commit = git_version(git, allow_dirty=args.allow_dirty)
    for key in args.only or sorted(IMAGES):
        for command in commands(IMAGES[key], args.registry, version, commit):
            print("+", " ".join(command), flush=True)
            if not args.dry_run:
                docker(command)
    print(f"Version {version}: TUJYA_VERSION={version} (docs/delivery.md)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
