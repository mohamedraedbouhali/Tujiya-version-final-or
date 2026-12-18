"""tools/push_images.py: version tag from Git, two tags per image, nothing run in dry-run."""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "push_images.py"
spec = importlib.util.spec_from_file_location("push_images", SCRIPT)
assert spec and spec.loader
push_images = importlib.util.module_from_spec(spec)
sys.modules["push_images"] = push_images
spec.loader.exec_module(push_images)

SHA = "0123456789abcdef0123456789abcdef01234567"


def fake_git(describe: str = "v6.3.0-monitoring", dirty: bool = False):
    answers = {
        "describe": describe,
        "rev-parse": SHA,
        "status": " M backend/app/main.py" if dirty else "",
    }

    def git(command: Sequence[str]) -> str:
        assert command[0] == "git"
        return answers[command[1]]

    return git


def test_the_version_is_the_git_description_of_the_checkout() -> None:
    assert push_images.git_version(fake_git()) == ("v6.3.0-monitoring", SHA)
    after = fake_git("v6.3.0-monitoring-2-gabc1234")
    assert push_images.git_version(after)[0] == "v6.3.0-monitoring-2-gabc1234"


def test_uncommitted_changes_are_refused_unless_allowed() -> None:
    with pytest.raises(SystemExit, match="Uncommitted changes"):
        push_images.git_version(fake_git(dirty=True))
    version, _ = push_images.git_version(fake_git(dirty=True), allow_dirty=True)
    assert version == "v6.3.0-monitoring-dirty"


def test_an_invalid_docker_tag_is_refused() -> None:
    with pytest.raises(SystemExit, match="not a valid Docker tag"):
        push_images.git_version(fake_git("-bad/tag"))


def test_each_image_is_built_once_tagged_twice_and_pushed_twice() -> None:
    image = push_images.IMAGES["backend"]
    build, tag, push_version, push_latest = push_images.commands(
        image, "localhost:5001", "v6.3.0-monitoring", SHA
    )
    assert build[:2] == ["docker", "build"] and build[-1] == "."
    assert build[2:4] == ["-f", "backend/Dockerfile"]
    assert "localhost:5001/tujya-backend:v6.3.0-monitoring" in build
    assert f"org.opencontainers.image.revision={SHA}" in build
    assert "org.opencontainers.image.version=v6.3.0-monitoring" in build
    assert tag == [
        "docker",
        "tag",
        "localhost:5001/tujya-backend:v6.3.0-monitoring",
        "localhost:5001/tujya-backend:latest",
    ]
    assert push_version == ["docker", "push", "localhost:5001/tujya-backend:v6.3.0-monitoring"]
    assert push_latest == ["docker", "push", "localhost:5001/tujya-backend:latest"]
    frontend = push_images.commands(push_images.IMAGES["frontend"], "r:1", "v1", SHA)[0]
    assert frontend[-1] == "frontend" and "frontend/Dockerfile" in frontend


def test_dry_run_prints_the_commands_and_runs_none(capsys: pytest.CaptureFixture) -> None:
    ran: list[Sequence[str]] = []
    assert push_images.main(["--dry-run"], git=fake_git(), docker=ran.append) == 0
    assert ran == []
    out = capsys.readouterr().out
    for image in ("tujya-backend", "tujya-frontend"):
        for tag in ("v6.3.0-monitoring", "latest"):
            assert f"+ docker push localhost:5001/{image}:{tag}" in out
    assert "TUJYA_VERSION=v6.3.0-monitoring" in out


def test_a_real_run_sends_every_command_to_docker() -> None:
    ran: list[Sequence[str]] = []

    def docker(command: Sequence[str]) -> str:
        ran.append(command)
        return ""

    push_images.main(["--only", "frontend", "--registry", "127.0.0.1:5001"], fake_git(), docker)
    assert [c[1] for c in ran] == ["build", "tag", "push", "push"]
    assert ran[-1] == ["docker", "push", "127.0.0.1:5001/tujya-frontend:latest"]
