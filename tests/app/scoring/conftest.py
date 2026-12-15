"""Network-free scoring app, separate from the published real-data fixture."""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import sys
import time

from conftest import wait_for_app_ready
import pytest


@contextmanager
def _serve(root: Path, *flags: str):
    """Launch the synthetic app in its own process and yield its URL."""
    script = Path(__file__).with_name("synthetic_app.py")
    with (root / "server.log").open("w") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import runpy,sys; runpy.run_path(sys.argv[1], run_name='__main__')",
                str(script),
                *flags,
                str(root),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 60
            while not (root / "url").exists():
                if process.poll() is not None or time.monotonic() > deadline:
                    pytest.fail((root / "server.log").read_text())
                time.sleep(0.1)
            yield (root / "url").read_text()
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)


@pytest.fixture(scope="session")
def app_url(tmp_path_factory):
    """Use ML_PEG_SCORING_TEST_URL or launch an isolated deterministic app."""
    external_url = os.environ.get("ML_PEG_SCORING_TEST_URL")
    if external_url:
        yield external_url
        return
    with _serve(tmp_path_factory.mktemp("scoring-app")) as url:
        yield url


@pytest.fixture(scope="session")
def partial_app_url(tmp_path_factory):
    """Launch the app holding the partial filtering benchmark."""
    with _serve(tmp_path_factory.mktemp("partial-app"), "--partial") as url:
        yield url


@pytest.fixture
def partial_page(page, partial_app_url):  # noqa: ANN001
    """Return a loaded page for the partial filtering app."""
    page.add_init_script(
        "try { window.localStorage.setItem('onboarding-state-store', "
        "JSON.stringify({completed: true})); } catch (e) {}"
    )
    page.goto(partial_app_url)
    wait_for_app_ready(page)
    return page


@pytest.fixture
def page_errors(page):
    """Fail on browser exceptions or failed Dash callback responses."""
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on(
        "response",
        lambda response: (
            errors.append(f"{response.status}: {response.url}")
            if response.status >= 400 and "_dash-update-component" in response.url
            else None
        ),
    )
    yield errors
    assert not errors, errors
