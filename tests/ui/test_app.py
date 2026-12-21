"""Tests for the Streamlit Web UI (`auditor.ui.app`) and subprocess timeout handling."""

from __future__ import annotations

import io
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest

st = pytest.importorskip("streamlit")

from auditor.reporting import AuditReport  # noqa: E402
from auditor.schemas import PaperVariant  # noqa: E402
from auditor.ui import app as ui_app  # noqa: E402
from auditor.ui.audit import AuditRequest  # noqa: E402


class _FakeStatus:
    def __init__(self, label: str, expanded: bool = True) -> None:
        self.updates: list[dict[str, Any]] = []

    def __enter__(self) -> _FakeStatus:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def update(self, **kwargs: Any) -> None:
        self.updates.append(kwargs)


class _FakePlaceholder:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def markdown(self, text: str) -> None:
        self.messages.append(text)

    def code(self, text: str, language: str | None = None) -> None:
        self.messages.append(text)


class _FakeProcess:
    def __init__(
        self,
        lines: list[str],
        *,
        returncode: int | None = 0,
        ignore_terminate: bool = False,
    ) -> None:
        self.stdout = io.StringIO("".join(lines))
        self.returncode = returncode
        self.ignore_terminate = ignore_terminate
        self.terminated = False
        self.killed = False
        self.wait_calls = 0

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        if not self.ignore_terminate:
            self.returncode = -15

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    def wait(self, timeout: float | None = None) -> int:
        self.wait_calls += 1
        if self.returncode is None:
            raise subprocess.TimeoutExpired(cmd="auditor", timeout=timeout or 0.0)
        return self.returncode


def _write_report(run_dir: Path, run_id: str) -> Path:
    report_path = run_dir / "p1-original" / "report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = AuditReport(
        run_id=run_id,
        paper_id="p1",
        variant=PaperVariant.ORIGINAL,
        title="Test Paper",
        notice="Advisory only.",
        tasks=1,
        task_outcomes={"checked": 1},
    )
    report_path.write_text(report.model_dump_json(), encoding="utf-8")
    return report_path


def test_md_escapes_markdown_and_collapses_whitespace() -> None:
    raw = "learning_rate * 2\n[ref] #1 $x$"
    escaped = ui_app.md(raw)
    assert "\n" not in escaped
    assert r"\_" in escaped
    assert r"\*" in escaped
    assert r"\[ref\]" in escaped
    assert r"\#1" in escaped
    assert r"\$x\$" in escaped


def test_reachable_handles_status_codes_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Resp:
        def __init__(self, code: int) -> None:
            self.status_code = code

    monkeypatch.setattr(httpx, "get", lambda url, timeout: _Resp(200))
    assert ui_app.reachable("http://example.test") is True

    monkeypatch.setattr(httpx, "get", lambda url, timeout: _Resp(503))
    assert ui_app.reachable("http://example.test") is False

    def _boom(url: str, timeout: float) -> _Resp:
        raise httpx.ConnectError("down")

    monkeypatch.setattr(httpx, "get", _boom)
    assert ui_app.reachable("http://example.test") is False


def test_stop_process_terminates_then_kills_unresponsive_child() -> None:
    polite = _FakeProcess([], returncode=None, ignore_terminate=False)
    ui_app._stop_process(polite)  # type: ignore[arg-type]
    assert polite.terminated is True
    assert polite.killed is False

    stubborn = _FakeProcess([], returncode=None, ignore_terminate=True)
    ui_app._stop_process(stubborn)  # type: ignore[arg-type]
    assert stubborn.terminated is True
    assert stubborn.killed is True


def test_run_audit_returns_report_on_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_status = _FakeStatus("Auditing")
    monkeypatch.setattr(ui_app, "new_run_id", lambda: "ui-test-ok")
    monkeypatch.setattr(st, "status", lambda label, expanded=True: fake_status)
    monkeypatch.setattr(st, "empty", _FakePlaceholder)

    run_dir = tmp_path / "ui-test-ok"
    expected = _write_report(run_dir, "ui-test-ok")
    proc = _FakeProcess(["starting audit\n", "finished\n"], returncode=0)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: proc)

    report = ui_app.run_audit(AuditRequest(paper=tmp_path / "p.json", runs_dir=tmp_path))
    assert report == expected
    assert fake_status.updates[-1]["state"] == "complete"
    assert proc.stdout.closed


def test_run_audit_handles_incomplete_and_failed_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_status = _FakeStatus("Auditing")
    monkeypatch.setattr(ui_app, "new_run_id", lambda: "ui-test-partial")
    monkeypatch.setattr(st, "status", lambda label, expanded=True: fake_status)
    monkeypatch.setattr(st, "empty", _FakePlaceholder)

    expected = _write_report(tmp_path / "ui-test-partial", "ui-test-partial")
    proc_partial = _FakeProcess(["limit reached\n"], returncode=2)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: proc_partial)
    assert ui_app.run_audit(AuditRequest(paper=tmp_path / "p.json", runs_dir=tmp_path)) == expected
    assert fake_status.updates[-1]["state"] == "error"

    proc_fail = _FakeProcess(["boom\n"], returncode=1)
    monkeypatch.setattr(ui_app, "new_run_id", lambda: "ui-test-fail")
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: proc_fail)
    assert ui_app.run_audit(AuditRequest(paper=tmp_path / "p.json", runs_dir=tmp_path)) is None
    assert fake_status.updates[-1]["state"] == "error"


def test_run_audit_enforces_timeout_and_kills_hanging_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_status = _FakeStatus("Auditing")
    monkeypatch.setattr(ui_app, "new_run_id", lambda: "ui-test-timeout")
    monkeypatch.setattr(st, "status", lambda label, expanded=True: fake_status)
    monkeypatch.setattr(st, "empty", _FakePlaceholder)

    hanging = _FakeProcess(["still working...\n"], returncode=None, ignore_terminate=True)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: hanging)

    result = ui_app.run_audit(
        AuditRequest(paper=tmp_path / "p.json", runs_dir=tmp_path),
        max_timeout_s=0.05,
    )
    assert result is None
    assert hanging.terminated is True
    assert hanging.killed is True
    assert hanging.stdout.closed
    assert fake_status.updates[-1]["state"] == "error"
    assert "timed out" in fake_status.updates[-1]["label"].lower()


def test_run_audit_cleans_up_subprocess_on_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ui_app, "new_run_id", lambda: "ui-test-interrupt")
    monkeypatch.setattr(st, "status", lambda label, expanded=True: _FakeStatus(label))
    monkeypatch.setattr(st, "empty", _FakePlaceholder)

    hanging = _FakeProcess([], returncode=None, ignore_terminate=False)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: hanging)

    def _interrupt(_run_dir: Path, _settings: Any) -> Any:
        raise RuntimeError("browser closed")

    monkeypatch.setattr(ui_app, "progress", _interrupt)

    with pytest.raises(RuntimeError, match="browser closed"):
        ui_app.run_audit(AuditRequest(paper=tmp_path / "p.json", runs_dir=tmp_path))

    assert hanging.terminated is True
    assert hanging.stdout.closed


def test_apptest_demo_mode_renders_without_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("AUDITOR_DEMO", "1")
    monkeypatch.setenv("AUDITOR_RUNS_DIR", str(tmp_path / "runs"))
    app_path = Path(ui_app.__file__).resolve()
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    assert not at.exception
    assert at.title[0].value == "Research Paper Auditor"
