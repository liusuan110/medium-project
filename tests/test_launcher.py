from __future__ import annotations

from scripts.dev_launcher import run_checks


def test_launcher_diagnostics_do_not_crash_without_env():
    checks = run_checks()

    assert checks
    assert any("Python" in item.message for item in checks)
