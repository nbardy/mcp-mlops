from pathlib import Path

from llm_tools import run_safe_cmd, tail_until_uuid


def test_run_safe_cmd_creates_logs(tmp_path):
    base = tmp_path / "runs"
    text, data = run_safe_cmd(
        ["bash", "-lc", "printf 'hello'"],
        base=str(base),
        seconds=0.5,
        tail_lines=10,
    )

    assert "UUID:" in text
    assert data["stdout_tail"].startswith("hello")
    assert data["returncode"] == 0
    for path in data["log_paths"].values():
        assert Path(path).exists()


def test_tail_until_uuid_matches_pattern(tmp_path):
    base = tmp_path / "state"
    _, data = run_safe_cmd(
        ["bash", "-lc", "(sleep 0.3; printf 'ready\\n')"],
        base=str(base),
        seconds=0.05,
        tail_lines=5,
    )

    class Ctx:
        def __init__(self):
            self.lines = []

        def info(self, message: str) -> None:
            self.lines.append(message)

    ctx = Ctx()
    text, tail = tail_until_uuid(
        data["uuid"],
        base=str(base),
        until="ready",
        timeout=2.0,
        follow=True,
        ctx=ctx,
    )

    assert "Condition met" in text
    assert tail["matched"] is True
    assert any("ready" in line for line in ctx.lines)
