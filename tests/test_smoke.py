import subprocess
import sys


def test_init_requires_database_url() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "rag", "init"],
        env={"DATABASE_URL": ""},
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1
    assert result.stdout == ""
    assert "DATABASE_URL" in result.stderr
    assert "Traceback" not in result.stderr
