import pytest

from data_analyst_agent.sandbox import SandboxViolation, check_code, run_analysis

FRAMES = [{"columns": ["region", "revenue"], "rows": [["West", 10.0], ["East", 30.0]]}]


def test_runs_code_and_saves_chart():
    code = "print(df['revenue'].sum())\nfig, ax = plt.subplots()\nax.bar(df['region'], df['revenue'])\nsave_chart(fig)"
    result = run_analysis(code, FRAMES, timeout_s=60)
    assert result.ok, result.error
    assert "40.0" in result.stdout
    assert result.chart_png and result.chart_png[:4] == b"\x89PNG"


@pytest.mark.parametrize(
    "code",
    [
        "import os\nos.system('ls')",
        "import subprocess",
        "open('/etc/passwd').read()",
        "df.to_csv('x.csv')",
        "pd.read_csv('/etc/passwd')",
        "().__class__.__bases__",
        "eval('1+1')",
        "plt.savefig('/tmp/x.png')",
        "from pathlib import Path",
    ],
)
def test_blocked_code(code):
    with pytest.raises(SandboxViolation):
        check_code(code)


def test_runtime_error_is_reported():
    result = run_analysis("print(1/0)", FRAMES, timeout_s=60)
    assert not result.ok and "ZeroDivisionError" in result.error


def test_timeout():
    result = run_analysis("while True:\n    pass", FRAMES, timeout_s=2)
    assert not result.ok and "Timed out" in result.error
