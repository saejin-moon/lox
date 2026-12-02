"""Domain-scoped tests for LOX ConsoleUI."""

from __future__ import annotations

from lox.ui.console import ConsoleUI


def test_compact_console_ui_rendering(capsys):
    console = ConsoleUI(use_color=False)
    console.header("LOX Gen 1")
    console.tool_call(
        1, "query_db", "SELECT * FROM runs WHERE is_outlier_good = TRUE", "5 rows", 12.4
    )
    console.progress(
        triggered_done=1000,
        triggered_target=1000,
        raw_done=1250,
        steps_per_sec=45000.0,
        avg_depth=4.25,
        max_depth=11,
        outliers=18,
    )
    console.info("Campaign step complete")
    console.warn("Minor warning")
    console.error("Hard failure")
    captured = capsys.readouterr().out
    assert "LOX Gen 1" in captured
    assert "[T1]" in captured
    assert "Campaign step complete" in captured
    assert "Minor warning" in captured
    assert "Hard failure" in captured
