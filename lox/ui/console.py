"""
Clean, non-bloated terminal UI for LOX.
Provides single-line in-place progress bars, compact 1-line tool logs,
and scannable generation/hypothesis summary tables without spamming stdout.
"""

from __future__ import annotations

import sys
import threading
import time


class ConsoleUI:
    """Compact ANSI terminal logger designed for high signal-to-noise ratio."""

    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    CYAN = "\033[36m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    RED = "\033[31m"
    MAGENTA = "\033[35m"
    BLUE = "\033[34m"
    BRIGHT_CYAN = "\033[96m"
    BRIGHT_GREEN = "\033[92m"
    BRIGHT_MAGENTA = "\033[95m"

    def __init__(self, enabled: bool = True, use_color: bool | None = None):
        self.enabled = enabled
        self.use_color = sys.stdout.isatty() if use_color is None else use_color
        self._in_progress_line = False
        self._lock = threading.Lock()

    def _c(self, color: str, text: str) -> str:
        if not self.use_color or not color:
            return text
        return f"{color}{text}{self.RESET}"

    def style(self, text: str, color: str = "") -> str:
        """Styles `text` with ANSI color/weight when TTY color is enabled."""
        return self._c(color, str(text))

    def _ts(self) -> str:
        return self._c(self.DIM, time.strftime("%H:%M:%S"))

    def _clear_progress(self) -> None:
        if self._in_progress_line and self.enabled:
            sys.stdout.write("\r\033[K")
            sys.stdout.flush()
            self._in_progress_line = False

    def header(self, title: str) -> None:
        if not self.enabled:
            return
        t = str(title or "")
        with self._lock:
            self._clear_progress()
            line = "═" * max(8, 74 - len(t))
            print("\n" + self._c(self.BOLD + self.BRIGHT_CYAN, f"═══ {t} {line}"))

    def phase(self, tag: str, msg: str, color: str | None = None) -> None:
        """Prints a timestamped, badged stage transition line (`▶ [TAG] msg`)."""
        if not self.enabled:
            return
        col = color if color is not None else self.BRIGHT_CYAN
        tag_s = f"[{str(tag):<6}]"
        with self._lock:
            self._clear_progress()
            print(
                f"  {self._ts()} {self._c(self.BOLD + col, '▶')} {self._c(self.BOLD + col, tag_s)} {msg}"
            )

    def success(self, msg: str, tag: str | None = None) -> None:
        """Prints a timestamped completion/win line (`✓ ...`)."""
        if not self.enabled:
            return
        prefix = f"{self._c(self.BOLD + self.GREEN, f'[{tag:<6}]')} " if tag else ""
        with self._lock:
            self._clear_progress()
            print(
                f"  {self._ts()} {self._c(self.BOLD + self.GREEN, '✓')} {prefix}{msg}"
            )

    def detail(self, msg: str, branch: str = "├─") -> None:
        """Prints an indented tree detail line aligned beneath a timestamped stage."""
        if not self.enabled:
            return
        with self._lock:
            self._clear_progress()
            print(f"             {self._c(self.DIM, branch)} {msg}")

    def delta_str(self, val: float, fmt: str = "+.3f") -> str:
        """Formats a numeric delta in green (>0), red (<0), or dim (~0)."""
        s = format(float(val), fmt)
        if val > 1e-9:
            return self._c(self.GREEN, s)
        if val < -1e-9:
            return self._c(self.RED, s)
        return self._c(self.DIM, s)

    def tool_call(
        self,
        turn_idx: int,
        tool_name: str,
        arg_summary: str | None,
        result_summary: str | None,
        elapsed_ms: float | None,
        agent_role: str | None = "",
    ) -> None:
        if not self.enabled:
            return
        role_s = str(agent_role or "")
        tool_s = str(tool_name or "")
        arg_s = str(arg_summary or "")
        res_s = str(result_summary or "")
        ms_v = float(elapsed_ms or 0.0)
        turn_i = int(turn_idx or 0)

        is_swarm = role_s not in ("", "author")
        if is_swarm and tool_s in (
            "query_monster",
            "query_item",
            "query_policy_docs",
            "read_skill",
        ):
            res_low = res_s.lower()
            if "error" not in res_low and "not found" not in res_low:
                return

        arg_clean = " ".join(arg_s.strip().split())
        if len(arg_clean) > 56:
            arg_clean = arg_clean[:53] + "..."
        res_clean = " ".join(res_s.strip().split())
        if len(res_clean) > 72:
            res_clean = res_clean[:69] + "..."

        res_low = res_clean.lower()
        is_err = (
            res_low.startswith(
                (
                    "error:",
                    "runtime error",
                    "sandbox",
                    "sql error",
                    "tool_arg_error",
                    "differential_",
                    "contract_validation_error",
                )
            )
            or "ok=false" in res_low[:60]
        )
        if is_err:
            tool_col = self.RED
            res_styled = self._c(self.RED, res_clean)
        elif tool_s in ("edit_file", "write_file", "delete_file", "revert_workspace"):
            tool_col = self.YELLOW
            res_styled = (
                self._c(self.GREEN, res_clean) if "ok=true" in res_low else res_clean
            )
        elif tool_s in (
            "validate_workspace",
            "submit_contract",
            "submit_audit",
            "record_hypotheses",
        ):
            tool_col = self.GREEN
            res_styled = self._c(self.GREEN, res_clean)
        else:
            tool_col = self.CYAN
            res_styled = res_clean

        turn_tag = f"[{role_s[:14]}:T{turn_i}]" if is_swarm else f"[T{turn_i}]"
        with self._lock:
            self._clear_progress()
            print(
                f"    {self._c(self.DIM, f'{turn_tag:<17}')} "
                f"{self._c(tool_col, f'{tool_s:<22}')} "
                f"{self._c(self.DIM, f'({arg_clean})')} -> {res_styled} "
                f"{self._c(self.DIM, f'[{ms_v:.0f}ms]')}"
            )

    def progress(
        self,
        triggered_done: int | None,
        triggered_target: int | None,
        raw_done: int | None,
        steps_per_sec: float | None,
        avg_depth: float | None,
        max_depth: int | None,
        outliers: int | None = 0,
    ) -> None:
        if not self.enabled:
            return
        td_i = int(triggered_done or 0)
        tt_i = int(triggered_target or 0)
        rd_i = int(raw_done or 0)
        out_i = int(outliers or 0)
        with self._lock:
            pct = min(100.0, 100.0 * td_i / max(1, tt_i)) if tt_i > 0 else 100.0
            bar_len = 16
            filled = int(round(bar_len * pct / 100.0))
            bar = "█" * filled + "░" * (bar_len - filled)
            avg_d_v = float(avg_depth if avg_depth is not None else 0.0)
            sps_v = float(steps_per_sec if steps_per_sec is not None else 0.0)
            max_d_v = int(max_depth if max_depth is not None else 0)
            msg = (
                f"\r  {self._c(self.CYAN, f'[{bar}]')} {pct:5.1f}% │ "
                f"Trig: {td_i:,}/{tt_i:,} "
                f"{self._c(self.DIM, f'(raw {rd_i:,})')} │ "
                f"{sps_v:,.0f} sps │ "
                f"Depth: {avg_d_v:.2f} (max {max_d_v}) │ "
                f"Outliers: {out_i}"
            )
            sys.stdout.write(msg + "\033[K")
            sys.stdout.flush()
            self._in_progress_line = True

    def status(self, msg: str) -> None:
        """Prints a temporary status line in place (cleared on next log)."""
        if not self.enabled:
            return
        with self._lock:
            if self._in_progress_line:
                sys.stdout.write("\r\033[K")
            sys.stdout.write(f"\r  {self._c(self.DIM, '…')} {self._c(self.DIM, msg)}")
            sys.stdout.flush()
            self._in_progress_line = True

    def info(self, msg: str) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._clear_progress()
            print(f"  {self._ts()} {self._c(self.CYAN, '•')} {msg}")

    def warn(self, msg: str) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._clear_progress()
            print(
                f"  {self._ts()} {self._c(self.YELLOW, '!')} {self._c(self.YELLOW, msg)}"
            )

    def error(self, msg: str) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._clear_progress()
            print(f"  {self._ts()} {self._c(self.RED, '✗')} {self._c(self.RED, msg)}")


ui = ConsoleUI()
