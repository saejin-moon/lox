"""
Clean, non-bloated terminal UI for LOX.
Provides single-line in-place progress bars, compact 1-line tool logs,
and scannable generation/hypothesis summary tables without spamming stdout.
"""

from __future__ import annotations

import sys
import threading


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

    def __init__(self, enabled: bool = True, use_color: bool | None = None):
        self.enabled = enabled
        self.use_color = sys.stdout.isatty() if use_color is None else use_color
        self._in_progress_line = False
        self._lock = threading.Lock()

    def _c(self, color: str, text: str) -> str:
        if not self.use_color:
            return text
        return f"{color}{text}{self.RESET}"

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
            line = "═" * max(10, 72 - len(t))
            print("\n" + self._c(self.BOLD + self.CYAN, f"═══ {t} {line}"))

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
        if len(arg_clean) > 42:
            arg_clean = arg_clean[:39] + "..."
        res_clean = " ".join(res_s.strip().split())
        if len(res_clean) > 46:
            res_clean = res_clean[:43] + "..."

        turn_tag = f"[{role_s[:16]}:T{turn_i}]" if is_swarm else f"[T{turn_i}]"
        with self._lock:
            self._clear_progress()
            print(
                f"  {self._c(self.DIM, turn_tag)} "
                f"{self._c(self.CYAN, f'{tool_s:<18}')} "
                f"{self._c(self.DIM, f'({arg_clean})')} -> {res_clean} "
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
            print(f"  {self._c(self.CYAN, '•')} {msg}")

    def warn(self, msg: str) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._clear_progress()
            print(f"  {self._c(self.YELLOW, '!')} {msg}")

    def error(self, msg: str) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._clear_progress()
            print(f"  {self._c(self.RED, '✗')} {msg}")


ui = ConsoleUI()
