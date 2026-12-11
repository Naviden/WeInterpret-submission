"""Progress display for the relation-comparison driver (rich bar when available,
plain lines otherwise). Display only; it does not affect any result.
"""

from __future__ import annotations

import sys
import time
from typing import Any

# Tolerance used when displaying sanity-check values.
SANITY_TOLERANCE = 1e-9
SANITY_FAMILIES = ("permutation", "sign-flip")


def _rich_available() -> bool:
    try:
        import rich  # noqa: F401
    except ImportError:
        return False
    return True


class ExperimentProgress:
    """Progress bar + live sanity panel for a driver run."""

    def __init__(self, experiment: str, total: int, enabled: bool = True,
                 show_sanity: bool = True, force_terminal: bool | None = None):
        self.experiment = experiment
        self.total = total
        self.show_sanity = show_sanity
        self.written = 0
        self.skipped = 0
        self.failures: list[str] = []
        self.sanity: dict[str, float] = {}
        self._current = ""
        self._started = time.time()
        self._progress = None
        self._task = None
        self._live = None

        # `force_terminal` lets the bar render when stdout is a pipe.
        self.force_terminal = force_terminal
        self.enabled = bool(
            enabled and total > 0 and _rich_available()
            and (force_terminal or sys.stdout.isatty())
        )

    # -- lifecycle ---------------------------------------------------------

    def __enter__(self) -> "ExperimentProgress":
        if not self.enabled:
            print(f"[{self.experiment}] {self.total} conditions planned")
            return self

        from rich.console import Console
        from rich.progress import (
            BarColumn, MofNCompleteColumn, Progress, SpinnerColumn,
            TextColumn, TimeElapsedColumn, TimeRemainingColumn,
        )

        self._console = Console(force_terminal=bool(self.force_terminal))
        self._progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]{task.description}"),
            BarColumn(bar_width=None),
            MofNCompleteColumn(),
            TextColumn("[dim]{task.fields[detail]}"),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=self._console,
            transient=False,
        )
        self._progress.start()
        self._task = self._progress.add_task(
            self.experiment, total=self.total, detail=""
        )
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._progress is not None:
            self._progress.stop()
        self.summary()

    # -- per-condition -----------------------------------------------------

    def start_condition(self, model: str, seed: int, label: str) -> None:
        self._current = f"{model} seed={seed} {label}"
        if self._progress is not None:
            self._progress.update(self._task, detail=self._current)

    def finish_condition(
        self, metrics: dict[str, float] | None = None, *,
        family: str = "", tier: str = "", written: bool = True,
    ) -> None:
        if written:
            self.written += 1
        else:
            self.skipped += 1

        if metrics and family in SANITY_FAMILIES:
            overlap = metrics.get("overlap.label_overlap")
            if overlap is not None:
                self.sanity[self._current] = overlap
                if abs(overlap - 1.0) > SANITY_TOLERANCE:
                    self.failures.append(
                        f"{self._current}: overlap={overlap:.6f} (must be 1.000)"
                    )

        if self._progress is not None:
            self._progress.advance(self._task)
            self._progress.update(
                self._task,
                detail=f"{self._current}  [written {self.written}/skipped {self.skipped}]",
            )
        else:
            done = self.written + self.skipped
            elapsed = time.time() - self._started
            rate = elapsed / done if done else 0.0
            remaining = (self.total - done) * rate
            state = "wrote" if written else "skip "
            line = (
                f"  [{done:4d}/{self.total}] {100*done/self.total:5.1f}% "
                f"{state} {self._current:<44s} "
                f"elapsed {elapsed/60:5.1f}m eta {remaining/60:5.1f}m"
            )
            if metrics:
                overlap = metrics.get("overlap.label_overlap")
                if overlap is not None:
                    line += f"  overlap={overlap:.3f}"
            if tier:
                line += f"  [{tier}]"
            print(line, flush=True)

    def note(self, message: str) -> None:
        if self._progress is not None:
            self._progress.console.print(message)
        else:
            print(message, flush=True)

    # -- summary -----------------------------------------------------------

    def summary(self) -> None:
        if not self.enabled:
            print(
                f"[{self.experiment}] {self.written} written, {self.skipped} resumed"
            )
            self._print_sanity_plain()
            return

        from rich.table import Table

        table = Table(title=f"{self.experiment}: invariance sanity checks", expand=False)
        table.add_column("condition")
        table.add_column("overlap", justify="right")
        table.add_column("verdict")
        for name, value in sorted(self.sanity.items()):
            ok = abs(value - 1.0) <= SANITY_TOLERANCE
            table.add_row(
                name, f"{value:.6f}",
                "[green]PASS[/green]" if ok else "[bold red]FAIL[/bold red]",
            )
        if self.sanity:
            self._console.print(table)

        self._console.print(
            f"[bold]{self.written}[/bold] records written, "
            f"[bold]{self.skipped}[/bold] resumed from disk"
        )
        if self.failures:
            self._console.print(
                "[bold red]INVARIANCE FAILURE - do not interpret any scientific "
                "result from this run:[/bold red]"
            )
            for failure in self.failures:
                self._console.print(f"  [red]{failure}[/red]")

    def _print_sanity_plain(self) -> None:
        for name, value in sorted(self.sanity.items()):
            ok = abs(value - 1.0) <= SANITY_TOLERANCE
            print(f"  {'PASS' if ok else 'FAIL'}  {name}  overlap={value:.6f}")
        for failure in self.failures:
            print(f"  INVARIANCE FAILURE: {failure}")

    @property
    def sanity_passed(self) -> bool:
        return not self.failures
