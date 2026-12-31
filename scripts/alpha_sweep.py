"""Run a case at a list of angles of attack, each from the flow of the angle before.

For every angle this writes a case file next to the given one (``case.toml`` -> ``case_a15.toml``), with its own
``alpha`` and ``[output] name``, and runs it with ``rans-warp run`` in a process of its own, so that the GPU memory is
free again for the next angle. The first angle starts as the case says (normally from the free stream); every other one
starts from the last state of the angle before it, with the CFL number ``cfl_initial`` of the case. ``rel_tol`` still
refers to the first residual of the first angle, so all angles have the same target. Each angle numbers its steps from
zero and has its own history.

An angle that ends without reaching ``rel_tol`` is marked in the table and the sweep goes on from its state. The sweep
stops if a run crashes or its state has invalid numbers.

Started again, the sweep keeps finished angles (``<name>_summary.json`` exists) and continues an interrupted one from
its restart file (set ``[output] restart_interval``). So a finished run of the case itself is used as well.

Usage::

    python scripts/alpha_sweep.py cases/HLPW6-TC1/case.toml --alphas 10:35:5             # first:last:step
    python scripts/alpha_sweep.py cases/HLPW6-TC1/case.toml --alphas 10 15 20 --dry-run  # only show the plan
    python scripts/alpha_sweep.py case.toml --alphas=-4:10:2                             # "=" before a minus sign

Then ``scripts/report.py`` makes the reports; the command is printed at the end.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from rans_warp.config.case import CaseError, load_case
from rans_warp.io.restart import read_restart, write_restart
from rans_warp.post.history import read_history, spread

COLUMNS = ("alpha", "CL", "CD", "CM", "dCL", "dCD", "dCM", "steps", "residual", "drop", "hours", "converged")


@dataclass(frozen=True)
class Angle:
    """One angle of the sweep and its files."""

    alpha: float
    name: str
    case_file: Path
    output: Path

    def file(self, suffix: str) -> Path:
        """Output file ``<name>_<suffix>``."""
        return self.output / f"{self.name}_{suffix}"

    @property
    def state(self) -> str:
        """``"finished"``, ``"interrupted"`` or ``"new"``."""
        if self.file("summary.json").is_file():
            return "finished"
        return "interrupted" if self.file("restart.h5").is_file() else "new"


def tag(alpha: float) -> str:
    """Name part of an angle: 15 -> ``a15``, 2.5 -> ``a2p5``, -4 -> ``am4``."""
    return "a" + f"{alpha:g}".replace("-", "m").replace(".", "p")


def parse_alphas(items: list[str]) -> list[float]:
    """Angles from numbers and ``first:last:step`` ranges, in the given order."""
    out: list[float] = []
    for item in items:
        parts = [float(v) for v in item.split(":")]
        if len(parts) == 1:
            out += parts
        elif len(parts) == 3 and parts[2] != 0.0 and (parts[1] - parts[0]) / parts[2] >= 0.0:
            first, last, step = parts
            out += [round(first + k * step, 10) for k in range(int((last - first) / step + 1e-9) + 1)]
        else:
            raise ValueError(f"{item!r} is neither a number nor first:last:step")
    if len({tag(a) for a in out}) < len(out):
        raise ValueError("an angle is given twice")
    return out


def set_keys(text: str, values: dict[tuple[str, str], object]) -> str:
    """Set keys of a TOML text, keeping all other lines; the header comment goes, it describes the original case.

    Raises
    ------
    ValueError
        If the text does not read back as the original with these values (e.g. inline tables).
    """
    expected = tomllib.loads(text)
    for (section, key), v in values.items():
        expected.setdefault(section, {})[key] = v
    lines = text.splitlines()
    while lines and (not lines[0].strip() or lines[0].lstrip().startswith("#")):
        lines.pop(0)
    for (section, key), v in values.items():
        new = f"{key} = {json.dumps(v)}"
        head = next((i for i, s in enumerate(lines) if re.match(rf"\s*\[\s*{re.escape(section)}\s*\]", s)), None)
        if head is None:
            lines += ["", f"[{section}]", new]
            continue
        end = next((i for i in range(head + 1, len(lines)) if re.match(r"\s*\[", lines[i])), len(lines))
        at = next((i for i in range(head + 1, end) if re.match(rf"\s*{re.escape(key)}\s*=", lines[i])), None)
        if at is None:
            lines.insert(head + 1, new)
        else:
            lines[at] = new
    out = "\n".join(lines) + "\n"
    if tomllib.loads(out) != expected:
        raise ValueError("the keys " + ", ".join(f"[{s}] {k}" for s, k in values) + " could not be set in the case file")
    return out


def plan(case_file: Path, alphas: list[float]) -> list[Angle]:
    """The angles of the sweep with their names and files."""
    case = load_case(case_file)
    base = re.sub(r"_am?\d+(p\d+)?$", "", case.output.name)
    return [Angle(a, f"{base}_{tag(a)}", case_file.with_name(f"{case_file.stem}_{tag(a)}.toml"), case.output.directory)
            for a in alphas]


def write_case(source: Path, angle: Angle, start: Path | None, cfl: float) -> None:
    """Write the case file of an angle; ``start`` is the restart file it begins from."""
    text = source.read_text()
    values: dict[tuple[str, str], object] = {("flow", "alpha"): float(angle.alpha), ("output", "name"): angle.name}
    if start is not None:
        values |= {("solver", "restart"): str(start), ("solver", "restart_cfl"): float(cfl)}
    note = f"# alpha {angle.alpha:g} deg. Written by scripts/alpha_sweep.py from {source.name}, which explains the settings.\n\n"
    angle.case_file.write_text(note + set_keys(text, values))


def write_start(previous: Angle, angle: Angle, cfl: float) -> Path:
    """The last state of the angle before as the start of a run of its own: step 0, no history, the same first residual."""
    data = read_restart(previous.file("restart.h5"))
    if not np.isfinite(data.state).all():
        raise FloatingPointError(f"{previous.file('restart.h5')} holds invalid numbers")
    return write_restart(angle.file("start.h5"), replace(data, iteration=0, cfl=cfl, history=""))


def run(angle: Angle, device: str | None, resume: bool, quiet: bool) -> int:
    """Run one angle, with its output in ``<name>.log`` and, unless quiet, on the terminal. Returns the exit code."""
    cmd = [sys.executable, "-u", "-m", "rans_warp.cli", *(["--device", device] if device else []), "run", str(angle.case_file)]
    if resume:
        cmd += ["--restart", str(angle.file("restart.h5"))]
    with open(angle.output / f"{angle.name}.log", "a" if resume else "w") as log, \
            subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as p:
        for line in p.stdout:
            log.write(line)
            log.flush()
            if not quiet:
                print(line, end="", flush=True)
    return p.returncode


def result(angle: Angle) -> dict:
    """Row of the table of a finished angle."""
    s = json.loads(angle.file("summary.json").read_text())
    h = read_history(angle.file("history.csv"))
    f = s["forces"] or {}
    row = {"alpha": angle.alpha, **{k: f.get(k, float("nan")) for k in ("CL", "CD", "CM")}}
    row |= {f"d{k}": spread(h, k) for k in ("CL", "CD", "CM")}
    return row | {"steps": s["iteration"], "residual": s["residual"], "drop": s["residual"] / s["initial_residual"],
                  "hours": float(np.nansum(h["seconds"])) / 3600.0, "converged": s["converged"]}


def table(rows: list[dict]) -> str:
    """The results as text, narrow enough for one screen."""
    out = ["  alpha        CL        CD        CM   dCL, dCD, dCM over the last 50 steps*  steps  res/res0  hours  status"]
    for r in rows:
        out.append(f"{r['alpha']:7.2f} {r['CL']:9.5f} {r['CD']:9.5f} {r['CM']:9.5f}     "
                   f"{r['dCL']:10.1e} {r['dCD']:10.1e} {r['dCM']:10.1e} {r['steps']:9d} {r['drop']:9.1e} {r['hours']:6.2f}  "
                   + ("converged" if r["converged"] else "NOT CONVERGED"))
    return "\n".join([*out, "  * largest minus smallest value; at most the last quarter of a run"])


def write_table(path: Path, rows: list[dict]) -> None:
    """The results as CSV."""
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> int:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case", type=Path)
    ap.add_argument("--alphas", nargs="+", required=True, metavar="A", help="angles in degrees, or first:last:step")
    ap.add_argument("--from-freestream", action="store_true", help="start every angle as the case says, not from the one before")
    ap.add_argument("--restart-cfl", type=float, help="first CFL number of an angle that starts from the one before "
                                                      "(default: cfl_initial of the case)")
    ap.add_argument("--redo", action="store_true", help="run finished and interrupted angles again from their start")
    ap.add_argument("--device", help="overrides [runtime] device")
    ap.add_argument("--quiet", action="store_true", help="solver output only in the log files")
    ap.add_argument("--dry-run", action="store_true", help="show the plan; write and run nothing")
    args = ap.parse_args(argv)
    try:
        alphas = parse_alphas(args.alphas)
        case = load_case(args.case)
        angles = plan(args.case, alphas)
    except (CaseError, ValueError, OSError) as exc:
        ap.error(str(exc))
    if any(a.case_file.resolve() == args.case.resolve() for a in angles):
        ap.error(f"{args.case} is itself a file of a sweep; give the case it was made from")
    cfl = args.restart_cfl or case.solver.cfl_initial

    print(f"{len(angles)} angles, output in {case.output.directory}")
    for k, a in enumerate(angles):
        state = "new" if args.redo else a.state
        begin = "as the case says" if k == 0 or args.from_freestream else f"from {angles[k - 1].alpha:g} deg, CFL {cfl:g}"
        text = {"finished": "finished, not run again (--redo runs it)", "interrupted": "interrupted, continues",
                "new": f"to run, starts {begin}"}[state]
        print(f"  {a.alpha:7.2f} deg  {a.name:24s} {text}")
    if args.dry_run:
        return 0

    case.output.directory.mkdir(parents=True, exist_ok=True)
    sweep_csv = case.output.directory / (re.sub(r"_am?\d+(p\d+)?$", "", case.output.name) + "_sweep.csv")
    rows, failed = [], ""
    for k, a in enumerate(angles):
        state = "new" if args.redo else a.state
        if state == "finished":
            if not a.case_file.exists():
                write_case(args.case, a, None, cfl)
        else:
            try:
                start = None
                if k > 0 and not args.from_freestream:
                    start = a.file("start.h5") if state == "interrupted" and a.file("start.h5").is_file() \
                        else write_start(angles[k - 1], a, cfl)
                write_case(args.case, a, start, cfl)
            except (FloatingPointError, ValueError, OSError) as exc:
                failed = f"{a.alpha:g} deg not started: {exc}"
                break
            a.file("summary.json").unlink(missing_ok=True)  # written at the end of a run: marks the angle as finished
            print(f"\n=== alpha {a.alpha:g} deg ({k + 1} of {len(angles)}), {time.strftime('%Y-%m-%d %H:%M')}", flush=True)
            try:
                code = run(a, args.device, state == "interrupted", args.quiet)
            except KeyboardInterrupt:
                print("\nstopped; the same command continues the sweep")
                return 130
            if not a.file("summary.json").is_file():
                failed = f"{a.alpha:g} deg stopped with exit code {code}, see {a.output / (a.name + '.log')}"
                break
        row = result(a)
        if not np.isfinite([row["CL"], row["CD"], row["residual"]]).all():
            failed = f"{a.alpha:g} deg ended with invalid numbers"
            break
        rows.append(row)
        write_table(sweep_csv, rows)
        print("\n" + table(rows), flush=True)
    if rows:
        files = " ".join(str(a.case_file) for a in angles[:len(rows)])
        print(f"\nwrote {sweep_csv}\nreports: python scripts/report.py {files} --y <span stations>")
    if failed:
        print(f"\nSTOPPED: {failed}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
