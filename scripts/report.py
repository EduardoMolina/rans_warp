"""HTML report of a finished run, or of an angle-of-attack sweep.

One self-contained file per case, ``<name>_report.html`` in the output directory of the case: conditions and settings,
residuals, force coefficients over the steps, and Cp, Cf and y+ on the no-slip walls seen from above and below.
Symmetry planes, slip walls and the far field are left out. With span stations (``--y``, in grid units) also Cp against
x around every element of the wing; slat, main wing and flap are told apart
(:func:`rans_warp.post.sections.element_sections`; ``--element`` corrects a marker). It opens in any browser, needs no
network, and is made without a display or a GPU.

Several cases of a sweep (``scripts/alpha_sweep.py``) also give ``<name>_sweep_report.html``: CL, CD and CM against the
angle, the drag polar, and Cp of all angles at each station.

Only the files of the runs are read. ``y_plus`` is on the walls file of new runs; for older ones it is computed from the
volume file ``<name>.vtu``.

Usage::

    python scripts/report.py cases/HLPW6-TC1/case.toml --y 10 20 32 45 60
    python scripts/report.py cases/HLPW6-TC1/case_a*.toml --y 10 20 32 45 60       # a sweep
    python scripts/report.py case.toml --y 20 --element FLAP_COVE=main             # element of a marker
"""

from __future__ import annotations

import argparse
import base64
import gzip
import html
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyvista as pv

from rans_warp.config.case import CaseConfig, CaseError, load_case
from rans_warp.post.history import read_history, spread, window
from rans_warp.post.raster import plan_view, triangles
from rans_warp.post.sections import ELEMENTS, element_of_marker, element_sections, select_markers
from rans_warp.post.wall import wall_y_plus

TEMPLATE = Path(__file__).resolve().with_name("report_template.html")
LEVELS = 4094    # steps between the smallest and the largest value of a picture
LABEL = {"slat": "Slat", "main": "Main wing", "flap": "Flap"}
CONDITION = {"no_slip_adiabatic": "no slip, adiabatic", "no_slip_isothermal": "no slip, isothermal", "slip_wall": "slip wall or symmetry",
             "farfield": "far field", "pressure_outlet": "pressure outlet"}
# one hue from light to dark (dark mode: from dark to light) for angles, which have an order
ANGLES = {"light": ("#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"), "dark": ("#1757ac", "#2370cd", "#338ced", "#6aabf1", "#cce3fd")}


class ReportError(ValueError):
    """The files of a run are missing or do not fit the case."""


@dataclass
class Run:
    """A finished run: its case and the files it wrote."""

    path: Path
    case: CaseConfig
    summary: dict
    history: dict[str, np.ndarray]
    walls: pv.PolyData | None = None  # no-slip walls only
    conditions: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        """Base name of the output files."""
        return self.case.output.name

    def file(self, suffix: str) -> Path:
        """Output file ``<name><suffix>``."""
        return self.case.output.directory / f"{self.name}{suffix}"

    @property
    def drop(self) -> float:
        """Last residual over the first."""
        return self.summary["residual"] / self.summary["initial_residual"]

    @property
    def report(self) -> Path:
        """The report file."""
        return self.file("_report.html")


def load_run(path: Path) -> Run:
    """Read a case and the files of its run (not the volume, unless y+ needs it)."""
    case = load_case(path)
    out, name = case.output.directory, case.output.name
    if not (out / f"{name}_summary.json").is_file():
        raise ReportError(f"{path}: no finished run ({out / (name + '_summary.json')} is missing)")
    summary = json.loads((out / f"{name}_summary.json").read_text())
    alpha = summary.get("alpha", case.flow.alpha)
    if abs(alpha - case.flow.alpha) > 1e-9:
        raise ReportError(f"{path}: the case has alpha {case.flow.alpha:g}, but the run in {out} was at {alpha:g}")
    run = Run(path, case, summary, read_history(out / f"{name}_history.csv"))
    run.conditions = {m: k.name.lower() for m, k in case.boundaries.items()}
    if run.file("_walls.vtp").is_file():
        _read_walls(run)
    return run


def _read_walls(run: Run) -> None:
    """The no-slip walls with cp, Cf and y+."""
    surf = pv.read(run.file("_walls.vtp"))
    names = [str(n) for n in surf.field_data["marker_names"]]
    present = [names[i] for i in np.unique(surf.cell_data["marker"])]
    for m in present:
        if m not in run.conditions:  # condition taken from the grid file: a wall whose nodes all carry friction does not slip
            nodes = np.unique(surf.extract_cells(surf.cell_data["marker"] == names.index(m)).point_data["node_id"])
            cf = surf.point_data["skin_friction"] if "skin_friction" in surf.point_data else np.zeros((surf.n_points, 3))
            on = np.isin(surf.point_data["node_id"], nodes)
            run.conditions[m] = "no_slip_adiabatic" if np.any(cf[on] != 0.0, axis=1).mean() > 0.9 else "slip_wall"
    solid = [m for m in present if run.conditions[m].startswith("no_slip")]
    if not solid:
        run.notes.append("no no-slip walls: no surface plots")
        return
    walls = select_markers(surf, solid)
    walls.field_data["marker_names"] = np.array(names)
    if "skin_friction" in walls.point_data:
        walls.point_data["cf"] = np.linalg.norm(walls.point_data["skin_friction"], axis=1)
    if "y_plus" not in walls.point_data and "wall_distance" in walls.point_data:
        if run.file(".vtu").is_file():
            vol = pv.read(run.file(".vtu"))
            yp = wall_y_plus(vol.cells_dict.values(), vol.point_data["wall_distance"], vol.point_data["density"],
                             vol.point_data["pressure"], vol.point_data["skin_friction"], run.case.flow.gas())
            walls.point_data["y_plus"] = yp[walls.point_data["node_id"]]
        else:
            run.notes.append(f"no y+: neither in the walls file nor {run.file('.vtu').name} to compute it from")
    run.walls = walls


# ---- numbers for the page ---------------------------------------------------------------------------------------------

def _num(v, digits: int = 5) -> str:
    """A number as text with a proper minus sign."""
    return "–" if v is None or not np.isfinite(v) else f"{v:.{digits}g}".replace("-", "\u2212")


def _power(v: float, digits: int = 2) -> str:
    """Scientific notation for large and small numbers: 5.5 x 10^-7."""
    if not np.isfinite(v) or 0.01 <= abs(v) < 1e4 or v == 0.0:
        return _num(v, digits + 1)
    m, e = f"{v:.{digits - 1}e}".split("e")
    m = m.rstrip("0").rstrip(".").replace("-", "−")
    return ("" if m == "1" else f"{m} × ") + f"10{str(int(e)).translate(str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'))}"


def _list(a, digits: int = 6) -> list:
    """Numbers for JSON: few digits, null for NaN."""
    return [None if not np.isfinite(v) else float(f"{v:.{digits}g}") for v in np.asarray(a, dtype=float)]


def node_areas(walls: pv.PolyData) -> np.ndarray:
    """Wall area that belongs to each node."""
    tris, _ = triangles(walls.faces)
    p = np.asarray(walls.points, dtype=float)[tris]
    a = 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    return np.bincount(tris.ravel(), np.repeat(a / 3.0, 3), walls.n_points)


def pack(a: np.ndarray) -> str:
    """Bytes as compressed base64 text."""
    return base64.b64encode(gzip.compress(a.tobytes(), 9, mtime=0)).decode()


def encode(img: np.ndarray) -> dict:
    """A picture of values: 0 for none, else 1 ... LEVELS + 1 between min and max; stored as differences along the rows."""
    ok = np.isfinite(img)
    lo, hi = (float(img[ok].min()), float(img[ok].max())) if ok.any() else (0.0, 1.0)
    code = np.zeros(img.shape, dtype=np.int64)
    code[ok] = 1 + np.rint((img[ok] - lo) / max(hi - lo, 1e-300) * LEVELS).astype(np.int64)
    d = np.diff(code, axis=1, prepend=0).astype(np.uint16)
    return {"min": lo, "max": hi, "data": pack(np.concatenate([(d & 255).astype(np.uint8).ravel(), (d >> 8).astype(np.uint8).ravel()]))}


def _round(v: float, up: bool) -> float:
    """Round outwards to two digits."""
    if v == 0.0:
        return 0.0
    p = 10.0 ** (np.floor(np.log10(abs(v))) - 1)
    return float(f"{(np.ceil if up else np.floor)(v / p - (1e-9 if up else -1e-9)) * p:.3g}")


def surface_maps(run: Run, stations: list[float], elements: dict[str, str], size: int) -> dict | None:
    """Pictures of Cp, Cf and y+ from above and below."""
    w = run.walls
    if w is None:
        return None
    tris, face = triangles(w.faces)
    marker = np.asarray(w.cell_data["marker"])[face]
    names = [str(n) for n in w.field_data["marker_names"]]
    points = np.asarray(w.points, dtype=float)
    views = {side: plan_view(points, tris, side, size) for side in ("upper", "lower")}
    group = {i: elements.get(names[i], element_of_marker(names[i])) for i in np.unique(marker).tolist()}
    label = {i: LABEL.get(e, names[i]) for i, e in group.items()}
    shown = sorted(set(label.values()))
    code = np.zeros(len(names) + 1, dtype=np.uint8)
    for i, t in label.items():
        code[i] = 1 + shown.index(t)
    ny, nx = views["upper"].triangle.shape
    out = {"nx": nx, "ny": ny, "extent": views["upper"].extent, "levels": LEVELS, "names": shown, "stations": stations, "fields": [],
           "mask": {s: pack(np.where(v.triangle >= 0, code[marker[v.triangle]], 0).astype(np.uint8)) for s, v in views.items()},
           "note": "No-slip walls only, seen along z; both views have the same x and y axes, in grid units. "
                   + ("Dashed lines: the span stations below. " if stations else "") + "Values beyond the ends of a color scale take the color of the end; "
                   "the ends can be changed in the boxes."}
    for key, label_, title, ramp, mid, note in (
            ("cp", "Cp", "Pressure coefficient Cp", "diverging", 0.0, "Blue is suction, red is pressure above the free stream. Each side of zero has its own slope of the color scale."),
            ("cf", "Cf", "Skin friction coefficient Cf", "blue", None, "Magnitude of the viscous traction on the wall over the dynamic pressure of the free stream."),
            ("y_plus", "y+", "Wall distance y+ of the first node", "orange", None, "From the first node above the wall, with density and viscosity at the wall.")):
        if key not in w.point_data:
            continue
        img = {s: v.sample(w.point_data[key]) for s, v in views.items()}
        seen = np.concatenate([a[np.isfinite(a)] for a in img.values()])
        if len(seen) == 0:
            continue
        lo, hi = np.percentile(seen, [1, 99])
        lim = [_round(min(lo, -0.1), False), 1.0] if key == "cp" else [0.0, _round(max(hi, 1e-6), True)]  # Cp 1: stagnation
        out["fields"].append({"key": key, "label": label_, "title": title, "ramp": ramp, "mid": mid, "note": note, "lim": lim,
                              **{s: encode(a) for s, a in img.items()}})
    if not out["fields"]:
        run.notes.append("no surface plots: the no-slip walls have no area seen along z")
        return None
    return out


def slices(run: Run, stations: list[float], elements: dict[str, str]) -> list[dict]:
    """Cp around every element at the span stations that cut the walls."""
    out = []
    for y in stations if run.walls is not None else []:
        try:
            curves = element_sections(run.walls, y, ("cp",), elements)
        except ValueError as exc:
            run.notes.append(f"station left out: {exc}")
            continue
        merged: dict[str, dict] = {}  # the pieces of an element next to a bracket are one entry with a gap
        for c in curves:
            label = LABEL[c.element] if c.element in LABEL else c.markers[0]
            m = merged.setdefault(label, {"element": c.element, "label": label, "name": label, "x": [], "z": [], "cp": [], "upper": [],
                                          "by": c.by, "markers": []})
            if m["x"]:
                for k in ("x", "z", "cp"):
                    m[k].append(None)
                m["upper"].append(0)
            m["x"] += _list(c.points[:, 0])
            m["z"] += _list(c.points[:, 2])
            m["cp"] += _list(c.values["cp"], 5)
            m["upper"] += c.upper.astype(int).tolist()
            m["markers"] += [k for k in c.markers if k not in m["markers"]]
        out.append({"y": y, "curves": list(merged.values())})
    return out


# ---- pages ------------------------------------------------------------------------------------------------------------

def write_page(path: Path, title: str, data: dict) -> Path:
    """Fill the template."""
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    page = TEMPLATE.read_text(encoding="utf-8").replace("__TITLE__", html.escape(title), 1).replace("__DATA__", text, 1)
    path.write_text(page, encoding="utf-8")
    return path


def _footer() -> str:
    import rans_warp

    return f"rans_warp {rans_warp.__version__}, scripts/report.py, {time.strftime('%Y-%m-%d %H:%M')}"


def _title(run: Run) -> str:
    return run.path.resolve().parent.name


def _conditions(run: Run) -> str:
    f = run.case.flow
    s = f"Mach {_num(f.mach)}, α = {_num(f.alpha)}°" + (f", β = {_num(f.beta)}°" if f.beta else "")
    if f.viscous:
        s += f", Re = {_power(f.reynolds * run.case.reference.length, 3)} on the reference length"
    return s


def _status(run: Run) -> dict:
    s = run.summary
    text = f"The residual fell to {_power(run.drop)} of the first one in {s['iteration']} steps"
    target = f" (target {_power(run.case.solver.rel_tol)})."
    return {"good": bool(s["converged"]), "label": "Converged" if s["converged"] else "Not converged", "text": text + target}


def _change(run: Run, key: str) -> str:
    d = spread(run.history, key)
    return f"moved by {_power(d) if d else '0'} over the last {window(run.history)} steps" if np.isfinite(d) else ""


def information(run: Run) -> dict:
    """Tables with the conditions, settings and boundaries of a run."""
    c, s, f = run.case, run.summary, run.case.flow
    ref, sv = c.reference, c.solver
    grid = [["Grid file", c.mesh.file.name], ["Nodes", f"{s['nodes']:,}"]]
    if "cells" in s:
        grid.append(["Cells", f"{s['cells']:,}"])
    flow = [["Equations", {"rans": "RANS", "navier_stokes": "Navier-Stokes, laminar", "euler": "Euler"}[f.equations]]]
    if s.get("turbulence_model"):
        flow += [["Turbulence model", s["turbulence_model"]], ["Free-stream ν̃/ν", _num(c.turbulence.chi_inf)]]
    flow += [["Gas", {"air": "air", "r134a": "R-134a", "r12": "R-12"}[f.fluid]], ["Ratio of specific heats", _num(f.gamma)],
             ["Mach number", _num(f.mach)], ["Angle of attack", f"{_num(f.alpha)}°"], ["Sideslip", f"{_num(f.beta)}°"]]
    if f.viscous:
        flow += [["Reynolds number", f"{_power(f.reynolds, 3)} per grid unit"], ["", f"{_power(f.reynolds * ref.length, 3)} on the reference length"],
                 ["Free-stream temperature", f"{_num(f.reference_temperature)} K"], ["Prandtl number", _num(f.prandtl)]]
    grid += [["Reference area", _num(ref.area, 6)], ["Reference length", _num(ref.length, 6)], ["Moment center", ", ".join(_num(v, 6) for v in ref.moment_center)]]
    hours = float(np.nansum(run.history["seconds"])) / 3600.0
    # a start written by scripts/alpha_sweep.py is named after this angle; the case file of the sweep names the angle before
    begin = Path(s["restarted_from"]).name if s.get("restarted_from") else "free stream"
    numerics = [["Steps", str(s["iteration"])], ["Time in the steps", f"{hours:.2f} h" if hours >= 0.1 else f"{hours * 3600:.0f} s"], ["Started from", begin],
                ["First residual", _power(s["initial_residual"])], ["Last residual", _power(s["residual"])], ["Partitions", str(s["partitions"])],
                ["Unknowns", s["variables"]], ["Shock capturing", c.discretization.sc_method if c.discretization.shock_capturing else "off"],
                ["Preconditioner", sv.preconditioner], ["Largest CFL number", _power(sv.cfl_max)]]
    rows = [[CONDITION.get(k, k.replace("_", " ")), ", ".join(m for m, q in run.conditions.items() if q == k), "yes" if k.startswith("no_slip") else "no"]
            for k in dict.fromkeys(run.conditions.values())]
    return {"tables": [{"title": "Flow", "rows": flow}, {"title": "Grid and reference values", "rows": grid}, {"title": "Run", "rows": numerics}],
            "boundaries": {"title": "Boundaries", "head": ["Condition", "Markers", "In the surface plots"], "right": [False] * 3, "rows": rows},
            "casefile": {"name": run.path.name, "text": run.path.read_text()}}


def history_data(run: Run) -> dict:
    """Curves over the steps, with a range of the coefficients that leaves the start-up out."""
    h = run.history
    first = run.summary["initial_residual"]
    keys = [k for k in ("CL", "CD", "CM") if k in h and np.isfinite(h[k]).any()]
    lim = {}
    for k in keys:
        v = h[k][np.isfinite(h[k])]
        v = v[len(v) // 2:]
        pad = max(0.6 * float(np.ptp(v)), 2e-3 * abs(float(v[-1])), 1e-9)
        lim[k] = [float(v.min() - pad), float(v.max() + pad)]
    rejected = int(np.sum(h["relaxation"] == 0.0))
    out = {"iteration": [int(v) for v in h["iteration"]], "residual": _list(h["residual"] / first),
           **{k: _list(h[k]) for k in ("linear_residual", "linear_iterations", "cfl")}, "coefficients": keys, "lim": lim,
           "note": f"{rejected} of {len(h['iteration']) - 1} steps were rejected and repeated at a lower CFL number." if rejected else "",
           "coefnote": "The axes show the range of the second half of the run; “All values” includes the start-up."}
    return out | {k: _list(h[k], 7) for k in keys}


def forces_table(run: Run) -> dict:
    """Final coefficients with their pressure and viscous parts."""
    f = run.summary["forces"] or {}
    rows = [[n, *(f"{f[k]:.6f}".replace("-", "−") if k in f else "–" for k in (n, f"{n}_pressure", f"{n}_viscous")),
             _power(spread(run.history, n)) if n in run.history else "–"] for n in ("CL", "CD", "CM", "CY") if n in f]
    return {"title": "Coefficients at the last step", "head": ["", "Total", "Pressure", "Viscous", f"Change over the last {window(run.history)} steps"],
            "right": [False, True, True, True, True], "rows": rows}


def run_report(run: Run, stations: list[float], elements: dict[str, str], size: int = 1100) -> Path:
    """Write the report of one run."""
    f = run.summary["forces"] or {}
    tiles = [{"label": k, "value": f"{f[k]:.5f}".replace("-", "−"), "note": _change(run, k)} for k in ("CL", "CD", "CM") if k in f]
    if f.get("CD"):
        tiles.append({"label": "CL/CD", "value": _num(f["CL"] / f["CD"], 4), "note": ""})
    tiles.append({"label": "Residual drop", "value": _power(run.drop), "note": f"{run.summary['iteration']} steps"})
    if run.walls is not None and "y_plus" in run.walls.point_data:
        yp, a = np.asarray(run.walls.point_data["y_plus"]), node_areas(run.walls)
        ok = np.isfinite(yp)
        order = np.argsort(yp[ok])
        part = np.cumsum(a[ok][order]) / a[ok].sum()  # of the wall area; a mean would follow single nodes at sharp edges
        mid, high = (float(yp[ok][order][np.searchsorted(part, q)]) for q in (0.5, 0.99))
        tiles.append({"label": "Median y+ of the first node", "value": _num(mid, 3),
                      "note": f"99 % of the wall area is below {_num(high, 3)}; largest {_power(float(yp[ok].max()))}"})
    cuts = slices(run, stations, elements)
    kept = [c["y"] for c in cuts]
    data = {"name": run.name, "title": f"{_title(run)}, α = {_num(run.case.flow.alpha)}°", "subtitle": f"{_conditions(run)}. Run {run.name}.",
            "status": _status(run), "tiles": tiles, "history": history_data(run), "forces": forces_table(run), "sweep": None,
            "maps": surface_maps(run, kept, elements, size), "slices": cuts or None, "xlabel": "x", "slicenote": _slice_note(cuts), "footer": _footer(),
            **information(run)}
    return write_page(run.report, data["title"], data)


def _slice_note(cuts: list[dict]) -> str:
    how = {}
    for c in (q for s in cuts for q in s["curves"]):
        how.setdefault(c["label"], ([], c["by"]))[0].extend(m for m in c["markers"] if m not in how[c["label"]][0])
    parts = [f"{k}: {', '.join(m)}" + (" (by position)" if by == "position" else "") for k, (m, by) in how.items() if k not in m]
    text = "Cp against x in grid units, in order around each element, with the shape of the cut below. "
    if parts:
        text += "Markers found on each element: " + "; ".join(parts) + ". "
    if any(q["element"] == "other" for s in cuts for q in s["curves"]):
        text += "Brackets and the like are gray and hidden at first in the Cp plots; click their name to show them."
    return text


def angle_colors(n: int) -> dict[str, list[str]]:
    """``n`` colors in order for light and dark pages."""
    out = {}
    for mode, stops in ANGLES.items():
        rgb = np.array([[int(c[k:k + 2], 16) for k in (1, 3, 5)] for c in stops], dtype=float)
        t = np.linspace(0, len(stops) - 1, n) if n > 1 else np.array([2.0])
        out[mode] = ["#" + "".join(f"{int(round(np.interp(v, np.arange(len(stops)), rgb[:, c]))):02x}" for c in range(3)) for v in t]
    return out


def sweep_report(runs: list[Run], stations: list[float], elements: dict[str, str]) -> Path:
    """Write the summary of a sweep."""
    runs = sorted(runs, key=lambda r: r.case.flow.alpha)
    colors = angle_colors(len(runs))
    base = re.sub(r"_am?\d+(p\d+)?$", "", runs[0].name)
    angles, rows = [], []
    for i, r in enumerate(runs):
        f, a = r.summary["forces"] or {}, r.case.flow.alpha
        angles.append({"alpha": a, "label": f"{_num(a)}°", "color": f"var(--a{i})", "converged": bool(r.summary["converged"]),
                       **{k: f.get(k) for k in ("CL", "CD", "CM")}})
        rows.append([{"text": f"{_num(a)}°", "href": r.report.name}, *(f"{f[k]:.5f}".replace("-", "−") if k in f else "–" for k in ("CL", "CD", "CM")),
                     _num(f["CL"] / f["CD"], 4) if f.get("CD") else "–", *(_power(spread(r.history, k)) for k in ("CL", "CD", "CM")),
                     str(r.summary["iteration"]), _power(r.drop), "converged" if r.summary["converged"] else "not converged"])
    cuts = []
    per_run = [slices(r, stations, elements) for r in runs]
    for y in stations:
        curves = []
        for i, (r, own) in enumerate(zip(runs, per_run)):
            for c in next((s["curves"] for s in own if s["y"] == y), []):
                curves.append({**c, "alpha": r.case.flow.alpha, "color": f"var(--a{i})", "first": i == 0,
                               "label": f"{c['name']}, α = {_num(r.case.flow.alpha)}°"})
        if curves:
            cuts.append({"y": y, "curves": curves})
    several = any(len({c["element"] for c in s["curves"]} - {"other"}) > 1 for s in cuts)
    best = max((a for a in angles if a["CL"] is not None), key=lambda a: a["CL"], default=None)
    open_ = [a["label"] for a in angles if not a["converged"]]
    f = runs[0].case.flow
    data = {"name": f"{base}_sweep", "title": f"{_title(runs[0])}, angles of attack {_num(runs[0].case.flow.alpha)}° to {_num(runs[-1].case.flow.alpha)}°",
            "subtitle": f"Mach {_num(f.mach)}" + (f", Re = {_power(f.reynolds * runs[0].case.reference.length, 3)} on the reference length" if f.viscous else "")
                        + f". Runs {base}, {runs[0].summary['nodes']:,} nodes.",
            "status": {"good": not open_, "label": "All angles converged" if not open_ else f"{len(open_)} of {len(runs)} angles not converged",
                       "text": "" if not open_ else "Not converged: " + ", ".join(open_) + "."},
            "tiles": [{"label": "Angles", "value": str(len(runs)), "note": ", ".join(a["label"] for a in angles)}]
            + ([{"label": "Largest CL of the angles run", "value": f"{best['CL']:.4f}", "note": f"at {best['label']}"}] if best else []),
            "sweep": {"angles": angles, "colors": colors, "note": "Hollow points did not reach the residual target." if open_ else "",
                      "table": {"title": "Results", "rows": rows, "right": [False] + [True] * 9 + [False],
                                "head": ["Angle", "CL", "CD", "CM", "CL/CD", "ΔCL", "ΔCD", "ΔCM", "Steps", "Residual drop", "Status"],
                                "note": "ΔCL, ΔCD and ΔCM: largest minus smallest value over the last 50 steps, at most the last quarter of a run. The angles link to their reports."}},
            "slices": cuts or None, "xlabel": "x", "slicenote": "Cp against x in grid units"
            + ("; slat, main wing and flap are in their true positions, from left to right" if several else "") + ". Click an angle to hide or show it.", "footer": _footer()}
    path = runs[0].case.output.directory / f"{base}_sweep_report.html"
    return write_page(path, data["title"], data)


def main(argv=None) -> int:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases", type=Path, nargs="+", help="case files of finished runs")
    ap.add_argument("--y", type=float, nargs="+", default=[], metavar="Y", help="span stations for Cp against x, in grid units")
    ap.add_argument("--element", action="append", default=[], metavar="MARKER=ELEMENT",
                    help=f"element of a marker ({', '.join(ELEMENTS)}), if its name misleads; can be repeated")
    ap.add_argument("--size", type=int, default=1100, help="pixels along the longer side of the surface views (default 1100)")
    args = ap.parse_args(argv)
    elements = {}
    for item in args.element:
        marker, _, e = item.rpartition("=")
        if not marker or e not in ELEMENTS:
            ap.error(f"--element {item}: expected MARKER=ELEMENT with one of {', '.join(ELEMENTS)}")
        elements[marker] = e
    stations = list(dict.fromkeys(args.y))
    runs, failed = [], False
    for path in args.cases:
        try:
            run = load_run(path)
            out = run_report(run, stations, elements, args.size)
        except (ReportError, CaseError, OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            failed = True
            continue
        runs.append(run)
        for note in dict.fromkeys(run.notes):
            print(f"note: {run.name}: {note}")
        print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    if len(runs) > 1:
        if len({r.case.flow.alpha for r in runs}) == len(runs):
            print(f"wrote {sweep_report(runs, stations, elements)}")
        else:
            print("no sweep report: two cases have the same angle of attack")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
