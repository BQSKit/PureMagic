#!/usr/bin/env python3
"""
Unified PureMagic results plotter.
"""

import argparse
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib

# Default to the non-interactive Agg backend: these scripts write their output
# to a file, and a GUI window popping up blocks batch figure regeneration.
# Override with matplotlib's own MPLBACKEND, e.g. MPLBACKEND=TkAgg.
if "MPLBACKEND" not in os.environ:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

import puremagic_log
from paper_style import PALETTE, figsize as paper_figsize, use_paper_style

use_paper_style()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# The paper's validated categorical sequence, extended with two further hues
# for the handful of plots that need more than six series. Those two are not
# part of the validated set -- anything relying on them must also carry a
# direct label, which in practice the circuit-axis plots do.
_COLOURS = PALETTE + ["#88ccee", "#aa4499"]

_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]

# Conversion factors to microseconds (for schedule_lcycle timing)
_TO_US = {"μs": 1.0, "us": 1.0, "ms": 1e3, "s": 1e6}

# X-axis: key -> (DataFrame column name, display label)
_X_AXES = {
    "circuit": ("circuit", "Circuit"),
    "cultivation": ("inv_lambda", "Expected Cultivation Time (cycles)"),
    "parallelism": ("parallelism", "Parallelism"),
    "ancilla_qubits": ("ancilla_qubits", "Routing and Cultivation Overhead (Logical Qubits)"),
    "data_qubits": ("data_qubits", "Logical Qubits"),
    "weight": ("weight", "Max. Transpilation Weight"),
    "ppl": ("ppl", "Avg. Products per Layer"),
}

# Y-axis: key -> display label  (column name == key, unless overridden in _Y_FIELD)
_Y_AXES = {
    "scheduling_efficiency": "Scheduling Efficiency",
    "scheduling_efficiency_loss": "Scheduling Efficiency Loss",
    "parallel_efficiency": "Parallel Efficiency",
    "cliffords": "Number of Cliffords",
    "lcycles": "Scheduled Logical Cycles",
    "parallelism": "Parallelism",
    "timing": "Average Time per Cycle (μs)",
    "total_qubits": "Total Qubits",
    "ancilla_qubits": "Area",
    "volume": "Volume",
    "volume_loss": "Volume Loss",
    "max_parallelism": "Max Parallelism",
    "cultivation": "Average Cultivation Time (cycles)",
}

# Y-axis keys whose DataFrame column name differs from the key itself
_Y_FIELD = {
    "cultivation": "avg_cultivation_time",
    # scheduling_efficiency_loss reads the same column but applies 1-x (see _Y_INVERT)
    "scheduling_efficiency_loss": "scheduling_efficiency",
    "volume_loss": "volume",
}

# Y-axis keys whose plotted value is (1 - raw_value) in non-ratio mode, or
# (1 - ratio) in ratio mode.
_Y_INVERT = {"scheduling_efficiency_loss", "volume_loss"}

# X-axis keys that are swept experimental controls rather than run outputs, so both
# files in a ratio (-f file1,file2) comparison share the same values per circuit and
# can be used as an additional exact-match merge key alongside "circuit".
_EXACT_MATCH_X_AXES = {"weight", "cultivation", "data_qubits"}


# ---------------------------------------------------------------------------
# Series dataclass
# ---------------------------------------------------------------------------
@dataclass
class Series:
    label: Optional[str]
    xs: list
    ys: list
    circuits: list
    is_ratio: bool = False
    ratio_label: Optional[str] = None
    point_labels: Optional[list] = None
    y_key: Optional[str] = None
    # (low, high) per point, drawn as a range bar; None where there is no range.
    yerr: Optional[list] = None


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------
def order_circuits(circuits, order_file=None):
    """`circuits` in the order `order_file` lists them, one circuit file stem per
    line (`#` starts a comment), with any it does not list after them; sorted
    alphabetically when there is no file. Names may carry a weight prefix
    ("m1.") or a suffix after the stem (".trans1")."""
    circuits = list(circuits)
    if not order_file:
        return sorted(circuits)
    with open(order_file) as f:
        order = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    rank = {c: i for i, c in enumerate(order)}

    def key(c):
        stem = re.sub(r"^m\d+\.", "", str(c)).split(".")[0]
        return (rank.get(stem, len(order)), str(c))

    return sorted(circuits, key=key)


def parse_output_file(filepath):
    """
    Parse a PureMagic output file and return a DataFrame, one row per run.

    Columns (NaN where missing):
        circuit, weight, magic_state_lambda, scheduling_efficiency,
        parallel_efficiency, parallelism, cliffords, layers, lcycles,
        data_qubits, total_qubits, magic_qubits, loaded_qubits, timing,
        avg_cultivation_time, inv_lambda, ancilla_qubits, volume, max_parallelism,
        min_volume, ppl
    """
    rows = []
    cur = {}  # mutable state for the current run
    in_qubit_block = False
    in_cultivation_block = False

    def _flush():
        nonlocal in_qubit_block, in_cultivation_block
        if not cur.get("circuit"):
            return
        pe = cur.get("parallel_efficiency")
        if pe is None and cur.get("parallelism") and cur.get("optimal_speedup"):
            pe = cur["parallelism"] / cur["optimal_speedup"]
        # Compute scheduling efficiency as optimal_lcycles / lcycles when available;
        # otherwise fall back to the directly parsed value (e.g. "Normalized scheduling efficiency").
        se = None
        if cur.get("optimal_lcycles") is not None and cur.get("lcycles"):
            se = cur["optimal_lcycles"] / cur["lcycles"]
        elif cur.get("scheduling_efficiency") is not None:
            se = cur["scheduling_efficiency"]
        rows.append(
            {
                "circuit": cur.get("circuit"),
                "weight": cur.get("weight"),
                "magic_state_lambda": cur.get("lambda"),
                "scheduling_efficiency": se,
                "parallel_efficiency": pe,
                "parallelism": cur.get("parallelism"),
                "cliffords": cur.get("cliffords"),
                "layers": cur.get("layers"),
                "lcycles": cur.get("lcycles"),
                "data_qubits": cur.get("data_qubits"),
                "total_qubits": cur.get("total_qubits"),
                "magic_qubits": cur.get("magic_qubits"),
                "loaded_qubits": cur.get("loaded_qubits"),
                "timing": cur.get("timing"),
                "timing_lo": cur.get("timing_lo"),
                "timing_hi": cur.get("timing_hi"),
                "avg_cultivation_time": cur.get("avg_cultivation_time"),
                "min_volume": cur.get("min_volume"),
                "ppl": cur.get("ppl"),
            }
        )
        for k in (
            "circuit",
            "parallelism",
            "optimal_speedup",
            "optimal_lcycles",
            "parallel_efficiency",
            "scheduling_efficiency",
            "lcycles",
            "cliffords",
            "layers",
            "timing",
            "timing_lo",
            "timing_hi",
            "loaded_qubits",
            "avg_cultivation_time",
            "min_volume",
        ):
            cur.pop(k, None)
        in_qubit_block = False
        in_cultivation_block = False

    with open(filepath) as f:
        for line in f:
            s = puremagic_log.ANSI_ESCAPE.sub("", line).strip()

            if m := re.match(r"^weight\s+(\d+)$", s):
                _flush()
                cur["weight"] = int(m.group(1))
                in_qubit_block = False
                continue

            if m := puremagic_log.MAGIC_STATE_LAMBDA.match(s):
                _flush()
                cur["lambda"] = float(m.group(1))
                in_qubit_block = False
                continue

            if s == "Number of qubits:":
                in_qubit_block = True
                cur.pop("data_qubits", None)
                cur.pop("total_qubits", None)
                continue

            if in_qubit_block:
                if m := re.match(r"data:\s+(\d+)", s):
                    cur["data_qubits"] = int(m.group(1))
                if m := re.match(r"magic:\s+(\d+)", s):
                    cur["magic_qubits"] = int(m.group(1))
                if m := re.match(r"total:\s+(\d+)", s):
                    cur["total_qubits"] = int(m.group(1))
                    in_qubit_block = False

            if m := re.match(r"Number of Cliffords:\s+(\d+)", s):
                cur["cliffords"] = int(m.group(1))

            if m := puremagic_log.LAYERS.match(s):
                cur["layers"] = int(m.group(1))

            if m := puremagic_log.WROTE_SCHEDULE.match(s):
                if cur.get("circuit"):
                    _flush()
                cur["circuit"] = m.group(1)

            if m := puremagic_log.LOADED_CIRCUIT.match(s):
                cur["loaded_qubits"] = int(m.group(1))

            if m := re.match(r"Scheduled \d+ in (\d+) logical cycles", s):
                cur["lcycles"] = int(m.group(1))

            if s == "Magic state cultivation time:":
                in_cultivation_block = True
                continue

            if in_cultivation_block:
                if m := re.match(r"average:\s+([0-9.eE+\-]+)", s):
                    cur["avg_cultivation_time"] = float(m.group(1))
                    in_cultivation_block = False

            if m := re.match(r"Volume estimate:\s+(\d+)", s):
                cur["min_volume"] = int(m.group(1))

            if m := re.match(r"Products per layer:\s+([0-9.eE+\-]+)\s+avg", s):
                cur["ppl"] = float(m.group(1))

            if m := re.match(r"(?:Normalized )?[Ss]cheduling efficiency:\s+([0-9.eE+\-]+)", s):
                cur["scheduling_efficiency"] = float(m.group(1))

            if m := re.match(r"Optimal logical cycles (\d+) \(([0-9.eE+\-]+) speedup\)", s):
                cur["optimal_lcycles"] = int(m.group(1))
                cur["optimal_speedup"] = float(m.group(2))
            if m := re.match(r"Parallelism:\s+([0-9.eE+\-]+)x", s):
                cur["parallelism"] = float(m.group(1))
            if m := re.match(r"Parallel efficiency:\s+([0-9.eE+\-]+)", s):
                cur["parallel_efficiency"] = float(m.group(1))
            if m := re.match(r"schedule_lcycle\s+total:.*avg:\s*([0-9.eE+\-]+)\s*(\S+)\s+max:", s):
                cur["timing"] = float(m.group(1)) * _TO_US.get(m.group(2), 1.0)
            # The mean cycle time of each repeated run of this configuration, when the
            # log kept is one of several (the timing sweep keeps the median run).
            if m := re.match(r"Cycle time repeats \(us\):\s+(.+)", s):
                reps = [float(v) for v in m.group(1).split()]
                cur["timing_lo"], cur["timing_hi"] = min(reps), max(reps)

            if re.match(r"Timing: main took", s):
                _flush()

    _flush()

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["inv_lambda"] = 1.0 / df["magic_state_lambda"]
    df["ancilla_qubits"] = df["total_qubits"] - df["data_qubits"]
    df["volume"] = df["lcycles"] * df["total_qubits"]
    df["max_parallelism"] = df["magic_qubits"] * df["magic_state_lambda"]
    return df


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def parse_estimates_file(filepath):
    """{(circuit stem, lambda): volume estimate} from circuit_stats output."""
    out, stem, lam = {}, None, None
    with open(filepath) as f:
        for line in f:
            s = line.strip()
            if m := re.match(r'circuit_fname: "(.*)"', s):
                stem, lam = os.path.basename(m.group(1)).split(".")[0], None
            elif m := puremagic_log.MAGIC_STATE_LAMBDA.match(s):
                lam = float(m.group(1))
            elif m := re.match(r"Volume estimate:\s+(\d+)", s):
                out[(stem, lam)] = int(m.group(1))
    return out


def _with_estimates(df, est_path):
    """Replace df's min_volume with the circuit_stats estimates in est_path."""
    est = parse_estimates_file(est_path)
    keys = list(zip(df["circuit"].map(lambda c: os.path.basename(str(c)).split(".")[0]),
                    df["magic_state_lambda"]))
    missing = [k for k in keys if k not in est]
    if missing:
        sys.exit(f"{est_path}: no estimate for {missing[:3]}")
    df = df.copy()
    df["min_volume"] = [est[k] for k in keys]
    return df


def split_file_arg(arg, default_label):
    """
    Parse a -f argument.  Returns (path1, path2_or_None, series_label, ratio_label_or_None).

    Accepted forms:
      file                     -> (file, None, default_label, None)
      file:label               -> (file, None, label, None)
      file1,file2              -> (file1, file2, default_label, None)
      file1,file2:label        -> (file1, file2, label, None)
      file1:l1,file2:l2        -> (file1, file2, "l1/l2", "l1/l2")
      file1:l1,file2:l2:label  -> (file1, file2, label, "l1/l2")
    """
    if "," not in arg:
        if ":" in arg:
            idx = arg.rfind(":")
            return arg[:idx].strip(), None, arg[idx + 1 :].strip() or None, None
        return arg.strip(), None, None, None

    comma_idx = arg.index(",")
    part1, rest = arg[:comma_idx].strip(), arg[comma_idx + 1 :].strip()

    if ":" in part1:
        c = part1.rfind(":")
        path1, label1 = part1[:c].strip(), part1[c + 1 :].strip() or None
    else:
        path1, label1 = part1, None

    series_label = label2 = None
    if label1 is not None:
        if rest.count(":") >= 2:
            lc = rest.rfind(":")
            series_label, rest = rest[lc + 1 :].strip() or None, rest[:lc].strip()
        if ":" in rest:
            c2 = rest.rfind(":")
            path2, label2 = rest[:c2].strip(), rest[c2 + 1 :].strip() or None
        else:
            path2 = rest
    else:
        if ":" in rest:
            c2 = rest.rfind(":")
            path2, series_label = rest[:c2].strip(), rest[c2 + 1 :].strip() or None
        else:
            path2 = rest

    ratio_label = f"{label1}/{label2}" if label1 and label2 else None
    if series_label is None:
        series_label = ratio_label if ratio_label is not None else default_label
    return path1, path2, series_label, ratio_label


def prettify_circuit_name(name):
    """Apply display-friendly substitutions to a circuit name."""
    # Strip leading path components (keep only the basename without extension)
    name = os.path.basename(name)
    # Strip all known intermediate extensions (e.g. "foo.pkl" -> "foo")
    while True:
        root, ext = os.path.splitext(name)
        if ext.lower() in (".pkl", ".qasm", ".trans", ".schedule", ".txt"):
            name = root
        else:
            break
    # Strip leading weight prefix "mN." (e.g. "m1.", "m23.")
    name = re.sub(r"^m\d+\.", "", name)

    # qaoa_barabasi_albert_N<n>_3reps -> QAOA(<n>)
    m = re.match(r"qaoa_barabasi_albert_N(\d+)_3reps(.*)", name, re.IGNORECASE)
    if m:
        return f"QAOA({m.group(1)}){m.group(2)}"

    # qv_N<n>_12345 -> QV(<n>)
    m = re.match(r"qv_N(\d+)_\d+(.*)", name, re.IGNORECASE)
    if m:
        return f"QV({m.group(1)}){m.group(2)}"

    # strip square_ prefix
    if name.startswith("square_"):
        name = name[len("square_") :]

    # Simple prefix/whole-name uppercasing substitutions (case-insensitive)
    _PREFIX_MAP = [
        (r"dnn", "DNN"),
        (r"qft", "QFT"),
        (r"knn", "KNN"),
        (r"ghz(?:_state)?", "GHZ"),
        (r"vqe_uccsd", "VQE"),
        (r"cdkm_ripple_carry_adder_indep_opt0_200", "ADD(200)"),
        (r"fermi_hubbard_1d_128q", "HUBBARD(128)"),
        (r"grover_n100_i10", "GROVER(100)"),
    ]
    for pattern, replacement in _PREFIX_MAP:
        name = re.sub(rf"(?i)^{pattern}(?=_|$)", replacement, name)

    if name == "cdkm_ripple_carry_adder_indep_opt0_200":
        name = "ADD(200)"

    if name == "grover_n100_i10":
        name = "GROVER(100)"

    if name == "fermi_hubbard_1d_128q":
        name = "HUBBARD(128)"

    # heisenberg -> heis
    name = re.sub(r"(?i)heisenberg", "heis", name)

    # separate trailing _n<digits> or _N<digits> qubit count: foo_n8 -> foo(8)
    name = re.sub(r"[_-][nN](\d+)$", lambda mo: f"({mo.group(1)})", name)

    name = re.sub(r"(?i)hubbard_18", "hubbard(18)", name)

    return name


def _y_axis_label(y_key, any_ratio, pct_improvement=False):
    label = _Y_AXES[y_key]
    if any_ratio:
        if pct_improvement:
            label += " % Improvement"
        else:
            label += " Ratio"
    return label


def _axis_label(yk_list, any_ratio, pct_improvement=False):
    return " / ".join(_y_axis_label(yk, any_ratio, pct_improvement) for yk in yk_list)


def _ordered_union_xs(series_list):
    """Return the union of all xs across series, in first-encounter order."""
    seen = {}
    for s in series_list:
        for xv in s.xs:
            seen.setdefault(xv, len(seen))
    return list(seen.keys())


# Sized for a figure drawn at exactly one column and included 1:1, so these
# are the point sizes that reach the page. They were 15/15/15/9, which only
# looked right because the figure was then shrunk 5x from 16 inches.
_LABEL_FONTSIZE = 8
_TICK_FONTSIZE = 7
_LEGEND_FONTSIZE = 7
_BAR_LABEL_FONTSIZE = 4.5
# Eleven circuit names rotated 45 degrees are far longer than a numeric tick,
# so the circuit axis sits one step below the 7 pt used for ticks elsewhere
# rather than matching it exactly. It was a hardcoded 12 pt, larger than the
# body text, which is what made these labels dominate their figures.
_CIRCUIT_TICK_FONTSIZE = 6


def _label_bars(ax, container, fmt="%.3g"):
    """Annotate each bar in a BarContainer with its height, above the bar."""
    ax.bar_label(container, fmt=fmt, fontsize=_BAR_LABEL_FONTSIZE, padding=2)


# Set from --legend-above: place the legend above the plot area instead of inside it.
_LEGEND_ABOVE = False


def _legend(ax, handles, labels):
    if _LEGEND_ABOVE:
        ax.legend(
            handles,
            labels,
            fontsize=_LEGEND_FONTSIZE,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=2,
            frameon=False,
        )
    else:
        ax.legend(handles, labels, fontsize=_LEGEND_FONTSIZE)


def _combine_legend(ax, ax2=None, no_legend=False):
    """Collect handles+labels from ax (and optionally ax2) and attach to ax."""
    if no_legend:
        ax.legend().set_visible(False) if ax.get_legend() else None
        return
    handles, labels = ax.get_legend_handles_labels()
    if ax2 is not None:
        h2, l2 = ax2.get_legend_handles_labels()
        handles += h2
        labels += l2
    # Filter out entries explicitly marked as no-legend
    filtered = [(h, l) for h, l in zip(handles, labels) if l != "_nolegend_"]
    if filtered:
        handles, labels = zip(*filtered)
    _legend(ax, handles, labels)


# ---------------------------------------------------------------------------
# WISQ helpers
# ---------------------------------------------------------------------------


def _dascot_square_sparse_counts(n: int) -> tuple:
    """
    Return (total_area, magic_count) for the Square Sparse layout with n data qubits.
    total_area = (2*ceil(sqrt(n))+3)^2
    magic_count = 4*(ceil(sqrt(n))+1)  (every other border cell)
    """
    s = math.ceil(math.sqrt(n))
    inner_side = 2 * s + 1
    final_side = inner_side + 2  # = 2s + 3
    total = final_side * final_side
    border_cells = total - inner_side * inner_side
    magic = border_cells // 2
    return total, magic


def _dascot_square_sparse_total(n: int) -> int:
    """Return the total logical qubit count for the Square Sparse layout with n data qubits."""
    return _dascot_square_sparse_counts(n)[0]


_WISQ_MAGIC_COST = 121  # logical qubits per magic state slot in the alternative area model


def _wisq_gate_depth(gates) -> int:
    """Depth of a WISQ gate list (each entry the qubits one gate acts on): the
    longest chain of gates sharing qubits. A qubit takes part in at most one
    gate per step, so no schedule of these gates has fewer steps."""
    last, depth = {}, 0
    for qubits in gates:
        level = 1 + max((last.get(q, 0) for q in qubits), default=0)
        for q in qubits:
            last[q] = level
        depth = max(depth, level)
    return depth


def _wisq_steps(data: dict, partial: str, fname: str):
    """-> (steps, estimated) for one WISQ result, or None to skip it.

    A run whose routing timed out writes a partial schedule ("fully_routed?"
    false) covering only the first gates, so its step count is not the
    circuit's. partial="skip" drops such runs. partial="depth" stands in the
    gate list's depth, the fewest steps any schedule could take, which WISQ
    itself reaches on most circuits it completes, so the estimate is the one
    most favourable to WISQ.
    """
    n_steps = len(data["steps"])
    if data.get("fully_routed?", True):
        return n_steps, False
    routed = sum(len(s) for s in data["steps"])
    total = len(data.get("gates", []))
    if partial == "depth" and total:
        print(
            f"Note: {fname} routed {routed}/{total} gates before timing out; "
            f"using its depth bound as the step count.",
            file=sys.stderr,
        )
        return _wisq_gate_depth(data["gates"]), True
    print(
        f"Warning: skipping {fname}: routing timed out after {routed}/{total} gates "
        f"(pass --wisq-partial depth to estimate it).",
        file=sys.stderr,
    )
    return None


def parse_wisq_dir(directory: str, magic_cost: int = 1, partial: str = "skip") -> list:
    """
    Read all *.json files in *directory* and return a list of
    (circuit_name, volume, estimated) tuples, where:
      circuit_name = filename stem stripped of '-wisq' suffix
      volume       = ((total_area - magic) + magic * magic_cost) * steps
      estimated    = True when steps is the depth bound of a partial run

    magic_cost=1 gives the standard square-sparse area.
    magic_cost=121 weights each magic slot as 121 logical qubits.
    """
    entries = []
    for fname in sorted(os.listdir(directory)):
        if not fname.endswith(".json"):
            continue
        fpath = os.path.join(directory, fname)
        try:
            with open(fpath) as f:
                data = json.load(f)
            got = _wisq_steps(data, partial, fname)
            if got is None:
                continue
            n_steps, estimated = got
            n_data = len(data["map"])
            total, magic = _dascot_square_sparse_counts(n_data)
            area = (total - magic) + magic * magic_cost
            stem = fname[: -len(".json")]
            # Strip trailing "-wisq" or "_wisq" suffix if present
            stem = re.sub(r"[-_]wisq$", "", stem, flags=re.IGNORECASE)
            entries.append((stem, area * n_steps, estimated))
        except Exception as exc:
            print(f"Warning: could not parse WISQ file {fpath}: {exc}", file=sys.stderr)
    return entries


# ---------------------------------------------------------------------------
# FLASQ plot
# ---------------------------------------------------------------------------


def parse_flasq_file(filepath):
    """
    Parse a concatenated FLASQ output file (produced by flasq_lower_bound.py)
    and return a list of (circuit_name, vol_conservative, vol_optimistic, n_data_qubits) tuples.

    The file consists of blocks of the form:
        ========================================================================
        FLASQ Lower Bound for <filepath>
          Layout: ...
        ========================================================================
          Circuit qubits (n_qubits)                 : <n>
          ...
          FLASQ spacetime volume (S, blocks)        :      <cons>       <opt>
        ========================================================================

    The circuit name is taken from the "FLASQ Lower Bound for" header line,
    n_data_qubits from the "Circuit qubits (n_qubits)" row, and the two volumes
    from the "FLASQ spacetime volume" row.
    """
    entries = []
    current_circuit = None
    current_n_qubits = None
    with open(filepath) as f:
        for line in f:
            s = line.strip()
            m = re.match(r"^FLASQ Lower Bound for\s+(.+)$", s)
            if m:
                current_circuit = m.group(1).strip()
                current_n_qubits = None
                continue
            m = re.match(r"Circuit qubits \(n_qubits\)\s*:\s*(\d+)", s)
            if m and current_circuit is not None:
                current_n_qubits = int(m.group(1))
                continue
            m = re.match(
                r"FLASQ spacetime volume \(S, blocks\)\s*:\s*([0-9.eE+\-]+)\s+([0-9.eE+\-]+)",
                s,
            )
            if m and current_circuit is not None:
                try:
                    vol_cons = float(m.group(1))
                    vol_opt = float(m.group(2))
                    entries.append((current_circuit, vol_cons, vol_opt, current_n_qubits))
                except ValueError:
                    pass
                current_circuit = None
                current_n_qubits = None
    return entries


def _flasq_canonical(path):
    """Canonicalize a circuit name from a FLASQ header line for matching against
    the -c circuits file and the -f series' circuit names."""
    name = os.path.basename(path)
    while True:
        root, ext = os.path.splitext(name)
        if ext.lower() in (
            ".pkl",
            ".qasm",
            ".trans",
            ".schedule",
            ".txt",
            ".cliffordt",
            ".compiled",
        ):
            name = root
        else:
            break
    name = re.sub(r"^m\d+\.", "", name)
    return name


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Unified PureMagic results plotter.")
    parser.add_argument(
        "--flasq",
        dest="flasq_file",
        default=None,
        metavar="FLASQ_FILE",
        help=(
            "Path to a concatenated FLASQ output file (produced by running "
            "flasq_lower_bound.py on multiple circuits and concatenating the output). "
            "When given, a FLASQ volume plot is produced and all other arguments "
            "except -o / --output, --logy, and --ylabel are ignored."
        ),
    )
    parser.add_argument(
        "--wisq",
        dest="wisq_dir",
        default=None,
        metavar="WISQ_DIR",
        help=(
            "Path to a directory containing WISQ *.json output files. "
            "When given, the WISQ volume (square-sparse area × steps) is computed "
            "for each circuit and plotted as an additional series. "
            "Forces the y-axis to 'volume'."
        ),
    )
    parser.add_argument(
        "--wisq-magic-q",
        dest="wisq_magic_q",
        type=int,
        default=1,
        metavar="N",
        help=(
            "Number of logical qubits per magic-state slot when computing the WISQ volume. "
            "Default: 1 (standard square-sparse area). "
            "Use e.g. 121 to account for the overhead of a magic-state factory."
        ),
    )
    parser.add_argument(
        "--wisq-partial",
        dest="wisq_partial",
        choices=["skip", "depth"],
        default="skip",
        help=(
            "What to do with WISQ runs whose routing timed out and left a partial schedule. "
            "'skip' (default) leaves them out. 'depth' estimates their step count by the gate "
            "list's depth, the fewest steps possible, and hatches their bars."
        ),
    )
    parser.add_argument("-x", "--xaxis", dest="x_axis", choices=list(_X_AXES))
    parser.add_argument(
        "-y",
        "--yaxis",
        dest="y_axis",
        default=None,
        metavar=f"KEY[/KEY...] or KEY,KEY",
        help=(
            "Y-axis key(s).  Three forms are accepted:\n"
            "  key              – single series on one axis\n"
            "  key1/key2[/...]  – multiple keys on the same (left) axis\n"
            "  key1,key2        – key1 on left axis, key2 on right axis (dual-y)\n"
            f"Valid keys: {', '.join(_Y_AXES)}"
        ),
    )
    parser.add_argument(
        "-f",
        "--file",
        dest="files",
        action="append",
        default=None,
        metavar="FILE[:LABEL] or FILE1,FILE2[:LABEL]",
    )
    parser.add_argument("-o", "--output", required=True, help="Output plot file path.")
    parser.add_argument(
        "--no-legend",
        dest="no_legend",
        action="store_true",
        default=False,
        help="Suppress the legend.",
    )
    parser.add_argument(
        "--figsize",
        default=None,
        metavar="W,H",
        help="Figure size in inches, e.g. --figsize 10,5. Default: 8,4.5.",
    )
    parser.add_argument(
        "-c",
        "--circuits",
        dest="circuits_file",
        default=None,
        metavar="CIRCUITS_FILE",
        help="Path to a file listing allowed circuit names (one per line, basenames without extension). Only data for circuits in this file will be plotted.",
    )
    parser.add_argument("-s", "--select", default=None, metavar="SUBSTRING")
    parser.add_argument("--lines", action="store_true", default=False)
    parser.add_argument(
        "--lines-with-markers", dest="lines_with_markers", action="store_true", default=False
    )
    parser.add_argument("--hline", action="store_true", default=False)
    parser.add_argument(
        "--legend-above",
        action="store_true",
        default=False,
        help="Place the legend above the plot area, in two columns, so it covers no data.",
    )
    parser.add_argument(
        "--no-fit",
        action="append",
        default=[],
        metavar="SUBSTRING",
        help="Draw no timing trendline for series whose label contains SUBSTRING (repeatable).",
    )
    parser.add_argument(
        "--hline-at",
        dest="hline_at",
        type=float,
        default=None,
        metavar="Y",
        help="Draw a dashed reference line at y=Y, e.g. a real-time budget (scatter plots).",
    )
    parser.add_argument(
        "--hline-label",
        dest="hline_label",
        default=None,
        help="Legend label for the --hline-at line.",
    )
    parser.add_argument(
        "--logx", action="store_true", default=False, help="Use a log scale on the x-axis."
    )
    parser.add_argument(
        "--logy",
        action="store_true",
        default=False,
        help="Use a log scale on the left y-axis (and right y-axis in dual mode).",
    )
    parser.add_argument(
        "--xlim", default=None, metavar="MIN,MAX", help="Set the x-axis range, e.g. --xlim 0,100."
    )
    parser.add_argument(
        "--xlabel", default=None, metavar="LABEL", help="Override the x-axis label."
    )
    parser.add_argument(
        "--ylabel", default=None, metavar="LABEL", help="Override the left y-axis label."
    )
    parser.add_argument("--ylim", default=None, metavar="MIN,MAX")
    parser.add_argument(
        "--axes-x",
        default=None,
        metavar="LEFT,RIGHT",
        help="Pin the plot area's left and right edges, in inches from the figure's "
        "left edge, so that separately saved panels stacked in a document line up "
        "(constrained layout otherwise sizes each margin to its own tick labels).",
    )
    parser.add_argument("--y2lim", default=None, metavar="MIN,MAX")
    parser.add_argument(
        "--label-data-qubits", dest="label_data_qubits", action="store_true", default=False
    )
    parser.add_argument(
        "--percent-improvement",
        dest="percent_improvement",
        action="store_true",
        default=False,
        help=(
            "When plotting a ratio (file1,file2 form), show %% improvement on the y-axis "
            "instead of the raw ratio. Computed as (1 - file1/file2) * 100, so positive "
            "values mean file2 is better (smaller metric)."
        ),
    )
    parser.add_argument(
        "--stackedbar",
        action="store_true",
        default=False,
        help=(
            "When -y is slash-separated and -f uses ratio (file1,file2) form, "
            "render a stacked bar chart instead of a scatter/line plot."
        ),
    )
    parser.add_argument(
        "--max-efficiency",
        dest="max_efficiency",
        action="store_true",
        default=False,
        help=(
            "When -y is 'volume', plot 1/volume instead of volume for all series "
            "(including --minvol, which becomes 1/min_volume). "
            "Represents throughput / efficiency rather than cost."
        ),
    )
    parser.add_argument(
        "--minvol",
        action="store_true",
        default=False,
        help=(
            "Read the 'Volume estimate' line from each data file and plot it as "
            "an additional dashed series alongside each regular volume series. "
            "Only meaningful when -y is 'volume'."
        ),
    )
    parser.add_argument(
        "--minvol-from",
        action="append",
        default=None,
        metavar="FILE",
        help=(
            "With --minvol, take the estimate from this circuit_stats output instead "
            "of the 'Volume estimate' line of the data file. Give one per -f, in the "
            "same order. Estimates are matched to runs by circuit and lambda."
        ),
    )
    args = parser.parse_args()
    global _LEGEND_ABOVE
    _LEGEND_ABOVE = args.legend_above

    # -----------------------------------------------------------------------
    # Validate -c (always required)
    # -----------------------------------------------------------------------
    if args.circuits_file is None:
        parser.error("-c/--circuits is required.")

    # -----------------------------------------------------------------------
    # FLASQ mode: force -y volume, default -x to circuit if not given
    # -----------------------------------------------------------------------
    if args.flasq_file is not None:
        if not args.files:
            parser.error("-f/--file is required when --flasq is given (provides scheduled volume).")
        if args.x_axis is None:
            args.x_axis = "circuit"
        args.y_axis = "volume"

    # -----------------------------------------------------------------------
    # WISQ mode: force -y volume
    # -----------------------------------------------------------------------
    if args.wisq_dir is not None:
        args.y_axis = "volume"
        if args.x_axis is None:
            args.x_axis = "circuit"

    # -----------------------------------------------------------------------
    # Normal mode — validate remaining required args
    # -----------------------------------------------------------------------
    if args.x_axis is None:
        parser.error("-x/--xaxis is required when --flasq/--wisq is not given.")
    if args.y_axis is None:
        parser.error("-y/--yaxis is required when --flasq/--wisq is not given.")
    if not args.files and args.wisq_dir is None:
        parser.error("-f/--file is required (or use --wisq to supply a WISQ directory).")
    # Allow --wisq-only mode (no -f files)
    if not args.files:
        args.files = []

    try:
        with open(args.circuits_file) as _cf:
            _circuit_list = [
                line.strip() for line in _cf if line.strip() and not line.startswith("#")
            ]
        _allowed_circuits = set(_circuit_list)
        # Circuits are shown in the order the file lists them.
        _circuit_rank = {c: i for i, c in enumerate(_circuit_list)}
    except OSError as e:
        print(f"Error: cannot read circuits file '{args.circuits_file}': {e}", file=sys.stderr)
        sys.exit(1)

    # FLASQ conservative/optimistic volume bounds, keyed by canonical circuit name.
    # When --flasq is given, -f volumes are normalized to the conservative bound
    # (see the circuit-x bar chart and the FLASQ overlay below).
    flasq_cons_map, flasq_opt_map = {}, {}
    _flasq_entries = []
    if args.flasq_file is not None:
        _flasq_entries = parse_flasq_file(args.flasq_file)
        _flasq_entries = [e for e in _flasq_entries if _flasq_canonical(e[0]) in _allowed_circuits]
        _flasq_entries.sort(key=lambda e: _circuit_rank[_flasq_canonical(e[0])])
        if args.select:
            _flasq_entries = [e for e in _flasq_entries if args.select in _flasq_canonical(e[0])]
        flasq_cons_map = {_flasq_canonical(e[0]): e[1] for e in _flasq_entries}
        flasq_opt_map = {_flasq_canonical(e[0]): e[2] for e in _flasq_entries}

    def _flasq_cons_for(circuit):
        """Look up the FLASQ conservative bound for a (possibly un-canonicalized) circuit name."""
        return flasq_cons_map.get(circuit) or flasq_cons_map.get(_flasq_canonical(circuit))

    def _flasq_opt_for(circuit):
        return flasq_opt_map.get(circuit) or flasq_opt_map.get(_flasq_canonical(circuit))

    # --max-efficiency: override the volume y-axis label to reflect 1/volume
    if args.max_efficiency:
        _Y_AXES["volume"] = "1 / Volume"

    x_key = args.x_axis
    x_field, x_label = _X_AXES[x_key]
    if args.xlabel:
        x_label = args.xlabel
    is_circuit_x = x_key == "circuit"
    is_cultivation_x = x_key == "cultivation"
    is_weight_x = x_key == "weight"
    is_parallelism_x = x_key == "parallelism"

    y_raw = args.y_axis.strip()
    dual_y = False
    if "," in y_raw:
        y_keys = [p.strip() for p in y_raw.split(",", 1)]
        if len(y_keys) != 2 or any(k not in _Y_AXES for k in y_keys):
            print(
                f"Error: invalid -y value '{y_raw}'. Dual-y requires exactly two valid keys separated by ','.",
                file=sys.stderr,
            )
            sys.exit(1)
        multi_y_keys = [[y_keys[0]], [y_keys[1]]]
        dual_y = True
    elif "/" in y_raw:
        # multi-key same-axis mode
        parts = [p.strip() for p in y_raw.split("/")]
        bad = [p for p in parts if p not in _Y_AXES]
        if bad:
            print(
                f"Error: unknown y-axis key(s): {', '.join(bad)}. Valid: {', '.join(_Y_AXES)}",
                file=sys.stderr,
            )
            sys.exit(1)
        multi_y_keys = [parts]
    else:
        if y_raw not in _Y_AXES:
            print(
                f"Error: unknown y-axis key '{y_raw}'. Valid: {', '.join(_Y_AXES)}", file=sys.stderr
            )
            sys.exit(1)
        multi_y_keys = [[y_raw]]

    # When -y uses slash form (multiple keys on the same axis), each key is paired
    # with its own -f argument.  Validate that the counts match.
    slash_y = not dual_y and len(multi_y_keys) == 1 and len(multi_y_keys[0]) > 1
    if slash_y:
        n_keys = len(multi_y_keys[0])
        n_files = len(args.files)
        if n_files != n_keys:
            print(
                f"Error: -y has {n_keys} slash-separated keys but {n_files} -f argument(s) "
                f"were given.  Provide exactly one -f per key.",
                file=sys.stderr,
            )
            sys.exit(1)

    def _load_df(path):
        df = parse_output_file(path)
        if df.empty:
            print(f"Warning: no data found in {path}", file=sys.stderr)
            return None
        if args.select:
            df = df[df["circuit"].str.contains(args.select, na=False)]

        # Filter to only circuits listed in the -c circuits file.
        # Strip all extensions (e.g. "m1.square_heisenberg_N64.pkl" -> strip ".pkl" -> "m1.square_heisenberg_N64")
        # and also strip a leading weight prefix like "m1." or "m23." before comparing.
        def _canonical_circuit_name(c):
            name = os.path.basename(str(c))
            # Strip all dot-separated extensions that are not part of the circuit name
            while True:
                root, ext = os.path.splitext(name)
                if ext.lower() in (".pkl", ".qasm", ".trans", ".schedule", ".txt"):
                    name = root
                else:
                    break
            # Strip leading weight prefix "mN." (e.g. "m1.", "m23.")
            name = re.sub(r"^m\d+\.", "", name)
            return name

        df = df[df["circuit"].apply(lambda c: _canonical_circuit_name(c) in _allowed_circuits)]
        if df.empty:
            print(f"Warning: no matching records in {path}", file=sys.stderr)
            return None
        rank = df["circuit"].map(lambda c: _circuit_rank[_canonical_circuit_name(c)])
        return df.iloc[rank.argsort(kind="stable")]

    def load_series(y_keys_for_axis, label_suffix=None):
        """
        Build Series objects for one axis.  y_keys_for_axis is a list of one or more
        y-axis column names.

        Normal mode (single key, or dual-y): each (file × key) pair produces its own
        Series on the same axis.

        Slash mode (multiple keys on the same axis, slash_y=True): each key is paired
        with its own -f argument (key[i] reads from files[i]).  The number of -f
        arguments must equal the number of keys (validated above).
        """
        series_list, any_ratio, ratio_labels = [], False, []

        if slash_y:
            # Pair each key with its corresponding file argument.
            pairs = list(zip(y_keys_for_axis, args.files))
        else:
            # Original behaviour: every file × every key.
            pairs = [(y_key, file_arg) for file_arg in args.files for y_key in y_keys_for_axis]

        for y_key, file_arg in pairs:
            path1, path2, file_label, ratio_label = split_file_arg(file_arg, "")
            is_ratio = path2 is not None

            df1 = _load_df(path1)
            if df1 is None:
                continue

            df2 = None
            if is_ratio:
                df2 = _load_df(path2)
                if df2 is None:
                    continue

            # Build a per-series label: include y-key name when multiple keys share an axis,
            # but in slash mode each key has its own file label so just use that label directly.
            multi_key = len(y_keys_for_axis) > 1
            if file_label is None:
                label = None
            elif slash_y:
                # In slash mode each key is paired with its own -f; use the file label as-is.
                if label_suffix:
                    label = f"{file_label} ({label_suffix})"
                else:
                    label = file_label
            elif multi_key and label_suffix:
                label = f"{file_label} {_Y_AXES[y_key]} ({label_suffix})"
            elif multi_key:
                label = f"{file_label} {_Y_AXES[y_key]}"
            elif label_suffix:
                label = f"{file_label} ({label_suffix})"
            else:
                label = file_label

            y_field = _Y_FIELD.get(y_key, y_key)
            d1 = df1.dropna(subset=[x_field, y_field])

            if is_ratio:
                any_ratio = True
                if ratio_label and ratio_label not in ratio_labels:
                    ratio_labels.append(ratio_label)
                assert (
                    df2 is not None
                )  # guaranteed: is_ratio=True and _load_df returned non-None (else continued)
                d2 = df2.dropna(subset=[x_field, y_field])
                # Only fold x_field into the merge key for axes that are swept experimental
                # controls (weight, cultivation/lambda, data_qubits), where both files share
                # the same x values per circuit. Axes like parallelism/ancilla_qubits/ppl are
                # outputs of the run itself and differ between the two files being compared,
                # so an exact-match merge on them would drop every row; match on circuit alone
                # and take the x value from file1.
                merge_keys = ["circuit", x_field] if x_key in _EXACT_MATCH_X_AXES else ["circuit"]
                merged = d1.merge(d2[merge_keys + [y_field]], on=merge_keys, suffixes=("_1", "_2"))
                merged = merged[merged[f"{y_field}_2"] != 0.0]
                if merged.empty:
                    print(
                        f"Warning: no matching points between {path1} and {path2} for y={y_key}",
                        file=sys.stderr,
                    )
                    continue
                merged["_ratio"] = merged[f"{y_field}_1"] / merged[f"{y_field}_2"]
                if y_key in _Y_INVERT:
                    ys_values = (1.0 - merged["_ratio"]).tolist()
                elif args.percent_improvement:
                    # ys_values = ((1.0 - merged["_ratio"]) * 100.0).tolist()
                    ys_values = ((merged["_ratio"] - 1) * 100.0).tolist()
                else:
                    ys_values = merged["_ratio"].tolist()
                series_list.append(
                    Series(
                        label=label,
                        xs=merged[x_field].tolist(),
                        ys=ys_values,
                        circuits=merged["circuit"].tolist(),
                        is_ratio=True,
                        ratio_label=ratio_label,
                        y_key=y_key,
                    )
                )
            else:
                if d1.empty:
                    print(
                        f"Warning: no usable ({x_key}, {y_key}) data in {path1}",
                        file=sys.stderr,
                    )
                    continue
                pt_labels = None
                if args.label_data_qubits and is_parallelism_x:
                    pt_map = d1.set_index(x_field)["loaded_qubits"].to_dict()
                    pt_labels = [
                        str(int(pt_map[x])) if x in pt_map and pd.notna(pt_map[x]) else ""
                        for x in d1[x_field]
                    ]
                raw_ys = d1[y_field].tolist()
                if y_key in _Y_INVERT:
                    ys_vals = [1.0 - v for v in raw_ys]
                elif args.max_efficiency and y_key == "volume":
                    ys_vals = [1.0 / v if v else float("nan") for v in raw_ys]
                else:
                    ys_vals = raw_ys
                yerr = None
                if y_key == "timing" and "timing_lo" in d1 and d1["timing_lo"].notna().any():
                    yerr = list(zip(d1["timing_lo"].tolist(), d1["timing_hi"].tolist()))
                series_list.append(
                    Series(
                        label=label,
                        xs=d1[x_field].tolist(),
                        ys=ys_vals,
                        circuits=d1["circuit"].fillna("").tolist(),
                        point_labels=pt_labels,
                        y_key=y_key,
                        yerr=yerr,
                    )
                )

        if not series_list:
            if args.wisq_dir is not None:
                print(
                    f"Warning: no -f data to plot for y={y_keys_for_axis}; will plot WISQ only.",
                    file=sys.stderr,
                )
                return [], False, []
            print(f"Error: no data to plot for y={y_keys_for_axis}.", file=sys.stderr)
            sys.exit(1)
        ratio_flags = [s.is_ratio for s in series_list]
        if any(ratio_flags) and not all(ratio_flags):
            print("Error: mix of ratio and non-ratio -f arguments.", file=sys.stderr)
            sys.exit(1)
        return series_list, any_ratio, ratio_labels

    def draw_series(ax, series_list, yk_list, colour_offset=0):
        y_key = yk_list[0] if isinstance(yk_list, list) else yk_list
        draw_lines = args.lines or args.lines_with_markers
        show_markers = args.lines_with_markers or (
            (is_cultivation_x or is_weight_x) and not args.lines
        )
        is_timing_y = y_key == "timing"
        is_total_qubits_y = y_key == "total_qubits"
        is_ancilla_qubits_y = "ancilla_qubits" in (
            yk_list if isinstance(yk_list, list) else [yk_list]
        )
        is_data_qubits_x = x_key == "data_qubits"
        colour_idx = colour_offset

        for s in series_list:
            colour = _COLOURS[colour_idx % len(_COLOURS)]
            marker = _MARKERS[colour_idx % len(_MARKERS)]
            colour_idx += 1

            if draw_lines:
                xs_plot, ys_plot = zip(*sorted(zip(s.xs, s.ys)))
                if show_markers:
                    ax.scatter(
                        xs_plot,
                        ys_plot,
                        marker=marker,
                        color=colour,
                        edgecolors="black",
                        linewidths=0.3,
                        s=9,
                        zorder=3,
                    )
                ax.plot(
                    xs_plot,
                    ys_plot,
                    color=colour,
                    linewidth=1.4 if not show_markers else 1.0,
                    alpha=0.8,
                    linestyle="-",
                    marker=marker if show_markers else None,
                    markersize=3,
                    markeredgecolor="black",
                    markeredgewidth=0.5,
                    zorder=2,
                    label=s.label if s.label is not None else "_nolegend_",
                )
            else:
                if s.yerr:
                    # Range of the repeated runs, from the fastest to the slowest.
                    # The marker is the log's average, rounded to fewer places than
                    # the range, so it can sit a hair outside it: clamp at zero.
                    lo = [max(0.0, y - l) if pd.notna(l) else 0.0 for y, (l, _) in zip(s.ys, s.yerr)]
                    hi = [max(0.0, h - y) if pd.notna(h) else 0.0 for y, (_, h) in zip(s.ys, s.yerr)]
                    ax.errorbar(
                        s.xs,
                        s.ys,
                        yerr=[lo, hi],
                        fmt="none",
                        ecolor=colour,
                        elinewidth=0.8,
                        capsize=2,
                        zorder=2,
                    )
                ax.scatter(
                    s.xs,
                    s.ys,
                    label=s.label if s.label is not None else "_nolegend_",
                    marker=marker,
                    color=colour,
                    edgecolors="black",
                    linewidths=0.3,
                    s=9,
                    zorder=3,
                )

            if s.point_labels:
                for xv, yv, lbl in zip(s.xs, s.ys, s.point_labels):
                    if lbl:
                        ax.annotate(
                            lbl,
                            (xv, yv),
                            textcoords="offset points",
                            xytext=(4, 4),
                            fontsize=_TICK_FONTSIZE,
                            color=colour,
                        )

            # Power-law trendline for timing y-axis, with IQR outlier rejection in log space
            if (
                is_timing_y
                and len(s.xs) >= 2
                and not any(sub in s.label for sub in args.no_fit)
            ):
                xa, ya = np.array(s.xs, float), np.array(s.ys, float)
                mask = (xa > 0) & (ya > 0)
                if mask.sum() >= 2:
                    lx_all = np.where(mask, np.log(np.where(xa > 0, xa, 1.0)), np.nan)
                    ly_all = np.where(mask, np.log(np.where(ya > 0, ya, 1.0)), np.nan)
                    a, b = np.polyfit(lx_all[mask], ly_all[mask], 1)
                    inliers = mask.copy()
                    for _ in range(10):
                        if inliers.sum() < 2:
                            break
                        a, b = np.polyfit(lx_all[inliers], ly_all[inliers], 1)
                        residuals = ly_all - (a * lx_all + b)
                        res_in = residuals[inliers]
                        q1, q3 = np.percentile(res_in, 25), np.percentile(res_in, 75)
                        iqr = q3 - q1
                        new_inliers = (
                            mask & (residuals >= q1 - 1.0 * iqr) & (residuals <= q3 + 1.0 * iqr)
                        )
                        if np.array_equal(new_inliers, inliers):
                            break
                        inliers = new_inliers
                    n_outliers = mask.sum() - inliers.sum()
                    lx_in, ly_in = lx_all[inliers], ly_all[inliers]
                    ly_pred = a * lx_in + b
                    ss_res = np.sum((ly_in - ly_pred) ** 2)
                    ss_tot = np.sum((ly_in - ly_in.mean()) ** 2)
                    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
                    xf = np.linspace(xa[mask].min(), xa[mask].max(), 200)
                    print(
                        f"{s.label} fit (excl. {n_outliers} outlier(s)): "
                        f"$c \\cdot x^{{{a:.2f}}}$, c={np.exp(b):.2f}, R²={r2:.3f}"
                    )
                    ax.plot(
                        xf,
                        np.exp(b) * xf**a,
                        color=colour,
                        linewidth=0.9,
                        linestyle="--",
                        alpha=0.7,
                        zorder=2,
                        label=f"Fit: $c \\cdot x^{{{a:.2f}}}$, $c={np.exp(b):.2f}$ ($R^2={r2:.2f}$)",
                    )

        # Fit y = A * x^(-0.5) on the ancilla_qubits ratio for data_qubits x-axis.
        # Works for any y-axis that includes ancilla_qubits (e.g. ancilla_qubits, volume/ancilla_qubits).
        # The fit is always applied to the ratio of ancilla_qubits between two series (or the
        # already-computed ratio/percent-improvement values when a ratio series is present).
        if is_data_qubits_x and is_ancilla_qubits_y:
            rx = ry = None
            # Case 1: a pre-computed ratio series exists (file1,file2 form) — ys are already
            # the ratio or percent-improvement values.
            ratio_series = [s for s in series_list if s.is_ratio]
            non_ratio_series = [s for s in series_list if not s.is_ratio]
            if ratio_series:
                # In slash mode multiple ratio series share the axis; pick the one for
                # ancilla_qubits, falling back to the first if none is tagged.
                ancilla_rs = [s for s in ratio_series if s.y_key == "ancilla_qubits"]
                s = ancilla_rs[0] if ancilla_rs else ratio_series[0]
                rx = np.array(s.xs, float)
                ry = np.array(s.ys, float)
            elif len(non_ratio_series) >= 2:
                # Compute the ancilla_qubits ratio from the first two non-ratio series,
                # matching on x (data_qubits).
                s0, s1 = non_ratio_series[0], non_ratio_series[1]
                mf = pd.DataFrame({"x": s0.xs, "y": s0.ys}).merge(
                    pd.DataFrame({"x": s1.xs, "y": s1.ys}), on="x", suffixes=("_0", "_1")
                )
                mf = mf[mf["y_1"] != 0.0]
                if len(mf) >= 2:
                    rx = mf["x"].to_numpy(float)
                    raw_ratio = (mf["y_0"] / mf["y_1"]).to_numpy(float)
                    if args.percent_improvement:
                        ry = (raw_ratio - 1.0) * 100.0
                    else:
                        ry = raw_ratio
            if rx is not None and ry is not None and len(rx) >= 2:
                mask = (rx > 0) & np.isfinite(ry)
                if mask.sum() >= 2:
                    sx, sy = rx[mask], ry[mask]
                    # Least-squares fit for y = A / sqrt(x):
                    # minimise sum((y - A/sqrt(x))^2)  =>  A = sum(y/sqrt(x)) / sum(1/x)
                    A = np.sum(sy / np.sqrt(sx)) / np.sum(1.0 / sx)
                    # A *= 0.85
                    y_pred = A / np.sqrt(sx)
                    ss_res = np.sum((sy - y_pred) ** 2)
                    ss_tot = np.sum((sy - sy.mean()) ** 2)
                    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
                    xf = np.linspace(sx.min(), sx.max(), 200)
                    print(f"fit ($A/\\sqrt{{x}}$, A={A:.2f}, R²={r2:.3f})")
                    ax.plot(
                        xf,
                        A / np.sqrt(xf),
                        color="black",
                        linewidth=1.0,
                        linestyle="--",
                        alpha=0.8,
                        zorder=2,
                        label=f"Area fit $\\alpha/\\sqrt{{x}}$",
                        # label="_nolegend_",
                    )

        # Sqrt ratio fit for data_qubits × total_qubits
        if is_data_qubits_x and is_total_qubits_y:
            rx = ry = None
            if len(series_list) == 1 and series_list[0].is_ratio:
                rx = np.array(series_list[0].xs, float)
                ry = np.array(series_list[0].ys, float)
            elif (
                len(series_list) >= 2
                and not series_list[0].is_ratio
                and not series_list[1].is_ratio
            ):
                s0, s1 = series_list[0], series_list[1]
                mf = pd.DataFrame({"x": s0.xs, "y": s0.ys}).merge(
                    pd.DataFrame({"x": s1.xs, "y": s1.ys}), on="x", suffixes=("_0", "_1")
                )
                mf = mf[mf["y_1"] != 0.0]
                if len(mf) >= 2:
                    rx = mf["x"].to_numpy(float)
                    ry = (mf["y_0"] / mf["y_1"]).to_numpy(float)
            if rx is not None and ry is not None and len(rx) >= 2:
                mask = (rx > 0) & (ry > 0)
                if mask.sum() >= 2:
                    c, r2 = 2.16, 0.99
                    xf = np.linspace(rx[mask].min(), rx[mask].max(), 200)
                    ax.plot(
                        xf,
                        c / np.sqrt(xf) + 1,
                        color="black",
                        linewidth=0.9,
                        linestyle="--",
                        alpha=0.8,
                        zorder=2,
                        label=f"ratio fit ($c/\\sqrt{{x}}$, c={c:.2f}, R²={r2:.3f})",
                    )

        # Linear trendline for ppl x-axis: fit y = a*x + b across all series points combined,
        # with iterative outlier rejection based on residuals (1.5 × IQR rule).
        if x_key == "ppl":
            all_xs = np.array([xv for s in series_list for xv in s.xs], float)
            all_ys = np.array([yv for s in series_list for yv in s.ys], float)
            mask = np.isfinite(all_xs) & np.isfinite(all_ys)
            if mask.sum() >= 2:
                a, b = np.polyfit(all_xs[mask], all_ys[mask], 1)
                inliers = mask.copy()
                for _ in range(10):  # iterate until stable
                    if inliers.sum() < 2:
                        break
                    a, b = np.polyfit(all_xs[inliers], all_ys[inliers], 1)
                    residuals = all_ys - (a * all_xs + b)
                    res_in = residuals[inliers]
                    q1, q3 = np.percentile(res_in, 25), np.percentile(res_in, 75)
                    iqr = q3 - q1
                    new_inliers = (
                        mask & (residuals >= q1 - 1.5 * iqr) & (residuals <= q3 + 1.5 * iqr)
                    )
                    if np.array_equal(new_inliers, inliers):
                        break
                    inliers = new_inliers
                n_outliers = mask.sum() - inliers.sum()
                sx, sy = all_xs[inliers], all_ys[inliers]
                y_pred = a * sx + b
                ss_res = np.sum((sy - y_pred) ** 2)
                ss_tot = np.sum((sy - sy.mean()) ** 2)
                r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
                xf = np.linspace(all_xs[mask].min(), all_xs[mask].max(), 200)
                print(
                    f"Linear fit (excl. {n_outliers} outlier(s)): y = {a:.3f}x + {b:.3f}  (R²={r2:.3f})"
                )
                ax.plot(
                    xf,
                    a * xf + b,
                    color="black",
                    linewidth=1.0,
                    linestyle="--",
                    alpha=0.8,
                    zorder=2,
                    label=f"Linear fit: $y = {a:.2f}x {'+' if b >= 0 else '-'} {abs(b):.2f}$ ($R^2={r2:.2f}$)",
                )

        # Sqrt trendline for data_qubits x-axis × parallelism y-axis: fit y = a*sqrt(x) + b,
        # with iterative outlier rejection based on residuals (1.5 × IQR rule).
        is_parallelism_y = "parallelism" in (yk_list if isinstance(yk_list, list) else [yk_list])
        if x_key == "data_qubits" and is_parallelism_y:
            all_xs = np.array([xv for s in series_list for xv in s.xs], float)
            all_ys = np.array([yv for s in series_list for yv in s.ys], float)
            mask = np.isfinite(all_xs) & np.isfinite(all_ys) & (all_xs > 0)
            if mask.sum() >= 2:
                # Fit y = a*sqrt(x) + b via linear regression on sqrt(x)
                sqrt_xs = np.sqrt(all_xs)
                a, b = np.polyfit(sqrt_xs[mask], all_ys[mask], 1)
                inliers = mask.copy()
                for _ in range(10):
                    if inliers.sum() < 2:
                        break
                    a, b = np.polyfit(sqrt_xs[inliers], all_ys[inliers], 1)
                    residuals = all_ys - (a * sqrt_xs + b)
                    res_in = residuals[inliers]
                    q1, q3 = np.percentile(res_in, 25), np.percentile(res_in, 75)
                    iqr = q3 - q1
                    new_inliers = (
                        mask & (residuals >= q1 - 1.5 * iqr) & (residuals <= q3 + 1.5 * iqr)
                    )
                    if np.array_equal(new_inliers, inliers):
                        break
                    inliers = new_inliers
                n_outliers = mask.sum() - inliers.sum()
                sx, sy = all_xs[inliers], all_ys[inliers]
                y_pred = a * np.sqrt(sx) + b
                ss_res = np.sum((sy - y_pred) ** 2)
                ss_tot = np.sum((sy - sy.mean()) ** 2)
                r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
                xf = np.linspace(all_xs[mask].min(), all_xs[mask].max(), 200)
                sign = "+" if b >= 0 else "-"
                print(
                    f"Sqrt fit (excl. {n_outliers} outlier(s)): y = {a:.3f}·√x {sign} {abs(b):.3f}  (R²={r2:.3f})"
                )
                ax.plot(
                    xf,
                    a * np.sqrt(xf) + b,
                    color="black",
                    linewidth=1.0,
                    linestyle="--",
                    alpha=0.8,
                    zorder=2,
                    label=f"Fit: $y = {a:.2f}\\sqrt{{x}} {sign} {abs(b):.2f}$ ($R^2={r2:.2f}$)",
                )

        return colour_idx

    # multi_y_keys[axis_idx] = list of y-keys for that axis;
    # for dual-y each list has one key; for multi-key same-axis the list has many keys.
    # When --wisq is used without any -f files, skip load_series entirely.
    if args.files:
        all_series = [
            load_series(yk_list, label_suffix=_Y_AXES[yk_list[0]] if dual_y else None)
            for yk_list in multi_y_keys
        ]
    else:
        # wisq-only mode: no -f series; create empty placeholders
        all_series = [([], False, []) for _ in multi_y_keys]

    # Weight 0 means no limit. On a weight axis, put it one gap past the largest
    # finite weight and label its tick "inf", rather than at x=0 to the left of w=1.
    weight_inf_pos = None
    if is_weight_x:
        finite = [x for sl, _, _ in all_series for s in sl for x in s.xs if x]
        if finite and any(x == 0 for sl, _, _ in all_series for s in sl for x in s.xs):
            weight_inf_pos = max(finite) * 1.2
            for sl, _, _ in all_series:
                for s in sl:
                    s.xs = [weight_inf_pos if x == 0 else x for x in s.xs]

    # --minvol: build one Series per -f file using the min_volume column.
    # Only meaningful when -y includes 'volume'; we build it regardless and let
    # the drawing code decide whether to use it.
    minvol_series: list = []  # list of Series, parallel to args.files
    if (args.minvol or args.max_efficiency) and args.files:
        for file_arg in args.files:
            path1, path2, file_label, _ = split_file_arg(file_arg, "")
            df1 = _load_df(path1)
            if df1 is not None and args.minvol_from:
                df1 = _with_estimates(df1, args.minvol_from[len(minvol_series)])
            if df1 is None or "min_volume" not in df1.columns:
                minvol_series.append(None)
                continue
            d1 = df1.dropna(subset=[x_field, "min_volume"])
            if d1.empty:
                minvol_series.append(None)
                continue
            mv_label = f"{file_label} Volume" if file_label else "Volume"
            mv_ys = d1["min_volume"].tolist()
            if args.max_efficiency:
                mv_ys = [1.0 / v if v else float("nan") for v in mv_ys]
            minvol_series.append(
                Series(
                    label=mv_label,
                    xs=d1[x_field].tolist(),
                    ys=mv_ys,
                    circuits=d1["circuit"].fillna("").tolist(),
                )
            )

    table_frames, col_names = [], []
    for yk_list, (series_list, any_ratio, ratio_labels) in zip(multi_y_keys, all_series):
        # Use a combined label for the axis when multiple keys share it
        y_label_base = _axis_label(yk_list, any_ratio)
        for s in series_list:
            col_name = (
                f"{y_label_base} [{s.label}]"
                if len(args.files) > 1 or dual_y or len(yk_list) > 1
                else y_label_base
            )
            col_names.append(col_name)
            table_frames.append(
                pd.DataFrame({"circuit": s.circuits, x_field: s.xs, col_name: s.ys})
            )

    if table_frames:
        df_table = table_frames[0]
        for tf in table_frames[1:]:
            df_table = df_table.merge(tf, on=["circuit", x_field], how="outer")
        df_table = df_table.sort_values(
            by=[x_field, "circuit"],
            key=lambda col: (
                pd.to_numeric(col, errors="coerce").fillna(col.astype(str))
                if col.name == x_field
                else col
            ),
        )
        for cn in col_names:
            df_table[cn] = df_table[cn].apply(lambda v: f"{v:.6g}" if pd.notna(v) else "N/A")
        df_display = df_table.rename(columns={x_field: x_label, "circuit": "Circuit"})
        if is_circuit_x:
            df_display = df_display.drop(columns=["Circuit"], errors="ignore")
        print("\nData table:")
        print(df_display.to_string(index=False))
        print()

    # One column wide, so `width=\columnwidth` scales the result 1:1 and the
    # 8/7 pt labels set in paper_style reach the page at those sizes. The old
    # default was 16x9 inches, which the column then shrank 5x.
    #
    # Circuit-axis charts get a taller canvas: eleven circuit names rotated
    # 45 degrees consume most of the height, and constrained layout responds
    # by shrinking the axes until the y-label is longer than the axes are
    # tall and overruns the figure. Width is what must stay fixed for the
    # fonts to land correctly; height is free to follow the content.
    _figsize = paper_figsize(1.15) if is_circuit_x else paper_figsize()
    if args.figsize:
        try:
            _fw, _fh = args.figsize.split(",", 1)
            _figsize = (float(_fw), float(_fh))
        except ValueError:
            print(
                f"Warning: invalid --figsize '{args.figsize}', using the "
                f"one-column default.",
                file=sys.stderr,
            )
    fig, ax = plt.subplots(figsize=_figsize)
    ax2 = ax.twinx() if dual_y else None
    axes = [ax, ax2] if dual_y else [ax]
    all_circuits: list = []  # populated in the circuit-x branch; used by FLASQ overlay

    if is_circuit_x:
        # --- Grouped bar chart ---
        for axis_idx, (yk_list, (series_list, any_ratio, ratio_labels)) in enumerate(
            zip(multi_y_keys, all_series)
        ):
            cur_ax = axes[axis_idx]

            if series_list:
                all_circuits = _ordered_union_xs(series_list)
            # (if series_list is empty, all_circuits stays [] until WISQ overlay fills it)

            left_count = len(all_series[0][0]) if dual_y else len(series_list)
            right_count = len(all_series[1][0]) if dual_y else 0
            total_count = left_count + right_count
            bar_width = 0.8 / max(total_count, 1)
            all_offsets = (
                np.linspace(-(total_count - 1) / 2, (total_count - 1) / 2, total_count) * bar_width
                if total_count > 0
                else np.array([0.0])
            )
            offsets = all_offsets[:left_count] if axis_idx == 0 else all_offsets[left_count:]
            colour_start = 0 if axis_idx == 0 else left_count

            for j, s in enumerate(series_list):
                colour = _COLOURS[(colour_start + j) % len(_COLOURS)]
                lookup = dict(zip(s.xs, s.ys))
                if args.flasq_file is not None:
                    # Normalize each circuit's volume to its FLASQ conservative bound.
                    heights = [
                        (lookup[c] / _flasq_cons_for(c))
                        if c in lookup and _flasq_cons_for(c)
                        else 0.0
                        for c in all_circuits
                    ]
                else:
                    heights = [lookup.get(c, 0.0) for c in all_circuits]
                bars = cur_ax.bar(
                    np.arange(len(all_circuits)) + offsets[j],
                    heights,
                    width=bar_width * 0.9,
                    label=s.label if s.label is not None else "_nolegend_",
                    color=colour,
                    alpha=0.6 if args.flasq_file is not None else 1.0,
                    edgecolor="black",
                    linewidth=0.4,
                )
                _label_bars(cur_ax, bars)

            cur_ax.set_ylabel(
                (
                    args.ylabel
                    if (axis_idx == 0 and args.ylabel)
                    else (
                        f"{_axis_label(yk_list, any_ratio, args.percent_improvement)} / FLASQ Conservative Estimate"
                        if args.flasq_file is not None
                        else _axis_label(yk_list, any_ratio, args.percent_improvement)
                    )
                ),
                fontsize=_LABEL_FONTSIZE,
            )
            cur_ax.tick_params(axis="y", labelsize=_TICK_FONTSIZE)

        # --minvol overlay on circuit-x bar chart: draw a horizontal tick/line per circuit
        if minvol_series and all_circuits:
            for fi, mv_s in enumerate(minvol_series):
                if mv_s is None:
                    continue
                colour = _COLOURS[fi % len(_COLOURS)]
                mv_lookup = dict(zip(mv_s.xs, mv_s.ys))
                half_w = 0.35
                for xi, c in enumerate(all_circuits):
                    mv_val = mv_lookup.get(c)
                    if mv_val is not None:
                        if args.flasq_file is not None:
                            cons = _flasq_cons_for(c)
                            if not cons:
                                continue
                            mv_val = mv_val / cons
                        ax.plot(
                            [xi - half_w, xi + half_w],
                            [mv_val, mv_val],
                            color=colour,
                            linewidth=1.0,
                            linestyle="--",
                            zorder=4,
                            label="_nolegend_",
                        )

        # x-axis ticks are set after WISQ overlay (which may populate all_circuits)
        _deferred_circuit_x_setup = True

    else:
        # Check whether to use a stacked bar chart:
        # condition: slash-separated y-keys (multi-key, single axis, not dual-y) + ratio mode.
        _yk_list_0 = multi_y_keys[0]
        _series_0, _any_ratio_0, _ratio_labels_0 = all_series[0]
        is_stacked_ratio = args.stackedbar and (not dual_y) and len(_yk_list_0) > 1 and _any_ratio_0

        if is_stacked_ratio:
            # --- Stacked bar chart for multi-key ratio, non-circuit x-axis ---
            # In normal mode series_list is ordered [file0_key0, file0_key1, ..., file1_key0, ...].
            # In slash mode each key is paired with its own file, so series_list is ordered
            # [key0_file0, key1_file1, ...] — one entry per key, treated as n_files=1 group.
            # Each Series has xs = x-axis values, ys = ratio values.
            # We draw one group of stacked bars per unique x value.
            series_list = _series_0
            yk_list = _yk_list_0
            any_ratio = _any_ratio_0
            ratio_labels = _ratio_labels_0

            if slash_y:
                # One series per key; treat as a single file-group with all keys stacked.
                n_files = 1
                n_keys = len(yk_list)
            else:
                n_files = len(args.files)
                n_keys = len(yk_list)

            all_x_vals = _ordered_union_xs(series_list)
            n_x = len(all_x_vals)

            bar_width = 0.8 / max(n_files, 1)
            file_offsets = (
                np.linspace(-(n_files - 1) / 2, (n_files - 1) / 2, n_files) * bar_width
                if n_files > 1
                else np.array([0.0])
            )
            _HATCHES = ["", "//", "xx", ".."]

            for fi in range(n_files):
                bottoms = np.zeros(n_x)
                prev_heights = np.zeros(n_x)
                for ki, y_key in enumerate(yk_list):
                    si = fi * n_keys + ki
                    if si >= len(series_list):
                        break
                    s = series_list[si]
                    colour = _COLOURS[ki % len(_COLOURS)]
                    lookup = dict(zip(s.xs, s.ys))
                    heights = np.array([lookup.get(xv, 0.0) for xv in all_x_vals])
                    # Each segment's drawn height = this key's value minus the previous key's
                    # value, so the total bar top equals the last key's ratio value.
                    seg_heights = heights - prev_heights
                    seg_label = (
                        _y_axis_label(y_key, any_ratio, args.percent_improvement)
                        if fi == 0
                        else "_nolegend_"
                    )
                    ax.bar(
                        np.arange(n_x) + file_offsets[fi],
                        seg_heights,
                        bottom=bottoms,
                        width=bar_width * 0.9,
                        label=seg_label,
                        color=colour,
                        edgecolor="black",
                        linewidth=0.4,
                        hatch=_HATCHES[fi % len(_HATCHES)],
                    )
                    bottoms += seg_heights
                    prev_heights = heights

                for xi, top in enumerate(bottoms):
                    ax.text(
                        xi + file_offsets[fi],
                        top,
                        f"{top:.3g}",
                        ha="center",
                        va="bottom",
                        fontsize=_BAR_LABEL_FONTSIZE,
                    )

                if n_files > 1:
                    file_label = split_file_arg(args.files[fi], f"file{fi + 1}")[2]
                    ax.bar(
                        [],
                        [],
                        color="white",
                        edgecolor="black",
                        linewidth=0.4,
                        hatch=_HATCHES[fi % len(_HATCHES)],
                        label=file_label if file_label is not None else "_nolegend_",
                    )

            ax.set_ylabel(
                (
                    args.ylabel
                    if args.ylabel
                    else _axis_label(yk_list, any_ratio, args.percent_improvement)
                ),
                fontsize=_LABEL_FONTSIZE,
            )
            ax.tick_params(axis="y", labelsize=_TICK_FONTSIZE)

            # X-axis: use the actual x values as tick labels.
            ax.set_xticks(np.arange(n_x))
            x_tick_labels = [str(xv) for xv in all_x_vals]
            ax.set_xticklabels(x_tick_labels, rotation=45, ha="right",
                               fontsize=_TICK_FONTSIZE)
            ax.set_xlim(-0.6, n_x - 0.4)
            ax.set_xlabel(x_label, fontsize=_LABEL_FONTSIZE)
            if args.hline:
                hline_y = 0.0 if args.percent_improvement else 1.0
                ax.axhline(
                    y=hline_y, color="grey", linestyle=":", linewidth=1.0, label="_nolegend_"
                )
            _combine_legend(ax, ax2, no_legend=args.no_legend)

        else:
            # --- Scatter / line plot ---
            colour_offset = 0
            for axis_idx, (yk_list, (series_list, any_ratio, ratio_labels)) in enumerate(
                zip(multi_y_keys, all_series)
            ):
                cur_ax = axes[axis_idx]
                # draw_series uses y_key only for special trendline logic; pass the first key
                # (trendlines are per-series and keyed by the series' own y_key name)
                colour_offset = draw_series(cur_ax, series_list, yk_list, colour_offset)
                cur_ax.set_ylabel(
                    (
                        args.ylabel
                        if (axis_idx == 0 and args.ylabel)
                        else _axis_label(yk_list, any_ratio, args.percent_improvement)
                    ),
                    fontsize=_LABEL_FONTSIZE,
                )
                cur_ax.tick_params(axis="y", labelsize=_TICK_FONTSIZE)

            # --minvol overlay on scatter/line plot: always a dashed line, never markers
            if minvol_series:
                for fi, mv_s in enumerate(minvol_series):
                    if mv_s is None:
                        continue
                    colour = _COLOURS[fi % len(_COLOURS)]
                    xs_mv, ys_mv = zip(*sorted(zip(mv_s.xs, mv_s.ys)))
                    ax.plot(
                        xs_mv,
                        ys_mv,
                        color=colour,
                        linewidth=1.0,
                        alpha=0.8,
                        linestyle="--",
                        zorder=2,
                        label="_nolegend_",
                    )

            if is_cultivation_x:
                ax.set_xscale("log", base=2)
                ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(round(x))}"))
                ax.xaxis.set_minor_formatter(ticker.NullFormatter())
            elif args.logx:
                ax.set_xscale("log")

            # Apply log2 scale to any y-axis whose key is "cultivation";
            # otherwise honour --logy for that axis.
            for axis_idx, yk_list in enumerate(multi_y_keys):
                cur_ax = axes[axis_idx]
                if "cultivation" in yk_list:
                    cur_ax.set_yscale("log", base=2)
                    cur_ax.yaxis.set_major_formatter(
                        ticker.FuncFormatter(lambda y, _: f"{int(round(y))}")
                    )
                    cur_ax.yaxis.set_minor_formatter(ticker.NullFormatter())
                elif args.logy:
                    cur_ax.set_yscale("log")

            ax.set_xlabel(x_label, fontsize=_LABEL_FONTSIZE)
            ax.tick_params(axis="x", labelsize=_TICK_FONTSIZE)
            if args.hline:
                hline_y = 0.0 if args.percent_improvement else 1.0
                ax.axhline(
                    y=hline_y, color="grey", linestyle=":", linewidth=1.0, label="_nolegend_"
                )
            if args.hline_at is not None:
                ax.axhline(
                    y=args.hline_at,
                    color="black",
                    linestyle="--",
                    linewidth=1.0,
                    label=args.hline_label or "_nolegend_",
                )
            _combine_legend(ax, ax2, no_legend=args.no_legend)
        _deferred_circuit_x_setup = False

    # -----------------------------------------------------------------------
    # WISQ overlay / ratio mode
    # -----------------------------------------------------------------------
    if args.wisq_dir is not None:
        wisq_entries = parse_wisq_dir(
            args.wisq_dir, magic_cost=args.wisq_magic_q, partial=args.wisq_partial
        )

        # Filter by allowed circuits
        def _wisq_canonical(stem):
            name = stem
            name = re.sub(r"^m\d+\.", "", name)
            return name

        wisq_entries = [e for e in wisq_entries if _wisq_canonical(e[0]) in _allowed_circuits]
        wisq_entries.sort(key=lambda e: _circuit_rank[_wisq_canonical(e[0])])
        if args.select:
            wisq_entries = [e for e in wisq_entries if args.select in _wisq_canonical(e[0])]

        if not wisq_entries:
            print("Warning: no WISQ entries matched the allowed circuits.", file=sys.stderr)
        else:
            wisq_map = {_wisq_canonical(e[0]): e[1] for e in wisq_entries}
            wisq_estimated = {_wisq_canonical(e[0]) for e in wisq_entries if e[2]}

            has_f_series = any(len(sl) > 0 for sl, _, _ in all_series)

            if has_f_series:
                # -----------------------------------------------------------------
                # Ratio mode: for each -f series, compute the per-circuit ratio
                # against the WISQ volume (per --wisq-magic-q). Clear and redraw.
                # -----------------------------------------------------------------
                ax.cla()
                if ax2 is not None:
                    ax2.cla()

                if args.percent_improvement:
                    ratio_y_label = args.ylabel if args.ylabel else "WISQ Volume % Overhead"
                else:
                    ratio_y_label = args.ylabel if args.ylabel else "WISQ Volume / Volume"

                def _apply_pct(ratio):
                    """Convert raw ratio to percent improvement if requested."""
                    return (ratio - 1.0) * 100.0 if args.percent_improvement else ratio

                if is_circuit_x:
                    # Collect ratio series: for each -f series, compute per-circuit ratios
                    ratio_series_data = []  # list of (label, {circuit: ratio})
                    for yk_list, (series_list, any_ratio, ratio_labels) in zip(
                        multi_y_keys, all_series
                    ):
                        for s in series_list:
                            lookup = dict(zip(s.xs, s.ys))
                            ratio_map = {}
                            for c, vol in lookup.items():
                                wisq_vol = wisq_map.get(c)
                                if wisq_vol is not None and vol and vol != 0:
                                    ratio_map[c] = _apply_pct(wisq_vol / vol)
                            ratio_series_data.append((s.label, ratio_map))

                    # all_circuits: union of circuits present in all ratio series AND wisq_map
                    ratio_circuits = [
                        c
                        for c in (all_circuits if all_circuits else list(wisq_map.keys()))
                        if any(c in rd for _, rd in ratio_series_data)
                    ]
                    all_circuits[:] = ratio_circuits  # update in-place for deferred setup

                    series_labels = [
                        lbl or f"series{i}" for i, (lbl, _) in enumerate(ratio_series_data)
                    ]
                    col_w = max(len(l) for l in series_labels) if series_labels else 8
                    circ_w = max(
                        (len(prettify_circuit_name(c)) for c in ratio_circuits), default=10
                    )
                    value_fmt = "{:>+.1f}%" if args.percent_improvement else "{:>6.3f}x"
                    header = f"{'Circuit':<{circ_w}}" + "".join(
                        f"  {l:>{col_w}}" for l in series_labels
                    )
                    print("\nWISQ ratio table:")
                    print(header)
                    print("-" * len(header))
                    for c in ratio_circuits:
                        row = f"{prettify_circuit_name(c):<{circ_w}}"
                        for _, ratio_map in ratio_series_data:
                            v = ratio_map.get(c)
                            if v is not None:
                                row += "  " + f"{value_fmt.format(v):>{col_w}}"
                            else:
                                row += "  " + f"{'N/A':>{col_w}}"
                        if c in wisq_estimated:
                            row += "  (WISQ estimated: depth bound)"
                        print(row)
                    print()

                    n_c = len(ratio_circuits)
                    n_s = len(ratio_series_data)
                    bar_width_r = 0.8 / max(n_s, 1)
                    offsets_r = (
                        np.linspace(-(n_s - 1) / 2, (n_s - 1) / 2, n_s) * bar_width_r
                        if n_s > 1
                        else np.array([0.0])
                    )
                    for j, (lbl, ratio_map) in enumerate(ratio_series_data):
                        colour = _COLOURS[j % len(_COLOURS)]
                        heights_r = [ratio_map.get(c, 0.0) for c in ratio_circuits]
                        bars_r = ax.bar(
                            np.arange(n_c) + offsets_r[j],
                            heights_r,
                            width=bar_width_r * 0.9,
                            label=lbl if lbl is not None else "_nolegend_",
                            color=colour,
                            edgecolor="black",
                            linewidth=0.4,
                        )
                        # Hatch the circuits whose WISQ volume is a depth-bound
                        # estimate rather than a completed schedule.
                        for bar, c in zip(bars_r, ratio_circuits):
                            if c in wisq_estimated:
                                bar.set_hatch("///")
                                bar.set_facecolor("white")
                                bar.set_edgecolor(colour)
                        _label_bars(ax, bars_r)

                    ax.set_ylabel(ratio_y_label, fontsize=_LABEL_FONTSIZE)
                    ax.tick_params(axis="y", labelsize=_TICK_FONTSIZE)
                    if args.logy:
                        ax.set_yscale("log")
                    if args.hline:
                        hline_y = 0.0 if args.percent_improvement else 1.0
                        ax.axhline(
                            y=hline_y,
                            color="black",
                            linestyle="-",
                            linewidth=1.0,
                            label="_nolegend_",
                        )

                else:
                    # Scatter / line ratio mode for non-circuit x-axis
                    draw_lines_r = args.lines or args.lines_with_markers
                    colour_idx = 0
                    for yk_list, (series_list, any_ratio_f, ratio_labels) in zip(
                        multi_y_keys, all_series
                    ):
                        for s in series_list:
                            colour = _COLOURS[colour_idx % len(_COLOURS)]
                            marker = _MARKERS[colour_idx % len(_MARKERS)]
                            colour_idx += 1
                            xs_r, ys_r = [], []
                            for xv, yv, circ in zip(s.xs, s.ys, s.circuits):
                                wisq_vol = wisq_map.get(circ)
                                if wisq_vol is not None and yv and yv != 0:
                                    xs_r.append(xv)
                                    ys_r.append(_apply_pct(wisq_vol / yv))
                            if not xs_r:
                                continue
                            if draw_lines_r:
                                pairs_r = sorted(zip(xs_r, ys_r))
                                xp_r, yp_r = zip(*pairs_r)
                                ax.plot(
                                    xp_r,
                                    yp_r,
                                    color=colour,
                                    linewidth=1.4 if not args.lines_with_markers else 1.0,
                                    alpha=0.8,
                                    linestyle="-",
                                    marker=marker if args.lines_with_markers else None,
                                    markersize=3,
                                    markeredgecolor="black",
                                    markeredgewidth=0.5,
                                    zorder=2,
                                    label=s.label if s.label is not None else "_nolegend_",
                                )
                            else:
                                ax.scatter(
                                    xs_r,
                                    ys_r,
                                    label=s.label if s.label is not None else "_nolegend_",
                                    marker=marker,
                                    color=colour,
                                    edgecolors="black",
                                    linewidths=0.3,
                                    s=9,
                                    zorder=3,
                                )

                    ax.set_ylabel(ratio_y_label, fontsize=_LABEL_FONTSIZE)
                    ax.tick_params(axis="y", labelsize=_TICK_FONTSIZE)
                    ax.set_xlabel(x_label, fontsize=_LABEL_FONTSIZE)
                    ax.tick_params(axis="x", labelsize=_TICK_FONTSIZE)
                    if args.logy:
                        ax.set_yscale("log")
                    if args.hline:
                        hline_y = 0.0 if args.percent_improvement else 1.0
                        ax.axhline(
                            y=hline_y,
                            color="grey",
                            linestyle=":",
                            linewidth=1.0,
                            label="_nolegend_",
                        )

                _combine_legend(ax, ax2, no_legend=args.no_legend)

            else:
                # -----------------------------------------------------------------
                # WISQ-only mode: plot absolute WISQ volumes
                # -----------------------------------------------------------------
                wisq_colour = _COLOURS[0]
                wisq_marker = _MARKERS[0]

                if is_circuit_x:
                    if not all_circuits:
                        all_circuits = [_wisq_canonical(e[0]) for e in wisq_entries]
                    heights = [wisq_map.get(c, 0.0) for c in all_circuits]
                    bars_w = ax.bar(
                        np.arange(len(all_circuits)),
                        heights,
                        width=0.8,
                        label="WISQ",
                        color=wisq_colour,
                        edgecolor="black",
                        linewidth=0.4,
                    )
                    _label_bars(ax, bars_w)
                    ax.set_ylabel(
                        args.ylabel if args.ylabel else _Y_AXES["volume"],
                        fontsize=_LABEL_FONTSIZE,
                    )
                    ax.tick_params(axis="y", labelsize=_TICK_FONTSIZE)
                    if args.logy:
                        ax.set_yscale("log")
                    if args.hline:
                        ax.axhline(
                            y=1.0, color="black", linestyle="-", linewidth=1.0, label="_nolegend_"
                        )
                else:
                    wisq_entries_full = []
                    for fname in sorted(os.listdir(args.wisq_dir)):
                        if not fname.endswith(".json"):
                            continue
                        fpath = os.path.join(args.wisq_dir, fname)
                        try:
                            with open(fpath) as f:
                                data = json.load(f)
                            stem = fname[: -len(".json")]
                            stem = re.sub(r"[-_]wisq$", "", stem, flags=re.IGNORECASE)
                            if _wisq_canonical(stem) not in _allowed_circuits:
                                continue
                            if args.select and args.select not in _wisq_canonical(stem):
                                continue
                            got = _wisq_steps(data, args.wisq_partial, fname)
                            if got is None:
                                continue
                            n_steps = got[0]
                            n_data = len(data["map"])
                            area = _dascot_square_sparse_total(n_data)
                            volume = area * n_steps
                            wisq_entries_full.append((stem, n_data, volume))
                        except Exception:
                            pass

                    if x_key == "data_qubits":
                        xs_w = [e[1] for e in wisq_entries_full]
                        ys_w = [e[2] for e in wisq_entries_full]
                    else:
                        xs_w = [e[0] for e in wisq_entries_full]
                        ys_w = [e[2] for e in wisq_entries_full]

                    draw_lines_wisq = args.lines or args.lines_with_markers
                    if draw_lines_wisq:
                        pairs_w = sorted(zip(xs_w, ys_w))
                        xp_w, yp_w = zip(*pairs_w) if pairs_w else ([], [])
                        ax.plot(
                            xp_w,
                            yp_w,
                            color=wisq_colour,
                            linewidth=1.4,
                            alpha=0.8,
                            linestyle="-",
                            marker=wisq_marker if args.lines_with_markers else None,
                            markersize=3,
                            markeredgecolor="black",
                            markeredgewidth=0.5,
                            zorder=2,
                            label="WISQ",
                        )
                    else:
                        ax.scatter(
                            xs_w,
                            ys_w,
                            label="WISQ",
                            marker=wisq_marker,
                            color=wisq_colour,
                            edgecolors="black",
                            linewidths=0.3,
                            s=9,
                            zorder=3,
                        )
                    ax.set_ylabel(
                        args.ylabel if args.ylabel else _Y_AXES["volume"],
                        fontsize=_LABEL_FONTSIZE,
                    )
                    ax.tick_params(axis="y", labelsize=_TICK_FONTSIZE)
                    ax.set_xlabel(x_label, fontsize=_LABEL_FONTSIZE)
                    ax.tick_params(axis="x", labelsize=_TICK_FONTSIZE)
                    if args.logy:
                        ax.set_yscale("log")

                _combine_legend(ax, ax2, no_legend=args.no_legend)

    # -----------------------------------------------------------------------
    # Deferred circuit-x axis setup (applied after WISQ overlay so all_circuits is final)
    # -----------------------------------------------------------------------
    if _deferred_circuit_x_setup and all_circuits:
        x_pos = np.arange(len(all_circuits))
        ax.set_xlim(x_pos[0] - 0.6, x_pos[-1] + 0.6)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(
            [prettify_circuit_name(c) for c in all_circuits],
            rotation=45, ha="right", fontsize=_CIRCUIT_TICK_FONTSIZE,
        )
        ax.set_xlabel(x_label, fontsize=_LABEL_FONTSIZE)
        if args.logy:
            ax.set_yscale("log")
            if ax2 is not None:
                ax2.set_yscale("log")
        if args.hline:
            hline_y = 0.0 if args.percent_improvement else 1.0
            ax.axhline(y=hline_y, color="black", linestyle="-", linewidth=1.0, label="_nolegend_")
        _combine_legend(ax, ax2, no_legend=args.no_legend)

    # -----------------------------------------------------------------------
    # FLASQ overlay: add conservative and optimistic series on top of the plot.
    # The -f volumes were already normalized to the FLASQ conservative bound
    # above (circuit-x bar chart), so the conservative bound itself is a flat
    # line at 1.0 and the optimistic bound is plotted relative to it.
    # -----------------------------------------------------------------------
    if args.flasq_file is not None:
        colour_cons = _COLOURS[len(args.files) % len(_COLOURS)]
        colour_opt = _COLOURS[(len(args.files) + 1) % len(_COLOURS)]

        def _plot_flasq_series(xs, ys, label, colour, stepped=False, edge_margin=0.6):
            """Draw a FLASQ series as a thick dashed line, sorted by x.

            stepped=True renders a staircase (flat segment per x, joined by vertical
            jumps at the midpoints between neighbours) instead of connecting points
            with diagonal segments, which turns a jagged ratio series into a clean
            step plot. The first/last segment is extended by edge_margin so the
            line spans the full plot width instead of stopping at the outermost
            data point (matching the 0.6 margin used for the circuit-x xlim).
            """
            if not xs:
                return
            pairs = sorted(zip(xs, ys))
            xp, yp = zip(*pairs)
            if stepped:
                n = len(xp)
                path_x, path_y = [], []
                for i in range(n):
                    left = xp[i] - edge_margin if i == 0 else (xp[i - 1] + xp[i]) / 2.0
                    right = xp[i] + edge_margin if i == n - 1 else (xp[i] + xp[i + 1]) / 2.0
                    path_x += [left, right]
                    path_y += [yp[i], yp[i]]
                xp, yp = path_x, path_y
            ax.plot(
                xp,
                yp,
                color=colour,
                linewidth=1.6,
                alpha=0.85,
                linestyle="-",
                zorder=3,
                label=label,
            )

        if flasq_cons_map and is_circuit_x:
            xs_cons, ys_cons, xs_opt, ys_opt = [], [], [], []
            for xi, c in enumerate(all_circuits):
                cons = _flasq_cons_for(c)
                if not cons:
                    continue
                xs_cons.append(xi)
                ys_cons.append(1.0)
                opt = _flasq_opt_for(c)
                if opt is not None:
                    xs_opt.append(xi)
                    ys_opt.append(opt / cons)
            _plot_flasq_series(xs_cons, ys_cons, "FLASQ conservative", colour_cons, stepped=True)
            _plot_flasq_series(xs_opt, ys_opt, "FLASQ optimistic", colour_opt, stepped=True)
            _combine_legend(ax, ax2, no_legend=args.no_legend)

        elif flasq_cons_map and x_key == "data_qubits":
            # Not normalized: the -f series on this x-axis is plotted in absolute
            # volume, so the FLASQ bounds are shown in absolute volume too.
            xs_cons, ys_cons, xs_opt, ys_opt = [], [], [], []
            for e in _flasq_entries:
                q, cons, opt = e[3], e[1], e[2]
                if q is not None:
                    xs_cons.append(q)
                    ys_cons.append(cons)
                    xs_opt.append(q)
                    ys_opt.append(opt)
            _plot_flasq_series(xs_cons, ys_cons, "FLASQ conservative", colour_cons)
            _plot_flasq_series(xs_opt, ys_opt, "FLASQ optimistic", colour_opt)
            _combine_legend(ax, ax2, no_legend=args.no_legend)

        elif flasq_cons_map:
            print(
                f"Warning: FLASQ overlay is not supported for x-axis '{x_key}'. "
                "Use 'circuit' or 'data_qubits'.",
                file=sys.stderr,
            )

    if weight_inf_pos is not None:
        top = weight_inf_pos / 1.2
        ticks = [t for t in ax.get_xticks() if 0 < t <= top * 1.001]
        if not ticks or ticks[0] != 1:
            ticks = [1] + ticks
        ax.set_xticks(ticks + [weight_inf_pos])
        ax.set_xticklabels([f"{t:g}" for t in ticks] + [r"$\infty$"])
        ax.set_xlim(0, weight_inf_pos * 1.04)
    if args.xlim:
        ax.set_xlim(*map(float, args.xlim.split(",", 1)))
    if args.ylim:
        ax.set_ylim(*map(float, args.ylim.split(",", 1)))
    if ax2 is not None and args.y2lim:
        ax2.set_ylim(*map(float, args.y2lim.split(",", 1)))

    if args.axes_x:
        left, right = (float(v) for v in args.axes_x.split(",", 1))
        fig = ax.figure
        fig.canvas.draw()  # let constrained layout place the axes vertically
        pos = ax.get_position()
        fig.set_layout_engine("none")
        width = fig.get_figwidth()
        ax.set_position([left / width, pos.y0, (right - left) / width, pos.height])
        # Put the y label at the same distance from the figure edge in every panel.
        ax.yaxis.set_label_coords((0.1 - left) / (right - left), 0.5)
    # No tight_layout and no bbox_inches="tight": both change the output's
    # width, so the figure would stop being exactly one column and
    # \columnwidth would rescale it -- shrinking the fonts again. Constrained
    # layout (set in paper_style) fits content to the fixed canvas instead.
    plt.savefig(args.output)
    print(f"Plot saved to {args.output}")
    # Only pop up a window when explicitly asked; the figure is already saved.
    if os.environ.get("PUREMAGIC_SHOW_PLOTS"):
        plt.show()


if __name__ == "__main__":
    main()
