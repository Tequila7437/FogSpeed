"""Plot front and rear outcomes against the time the layer receives visibility."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fogspeed import cohort as co
from fogspeed.approach import accepted
from fogspeed.warnings import read

NAMES = dict(alpamayo="Alpamayo 1.5", uniad="UniAD", ltf="LTF", drivor="DrivoR")
COLORS = ("#087c6d", "#eea348", "#dbe4ea", "#a33e3e")
CATEGORIES = ("Stop, no conflict", "Stop, conflict", "Other outcome", "Collision ahead")
ARMS = ("g8", "late1", "late2", "late3")
INK = "#102c3c"


def split(r):
    free = r.get("first_free", r.get("first"))
    if not isinstance(free, int) or not 0 <= free <= 200:
        raise ValueError("Missing first-follower outcome")
    if accepted(r):
        return free, 200 - free, 0, 0
    if free:
        raise ValueError("Joint successes require a successful approach")
    if r["outcome"] == "collision_lead":
        return 0, 0, 0, 200
    return 0, 0, 200, 0


def series(rows):
    groups = defaultdict(dict)
    for r in rows:
        if r["kind"] != "st" or r.get("phase", "cross") not in ("cross", "report"):
            continue
        a = "g8" if r["arm"] == "layer" else r["arm"]
        if a not in ARMS:
            continue
        key = r["street"], r["fog"], r["seed"]
        if key in groups[a]:
            raise ValueError("Duplicate approach")
        groups[a][key] = split(r)
    expected = {(s, f, k) for s in co.NUSCENES for f in co.STOP for k in "HJ"}
    out = []
    for arm in ARMS:
        if set(groups[arm]) != expected:
            raise ValueError("Incomplete group")
        v = np.sum(list(groups[arm].values()), axis=0)
        assert sum(v) == 16000
        out.append(v)
    return np.asarray(out)


TIME_LABELS = ("No advice", "At report", "At capture", "Preset", "Update", "Standard", "FogSpeed")
TIMING = ("none", "report_time", "image", "start")


def timing_counts(events, images):
    from fogspeed import alert as a

    old = a.ff.to_index(events)
    new = a.ff.to_index(images)
    if not old or new.keys() != old.keys():
        raise ValueError("Different approaches for image and report")
    totals = np.zeros(4, dtype=int)
    for key, run in old.items():
        frame = new[key]
        if run["batch"] != 0 or any(run[k] != frame[k] for k in a.KEYS):
            raise ValueError("Different reports")
        if ("start" in run) != ("image" in frame):
            raise ValueError("Different stopping outcome")
        if "start" in run:
            for j, method in enumerate(TIMING):
                data = frame if method == "image" else run
                totals[j] += np.count_nonzero(~a.bt.decode(data[method]["any_contact"]))
    return totals, 200 * len(old)


def staged_counts(events, provisional, preset):
    """Compare a report that supplies visibility with a report used only as a cue."""
    from fogspeed import alert as a

    recorded = a.ff.to_index(events)
    first = a.ff.to_index(provisional)
    second = a.ff.to_index(preset)
    if not recorded or set(first) != set(recorded) or set(second) != set(recorded):
        raise ValueError("Incomplete speed-advice comparisons")
    counts = np.zeros(2, dtype=int)
    for key, r in recorded.items():
        updated, pair = first[key], second[key]
        if pair["after"] != "10" or r["batch"] != 0:
            raise ValueError("Wrong final limit or driver cohort")
        for k, q in enumerate([updated, pair]):
            if q["source"] != "nuScenes" or q["report"] != r["report"]:
                raise ValueError("The timing or dataset changed")
            if ("20" in q) != ("start" in r):
                raise ValueError("Qualifying stops differ")
            if "20" in q:
                counts[k] += np.count_nonzero(~a.bt.decode(q["20"]["strike"]))
        if (
            "20" in updated
            and (r["fog"] == "S10" or r["report"] is None)
            and updated["20"]["strike"] != pair["20"]["strike"]
        ):
            raise ValueError("The same settings should give identical contacts")
    return counts[::-1]


def standard_counts(events, offsets):
    """Keep the real-time approaches and change only the speed advised at the start."""
    from fogspeed import advice_offset as offset, timing_curve as curve

    ref = {curve.case(r): r for r in events}
    selected = [r for r in offsets if r["fog"] != "LF10"]
    if len(ref) != len(events) or len(selected) != len(ref) or set(map(curve.case, selected)) != set(ref):
        raise ValueError("Inconsistent approaches for the conventional speed rule")
    successes = 0
    for row in selected:
        control = ref[curve.case(row)]
        if ("start" in control) != ("standard" in row):
            raise ValueError("Stopping outcomes differ between speed rules")
        if "standard" in row:
            if row["ten"]["0"][0] != control["start"]["any_contact"]:
                raise ValueError("Different platoon identities at the start")
            successes += int((~offset.decode(row["standard"]["0"][0])).sum())
    return successes


def traffic_times():
    from fogspeed import advice_offset as offset
    from fogspeed import alert as a, capture as c, provisional_limits as pr, report_signal as sig

    first = [r for r in a.read() if r["batch"] == 0]
    a.check(first, 0, co.POLICIES)
    base, n = timing_counts(first, c.read())
    stage = staged_counts(
        first,
        [q for q in pr.read() if q["source"] == "nuScenes"],
        [q for q in sig.read() if q["source"] == "nuScenes" and q["after"] == "10"],
    )
    standard = standard_counts(first, offset.read())
    return np.r_[base[:3], stage, standard, base[-1]], n


def platoon_axes(fig, width, height, counts):
    scores, trials = counts
    if (
        scores.shape != (len(TIME_LABELS),)
        or trials != 64000
        or not (0 <= scores).all()
        or not (scores <= trials).all()
    ):
        raise ValueError("Expected joint outcomes for 320 trials with 200 platoons each")
    left, top, span = 5.92, 1.69, 1.19
    p = fig.add_axes([left / width, 0.49 / height, span / width, (top - 0.49) / height])
    p.set(xlim=(0, 82), ylim=(-0.5, len(TIME_LABELS) - 0.5))
    p.set_title("(e) Ten followers", pad=5, x=0.27, fontsize=8.2)
    p.set_yticks(range(len(TIME_LABELS)), TIME_LABELS[::-1])
    p.set_xticks([])
    p.spines[:].set_visible(False)
    p.tick_params(axis="y", length=0, pad=4)
    fill = ("#9aafbb", "#536c81", "#536c81", "#b45321", "#507995", "#436288", "#087c6d")
    for j, (count, color) in enumerate(zip(scores, fill)):
        y, val = len(TIME_LABELS) - 1 - j, count * 100 / trials
        p.barh(y, val, height=0.57, color=color)
        p.text(val + 2, y, f"{val:.1f}", va="center", ha="left", color=INK, fontsize=8)
    fig.text(6.195 / width, 0.938, "Speed advice in fog", ha="center", va="center", fontsize=8.5)
    fig.text(6.195 / width, 0.152 / height, "Platoon success (%)", ha="center", va="center", fontsize=8)
    from matplotlib.lines import Line2D

    fig.add_artist(
        Line2D(
            [5.27 / width] * 2, [0.06, 0.975], transform=fig.transFigure, color="#c4d1d9", linewidth=0.7
        )
    )


def require_matplotlib_panel_alignment(fig, n_policies):
    """Check the rendered plot boxes in points before exporting either layout."""
    fig.canvas.draw()
    boxes = np.array([ax.get_window_extent().extents for ax in fig.axes]) * 72 / fig.dpi
    if not len(boxes) or n_policies > len(boxes) or not np.isfinite(boxes).all():
        raise ValueError("Missing measured plot areas")
    if not np.allclose(boxes[:, [1, 3]], boxes[0, [1, 3]], rtol=0, atol=0.1):
        raise ValueError("The plot areas have different vertical extents")
    widths = boxes[:n_policies, 2] - boxes[:n_policies, 0]
    gaps = boxes[1:n_policies, 0] - boxes[: n_policies - 1, 2]
    if np.ptp(widths) > 0.1 or (len(gaps) and np.ptp(gaps) > 0.1):
        raise ValueError("Policy panels must have equal widths and spacing")
    if np.any(boxes[1:, 0] <= boxes[:-1, 2]) or np.any(boxes[:, :2] < 0):
        raise ValueError("Overlapping or clipped panels")
    if np.any(boxes[:, 2:] > fig.get_size_inches() * 72):
        raise ValueError("Panel exceeds page size")


def render(values, times=None):
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans"],
            "font.size": 8.5,
            "axes.titlesize": 9.2,
            "axes.titleweight": "bold",
            "axes.edgecolor": "#5b717e",
            "axes.linewidth": 0.6,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.labelcolor": INK,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "FogSpeed",
        }
    )
    number = len(values)
    if times is None:
        width, height, step, side, base = 0.55 + 1.65 * number, 2.55, 1.65, 1.51, 0.44
    else:
        if number != 4:
            raise ValueError("All four policies are required for the platoon chart")
        width_mm = 181.864
        width, height, step, side, base = width_mm / 25.4, 2.30, 1.18, 1.07, 0.49
    fig = plt.figure(figsize=(width, height))
    for i, (name, data) in enumerate(values.items()):
        ax = fig.add_axes(
            [
                (0.52 + step * i) / width,
                base / height,
                side / width,
                (1.5 if times is None else 1.20) / height,
            ]
        )
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d9e1e6", linewidth=0.45)
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(width=0.55, length=2.5, pad=2.5)
        ax.set_title(f"({chr(97 + i)}) {NAMES[name]}", pad=5, fontsize=9.2 if times is None else 8.2)
        ax.set(xlim=(-0.56, 3.56), ylim=(0, 100), xticks=range(4), yticks=range(0, 101, 25))
        totals = np.zeros(4)
        for color, count in zip(COLORS, data.T):
            proportions = count / 160.0
            ax.bar(np.arange(4), proportions, width=0.7, color=color, bottom=totals, linewidth=0)
            totals += proportions
        assert np.allclose(totals, 100.0)
        if i:
            ax.tick_params(axis="y", left=False, labelleft=False)
            ax.spines["left"].set_visible(False)
        else:
            ax.set_ylabel("Cases (%)", labelpad=2)
    if times is not None:
        platoon_axes(fig, width, height, times)
    fig.text(
        0.52 if times is None else 2.84 / width,
        0.062 if times is None else 0.152 / height,
        "Time until visibility information arrives (s)",
        ha="center",
        va="center",
    )
    fig.legend(
        [Patch(facecolor=color) for color in COLORS],
        CATEGORIES,
        loc="upper center",
        bbox_to_anchor=(0.515 if times is None else 0.379, 1.0),
        frameon=False,
        ncol=4,
        columnspacing=1.7,
        handlelength=1.25,
        handleheight=0.88,
        handletextpad=0.5,
    )
    require_matplotlib_panel_alignment(fig, number)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path)
    parser.add_argument(
        "--followers", action="store_true", help="Include timing of advice for ten followers."
    )
    parser.add_argument("files", nargs="*", type=Path, default=[ROOT / "assets/traffic.svg"])
    args = parser.parse_args()
    rows = co.read(args.records)
    co.check(rows)
    tabs = {k: series([r for r in rows if r["policy"] == k]) for k in NAMES}
    assert np.array_equal(tabs["alpamayo"], series(read()))
    fig = render(tabs, traffic_times() if args.followers else None)
    for file in args.files:
        meta = (
            {"Date": None, "Creator": "FogSpeed"}
            if file.suffix == ".svg"
            else ({"CreationDate": None, "Creator": "FogSpeed"} if file.suffix == ".pdf" else {})
        )
        if file.suffix in {".png", ".tiff"}:
            fig.savefig(file, dpi=600)
        else:
            fig.savefig(file, metadata=meta)
        if file.suffix == ".svg":
            svg = file.read_bytes().splitlines()
            file.write_bytes(b"".join(row.rstrip() + b"\n" for row in svg))
    plt.close(fig)


if __name__ == "__main__":
    main()
