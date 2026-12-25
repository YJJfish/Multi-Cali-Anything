"""Collect the errors written by the authors' program (history.csv) and compare them with the paper.

FocalLengthAbsError etc. are the metrics of Eq. 14-21 in arXiv 2503.00737. The first value of
each history is the error of the input model, the last one the error after the refinement.

Exit code: 0 if the working part (c) is met; with STRICT=1 all the criteria must be met.
"""
import csv
import os
import sys
from pathlib import Path

KEYS = ("FocalLengthAbsError", "FocalLengthRelError", "PrincipalPointAbsError", "PrincipalPointRelError")
# Table I and II (focal px, focal per mille, principal point px, principal point per mille)
PAPER = {
    "pixelsfm": {
        "input": (490.563, 65.008, 207.518, 130.619),
        "single, no dense features": (6.616, 0.873, 2.241, None),
        "single": (6.598, 0.870, 2.227, 1.483),
        "multi, no dense features": (None, None, None, None),
        "multi": (5.405, 0.712, 1.994, 1.335),
    },
    "colmap": {"input": (240.107, 31.610, 66.786, 42.415)},
}


def history(folder):
    with open(folder / "history.csv", newline="") as f:
        rows = {r[0]: [float(v) for v in r[1:]] for r in csv.reader(f) if r[0] != "Name"}
    scale = (1, 1000, 1, 1000)
    return [tuple(rows[k][i] * s for k, s in zip(KEYS, scale)) for i in (0, -1)]


def text(values):
    return " ".join("%9s" % ("-" if v is None else "%.3f" % v) for v in values)


def main():
    work = Path(sys.argv[1])
    paper = PAPER.get(work.name, {})
    result = work / "result"
    groups = {}
    for d in sorted(result.iterdir()):
        if not (d / "history.csv").is_file():
            continue
        first, last = history(d)
        print("%-22s before %s | after %s" % (d.name, text(first), text(last)))
        if d.name.startswith("single_"):
            groups.setdefault("input", []).append(first)
            groups.setdefault("single", []).append(last)
        elif d.name.startswith("nodense_"):
            groups.setdefault("single, no dense features", []).append(last)
        elif d.name == "multi":
            groups["multi"] = [last]
        elif d.name == "multi_nodense":
            groups["multi, no dense features"] = [last]
    print("\n%-28s %-5s %9s %9s %9s %9s" % ("", "", "focal px", "focal o/oo", "pp px", "pp o/oo"))
    mean = {}
    for name in ("input", "single, no dense features", "single", "multi, no dense features", "multi"):
        if name not in groups:
            continue
        v = groups[name]
        mean[name] = [sum(c) / len(v) for c in zip(*v)]
        print("%-28s ours  %s   (n=%d, focal max %.3f min %.3f)" % (
            name, text(mean[name]), len(v), max(c[0] for c in v), min(c[0] for c in v)))
        if name in paper:
            print("%-28s paper %s" % ("", text(paper[name])))
    if work.name != "pixelsfm":
        return 0  # no criterion was set for the COLMAP input
    if not {"multi", "single", "input"} <= set(mean):
        print("[demo] the stages multi and single are needed for the criteria")
        return 1
    m, s, i = mean["multi"], mean["single"], mean["input"]
    checks = {
        "(a) multi: focal <= 8.11 px, pp <= 2.99 px": m[0] <= 8.11 and m[2] <= 2.99,
        "(b) single: focal <= 9.90 px, pp <= 3.34 px": s[0] <= 9.90 and s[2] <= 3.34,
        "(c) multi focal at least 10 times below the input": 10 * m[0] <= i[0],
    }
    for name, ok in checks.items():
        print("[demo] %-52s %s" % (name, "ok" if ok else "NOT met"))
    print("[demo] RESULT: %s (multi-frame focal %.3f px, pp %.3f px; paper 5.405, 1.994)" % (
        "PASS" if all(checks.values()) else "FAIL", m[0], m[2]))
    strict = os.environ.get("STRICT", "0") == "1"
    done = all(checks.values()) if strict else checks["(c) multi focal at least 10 times below the input"]
    print("[demo] exit code: %s, %s" % (0 if done else 1, "all criteria" if strict else "only (c), the working part"))
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
