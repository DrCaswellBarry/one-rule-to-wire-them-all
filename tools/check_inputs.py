"""Check that every input file read by a figure, table or notebook is present (the completeness check of the data in `data/`).

For each target (a figure, table or notebook named in `tools/input_map.json`) the script reports how many of its input files are
present under `data/` (records, published, criteria; `paths.py` lists the environment variables that move them), and which are missing
and by which targets they are needed. The large files (the pushed clouds in `records/fig2push/` and the firing-map records in
`records/pushmapB/`) are in the data deposit, not in the code archive; copy them into `data/records/` keeping their folder names. The
exit status is 0 only if nothing is missing.

Output: one line per target on stdout, then the list of missing files.
Commands (from the repository root):
    python tools/check_inputs.py                 every target
    python tools/check_inputs.py fig2 tables     the targets whose name starts with one of the given texts
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402

LARGE = ("records/fig2push/", "records/pushmapB/")
INPUTS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "input_map.json")))["targets"]


def where(rel):
    top, _, rest = rel.partition("/")
    base = {"records": paths.RECORDS, "published": paths.PUBLISHED, "criteria": paths.CRITERIA}[top]
    return os.path.join(base, rest)


def main(argv):
    names = [t for t in INPUTS if not argv or any(t.lower().startswith(a.lower()) for a in argv)]
    missing_all = {}
    for t in names:
        miss = [r for r in INPUTS[t] if not os.path.exists(where(r))]
        print(f"{'ok     ' if not miss else 'MISSING'}  {t:28s} {len(INPUTS[t]) - len(miss)} of {len(INPUTS[t])} inputs present")
        for r in miss:
            missing_all.setdefault(r, []).append(t)
    if missing_all:
        print(f"\n{len(missing_all)} missing files:")
        for r, ts in sorted(missing_all.items()):
            note = "  (in the data deposit)" if r.startswith(LARGE) else ""
            print(f"  data/{r}{note}   needed by {', '.join(sorted(set(ts)))}")
    return 1 if missing_all else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
