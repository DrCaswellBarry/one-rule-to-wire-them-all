"""Write MANIFEST.md, a table of every file in the repository with what it is, what uses it, its size and its SHA-256.

The descriptions of code come from the first line of each file's module docstring, and what uses it from the imports of the other
files; for data, from the name of the file and from `tools/input_map.json` (the figures, tables and notebooks that read it). Files
written by a run (`out/`, `cache/`) and the Python environment (`env/`) are not listed. `--deposit` names the folder that holds the large data files kept outside the code
archive (same layout as `data/`); its files are listed in a second table. Run it again after any change to the files.

Inputs: the repository, `tools/input_map.json` and `tools/stripped_json.txt` (the records whose private paths were removed).
Output: `MANIFEST.md` in the repository root.
Command (from the repository root):
    python tools/make_manifest.py [--deposit FOLDER]
"""
import argparse, ast, collections, fnmatch, hashlib, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402

ROOT = paths.ROOT
SKIP_DIRS = {"out", "cache", "env", ".venv", "__pycache__", ".git", ".ipynb_checkpoints"}
SKIP_FILES = {"MANIFEST.md", ".DS_Store"}

DATA_NOTES = [   # (pattern on the path relative to data/, description)
    ("records/open_learn_*.json", "learning run: arguments, checkpoints, translation average of the learned connectivity"),
    ("records/open_test_*.json", "tests of a learned connectivity: settling, drag and push on W and W_bar"),
    ("records/open_drive2d_*.json", "two-dimensional drive test of a learned lattice network"),
    ("records/open_place_*.json", "placement test of a learned network"),
    ("records/open_map_gpu_*.json", "pattern map or onset ramp without plasticity"),
    ("records/open_map_recipe_*", "pattern map with the single recipe (adaptation and bias)"),
    ("records/open_phasemap_*", "phase map of a learned network: similarity to the centre cell"),
    ("records/open_ringmaps_*", "phase map of the ring learned from bands"),
    ("records/open_maps_*", "response maps over the phase torus of a learned network"),
    ("records/fig2push/push_*", "pushed states of a connectivity (the cloud that is embedded and analysed)"),
    ("records/fig2push/fig2an_*", "principal components, embedding and Betti numbers of a pushed cloud"),
    ("records/fig2push/umap_sub1500_*", "UMAP embedding of 1,500 pushed states"),
    ("records/pushmapB/*", "firing maps along a simulated path, or against head direction"),
    ("records/fig4_rivals/pools/*", "simulated data sets of the published designs under one account (parametric bootstrap)"),
    ("records/fig4_rivals/*", "fits and tests of the accounts of the published curves"),
    ("records/jitter_results/*", "learning runs on an irregular arrangement of cells, with their topology"),
    ("records/open3d_travel/*", "three-dimensional volume runs without plasticity"),
    ("records/two_scale/*", "two-length-scale test: kernels, final patterns and summaries"),
    ("records/hebb_norm/*", "plain Hebbian control: learning, test and drive records"),
    ("records/push_remeasure/*", "push speeds of learned networks, measured three ways (W and its translation average)"),
    ("records/diagnostics/*", "diagnostics of a learning run (q by region, standing activity, imprint)"),
    ("records/edge_fig_source/*", "saved PDF and log from which Figure S6E to S6I are rebuilt"),
    ("records/topology/*", "persistent homology records of the pushed clouds"),
    ("records/table_s4/*", "inputs of the Table S4 chain"),
    ("records/mini_more/*", "learning records of the 20 further lattices (seeds 41 to 60)"),
    ("records/band15air/*", "learning and test records of band networks 36 to 40"),
    ("records/wm_band15/*", "learning and test records of band networks 26 to 35"),
    ("records/*analysis*.json", "classification of the runs by the fixed criteria"),
    ("records/tableS4_*", "topology of the learned networks (Table S4)"),
    ("records/*_forward.json", "forward model of a published measurement"),
    ("records/gu_module2_fit.json", "fit of the second group of modules in Gu et al."),
    ("records/micromap*", "periodic micro-map and its measurement model"),
    ("records/angular_structure*", "angular structure of the learned and periodic maps"),
    ("records/basin_*", "final patterns and classification of the 240-run ceiling"),
    ("records/open_basin*.json", "the ceiling runs (240 starts)"),
    ("records/ramp_*", "onset ramps of loop gain and their snapshots"),
    ("records/pattern_complexity_*", "local wave counts"),
    ("records/fig3_AB.png", "saved image of Figure 3A and B"),
    ("records/*.png", "saved raster used by a figure"),
    ("published/*.csv", "values read off a published figure"),
    ("published/*_provenance.json", "provenance of the values read off a published figure"),
    ("criteria/*_s20.md", "classification criteria of the first set of 20 seeds, written before any test result was read (kept as written, in the vocabulary of the time)"),
    ("criteria/*_L15.md", "classification criteria of the confirmatory set, written before any run started (kept as written, in the vocabulary of the time)"),
    ("criteria/*.sha256", "SHA-256 hash of the criteria file"),
]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def first_line(path):
    try:
        d = ast.get_docstring(ast.parse(open(path, encoding="utf-8").read())) or ""
    except SyntaxError:
        return ""
    line = next((l.strip() for l in d.splitlines() if l.strip()), "")
    return (line[:117] + "...") if len(line) > 120 else line


def walk(root):
    out = []
    for dp, dn, fn in os.walk(root):
        dn[:] = sorted(d for d in dn if d not in SKIP_DIRS)
        for f in sorted(fn):
            if f in SKIP_FILES:
                continue
            out.append(os.path.relpath(os.path.join(dp, f), root))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deposit", default="")
    a = ap.parse_args()
    files = [f for f in walk(ROOT) if not f.startswith("data/")]
    imported_by = collections.defaultdict(set)
    py = [f for f in files if f.endswith(".py")]
    mods = {os.path.splitext(os.path.basename(f))[0]: f for f in py}
    for f in py:
        try:
            t = ast.parse(open(os.path.join(ROOT, f), encoding="utf-8").read())
        except SyntaxError:
            continue
        for n in ast.walk(t):
            names = [x.name.split(".")[0] for x in n.names] if isinstance(n, ast.Import) else ([n.module.split(".")[0]] if isinstance(n, ast.ImportFrom) and n.module and n.level == 0 else [])
            for m in names:
                if m in mods and mods[m] != f:
                    imported_by[mods[m]].add(os.path.basename(f))
    imap = json.load(open(os.path.join(ROOT, "tools", "input_map.json")))["targets"]
    read_by = collections.defaultdict(list)
    for t, rels in imap.items():
        for r in rels:
            read_by[r].append(t)
    stripped = set()
    sp = os.path.join(ROOT, "tools", "stripped_json.txt")
    if os.path.exists(sp):
        stripped = set(l.strip() for l in open(sp) if l.strip())
    lines = ["# Manifest", "",
             "Every file of the repository, with what it is, what uses it, its size in bytes and its SHA-256. Written by `python tools/make_manifest.py`; ",
             "the descriptions of code come from the first line of each file's docstring. Run `python tools/make_manifest.py` again after any change.", ""]
    lines += ["## Code, documents and tools", "", "| file | what it is | used by | bytes | SHA-256 |", "|---|---|---|---|---|"]
    for f in files:
        p = os.path.join(ROOT, f)
        if f.endswith(".py"):
            what = first_line(p).replace("|", "/")
            ub = ", ".join(sorted(imported_by[f])) or "run as a command"
            if f.startswith("notebooks/") and f not in ("notebooks/nbcommon.py", "notebooks/run_all.py"):
                what = what or "notebook"
                ub = "run as a command or opened as a notebook"
        else:
            what = {"README.md": "what this folder is, how to check it, the panel to script to input table, the glossary",
                    "RECIPES.md": "the command of each record and figure, with its arguments", "KNOWN_ISSUES.md": "known defects, output file names, what cannot be rerun",
                    "requirements.txt": "main environment", "requirements-umap.txt": "second environment (UMAP embeddings)",
                    "tools/input_map.json": "inputs read by each figure, table and notebook", "tools/stripped_json.txt": "records whose private paths were removed",
                    }.get(f, "")
            if f.startswith("expected/"):
                what = "the paper's figure or table, for comparison"
            ub = {"expected/": "notebooks"}.get(next((k for k in ("expected/",) if f.startswith(k)), ""), "")
        lines.append(f"| `{f}` | {what} | {ub} | {os.path.getsize(p)} | `{sha(p)}` |")
    for title, root, prefix in (("Data in this folder (`data/`)", ROOT, "data/"),):
        lines += ["", f"## {title}", "", "| file | what it is | read by | bytes | SHA-256 |", "|---|---|---|---|---|"]
        for f in [x for x in walk(ROOT) if x.startswith("data/")]:
            rel = f[len("data/"):]
            what = next((d for pat, d in DATA_NOTES if fnmatch.fnmatch(rel, pat)), "")
            rb = ", ".join(sorted(read_by.get(rel, []))) or "listed in RECIPES.md"
            p = os.path.join(ROOT, f)
            lines.append(f"| `{f}` | {what}{' (private paths removed)' if rel in stripped else ''} | {rb} | {os.path.getsize(p)} | `{sha(p)}` |")
    if a.deposit:
        lines += ["", "## Data kept outside the code archive (the data deposit)", "",
                  "These files go in `data/` with the folder names shown. They are not in this folder because together they bring it above 200 MB.", "",
                  "| file | what it is | read by | bytes | SHA-256 |", "|---|---|---|---|---|"]
        dep = os.path.join(a.deposit, "data")
        for dp, dn, fn in sorted(os.walk(dep)):
            dn.sort()
            for f in sorted(fn):
                p = os.path.join(dp, f); rel = os.path.relpath(p, dep)
                what = next((d for pat, d in DATA_NOTES if fnmatch.fnmatch(rel, pat)), "")
                rb = ", ".join(sorted(read_by.get(rel, []))) or "listed in RECIPES.md"
                lines.append(f"| `data/{rel}` | {what} | {rb} | {os.path.getsize(p)} | `{sha(p)}` |")
    lines += ["", "## Records whose private paths were removed", "",
              "The text of these records had paths of the machines they were written on (the `cache` field of a learning record, the folders of",
              "a provenance file) or the name of a private folder or machine replaced by the file name or a neutral description; no number was changed.", ""]
    lines += [f"- `data/{r}`" for r in sorted(stripped)]
    open(os.path.join(ROOT, "MANIFEST.md"), "w").write("\n".join(lines) + "\n")
    print("wrote MANIFEST.md:", len(files), "code and document files,", len(walk(ROOT)) - len(files), "data files")


if __name__ == "__main__":
    main()
