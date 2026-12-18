"""Where everything lives.

Every script in this repository finds its files through this module and holds no absolute path of its own. Import it first
(each script inserts the repository root into sys.path for that purpose). Importing it also puts every code folder on
sys.path, so scripts import one another by module name.

Folders and the environment variables that move them
    ROOT         the repository root (the folder holding this file)
    DATA_DIR     the data folder, default ROOT/data. Read-only inputs: records/, published/, criteria/
    RECORDS      DATA_DIR/records, or the folder named by RECORDS_DIR. Run records and saved outputs the figures and
                 tables read. rec() looks in OUT_DIR first, so a file you have just regenerated is used in place of the
                 deposited one; empty OUT_DIR to go back to the deposited records.
    PUBLISHED    DATA_DIR/published: values digitised from published figures
    CRITERIA     DATA_DIR/criteria: the classification criteria fixed before the confirmatory runs, with their hashes
    EXPECTED     ROOT/expected: the figures and tables of the paper, for comparison
    OPEN_CACHE   learned weights and long snapshots, default ROOT/cache (a learned connectivity is about 1 GB)
    OUT_DIR      everything the scripts write, default ROOT/out; created when this module is imported
    TURING_DEVICE  not used here; see opensheet.DEV (Apple Metal when present, otherwise the CPU)
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("DATA_DIR") or os.path.join(ROOT, "data")
RECORDS = os.environ.get("RECORDS_DIR") or os.path.join(DATA_DIR, "records")
PUBLISHED = os.path.join(DATA_DIR, "published")
CRITERIA = os.path.join(DATA_DIR, "criteria")
EXPECTED = os.path.join(ROOT, "expected")
OPEN_CACHE = os.environ.get("OPEN_CACHE") or os.path.join(ROOT, "cache")
OUT_DIR = os.environ.get("OUT_DIR") or os.path.join(ROOT, "out")
os.makedirs(OUT_DIR, exist_ok=True)      # several figure scripts write here directly

CODE_DIRS = ["model", "experiments", "experiments/two_scale", "analysis", "analysis/rivals", "analysis/table_s4",
             "analysis/two_scale", "analysis/digitise", "figures", "tools"]
for _d in reversed(CODE_DIRS):
    _p = os.path.join(ROOT, _d)
    if _p not in sys.path:
        sys.path.insert(0, _p)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def rec(*parts):
    """Path to read a record. Your own output (OUT_DIR) is used if it exists, otherwise the deposited record (RECORDS)."""
    mine = os.path.join(OUT_DIR, *parts)
    return mine if os.path.exists(mine) else os.path.join(RECORDS, *parts)


def out(*parts):
    """Path of a file under the output folder (write); the folder is created."""
    p = os.path.join(OUT_DIR, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def published(*parts):
    """Path of a file under the published-data folder (read)."""
    return os.path.join(PUBLISHED, *parts)


def criteria(*parts):
    """Path of a file under the criteria folder (read)."""
    return os.path.join(CRITERIA, *parts)


def cache(*parts):
    """Path of a file under the weights cache; the folder is created."""
    p = os.path.join(OPEN_CACHE, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p
