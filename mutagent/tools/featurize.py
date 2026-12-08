"""Feature jobs for prepared datasets (jobs/featurize.py through run_featurize.slurm), in stages.

A family's stages run in order; the stages of different families with the same number run together:
  stage 0  folders compute (array; shared prerequisite of lapfix and esm), strctx run, saafec run
  stage 1  lapfix compute, esm compute, topo compute (arrays over the mapped rows)
  stage 2  lapfix assemble, esm assemble, ph / pl / ca / fprc / eic assemble
Every family ends in <out_dir>/X_<dataset>_<family>.npy, one row per annotated row.
"""
from __future__ import annotations

FAMILIES = {
    "lapfix": {"needs": ["folders"], "stages": {1: "compute", 2: "assemble"}},
    "esm": {"needs": ["folders"], "stages": {1: "compute", 2: "assemble"}},
    "strctx": {"needs": [], "stages": {0: "run"}},
    "saafec": {"needs": [], "stages": {0: "run"}},
    "folders": {"needs": [], "stages": {0: "compute"}},
    "auxphys": {"needs": ["folders"], "stages": {1: "compute", 2: "assemble"}},
    "auxphys2": {"needs": ["folders"], "stages": {1: "compute", 2: "assemble"}},   # corrected pairwise terms; auxphys keeps the original ones
    "topo": {"needs": ["folders"], "stages": {1: "compute"}},   # all five invariants in one pass
    "pssmwt": {"needs": [], "stages": {0: "compute", 1: "assemble"}},   # one wild-type PSI-BLAST per protein (UniRef50)
    "pssmsp": {"needs": [], "stages": {0: "compute", 1: "assemble"}},   # the same against Swiss-Prot
    **{f: {"needs": ["topo"], "stages": {2: "assemble"}} for f in ("ph", "pl", "ca", "fprc", "eic")},
}
HELPERS = {"folders", "topo"}   # prerequisite steps, not families of their own
ROWS_PER_TASK = 25
# Families whose task loads a large model (about half a minute) run bigger tasks, so the load is paid less often.
ROWS_PER_TASK_LARGE_MODEL = 100
LARGE_MODEL = {"esm"}


def feature_stages(datasets: dict[str, dict], families: list[str], remote_root: str, prefix: str = "output",
                   train: str | None = None) -> list[list[dict]]:
    """Job groups per stage for every dataset: {"dataset", "family", "stage", "array", "env"}. All paths of a run sit
    under <remote_root>/<prefix>/ (prepared/, raw/, topo_work/, features/), so a run never reuses another run's files."""
    unknown = [f for f in families if f not in FAMILIES or f in HELPERS]
    if unknown:
        raise ValueError(f"no feature recipe for {unknown}")
    needed, todo = set(), list(families)
    while todo:   # families and every prerequisite they need, recursively
        f = todo.pop()
        if f not in needed:
            needed.add(f)
            todo += FAMILIES[f]["needs"]
    stages: list[list[dict]] = [[], [], []]
    for name, ds in datasets.items():
        root = f"{remote_root}/{prefix}"
        env = {"DATASET": name, "PREPARED": f"{root}/prepared/{name}", "OUT_DIR": f"{root}/features/{name}",
               "WORK_DIR": f"{root}/topo_work/{name}", "RAW_DIR": ds.get("remote_raw_dir", f"{root}/raw/{name}")}
        for family in sorted(needed):
            per_task = ROWS_PER_TASK_LARGE_MODEL if family in LARGE_MODEL else ROWS_PER_TASK
            n_tasks = max(1, -(-ds["mapped_rows"] // per_task))
            for number, stage in FAMILIES[family]["stages"].items():
                array = f"0-{n_tasks - 1}" if stage == "compute" else "0"
                stages[number].append({"dataset": name, "family": family, "stage": stage, "array": array,
                                       "env": {**env, "FAMILY": family, "STAGE": stage}})
    root = f"{remote_root}/{prefix}"   # identity clusters of all datasets and the training set's exclusion lists
    stages[0].append({"dataset": ",".join(datasets), "family": "clusters", "stage": "run", "array": "0",
                      "env": {"FAMILY": "clusters", "STAGE": "run", "PREPARED_ROOT": f"{root}/prepared",
                              "DATASETS": ",".join(datasets), "TRAIN": train or "", "OUT_ROOT": f"{root}/features"}})
    return [s for s in stages if s]


def run_data(datasets: dict[str, dict], families: list[str], remote_root: str, prefix: str = "output",
             clusters: str | None = None) -> dict | None:
    """Paths of the run's training set and test sets on the cluster, as the selection and validation jobs read them.
    clusters: a group table the protocol names itself, which stands in for the identity clusters -- a deep mutational
    scan is one protein, so its grouped split holds out positions and the table keys its groups by row. It is kept as
    "group_table" too: the random split then resamples its groups for every confidence interval, because resampling
    the one protein chain would give intervals of zero width."""
    root = f"{remote_root}/{prefix}"
    train = next((n for n, d in datasets.items() if d.get("role") == "train" and d.get("featurize")), None)
    if train is None:
        return None
    paths = lambda n: {"prepared": f"{root}/prepared/{n}", "feature_dir": f"{root}/features/{n}", "dataset": n}
    official = {"official_split": f"{root}/prepared/{train}/official_split.json"} if datasets[train].get("official_split") else {}
    if datasets[train].get("selection_rows"):   # training rows without any test row (official split, subset test sets)
        official["selection_rows"] = f"{root}/prepared/{train}/selection_rows.json"
    tests = {n.lower(): {**paths(n), "families": families, "exclude": f"{root}/features/{train}/exclude_for_{n}.txt"}
             for n, d in datasets.items() if d.get("role") == "test" and d.get("featurize")}
    tests.update({n.lower(): {**paths(train), "families": families, "split": f"{root}/prepared/{train}/subset_{n}.json", "subset": True}
                  for n, d in datasets.items() if d.get("subset_of") == train})
    return {**paths(train), **official, "clusters": clusters or f"{root}/features/{train}/{train}_clusters_id40.tsv", "families": families,
            "tests": tests, **({"group_table": clusters} if clusters else {})}


def feature_files(datasets: dict[str, dict], families: list[str], prefix: str = "output") -> dict[tuple[str, str], str]:
    """(dataset, family) -> relative path of the assembled matrix on the cluster."""
    return {(name, f): f"{prefix}/features/{name}/X_{name}_{f}.npy" for name in datasets for f in families}
