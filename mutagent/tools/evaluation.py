"""Turn a protocol into job lines for the evaluation jobs, and turn prediction files into metrics.

Prediction files of gbt_eval.py end with two columns: ensemble prediction
and experimental value. Metrics use a protein-chain bootstrap; only aggregates are returned.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

CATEGORY_NAMES = set(json.loads((Path(__file__).resolve().parents[1] / "knowledge" / "costs.json").read_text())["categories"])
NO_DATA = "no agent-prepared training set: the run configuration's training dataset needs featurize: true"


def read_rows(path: str | Path) -> list[list[str]]:
    return [line.strip().split(",") for line in Path(path).read_text().splitlines() if line.strip()]


def _metric(protocol: dict) -> dict:
    """The protocol's metric as a mapping. A regression task may give it as a bare name ("spearman"), while a
    classification task gives the name together with its labels and decision rule."""
    metric = protocol.get("metric")
    return {"name": metric} if isinstance(metric, str) else (metric or {})


def task_args(protocol: dict, split: str | None = None, weighted: bool = True) -> str:
    """Command-line options of select_features.py / gbt_eval.py (empty when the metric is the default Pearson):
    the metric, the classes and decision rule of a classification protocol, and the scoring weight cap of this
    split (new-protein CV only, never external tests)."""
    metric = _metric(protocol)
    if metric.get("name", "pearson") == "pearson":
        return ""
    out = f" --metric {metric['name']}"
    if metric.get("classes"):   # classification brings its labels, and a decision rule other than the default
        out += f" --classes={','.join(f'{float(c):g}' for c in metric['classes'])}"
        if metric.get("decision", "argmax") != "argmax":
            out += f" --decision {metric['decision']}"
    cap = (protocol.get("score_weight_cap") or {}).get(split) if weighted and split else None
    return out + (f" --score-weight-cap {cap:g}" if cap else "")


def task_env(protocol: dict) -> dict:
    """Environment of run_model.slurm for a classification protocol: the class labels and the decision rule. Empty
    for regression, whose metric reaches the model through task_args alone."""
    metric = _metric(protocol)
    if not metric.get("classes"):
        return {}
    env = {"CLASSES": ",".join(f"{float(c):g}" for c in metric["classes"])}
    if metric.get("decision", "argmax") != "argmax":
        env["DECISION"] = metric["decision"]
    return env


def compare_hypotheses(hypotheses: dict | None, selection: dict, threshold: float = 0.5) -> list[dict]:
    """The predictions sealed with the protocol against what the selection did. A prediction about a category is checked
    against the category-level selection, one about a family against the family level, each in the predicted scenario
    (split) with the pre-registered stop rule; the unit counts as selected when chosen in >= `threshold` of outer folds."""
    out = []
    for p in (hypotheses or {}).get("predictions", []):
        level = "category" if p["unit"] in CATEGORY_NAMES else "family"
        entry = next((s for s in selection.values() if s.get("level") == level and s.get("split") == p["scenario"]
                      and s.get("stop_rule", "ci") == "ci"), None)
        frequency = None if entry is None else float(entry.get("selection_frequency", {}).get(p["unit"], 0.0))
        observed = None if frequency is None else ("selected" if frequency >= threshold else "not_selected")
        agrees = None if observed is None or p["expected"] == "uncertain" else p["expected"] == observed
        out.append({"unit": p["unit"], "scenario": p["scenario"], "expected": p["expected"], "frequency": frequency,
                    "agrees": agrees, "reason": p.get("reason", "")})
    return out


def selection_jobs(protocol: dict, data: dict, decisions: dict | None = None) -> list[dict]:
    """One run_select.slurm array per selection level (category level, family level, ...) on `data`, the
    agent-prepared training set (prepared / feature_dir / dataset / clusters paths on the cluster)."""
    sel = protocol.get("selection")
    if not sel:
        return []
    if not data:
        raise ValueError(NO_DATA)
    jobs = []
    for level in sel["levels"]:
        # protein: PDB chains kept together; cluster: 40% identity clusters kept together (new protein families);
        # random: seen proteins
        for split in sel.get("splits", ["protein"]):
            for rule in sel.get("stop_rules", ["ci"]):   # "ci" is pre-registered; "estimate" is an exploratory variant
                suffix = {"protein": "", "cluster": "_id40", "random": "_random"}[split] + ("" if rule == "ci" else "_lenient")
                tag = f"_{level['level']}_{sel['criterion']}{suffix}_{sel['run_name']}"
                env = {"FAMILIES": ",".join(level["candidates"]), "LEVEL": level["level"], "EVALUATOR": sel["evaluator"],
                       "LEARNER": sel["learner"], "CRITERION": sel["criterion"], "STOP_RULE": rule, "SPLIT": split,
                       "TAG": tag, "COSTS": cost_table(sel)}
                env.update(PREPARED=data["prepared"], FEATURE_DIR=data["feature_dir"], DATASET=data["dataset"])
                if _train_rows(data):   # select on the training rows; test rows cut from the table stay unseen
                    env["TRAIN_ROWS"] = _train_rows(data)
                if split == "cluster":
                    env["CLUSTERS"] = data["clusters"]
                if split == "random" and data.get("group_table"):   # one protein: its gain intervals resample these groups
                    env["BOOT_GROUPS"] = data["group_table"]
                metric = _metric(protocol)
                if metric.get("name", "pearson") != "pearson":   # run_select.slurm passes these on
                    env["METRIC"] = metric["name"]
                if metric.get("classes"):                        # classification: labels, decision rule, weight cap
                    env["CLASSES"] = ",".join(f"{float(c):g}" for c in metric["classes"])
                    if metric.get("decision", "argmax") != "argmax":
                        env["DECISION"] = metric["decision"]
                    cap = (protocol.get("score_weight_cap") or {}).get(split)
                    if cap:
                        env["WEIGHT_CAP"] = f"{cap:g}"
                from .technique_check import settings
                decided = settings(protocol, decisions, split)   # techniques adopted by the technique check
                if decided["decision"] != "argmax":
                    env["DECISION"] = decided["decision"]
                if decided["antisymmetric"]:
                    env["ANTISYMMETRIC"] = "1"
                key = level["level"]
                if split == "random":
                    key += " | seen proteins (random split)"
                elif split == "cluster":
                    key += " | new protein families (40% identity clusters)"
                if rule != "ci":
                    key += " | lenient stop rule, exploratory"
                jobs.append({"kind": "selection", "level": level["level"], "split": split, "key": key,
                             "stop_rule": rule, "tag": tag, "env": env,
                             "array": f"0-{sel['repeats'] * sel['outer_k'] - 1}"})
    return jobs


def cost_table(sel: dict) -> str:
    """The cost table the search divides by: the protocol's selection.costs, else (ratio criterion) the measured table
    selection.recost, else the knowledge base's table.

    The gain criterion never looks at a cost while searching -- its path is re-costed afterwards (--recost). The ratio
    criterion divides every step's gain by that step's cost, so a wrong number changes the order the families are
    picked in, and no later re-costing can undo it; it therefore searches with measured costs.
    """
    if sel.get("costs"):
        return sel["costs"]      # the category level reads its members from this file
    measured = sel.get("recost")
    if sel.get("criterion") == "ratio" and measured and Path(measured).exists():
        return measured
    return "mutagent/knowledge/costs.json"


def selection_summary_command(job: dict, protocol: dict) -> str:
    sel = protocol["selection"]
    cmd = (f"python select_features.py summarize --families {job['env']['FAMILIES']} "
           f"--level {job['level']} --costs {cost_table(sel)} --criterion {sel['criterion']} "
           f"--stop-rule {job.get('stop_rule', 'ci')} "
           f"--repeats {sel['repeats']} --outer-k {sel['outer_k']} --out-dir output/selection --tag {job['tag']}"
           + task_args(protocol, weighted=False))   # scoring weights travel with the fold files
    if job["env"].get("PREPARED"):   # labels come with the fold files
        cmd += f" --prepared {job['env']['PREPARED']} --feature-dir {job['env']['FEATURE_DIR']} --dataset {job['env']['DATASET']}"
    if sel.get("recost") and sel["criterion"] == "gain":   # use measured costs once they exist on the cluster
        cmd += f" $([ -f {sel['recost']} ] && echo --recost {sel['recost']})"
    return f"module load PyTorch/2.1.2-foss-2023a scikit-learn/1.3.1-gfbf-2023a >/dev/null 2>&1; {cmd}"


def collect_selection(results_dir: str | Path, jobs: list[dict]) -> dict:
    """Aggregate selection summaries per level (outer-fold scores, budget curve, selection frequency)."""
    out = {}
    for job in jobs:
        path = Path(results_dir) / f"select{job['tag']}_summary.json"
        if path.exists():
            s = json.loads(path.read_text())
            final = s.get("final_score_mean", s.get("final_pearson_mean"))
            metric = s.get("metric", "pearson")
            out[job.get("key", job["level"])] = {
                **{k: s[k] for k in ("repeats", "selection_frequency", "budget_curve_mean")},
                "metric": metric, "final_score_mean": final, **({"final_pearson_mean": final} if metric == "pearson" else {}),
                "selected_sets": s.get("selected_sets", []), "level": job["level"], "split": job.get("split", "protein"),
                "stop_rule": job.get("stop_rule", "ci"), "exploratory": job.get("stop_rule", "ci") != "ci"}
    return out


# ------------------------------------------------------------------ validation of recommended combinations

def categories_of(protocol: dict) -> dict[str, list[str]]:
    """Families of every category, from the cost table the selection used (selection.recost)."""
    path = (protocol.get("selection") or {}).get("recost")
    if not path or not Path(path).exists():
        return {}
    return json.loads(Path(path).read_text()).get("categories", {})


def validation_plan(protocol: dict, selection: dict, data: dict | None = None) -> dict:
    """Recommended combination per scenario (fixed rule, tools/recommend.py) and the fixed-combination
    evaluations that check it: grouped 5-fold CV in its own scenario and every external test set whose
    features exist for all of its families, each next to the baselines.

    The same selection runs at two levels: families one by one, and whole categories (a category is kept or
    dropped with all of its families). Both recommendations go into the cross-validation phase on the training
    rows, and finalize_recommendations keeps the better one (pre-registered rule, decided before any test set is
    opened). The levels can disagree: a category can carry a pair of families that complement each other but that
    the family-by-family search never reaches, because neither is the strongest on its own."""
    from .recommend import recommend
    val = protocol.get("validation")
    if not val:
        return {}
    source = val.get("from", {"level": "family", "stop_rule": "ci"})
    levels = val.get("from_levels") or [source["level"], "category" if source["level"] != "category" else "family"]
    members = categories_of(protocol)
    found: dict[str, dict[str, dict]] = {}
    for key, s in selection.items():
        if s.get("stop_rule") != source["stop_rule"] or not s.get("selected_sets") or s.get("level") not in levels:
            continue
        groups = val.get("interchangeable", {}) if s["level"] == "family" else {}
        rec = recommend(s["selected_sets"], groups, val.get("threshold", 0.5))
        families = ([f for unit in rec["families"] for f in members.get(unit, [unit])] if s["level"] == "category"
                    else rec["families"])
        found.setdefault(s["split"], {})[s["level"]] = {"key": key, **rec, "families": families, "level": s["level"]}
    scenarios, alternatives = {}, {}
    for split, by_level in found.items():
        primary = by_level.get(source["level"]) or next(iter(by_level.values()))
        scenarios[split] = primary
        other = next((r for lv, r in sorted(by_level.items()) if lv != primary["level"]), None)
        if other and other["families"] and set(other["families"]) != set(primary["families"]):
            alternatives[split] = other
    return {"scenarios": scenarios, "alternatives": alternatives,
            "evaluations": cv_evaluations(protocol, scenarios, data, alternatives) + test_evaluations(protocol, scenarios, data)}


BORDERLINE = (0.4, 0.6)   # selection frequencies whose unit is settled by a with / without comparison on the training rows


def cv_evaluations(protocol: dict, scenarios: dict, data: dict | None = None, alternatives: dict | None = None) -> list[dict]:
    """Grouped 5-fold CV on the training rows: the recommendation, the other selection level's recommendation, the
    baselines, and for every unit selected in 40-60% of the outer folds the recommendation with that unit added
    (or removed).

    Each level settles its own borderline units: a unit of the family level is tested against the family-level
    recommendation and a category of the category level against the category-level recommendation (all its families
    added or removed together), and finalize_recommendations applies only the variants of the level it keeps. Every
    variant names its level and its base set. A set planned twice (a variant that equals a baseline, say) is
    evaluated once: the later plan only adds its variant to the first evaluation's "variants"."""
    val = protocol["validation"]
    name = "+".join   # a feature set is named by its families joined with '+'
    members = categories_of(protocol)
    evals = []
    for split, rec in scenarios.items():
        combos = [(rec["families"], "recommended", None)] if rec["families"] else []   # no fold selected anything
        other = (alternatives or {}).get(split)
        if other:
            combos.append((other["families"], "alternative_level", None))
        combos += [(b, "baseline", None) for b in val.get("baselines", []) if set(b) != set(rec["families"])]
        if data:
            for base in (rec, other):
                if not base or not base["families"]:
                    continue
                level = base.get("level", "family")
                for u in base.get("units", []):
                    if not BORDERLINE[0] <= u["frequency"] < BORDERLINE[1]:
                        continue
                    unit_families = (list(members.get(u["unit"], [u["representative"]])) if level == "category"
                                     else [u["representative"]])
                    fams = ([f for f in base["families"] if f not in unit_families] if u["recommended"]
                            else base["families"] + [f for f in unit_families if f not in base["families"]])
                    if fams and set(fams) != set(base["families"]):
                        combos.append((fams, "variant", {"unit": u["unit"], "family": u["representative"],
                                                          "families": unit_families, "level": level,
                                                          "base": name(base["families"]),
                                                          "change": "remove" if u["recommended"] else "add"}))
        planned: dict[str, dict] = {}
        for fams, role, variant in combos:
            fs = name(fams)
            if fs in planned:   # one evaluation per set; the variant reads the same predictions
                if variant:
                    planned[fs].setdefault("variants", []).append(variant)
                continue
            e = {"feature_set": fs, "families": fams, "split": split, "kind": "cv5", "role": role, "phase": "cv"}
            if role == "alternative_level":
                e["level"] = other["level"]
            if variant:
                e = {**e, "variant": variant, "variants": [variant]}
            planned[fs] = e
            evals.append(e)
    return evals


def test_evaluations(protocol: dict, scenarios: dict, data: dict | None = None) -> list[dict]:
    """The test sets, opened once for the final recommendation and the fixed baselines: every external / subset test set
    checks the recommendation of its own scenario, the official split the seen-protein one."""
    val = protocol["validation"]
    external = {t: d["families"] for t, d in data["tests"].items()} if data else {}
    scenario_of = _test_scenarios(protocol, data)
    evals = []
    for split, rec in scenarios.items():
        combos = [(rec["families"], "recommended")] if rec["families"] else []
        combos += [(b, "baseline") for b in val.get("baselines", []) if set(b) != set(rec["families"])]
        for fams, role in combos:
            fs = "+".join(fams)
            for test, available in external.items():
                # each test set checks the recommendation of its own scenario (technique card primary_scenario)
                if scenario_of(test) == split and set(fams) <= set(available):
                    evals.append({"feature_set": fs, "families": fams, "split": split, "kind": "external",
                                  "test": test, "role": role, "phase": "test"})
            if data and data.get("official_split") and split == scenario_of("official"):
                # the dataset's published train / test split: mostly proteins seen in training, so it checks the
                # seen-protein recommendation
                evals.append({"feature_set": "+".join(fams), "families": fams, "split": split, "kind": "external",
                              "test": "official", "role": role, "phase": "test"})
        if data and data.get("official_split") and split == scenario_of("official") and val.get("official_singles"):
            done = {tuple(e["families"]) for e in evals if e.get("test") == "official"}
            for fam in data["families"]:
                if (fam,) not in done:   # every family alone, as the per-descriptor tables of published work
                    evals.append({"feature_set": fam, "families": [fam], "split": split, "kind": "external",
                                  "test": "official", "role": "single", "phase": "test"})
    return evals


def level_settings(protocol: dict):
    """How the two selection levels are compared, and what a set costs. A ratio run buys score per second, so by
    default it settles the level the same way: the dearer recommendation has to prove its advantage. A gain run
    buys score, so the higher score wins. protocol["validation"]["level_rule"] overrides either."""
    sel = protocol.get("selection") or {}
    rule = (protocol.get("validation") or {}).get("level_rule") or ("value" if sel.get("criterion") == "ratio" else "score")
    if rule != "value":
        return rule, None
    from .selection import CostModel
    table = cost_table(sel)
    if not Path(table).exists():
        return "score", None
    costs = CostModel.from_json(table)
    return rule, lambda families: costs.total(list(families))


def choose_level(rec: dict, other: dict, summary: dict, rule: str = "score",
                 cost_of=None) -> tuple[dict, dict]:
    """Which of the two selection levels to follow, and the record of that decision.

    "score" (the pre-registered rule for the gain criterion): the higher cross-validated score on the training
    rows wins, a tie keeping the primary level. The run is buying score, so it takes the better score.

    "value" (for the ratio criterion): the run is buying score per second, so the more expensive recommendation
    has to prove it is worth the difference -- the paired 95% CI of its advantage must lie above 0. A difference
    the bootstrap cannot tell from zero is not worth paying for: under "score" a recommendation that wins by 0.001
    Pearson while costing twenty times more per mutation would be kept. The rule never prefers the dearer set on a
    tie, and when the dearer one is also the worse one both rules agree.
    """
    mine = summary.get(_name_of(rec["families"], summary), {}).get("score")
    entry = summary.get(_name_of(other["families"], summary), {})
    theirs = entry.get("score")
    record = {"unit": f"level:{other['level']}", "family": "-", "rule": rule, "ci": None,
              "levels": {rec["level"]: mine, other["level"]: theirs},
              "gain_with_unit": theirs - mine if mine is not None and theirs is not None else None}
    if mine is None or theirs is None:
        record["in_recommendation"] = False
        return rec, record
    if rule != "value" or cost_of is None:
        chosen = other if theirs > mine else rec
    else:
        costs = {"mine": cost_of(rec["families"]), "theirs": cost_of(other["families"])}
        record["costs"] = {rec["level"]: costs["mine"], other["level"]: costs["theirs"]}
        dearer, cheaper = (other, rec) if costs["theirs"] > costs["mine"] else (rec, other)
        ci = (entry.get("vs_recommended") or {}).get("ci") if dearer is other else None
        if dearer is rec:   # the primary level is the expensive one; its advantage is the negated difference
            d = (entry.get("vs_recommended") or {}).get("ci")
            ci = [-d[1], -d[0]] if d else None
        record["ci"] = ci
        chosen = dearer if ci is not None and ci[0] > 0 else cheaper
    record["in_recommendation"] = chosen is other
    return chosen, record


def finalize_recommendations(scenarios: dict, cv_summary: dict, alternatives: dict | None = None,
                             level_rule: str = "score", cost_of=None) -> tuple[dict, list[dict]]:
    """Settle the recommendation on the training rows, before any test set is opened.

    First the level (choose_level): the family-by-family and the category recommendation are both cross-validated
    on the training rows and one of them is kept. Then the borderline units of the chosen recommendation: a unit
    is kept when the recommendation with it beats the one without it (paired CV difference, 95% CI lower bound
    > 0)."""
    final, decided = {}, []
    for split, rec in scenarios.items():
        summary = cv_summary.get(f"cv5 {split}", {})
        other = (alternatives or {}).get(split)
        if other:
            rec, record = choose_level(rec, other, summary, level_rule, cost_of)
            decided.append({"split": split, **record})
        families = list(rec["families"])
        for fs, v in summary.items():
            for var, d in _borderline_tests(v, rec.get("level", "family")):
                with_unit = d["ci"] if var["change"] == "add" else [-d["ci"][1], -d["ci"][0]]
                keep = with_unit[0] > 0
                diff = d["difference"] if var["change"] == "add" else -d["difference"]
                unit_families = var.get("families") or [var["family"]]
                if keep:
                    families += [f for f in unit_families if f not in families]
                else:
                    families = [f for f in families if f not in unit_families]
                decided.append({"split": split, "unit": var["unit"], "family": var["family"], "in_recommendation": keep,
                                "gain_with_unit": diff, "ci": with_unit,
                                **({"level": var["level"], "families": unit_families} if "level" in var else {})})
        final[split] = {**rec, "families": families, "selected_families": rec["families"]}
    return final, decided


def _borderline_tests(entry: dict, level: str) -> list[tuple[dict, dict]]:
    """The borderline variants an evaluation stands for, each with its paired difference to its base. Variants planned
    per level (they name a level and a base) count only for the level that was kept, against their own base; variants
    without a level are read against the primary recommendation."""
    variants = entry.get("variants") or ([entry["variant"]] if entry.get("role") == "variant" and entry.get("variant") else [])
    out = []
    for var in variants:
        if "level" in var:
            d = (entry.get("vs_base") or {}).get(var.get("base"))
            if var["level"] == level and d is not None:
                out.append((var, d))
        elif entry.get("role") == "variant" and "vs_recommended" in entry:
            out.append((var, entry["vs_recommended"]))
    return out


def _name_of(families: list[str], summary: dict) -> str:
    """The key a feature set has in the cross-validation summary (the names the task lines used)."""
    wanted = set(families)
    for key, value in summary.items():
        if set(value.get("families", [])) == wanted:
            return key
    return "+".join(families)


def _train_rows(data: dict | None) -> str | None:
    """File of the training rows selection and CV may use: no official-test and no subset-test row."""
    if not data:
        return None
    return data.get("selection_rows") or data.get("official_split")


def _test_scenarios(protocol: dict, data: dict | None):
    """Scenario of every test set: from the run facts (protocol knowledge), else new proteins for a separate dataset and
    seen proteins for one cut from the training table."""
    known = {k.lower(): v for k, v in (protocol.get("knowledge") or {}).get("scenarios", {}).items()}

    def scenario(test: str) -> str:
        if test.lower() in known:
            return known[test.lower()]
        subset = bool(data and data["tests"].get(test, {}).get("subset"))
        return "random" if subset or test == "official" else "cluster"
    return scenario


def _prepared_args(data: dict) -> str:
    if not data:
        raise ValueError(NO_DATA)
    return f"--prepared {data['prepared']} --feature-dir {data['feature_dir']} --dataset {data['dataset']}"


def validation_task_lines(plan: dict, protocol: dict, data: dict, decisions: dict | None = None) -> list[str]:
    """Lines for run_gbt.slurm: 'cv5 <set> <split> <repeat> [args]' and 'external <set> <test> - [args]'."""
    from .technique_check import extra_args
    val = protocol["validation"]
    lines, seen = [], set()
    for e in plan.get("evaluations", []):
        if e["kind"] == "cv5":
            extra = f"{_prepared_args(data)} --clusters {data['clusters']}{task_args(protocol, e['split'])}"
            if _train_rows(data):   # cross-validate the training rows only; test rows cut from the table stay unseen
                extra += f" --train-rows {_train_rows(data)}"
            extra += extra_args(protocol, decisions, e["split"])
            for r in range(val.get("repeats", 10)):
                lines.append(f"cv5 {e['feature_set']} {e['split']} {r} {extra}".rstrip())
        elif (e["feature_set"], e["test"]) not in seen:
            seen.add((e["feature_set"], e["test"]))
            if e["test"] == "official":   # train and test rows of the same prepared table, no exclusion
                extra = (f"{_prepared_args(data)} --test-prepared {data['prepared']} --test-feature-dir {data['feature_dir']} "
                         f"--test-dataset {data['dataset']} --official-split {data['official_split']}{task_args(protocol, weighted=False)}")
            elif data["tests"].get(e["test"], {}).get("subset"):   # a test set cut from the training table
                t = data["tests"][e["test"]]
                extra = (f"{_prepared_args(data)} --test-prepared {t['prepared']} --test-feature-dir {t['feature_dir']} "
                         f"--test-dataset {t['dataset']} --official-split {t['split']}{task_args(protocol, weighted=False)}")
            else:
                t = data["tests"][e["test"]]
                extra = (f"{_prepared_args(data)} --test-prepared {t['prepared']} --test-feature-dir {t['feature_dir']} "
                         f"--test-dataset {t['dataset']} --exclude-chains @{t['exclude']}{task_args(protocol, weighted=False)}")
            extra += extra_args(protocol, decisions, e["split"])
            lines.append(f"external {e['feature_set']} {e['test']} - {extra}".rstrip())
    return lines


def validation_merge_commands(plan: dict, protocol: dict, data: dict) -> list[str]:
    val = protocol["validation"]
    pairs = sorted({(e["feature_set"], e["split"]) for e in plan.get("evaluations", []) if e["kind"] == "cv5"})
    source = _prepared_args(data)
    rows = f" --train-rows {_train_rows(data)}" if _train_rows(data) else ""
    return [f"module load PyTorch/2.1.2-foss-2023a scikit-learn/1.3.1-gfbf-2023a >/dev/null 2>&1; python gbt_eval.py merge "
            f"{source} --feature-set {fs} --split {split} --repeats {val.get('repeats', 10)} "
            f"--out-dir {val['out_dir']}{task_args(protocol, split)}{rows}" for fs, split in pairs]


def validation_flags(validation: dict) -> list[dict]:
    """Deterministic review flags: a recommendation must not lose to, and should beat, the baselines."""
    flags = []
    for where, entry in validation.items():
        for fs, v in entry.items():
            for base, d in v.get("vs_baseline", {}).items():
                if d["ci"][1] < 0:
                    flags.append({"type": "recommendation_worse_than_baseline", "where": f"{where}: {fs}",
                                  "message": f"{d['difference']:+.3f} vs {base} (95% CI {d['ci'][0]:+.3f} to {d['ci'][1]:+.3f})"})
                elif d["ci"][0] <= 0:
                    flags.append({"type": "no_clear_gain_over_baseline", "where": f"{where}: {fs}",
                                  "message": f"{d['difference']:+.3f} vs {base}; 95% CI {d['ci'][0]:+.3f} to {d['ci'][1]:+.3f} includes 0"})
    return flags


def read_group_table(path: str | Path) -> tuple[str, dict[str, str]]:
    """A group table, and what its first column keys the groups by: "chain" for the identity clusters, "row_id" for a
    deep mutational scan, whose groups are the mutated positions of its one protein (as prepared_data.read_groups, which
    the jobs use)."""
    lines = Path(path).read_text().splitlines()
    key = lines[0].split("\t")[0].strip() if lines else "chain"
    return key, dict(line.split("\t")[:2] for line in lines[1:] if line.strip())


def _groups(rows: list[list[str]], clusters: dict[str, str] | None, key: str = "chain") -> np.ndarray:
    """The group of every row: its protein chain, or its group in a table keyed by chain or by row id (the rows then
    carry their row id fourth: [pdb, partners, chain, row_id])."""
    if clusters and key == "row_id":
        missing = [r[3] for r in rows if r[3] not in clusters]
        if missing:
            raise ValueError(f"row_ids without a group: {missing[:10]}")
        return np.array([clusters[r[3]] for r in rows])
    chains = [f"{r[0]}_{r[2]}" for r in rows]
    return np.array([clusters.get(c, c) for c in chains] if clusters else chains)


def collect_validation(results_dir: str | Path, plan: dict, clusters: dict[str, str] | None = None,
                       resamples: int = 500, seed: int = 0, rows: dict[str, list] | None = None, protocol: dict | None = None,
                       group_key: str = "chain", random_groups: bool = False) -> dict:
    """Score with a 95% group-bootstrap CI for every evaluation, and the paired difference of the recommended
    combination against each baseline (same bootstrap samples). Groups are identity clusters for the cluster
    split and protein chains otherwise. A dataset that brings its own groups (random_groups: a deep mutational scan,
    one protein grouped by position, group_key "row_id") resamples them in the random split too, because its one
    chain would make every bootstrap sample the whole set and every interval a point.

    The score is the protocol's metric (Pearson, or Spearman), or for a classification protocol the balanced accuracy
    of the ensemble class probabilities, weighted in the new-protein CV as the protocol's score_weight_cap says. `rows`
    maps "train" and every external test to its annotated rows [pdb, partners, chain, row_id].
    """
    from .tasks import capped_weights, metric_from
    metric = metric_from((protocol or {}).get("metric"))
    caps = (protocol or {}).get("score_weight_cap") or {}
    results_dir = Path(results_dir)
    if rows is None:
        raise ValueError("collect_validation needs the annotated rows of the training and test sets")
    train = "train"
    k = len(metric.classes)
    out = {}
    for e in plan.get("evaluations", []):
        if e["kind"] == "cv5":
            path, table, where = results_dir / f"gbt_cv5_{e['feature_set']}_{e['split']}_oof.txt", train, f"cv5 {e['split']}"
        else:
            path, table, where = results_dir / f"gbt_{e['test']}_{e['feature_set']}_predictions.txt", e["test"], e["test"]
        anti = results_dir / f"gbt_{e.get('test')}_{e['feature_set']}_antisym_predictions.txt"
        extra = {}
        if path.exists():
            t = np.loadtxt(path, ndmin=2)
            pred = t[:, -1 - k:-1] if metric.classification else t[:, -2]   # class probabilities, or the ensemble value
            true = t[:, -1]
        elif e["kind"] != "cv5" and anti.exists():   # trained with reverse mutations: forward, reverse, label
            t = np.loadtxt(anti, ndmin=2)
            pred, true = t[:, 0], t[:, 2]
            metrics_file = anti.with_name(anti.name.replace("_predictions.txt", "_metrics.json"))
            if metrics_file.exists():
                m = json.loads(metrics_file.read_text())["ensemble"]
                extra["antisymmetry"] = {"forward": m["forward"]["pearson"], "reverse": m["reverse"]["pearson"],
                                         "total": m["total"]["pearson"], "r_fr": m["r_fr"], "delta": m["delta"]}
        else:
            continue
        out.setdefault(where, {})[e["feature_set"]] = {"pred": pred, "true": true, "role": e["role"], "families": e["families"],
                                                      "table": table, "split": e["split"], "kind": e["kind"],
                                                      **({"variant": e["variant"]} if e.get("variant") else {}),
                                                      **({"variants": e["variants"]} if e.get("variants") else {}), **extra}
    rng = np.random.default_rng(seed)
    summary = {}
    for where, sets in out.items():
        first = next(iter(sets.values()))
        own = where == "cv5 cluster" or (random_groups and where == "cv5 random")
        groups = _groups(rows[first["table"]], clusters if own else None, group_key)
        chains = _groups(rows[first["table"]], None)
        weights = None
        if first["kind"] == "cv5" and caps.get(first["split"]):   # each protein counts as at most `cap` of the scored rows
            p = first["pred"]
            scored = (np.isfinite(p).all(axis=1) if p.ndim == 2 else np.isfinite(p)) & np.isfinite(first["true"])
            weights = np.zeros(len(chains))
            weights[scored] = capped_weights(chains[scored], caps[first["split"]])
        members = [np.where(groups == g)[0] for g in np.unique(groups)]
        samples = [np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))]) for _ in range(resamples)]
        def r(v, idx):
            p, t = v["pred"][idx], v["true"][idx]
            ok = (np.isfinite(p).all(axis=1) if p.ndim == 2 else np.isfinite(p)) & np.isfinite(t)
            if not metric.classification:   # the protocol's metric: Pearson, or Spearman for the fitness assays
                return metric.score(p[ok], t[ok])
            return metric.score(p[ok], t[ok], None if weights is None else weights[idx][ok])
        boots = {fs: np.array([r(v, s) for s in samples]) for fs, v in sets.items()}
        entry = {}
        for fs, v in sets.items():
            value = r(v, slice(None))
            entry[fs] = {"metric": metric.name, "score": value, **({"pearson": value} if metric.name == "pearson" else {}),
                         "ci": [float(np.percentile(boots[fs], 2.5)), float(np.percentile(boots[fs], 97.5))],
                         "role": v["role"], "families": v["families"],
                         **{k: v[k] for k in ("variant", "variants", "antisymmetry") if k in v}}
        rec_fs = next((fs for fs, v in sets.items() if v["role"] == "recommended"), None)
        for fs, v in sets.items():
            if v["role"] in ("variant", "alternative_level") and rec_fs:   # paired difference to the recommendation (same bootstrap samples)
                d = boots[fs] - boots[rec_fs]
                entry[fs]["vs_recommended"] = {"difference": entry[fs]["score"] - entry[rec_fs]["score"],
                                               "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
            for variant in v.get("variants", []):   # a borderline variant against its own level's recommendation
                base = variant.get("base")
                if base in sets and base != fs:
                    d = boots[fs] - boots[base]
                    entry[fs].setdefault("vs_base", {})[base] = {"difference": entry[fs]["score"] - entry[base]["score"],
                                                                 "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
        for fs, v in sets.items():
            if v["role"] != "recommended":
                continue
            for b, w in sets.items():
                if w["role"] == "baseline":
                    d = boots[fs] - boots[b]
                    entry[fs].setdefault("vs_baseline", {})[b] = {
                        "difference": entry[fs]["score"] - entry[b]["score"],
                        "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
        summary[where] = entry
    return summary

