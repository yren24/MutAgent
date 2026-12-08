"""LangGraph workflow: draft_specs (<-> review_specs) -> prepare -> curate -> qc_gate -> plan -> approve -> featurize (stages) -> submit -> collect (<-> wait) -> recommend ->
submit_validation -> collect_validation (<-> wait_validation) -> review -> report.

Two places always stop for a person: the QC gate (whenever a decision needs a human, including every
proposed code change) and protocol approval (the protocol is frozen once approved). The run also pauses
when the SSH connection to the cluster has expired or jobs are still running; the checkpointer lets it resume.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shlex
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .llm import LLM, candidate_families, validate_decisions
from .memory import LongTermMemory
from .registry import ExperimentRegistry, code_version
from .state import AgentState
from .tools import evaluation, qc
from .tools import facts as facts_tools
from .tools import featurize as feature_tools
from .tools import jobs as job_tools
from .tools import technique_check
from .tools import techniques
from .tools import prepare as prepare_tools
from .tools import card_proposals
from .tools import repair_run
from .tools import spec_draft
from .tools.hpc import NeedsLogin
from .vault import TestVault


@dataclass
class AgentContext:
    config: dict
    llm: LLM
    executor: object
    memory: LongTermMemory
    registry: ExperimentRegistry
    vault: TestVault = field(init=False)

    def __post_init__(self) -> None:
        self.vault = TestVault(self.config["datasets"])


def _log(state: AgentState, node: str, **info) -> list[dict]:
    return state.get("log", []) + [{"node": node, "time": time.strftime("%H:%M:%S"), **info}]


def _labels(rows: list[list[str]]) -> np.ndarray:
    return np.array([float(r[7]) for r in rows])


def _read_tsv(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def build_graph(ctx: AgentContext, checkpointer):
    cfg = ctx.config

    def draft_specs(state: AgentState) -> dict:
        """Datasets given as a raw table and a statement ({"draft": {"table", "statement"}} instead of "spec"): the
        language model drafts the spec and code checks it against the whole table (tools/spec_draft.py). A spec that
        passes is used as it is; questions, errors left after the retries, or a new task go to review_specs."""
        datasets = {k: dict(v) for k, v in state.get("datasets", cfg["datasets"]).items()}
        todo = [n for n, d in datasets.items() if d.get("draft") and not d.get("spec")]
        if not todo:
            return {}
        folder = Path(cfg["runs_dir"]) / "specs"
        folder.mkdir(parents=True, exist_ok=True)
        drafts = dict(state.get("spec_drafts") or {})
        cards = ctx.memory.task_cards()
        for name in todo:
            d = datasets[name]
            request = {"name": name, "statement": d["draft"]["statement"], "role": d.get("role", "train"),
                       "table": str(spec_draft.text_table(d["draft"]["table"], folder)),
                       "structures_dir": d["draft"].get("structures_dir") or str(Path(cfg["runs_dir"]) / "raw_structures" / name)}
            result = spec_draft.draft_spec(ctx.llm, request, cards)
            if result.get("task_card"):   # the other tables of this run see it, so one task gets one card
                cards = {**cards, result["spec"]["task"]: result["task_card"]}
            drafts[name] = _write_draft(folder, name, result)
            if drafts[name]["status"] == "ok":
                d["spec"] = drafts[name]["spec_file"]
        return {"datasets": datasets, "spec_drafts": drafts, **_task_from_specs(state, datasets, drafts),
                "log": _log(state, "draft_specs", drafts={n: {k: drafts[n][k] for k in ("status", "attempts", "questions")}
                                                           for n in todo})}

    def _write_draft(folder: Path, name: str, result: dict) -> dict:
        """The spec (for people to edit), the drafted task card of a new task, and the full record of the attempts."""
        spec_file, card_file = folder / f"{name}.json", None
        if result["spec"]:
            spec_file.write_text(json.dumps(result["spec"], indent=2, ensure_ascii=False))
        if result.get("task_card"):
            card_file = folder / f"task_card_{result['spec']['task']}.json"
            card_file.write_text(json.dumps(result["task_card"], indent=2, ensure_ascii=False))
        (folder / f"{name}_draft_record.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str))
        check = result.get("check") or {}
        return {"status": result["status"], "spec_file": str(spec_file), "task_card_file": str(card_file) if card_file else None,
                "questions": result["questions"], "settled_by_checks": result.get("settled_by_checks", []),
                "notes": result.get("notes", []),
                "errors": check.get("errors", []), "warnings": check.get("warnings", []),
                "summary": check.get("summary", {}), "attempts": len(result.get("attempts", [])), "model": result.get("model")}

    def _task_from_specs(state: AgentState, datasets: dict, drafts: dict) -> dict:
        """A run started without a task ("auto") takes the task of its drafted training spec once that spec is settled."""
        if state.get("task") not in (None, "", "auto"):
            return {}
        for name, d in datasets.items():
            if d.get("role", "train") == "train" and d.get("spec") and drafts.get(name, {}).get("status") == "ok":
                return {"task": json.loads(Path(d["spec"]).read_text())["task"]}
        return {}

    def review_specs(state: AgentState) -> dict:
        """A person settles the drafts that need one: edit <runs_dir>/specs/<name>.json (and task_card_<task>.json for a
        new task), then answer {"approved": true}. The edited files are checked again against the whole table; a new
        task card enters long-term memory as approved by a person. A spec that still fails pauses here again."""
        drafts = {k: dict(v) for k, v in state["spec_drafts"].items()}
        pending = {n: r for n, r in drafts.items() if r["status"] != "ok"}
        answer = interrupt({"type": "spec_review", "folder": str(Path(cfg["runs_dir"]) / "specs"), "datasets": {
            n: {k: r[k] for k in ("spec_file", "task_card_file", "questions", "errors", "warnings", "summary", "model")}
            for n, r in pending.items()},
            "answer": 'edit the files, then {"approved": true}'})
        if not answer.get("approved"):
            return {"log": _log(state, "review_specs", approved=False)}
        datasets = {k: dict(v) for k, v in state["datasets"].items()}
        cards = ctx.memory.task_cards()
        for name, r in pending.items():
            if not Path(r["spec_file"]).exists():
                r.update(errors=[f"no spec at {r['spec_file']}: write it (layout in tools/prepare.py)"])
                continue
            spec = json.loads(Path(r["spec_file"]).read_text())
            if r.get("task_card_file") and spec["task"] not in cards and Path(r["task_card_file"]).exists():
                card = json.loads(Path(r["task_card_file"]).read_text())
                ctx.memory.add_task_card(spec["task"], {**card, "status": "active", "approved_by": "human",
                                                        "approved": time.strftime("%Y-%m-%d")})
                cards = ctx.memory.task_cards()
            check = spec_draft.check_spec(spec, cards)
            r.update(errors=check["errors"], warnings=check["warnings"], summary=check["summary"],
                     status="ok" if not check["errors"] and spec["task"] in cards else "needs_person",
                     questions=[] if not check["errors"] else r["questions"], reviewed_by="human")
            if r["status"] == "ok":
                datasets[name]["spec"] = r["spec_file"]
        return {"datasets": datasets, "spec_drafts": drafts, **_task_from_specs(state, datasets, drafts),
                "log": _log(state, "review_specs", approved=True, status={n: drafts[n]["status"] for n in pending})}

    def prepare(state: AgentState) -> dict:
        """User tables described by a dataset spec -> standard mapped tables and renumbered structures."""
        datasets = {k: dict(v) for k, v in state.get("datasets", cfg["datasets"]).items()}
        prepared = {}
        for name, ds in datasets.items():
            if not ds.get("spec"):
                continue
            spec = json.loads(Path(ds["spec"]).read_text())
            out = prepare_tools.prepare(spec, Path(cfg["runs_dir"]) / "prepared" / name, cfg.get("allow_downloads", False))
            ds.update(annotated=out["annotated"], structures=out["structures"], label=spec.get("label", {}),
                      raw_dir=spec.get("structures", {}).get("dir"),
                      table=ds.get("table") or spec["table"], official_split=bool(out.get("official_split")))
            prepared[name] = out["report"]["status_counts"]
        for name, ds in datasets.items():   # test sets cut from the training table (S350 in S2648)
            parent = ds.get("subset_of")
            if not parent:
                continue
            split = prepare_tools.subset_split(datasets[parent]["annotated"], ds["table"], ds.get("match"), ds.get("delimiter", ","))
            path = Path(datasets[parent]["annotated"]).parent / f"subset_{name}.json"
            path.write_text(json.dumps(split))
            ds.update(annotated=datasets[parent]["annotated"], subset_split=str(path), featurize=False,
                      label=datasets[parent].get("label", {}), role="test")
            prepared[name] = {"subset_of": parent, "test_rows": len(split["test"]), "unmatched": split["unmatched"]}
        for name, ds in datasets.items():   # the rows selection and cross-validation may use: no test row of any kind
            subsets = [d for d in datasets.values() if d.get("subset_of") == name]
            if ds.get("annotated") and (ds.get("official_split") or subsets):
                folder = Path(ds["annotated"]).parent
                with open(ds["annotated"], encoding="utf-8") as handle:
                    ids = [int(r["row_id"]) for r in csv.DictReader(handle, delimiter="\t")]
                blind = set()
                if ds.get("official_split"):
                    blind |= set(json.loads((folder / "official_split.json").read_text())["test"])
                for d in subsets:
                    blind |= set(json.loads(Path(d["subset_split"]).read_text())["test"])
                (folder / "selection_rows.json").write_text(json.dumps({"train": [i for i in ids if i not in blind],
                                                                        "excluded_test_rows": len(blind)}))
                ds["selection_rows"] = True
        return {"datasets": datasets, "log": _log(state, "prepare", datasets=prepared)}

    def curate(state: AgentState) -> dict:
        findings = []
        for name, ds in state.get("datasets", cfg["datasets"]).items():
            if ds.get("annotated"):
                findings += qc.check_mapping(ds["annotated"], name)
                if ds.get("label"):
                    findings += qc.check_label_convention(ds["annotated"], ds["label"], name)
                    findings += qc.check_label_classes(ds["annotated"], ds["label"], name)
            for pair in ds.get("pqr_pairs", []):
                findings += qc.check_far_atom_invariance(pair["wt"], pair["mt"], pair["chain"], pair["resid"], name)
            for block, path in ds.get("feature_files", {}).items():
                findings += qc.check_value_range(np.load(path, mmap_mode="r")[::2], block, name)
        for item in cfg.get("overlap_checks", []):
            test_rows = evaluation.read_rows(item["test_table"])
            train_rows = evaluation.read_rows(item["train_table"])
            if item.get("exclude_test_from_train"):
                keys = {tuple(r[:7]) for r in test_rows}
                train_rows = [r for r in train_rows if tuple(r[:7]) not in keys]
            findings += qc.check_protein_overlap(train_rows, test_rows, _labels(train_rows), _labels(test_rows), item["test"])
        repairs = _try_repairs(state, findings) if cfg.get("allow_written_repairs") else []
        if any(r["status"] == "repaired" for r in repairs):   # the tables changed, so check them again
            findings = _data_findings(state)
        decisions = validate_decisions(ctx.llm.decide_findings(findings, ctx.memory.pitfalls()), len(findings))
        tickets = [{"title": f"{findings[d['finding']]['check']} in {findings[d['finding']]['dataset']}",
                    "proposal": d["rationale"], "evidence": findings[d["finding"]].get("evidence", {})}
                   for d in decisions if d["action"] == "propose_code_fix"]
        return {"findings": findings, "decisions": decisions, "tickets": tickets, "repairs": repairs,
                "log": _log(state, "curate", findings=len(findings), tickets=len(tickets),
                            repairs={r["status"]: 1 for r in repairs} if repairs else {})}

    def _data_findings(state: AgentState) -> list:
        """The row-level checks of every prepared dataset, re-run after a repair changed a table."""
        out = []
        for name, ds in state.get("datasets", cfg["datasets"]).items():
            if ds.get("annotated"):
                out += qc.check_mapping(ds["annotated"], name)
                if ds.get("label"):
                    out += qc.check_label_convention(ds["annotated"], ds["label"], name)
                    out += qc.check_label_classes(ds["annotated"], ds["label"], name)
        return out

    def _try_repairs(state: AgentState, findings: list) -> list[dict]:
        """Phase F: for findings the rules could not repair, let the model write a repair program, run it in the
        sandbox on a copy and keep it only if every check passes (tools/repair_run.py). A program that is used is
        recorded in memory as 'proposed' until a person has read it."""
        datasets = state.get("datasets", cfg["datasets"])
        known = ctx.memory.repair_programs()
        out = []
        for finding in findings:
            ds = datasets.get(finding.get("dataset", ""))
            if finding.get("check") not in repair_run.REPAIRABLE or finding.get("severity") == "info" or not (ds or {}).get("annotated"):
                continue
            spec = json.loads(Path(ds["spec"]).read_text()) if ds.get("spec") else None
            record = repair_run.attempt(ctx.llm, finding, ds["annotated"], finding["dataset"], spec, known)
            if record["status"] == "not_attempted":
                continue
            out.append(record)
            if record["status"] == "repaired":
                ctx.memory.add_repair_program(repair_run.memory_entry(record))
        return out

    def qc_gate(state: AgentState) -> dict:
        pending = [i for i, d in enumerate(state["decisions"]) if d.get("requires_human")]
        if not pending:
            return {"gate_passed": True, "log": _log(state, "qc_gate", passed=True)}
        answer = interrupt({"type": "qc_gate", "pending": [
            {"finding": state["findings"][state["decisions"][i]["finding"]], "proposed_action": state["decisions"][i]["action"],
             "rationale": state["decisions"][i]["rationale"]} for i in pending], "tickets": state["tickets"]})
        decisions = [dict(d) for d in state["decisions"]]
        for i in pending:
            decisions[i]["decided_by"] = "human"
            decisions[i]["human_note"] = answer.get("notes", "")
        passed = bool(answer.get("resolved"))
        return {"decisions": decisions, "gate_passed": passed, "status": "running" if passed else "stopped_at_qc_gate",
                "log": _log(state, "qc_gate", passed=passed, notes=answer.get("notes", ""))}

    def plan(state: AgentState) -> dict:
        template = json.loads(Path(cfg["protocol_template"]).read_text())
        priors = ctx.memory.priors(state["task"], exclude_datasets=ctx.vault.test_sets)
        protocol = ctx.llm.draft_protocol(state["task"], template, priors, cfg.get("budget", {}))
        if cfg.get("protocol_overrides"):   # the run's own settings (families, run name, output folders), part of what is sealed
            from .runner import deep_merge
            protocol = deep_merge(protocol, cfg["protocol_overrides"])
        protocol = _apply_knowledge(state, protocol)   # added by code after the draft, so the model cannot change it
        knowledge = protocol.get("knowledge", {})
        return {"protocol": protocol, "log": _log(state, "plan", techniques={t["id"]: t["status"] for t in knowledge.get("techniques", [])})}

    def _apply_knowledge(state: AgentState, protocol: dict) -> dict:
        """Run facts, the technique cards evaluated on them, and the rule cards applied to the protocol.

        Theory / empirical techniques that apply are recorded as 'to_check'; the technique check on the training rows
        decides them before selection. Test rows cut from the training table (official split) count as a test set and
        are left out of the training facts."""
        datasets = state.get("datasets", cfg["datasets"])
        train_name = next((n for n, d in datasets.items() if d.get("role") == "train" and d.get("annotated")), None)
        if train_name is None:
            return protocol
        train = datasets[train_name]
        rows, tests = _read_tsv(train["annotated"]), {}
        if train.get("official_split"):
            split = json.loads((Path(train["annotated"]).parent / "official_split.json").read_text())
            blind = {int(i) for i in split["test"]}
            tests["official"] = {"rows": [r for r in rows if int(r["row_id"]) in blind], "subset_of_train": True}
            rows = [r for r in rows if int(r["row_id"]) not in blind]
        for name, ds in datasets.items():
            if ds.get("subset_of") == train_name:
                cut = set(json.loads(Path(ds["subset_split"]).read_text())["test"])
                tests[name] = {"rows": [r for r in _read_tsv(train["annotated"]) if int(r["row_id"]) in cut], "subset_of_train": True}
                rows = [r for r in rows if int(r["row_id"]) not in cut]
            elif ds.get("role") == "test" and ds.get("annotated"):
                tests[name] = {"rows": _read_tsv(ds["annotated"])}
        task = state.get("task", "")
        facts = facts_tools.run_facts(task, ctx.memory.task_card(task), train.get("label", {}), protocol.get("metric"), rows, tests,
                                      candidate_families(protocol), ctx.memory.feature_cards())
        assessment = techniques.assess(ctx.memory.technique_cards(), facts)
        protocol = dict(protocol)
        for t in assessment:
            if t["status"] == "applied" and "score_weight_cap" in t["action"] and not protocol.get("score_weight_cap"):
                protocol["score_weight_cap"] = t["action"]["score_weight_cap"]
        protocol["knowledge"] = {"version": ctx.memory.version(), "facts": facts, "techniques": assessment,
                                 "scenarios": {name: facts[f"tests.{name}.primary_scenario"] for name in tests}}
        return protocol

    def approve(state: AgentState) -> dict:
        answer = interrupt({"type": "protocol_approval", "protocol": state["protocol"]})
        if not answer.get("approved"):
            return {"protocol_approved": False, "status": "protocol_rejected", "log": _log(state, "approve", approved=False)}
        protocol = dict(answer.get("protocol") or state["protocol"])
        units = {lv["level"]: list(lv["candidates"]) for lv in protocol.get("selection", {}).get("levels", [])}
        if units and "hypotheses" not in protocol:   # predictions are sealed with the protocol, before any result exists
            hypotheses = ctx.llm.predict_relevance(_task_card(state), units, _unit_cards())
            if hypotheses:
                protocol["hypotheses"] = hypotheses
        protocol["registered_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        protocol["registration_hash"] = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:16]
        return {"protocol": protocol, "protocol_approved": True, "log": _log(state, "approve", approved=True)}

    def _to_featurize(state: AgentState) -> dict[str, dict]:
        return {k: v for k, v in state.get("datasets", {}).items() if v.get("featurize") and v.get("annotated")}

    def featurize(state: AgentState) -> dict:
        """Submit the next stage of feature jobs for datasets that need features (prepared from a spec)."""
        datasets, families = _to_featurize(state), state["protocol"].get("featurize", {}).get("families", [])
        if not datasets or not families:
            return {"features_done": True, "log": _log(state, "featurize", skipped=True)}
        info = {}
        for name, ds in datasets.items():
            with open(ds["annotated"], encoding="utf-8") as handle:
                info[name] = {**ds, "mapped_rows": sum(r["status"] == "mapped" for r in csv.DictReader(handle, delimiter="\t"))}
        prefix = cfg.get("remote_prefix", "output")
        train = next((n for n, d in datasets.items() if d.get("role") == "train"), None)
        stages = feature_tools.feature_stages(info, families, cfg["remote_root"], prefix, train)
        # A grouping the dataset brings itself, in place of the identity clusters the run computes. "clusters" is not
        # it: that one names a table from before the agent, which the computed one is meant to replace.
        groups = (state["protocol"].get("selection") or {}).get("group_table")
        data = feature_tools.run_data(state.get("datasets", cfg["datasets"]), families, cfg["remote_root"], prefix,
                                      groups)   # subset tests too
        stage = state.get("feature_stage", 0)
        if stage == 0:   # a resumed or repeated run reuses features that are already complete on the cluster
            needed = [f"{prefix}/features/{n}/X_{n}_{f}.npy" for n in datasets for f in families]
            if data:
                needed += [f"{prefix}/features/{train}/{train}_clusters_id40.tsv"]
                needed += [f"{prefix}/features/{train}/exclude_for_{t['dataset']}.txt" for t in data["tests"].values() if not t.get("subset")]
            try:
                done = "ALL_PRESENT" in ctx.executor.run("for f in " + " ".join(needed) + '; do [ -s "$f" ] || exit 3; done; echo ALL_PRESENT')
            except (RuntimeError, NeedsLogin):
                done = False
            if done:   # still mirror the prepared tables: files written since (e.g. official_split.json) must reach the cluster
                try:
                    for name, ds in datasets.items():
                        ctx.executor.sync_dir(Path(ds["annotated"]).parent, f"{prefix}/prepared/{name}")
                except NeedsLogin as exc:
                    interrupt({"type": "needs_login", "message": f"Cluster SSH connection expired: {exc}. Log in, then resume."})
                return {"feature_jobs": [], "feature_stage": len(stages) - 1, "feature_stage_count": len(stages), "data": data,
                        "features_done": False, "log": _log(state, "featurize", reused=len(needed))}
        while True:
            try:
                if stage == 0:   # the cluster needs the prepared tables, structures and raw PDB files
                    for name, ds in datasets.items():
                        ctx.executor.sync_dir(Path(ds["annotated"]).parent, f"{prefix}/prepared/{name}")
                        ctx.executor.sync_dir(ds["raw_dir"], f"{prefix}/raw/{name}")
                jobs = [{**j, "script": "run_featurize.slurm", "id": ctx.executor.submit("run_featurize.slurm", j["array"], j["env"])}
                        for j in stages[stage]]
                break
            except NeedsLogin as exc:
                interrupt({"type": "needs_login", "message": f"Cluster SSH connection expired: {exc}. Log in, then resume."})
        return {"feature_jobs": jobs, "feature_stage": stage, "features_done": False, "feature_stage_count": len(stages), "data": data,
                "log": _log(state, "featurize", stage=stage, jobs=[(j["dataset"], j["family"], j["stage"], j["id"]) for j in jobs])}

    def collect_features(state: AgentState) -> dict:
        if state.get("features_done"):
            return {}
        try:
            jobs, verdict = _poll(state["feature_jobs"], "run_featurize.slurm")
        except NeedsLogin as exc:
            return {"wait_reason": {"type": "needs_login", "message": str(exc)}, "feature_next": "wait"}
        counts = verdict["counts"]
        if verdict["waiting"]:
            return {"feature_jobs": jobs, "wait_reason": {"type": "waiting_for_features", "stage": state["feature_stage"], "status": counts},
                    "feature_next": "wait"}
        if verdict["failed"] and state.get("feature_failures_accepted") != state["feature_stage"]:
            return {"feature_jobs": jobs, "wait_reason": {"type": "feature_jobs_failed", "stage": state["feature_stage"], "status": counts,
                                                          "failed": verdict["failed"][:20]}, "feature_next": "wait"}
        if state["feature_stage"] + 1 < state["feature_stage_count"]:
            return {"feature_stage": state["feature_stage"] + 1, "feature_next": "featurize"}
        findings, files = [], {}
        data = state.get("data") or {}
        if data.get("group_table"):   # the dataset's own groups travel with its features, as the identity clusters do
            try:
                ctx.executor.run(f"cp {shlex.quote(data['group_table'])} {shlex.quote(data['feature_dir'])}/")
            except NeedsLogin as exc:
                return {"wait_reason": {"type": "needs_login", "message": str(exc)}, "feature_next": "wait"}
        for name, ds in _to_featurize(state).items():
            local = Path(cfg["runs_dir"]) / "features" / name
            try:
                ctx.executor.fetch(f"{cfg.get('remote_prefix', 'output')}/features/{name}", local)
            except NeedsLogin as exc:
                return {"wait_reason": {"type": "needs_login", "message": str(exc)}, "feature_next": "wait"}
            for family in state["protocol"]["featurize"]["families"]:
                path = local / f"X_{name}_{family}.npy"
                if not path.exists():
                    findings.append({"check": "feature_matrix", "dataset": name, "severity": "block",
                                     "message": f"{family} features were not produced"})
                    continue
                files[f"{name}:{family}"] = str(path)
                findings += qc.check_feature_matrix(path, ds["annotated"], family, name)
        return {"features_done": True, "feature_files": files, "feature_findings": findings, "feature_next": "submit",
                "log": _log(state, "collect_features", files=len(files), findings=len(findings))}

    def wait_features(state: AgentState) -> dict:
        answer = interrupt(state["wait_reason"])
        if state["wait_reason"]["type"] == "feature_jobs_failed":
            if not (answer or {}).get("continue"):
                return {"status": "stopped_at_features"}
            # A person has looked at the failed jobs (and may have re-run them by hand). Polling the same job ids
            # again would report the same failure forever, so go on: the feature-matrix checks then decide
            # whether what was produced can be used.
            return {"feature_failures_accepted": state["feature_stage"]}
        return {}

    def feature_gate(state: AgentState) -> dict:
        blocking = [f for f in state.get("feature_findings", []) if f["severity"] == "block"]
        if not blocking:
            return {}
        answer = interrupt({"type": "feature_gate", "findings": blocking})
        return {} if answer.get("resolved") else {"status": "stopped_at_feature_gate"}

    def _task_file(protocol: dict, name: str) -> Path:
        """A task list of this run. It is uploaded to the cluster's root by file name, where the array jobs read it, so
        the name carries the run's registration hash: runs side by side would otherwise overwrite one another's lists
        and run each other's tasks."""
        run_dir = Path(cfg["runs_dir"]) / protocol["registration_hash"]
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir / f"{name}_{protocol['registration_hash']}.txt"

    def check_techniques(state: AgentState) -> dict:
        """Technique check (technique_check.py): cross-validate all candidate families on the training rows with and
        without each technique the knowledge cards left 'to_check', before any family is selected."""
        if state.get("techniques_done") or state.get("technique_jobs"):
            return {}
        protocol, data = state["protocol"], state.get("data")
        checks = technique_check.checks_to_run(protocol) if data else []
        if not checks:
            return {"techniques_done": True, "technique_decisions": {}, "technique_checks": [],
                    "log": _log(state, "check_techniques", checks=0)}
        task_file = _task_file(protocol, "technique_tasks")
        task_file.write_text("\n".join(technique_check.task_lines(protocol, data, checks)) + "\n")
        n = len(task_file.read_text().splitlines())
        while True:
            try:
                ctx.executor.sync([task_file])
                env = {"TASK_FILE": f"{cfg['remote_root']}/{task_file.name}",
                       "OUT_DIR": _remote(f"technique_check/{protocol['registration_hash']}")}
                jobs = [{"kind": "technique_check", "script": "run_gbt.slurm", "array": f"1-{n}%50", "env": env,
                         "id": ctx.executor.submit("run_gbt.slurm", f"1-{n}%50", env)}]
                break
            except NeedsLogin as exc:
                interrupt({"type": "needs_login", "message": f"Cluster SSH connection expired: {exc}. Log in, then resume."})
        return {"technique_checks": checks, "technique_jobs": jobs, "techniques_done": False,
                "log": _log(state, "check_techniques", checks=[(c["id"], c["splits"]) for c in checks], tasks=n)}

    def collect_techniques(state: AgentState) -> dict:
        if state.get("techniques_done"):
            return {}
        protocol, data, checks = state["protocol"], state["data"], state["technique_checks"]
        out_dir = f"{cfg.get('remote_prefix', 'output')}/technique_check/{protocol['registration_hash']}"
        try:
            jobs, verdict = _poll(state["technique_jobs"], "run_gbt.slurm")
            if verdict["waiting"]:
                return {"technique_jobs": jobs, "wait_reason": {"type": "waiting_for_technique_check", "status": verdict["counts"]}}
            if verdict["failed"] and not state.get("failures_accepted", {}).get("technique_check"):
                return {"technique_jobs": jobs, "wait_reason": {"type": "jobs_failed", "stage": "technique_check",
                                                                "status": verdict["counts"], "failed": verdict["failed"][:20]}}
            for command in technique_check.merge_commands(protocol, data, checks, _remote(f"technique_check/{protocol['registration_hash']}")):
                ctx.executor.run(command)
            local = Path(cfg["runs_dir"]) / protocol["registration_hash"] / "technique_check"
            ctx.executor.fetch(out_dir, local)
        except NeedsLogin as exc:
            return {"wait_reason": {"type": "needs_login", "message": str(exc)}}
        train = state.get("datasets", cfg["datasets"])[data["dataset"]]
        chains = np.array([f"{r['pdb']}_{r['chain']}" for r in _read_tsv(train["annotated"])])
        clusters_table = Path(cfg["runs_dir"]) / "features" / data["dataset"] / Path(data["clusters"]).name
        clusters = None
        if clusters_table.exists():
            clusters = dict(l.split("\t")[:2] for l in clusters_table.read_text().splitlines()[1:] if l.strip())
        decided = technique_check.decisions(local, protocol, data, checks, chains, clusters)
        ctx.registry.record("technique_check", protocol, code_version(cfg.get("code_files", [])), decided)
        return {"technique_jobs": jobs, "technique_decisions": decided, "techniques_done": True,
                "log": _log(state, "collect_techniques", adopted={t: {s: v["adopted"] for s, v in d.items()} for t, d in decided.items()})}

    def wait_techniques(state: AgentState) -> dict:
        return _pause(state)

    def submit(state: AgentState) -> dict:
        if state.get("jobs"):
            return {}
        protocol = state["protocol"]
        run_dir = Path(cfg["runs_dir"]) / protocol["registration_hash"]
        run_dir.mkdir(parents=True, exist_ok=True)
        jobs = []
        while True:
            try:
                for job in evaluation.selection_jobs(protocol, state.get("data"), state.get("technique_decisions")):   # one array per level
                    jobs.append({**job, "script": "run_select.slurm", "id": ctx.executor.submit("run_select.slurm", job["array"], job["env"])})
                break
            except NeedsLogin as exc:
                jobs = []
                interrupt({"type": "needs_login", "message": f"Cluster SSH connection expired: {exc}. Log in, then resume."})
        return {"jobs": jobs, "log": _log(state, "submit", jobs=[j["id"] for j in jobs])}

    def collect(state: AgentState) -> dict:
        try:
            jobs, verdict = _poll(state["jobs"], "run_select.slurm")
        except NeedsLogin as exc:
            return {"jobs_done": False, "wait_reason": {"type": "needs_login", "message": str(exc)}}
        counts = verdict["counts"]
        if verdict["waiting"]:
            return {"jobs": jobs, "jobs_done": False, "wait_reason": {"type": "waiting_for_jobs", "status": counts}}
        if verdict["failed"] and not state.get("failures_accepted", {}).get("selection"):
            return {"jobs": jobs, "jobs_done": False, "wait_reason": {"type": "jobs_failed", "stage": "selection", "status": counts,
                                                                     "failed": verdict["failed"][:20]}}
        protocol = state["protocol"]
        local = Path(cfg["runs_dir"]) / protocol["registration_hash"] / "predictions"
        selection_jobs = [j for j in state["jobs"] if j.get("kind") == "selection"]
        try:
            for job in selection_jobs:
                ctx.executor.run(evaluation.selection_summary_command(job, protocol))
            if selection_jobs:
                ctx.executor.fetch("output/selection", local)
        except NeedsLogin as exc:
            return {"jobs_done": False, "wait_reason": {"type": "needs_login", "message": str(exc)}}
        results: dict = {}   # results of fixed feature sets: none, the selection chooses the sets
        selection = evaluation.collect_selection(local, selection_jobs)
        ctx.registry.record("selection", protocol, code_version(cfg.get("code_files", [])),
                            {"feature_sets": results, "selection": selection})
        return {"results": results, "selection": selection, "jobs_done": True,
                "log": _log(state, "collect", results=len(results), selection_levels=list(selection), job_status=counts)}

    def wait(state: AgentState) -> dict:
        # A separate node, so every visit pauses again (resumed interrupts inside one node are skipped).
        return _pause(state)

    def recommend(state: AgentState) -> dict:
        plan = evaluation.validation_plan(state["protocol"], state.get("selection", {}), state.get("data"))
        check = evaluation.compare_hypotheses(state["protocol"].get("hypotheses"), state.get("selection", {}))
        return {"validation_plan": plan, "hypothesis_check": check, "log": _log(state, "recommend", scenarios={
            k: v["families"] for k, v in plan.get("scenarios", {}).items()}, evaluations=len(plan.get("evaluations", [])))}

    def _submit_lines(state: AgentState, name: str, evaluations: list[dict]) -> list[dict]:
        protocol = state["protocol"]
        task_file = _task_file(protocol, name)
        task_file.write_text("\n".join(evaluation.validation_task_lines({"evaluations": evaluations}, protocol, state.get("data"),
                                                                        state.get("technique_decisions"))) + "\n")
        n = len(task_file.read_text().splitlines())
        while True:
            try:
                ctx.executor.sync([task_file])
                env = {"TASK_FILE": f"{cfg['remote_root']}/{task_file.name}",
                       "OUT_DIR": f"{cfg['remote_root']}/{protocol['validation']['out_dir']}"}
                return [{"kind": "validation", "script": "run_gbt.slurm", "array": f"1-{n}%50", "env": env,
                         "id": ctx.executor.submit("run_gbt.slurm", f"1-{n}%50", env)}]
            except NeedsLogin as exc:
                interrupt({"type": "needs_login", "message": f"Cluster SSH connection expired: {exc}. Log in, then resume."})

    def submit_validation(state: AgentState) -> dict:
        """Validation, first part: grouped CV on the training rows only (recommendation, baselines, borderline variants).
        The test sets are opened only after the final recommendation is fixed (collect_validation)."""
        if state.get("validation_jobs"):
            return {}
        cv = [e for e in state["validation_plan"].get("evaluations", []) if e["kind"] == "cv5"]
        jobs = _submit_lines(state, "validation_tasks", cv)
        return {"validation_jobs": jobs, "validation_phase": "cv",
                "log": _log(state, "submit_validation", phase="cv", tasks=len(cv), jobs=[j["id"] for j in jobs])}

    def _validation_inputs(state: AgentState):
        """Annotated rows, the group table (keyed by chain or by row id) and whether the random split resamples its
        groups too: it does when the dataset brings its own (one protein, grouped by position)."""
        clusters, rows, data, key = None, None, state.get("data"), "chain"
        clusters_table = cfg.get("clusters_table")
        if data:   # agent-prepared run: its own annotated tables, and the cluster table fetched with the features
            datasets = state.get("datasets", cfg["datasets"])
            read = lambda name: [[a["pdb"], a["partner_chains"], a["chain"], a.get("row_id", "")] for a in
                                 csv.DictReader(open(datasets[name]["annotated"], encoding="utf-8"), delimiter="\t")]
            rows = {"train": read(data["dataset"]), **{t: read(d["dataset"]) for t, d in data["tests"].items()}}
            rows["official"] = rows["train"]   # the published split uses rows of the training table
            clusters_table = Path(cfg["runs_dir"]) / "features" / data["dataset"] / Path(data["clusters"]).name
            if data.get("group_table") and not clusters_table.exists():   # the bootstrap would fall back to one chain
                raise FileNotFoundError(f"group table {clusters_table} was not fetched with the features")
        if clusters_table and Path(clusters_table).exists():
            key, clusters = evaluation.read_group_table(clusters_table)
        return rows, clusters, key, bool(data and data.get("group_table"))

    def collect_validation(state: AgentState) -> dict:
        protocol, plan = state["protocol"], state["validation_plan"]
        phase = state.get("validation_phase") or "cv"
        local = Path(cfg["runs_dir"]) / protocol["registration_hash"] / "validation"
        try:
            jobs, verdict = _poll(state["validation_jobs"], "run_gbt.slurm")
            counts = verdict["counts"]
            if verdict["waiting"]:
                return {"validation_jobs": jobs, "validation_done": False, "validation_poll_now": False,
                        "wait_reason": {"type": "waiting_for_validation", "phase": phase, "status": counts}}
            if verdict["failed"] and not state.get("failures_accepted", {}).get("validation"):
                return {"validation_jobs": jobs, "validation_done": False,
                        "wait_reason": {"type": "jobs_failed", "stage": "validation", "status": counts, "failed": verdict["failed"][:20]}}
            if phase == "cv":
                for command in evaluation.validation_merge_commands(plan, protocol, state.get("data")):
                    ctx.executor.run(command)
            ctx.executor.fetch(protocol["validation"]["out_dir"], local)
        except NeedsLogin as exc:
            return {"validation_done": False, "wait_reason": {"type": "needs_login", "message": str(exc)}}
        try:
            rows, clusters, key, random_groups = _validation_inputs(state)
        except FileNotFoundError as exc:   # without the dataset's own groups every interval would be a point: a person looks
            return {"validation_jobs": jobs, "validation_done": False,
                    "wait_reason": {"type": "group_table_missing", "message": str(exc)}}
        grouping = {"group_key": key, "random_groups": random_groups}
        if phase == "cv":   # fix the final recommendation on the training rows, then open the test sets once
            cv_plan = {"evaluations": [e for e in plan.get("evaluations", []) if e["kind"] == "cv5"]}
            cv_summary = evaluation.collect_validation(local, cv_plan, clusters, rows=rows, protocol=protocol,
                                                       **grouping)
            level_rule, cost_of = evaluation.level_settings(protocol)
            scenarios, borderline = evaluation.finalize_recommendations(plan.get("scenarios", {}), cv_summary,
                                                                         plan.get("alternatives", {}),
                                                                         level_rule, cost_of)
            tests = evaluation.test_evaluations(protocol, scenarios, state.get("data"))
            plan = {**plan, "scenarios": scenarios, "borderline": borderline, "evaluations": cv_plan["evaluations"] + tests}
            log = _log(state, "collect_validation", phase="cv", final={k: v["families"] for k, v in scenarios.items()},
                       borderline=[(b["split"], b["unit"], b["in_recommendation"]) for b in borderline])
            if tests:
                jobs = _submit_lines(state, "test_tasks", tests)
                return {"validation_plan": plan, "validation_phase": "test", "validation_jobs": jobs, "validation_done": False,
                        "validation_poll_now": True, "log": log}   # look at the new jobs at once (collect_validation again)
            state = {**state, "log": log}
        validation = evaluation.collect_validation(local, plan, clusters, rows=rows, protocol=protocol,
                                                   **grouping)
        ctx.registry.record("validation", protocol, code_version(cfg.get("code_files", [])),
                            {"plan": plan.get("scenarios", {}), "borderline": plan.get("borderline", []), "validation": validation})
        return {"validation_plan": plan, "validation": validation, "validation_done": True, "validation_poll_now": False,
                "log": _log(state, "collect_validation", phase="test", evaluations=sum(len(v) for v in validation.values()),
                            job_status=counts)}

    def wait_validation(state: AgentState) -> dict:
        # A separate node, so every visit pauses again (resumed interrupts inside one node are skipped).
        return _pause(state)

    def _task_card(state: AgentState) -> dict:
        """The task as the model sees it: its card (label meaning, physics) and the training set's label definition."""
        datasets = state.get("datasets", cfg["datasets"])
        train = next((d for d in datasets.values() if d.get("role") == "train"), {})
        return {"task": state.get("task"), **ctx.memory.task_card(state.get("task", "")), "label_definition": train.get("label", {})}

    def _unit_cards() -> dict[str, dict]:
        cards = ctx.memory.feature_cards()
        costs = json.loads((Path(cfg.get("memory_dir", "mutagent/knowledge")) / "costs.json").read_text())
        return {**cards, **{c: {"members": m} for c, m in costs.get("categories", {}).items()}}

    def _remote(path: str) -> str:
        return f"{cfg['remote_root']}/{cfg.get('remote_prefix', 'output')}/{path}"

    def _poll(jobs: list[dict], default_script: str) -> tuple[list[dict], dict]:
        """Latest state of every task of these jobs (tools/jobs.py); recoverable failures (out of memory, time limit,
        node failure) are resubmitted with more memory / time and count as waiting. Raises NeedsLogin."""
        ids = [str(j["id"]) for j in jobs] + [str(r["id"]) for j in jobs for r in j.get("retries", [])]
        verdict = job_tools.review(jobs, ctx.executor.task_states(ids) if ids else {})
        if not verdict["retries"]:
            return jobs, verdict
        jobs = [dict(j, retries=list(j.get("retries", []))) for j in jobs]
        for k, kind, indices in verdict["retries"]:
            job = jobs[k]
            script, attempt = job.get("script", default_script), len(job["retries"]) + 1
            array = ",".join(map(str, indices))
            new_id = ctx.executor.submit(script, array, job.get("env", {}), job_tools.retry_args(script, kind, attempt))
            job["retries"].append({"id": new_id, "array": array, "kind": kind, "attempt": attempt})
        return jobs, {**verdict, "waiting": True, "resubmitted": [(jobs[k]["id"], kind, idx) for k, kind, idx in verdict["retries"]]}

    def _pause(state: AgentState) -> dict:
        """Pause on the wait reason. Failed jobs that could not be resubmitted stop the run; a person who has looked at
        them answers {"continue": true} to go on with what was produced, recorded per stage."""
        reason = state["wait_reason"]
        answer = interrupt(reason)
        if reason.get("type") == "jobs_failed" and (answer or {}).get("continue"):
            return {"failures_accepted": {**state.get("failures_accepted", {}), reason["stage"]: True}}
        return {}

    def train_final(state: AgentState) -> dict:
        """One final model per scenario, trained on every usable training row with the recommended families. Each run
        keeps its models under its registration hash: runs that share a remote prefix would otherwise write into one
        folder, and the last to finish would be every run's model (twelve fitness runs were)."""
        data, scenarios = state.get("data"), state.get("validation_plan", {}).get("scenarios", {})
        if state.get("final_jobs") or not data or not scenarios:
            return {"final_done": not state.get("final_jobs"), "log": _log(state, "train_final", skipped=not state.get("final_jobs"))}
        jobs = []
        while True:
            try:
                for split, rec in scenarios.items():
                    model_dir = _remote(f"models/{state['protocol']['registration_hash']}/{split}")
                    env = {"MODE": "train", "PREPARED": data["prepared"], "FEATURE_DIR": data["feature_dir"],
                           "DATASET": data["dataset"], "MODEL_DIR": model_dir, "FAMILIES": ",".join(rec["families"]),
                           **evaluation.task_env(state["protocol"])}
                    decided = technique_check.settings(state["protocol"], state.get("technique_decisions"), split)
                    if decided["decision"] != "argmax":
                        env["DECISION"] = decided["decision"]
                    if decided["antisymmetric"]:
                        env["ANTISYMMETRIC"] = "1"
                    jobs.append({"split": split, "families": rec["families"], "model_dir": model_dir, "script": "run_model.slurm",
                                 "array": "0", "env": env, "id": ctx.executor.submit("run_model.slurm", "0", env)})
                break
            except NeedsLogin as exc:
                jobs = []
                interrupt({"type": "needs_login", "message": f"Cluster SSH connection expired: {exc}. Log in, then resume."})
        return {"final_jobs": jobs, "final_done": False, "log": _log(state, "train_final", models=[(j["split"], j["families"]) for j in jobs])}

    def collect_final(state: AgentState) -> dict:
        if state.get("final_done"):
            return {}
        try:
            jobs, verdict = _poll(state["final_jobs"], "run_model.slurm")
        except NeedsLogin as exc:
            return {"wait_reason": {"type": "needs_login", "message": str(exc)}}
        counts = verdict["counts"]
        if verdict["waiting"]:
            return {"final_jobs": jobs, "wait_reason": {"type": "waiting_for_final_models", "status": counts}}
        if verdict["failed"] and not state.get("failures_accepted", {}).get("final_models"):
            return {"final_jobs": jobs, "wait_reason": {"type": "jobs_failed", "stage": "final_models", "status": counts,
                                                        "failed": verdict["failed"][:20]}}
        failed_ids = {f["job"] for f in verdict["failed"]}
        models = {j["split"]: {"model_dir": j["model_dir"], "families": j["families"], "ok": j["id"] not in failed_ids}
                  for j in jobs}
        return {"final_jobs": jobs, "final_models": models, "final_done": True, "log": _log(state, "collect_final", job_status=counts)}

    def wait_final(state: AgentState) -> dict:
        return _pause(state)

    def predict_plan(state: AgentState) -> dict:
        """Prediction mode: features of the final model's families for the new data, nothing is selected or trained."""
        model = cfg["model"]
        protocol = {"mode": "predict", "featurize": {"families": model["families"]}, "model_dir": model["remote_dir"],
                    "registered_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        protocol["registration_hash"] = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:16]
        return {"protocol": protocol, "protocol_approved": True, "log": _log(state, "predict_plan", model=model["remote_dir"])}

    def predict_submit(state: AgentState) -> dict:
        if state.get("prediction_jobs"):
            return {}
        jobs = []
        while True:
            try:
                for name, ds in _to_featurize(state).items():
                    out = _remote(f"predictions/{name}.tsv")
                    env = {"MODE": "predict", "PREPARED": _remote(f"prepared/{name}"), "FEATURE_DIR": _remote(f"features/{name}"),
                           "DATASET": name, "MODEL_DIR": state["protocol"]["model_dir"], "OUT": out}
                    jobs.append({"dataset": name, "out": out, "script": "run_model.slurm", "array": "0", "env": env,
                                 "id": ctx.executor.submit("run_model.slurm", "0", env)})
                break
            except NeedsLogin as exc:
                jobs = []
                interrupt({"type": "needs_login", "message": f"Cluster SSH connection expired: {exc}. Log in, then resume."})
        return {"prediction_jobs": jobs, "predictions_done": False, "log": _log(state, "predict_submit", jobs=[j["id"] for j in jobs])}

    def collect_predictions(state: AgentState) -> dict:
        try:
            jobs, verdict = _poll(state["prediction_jobs"], "run_model.slurm")
            if verdict["waiting"]:
                return {"prediction_jobs": jobs, "wait_reason": {"type": "waiting_for_predictions", "status": verdict["counts"]}}
            if verdict["failed"] and not state.get("failures_accepted", {}).get("predictions"):
                return {"prediction_jobs": jobs, "wait_reason": {"type": "jobs_failed", "stage": "predictions", "status": verdict["counts"],
                                                                 "failed": verdict["failed"][:20]}}
            local = Path(cfg["runs_dir"]) / state["protocol"]["registration_hash"] / "predictions"
            ctx.executor.fetch(f"{cfg.get('remote_prefix', 'output')}/predictions", local)
        except NeedsLogin as exc:
            return {"wait_reason": {"type": "needs_login", "message": str(exc)}}
        predictions = {}
        for j in state["prediction_jobs"]:
            path = local / Path(j["out"]).name
            if path.exists():
                with open(path, encoding="utf-8") as handle:
                    rows = list(csv.DictReader(handle, delimiter="\t"))
                predictions[j["dataset"]] = {"path": str(path), "rows": len(rows), "predicted": sum(bool(r["prediction"]) for r in rows)}
        return {"predictions": predictions, "predictions_done": True, "log": _log(state, "collect_predictions", predictions=predictions)}

    def wait_predictions(state: AgentState) -> dict:
        # A separate node, so every visit pauses again (resumed interrupts inside one node are skipped).
        return _pause(state)

    def review(state: AgentState) -> dict:
        flags = ctx.llm.review(ctx.vault.llm_view(state.get("results", {})), state["protocol"], state.get("selection", {}))
        flags += evaluation.validation_flags(state.get("validation", {}))
        follow_ups = [{"description": f"[exploratory] investigate {f['type']} at {f['where']}: {f['message']}"}
                      for f in flags if f["type"] == "suspected_bug"]
        proposals = {}
        if state.get("selection"):   # the feedback step: what to try next, for people to decide
            compact = {k: {x: v.get(x) for x in ("level", "split", "metric", "final_score_mean", "selection_frequency")}
                       for k, v in state["selection"].items()}
            proposals = ctx.llm.propose_next(_task_card(state), {
                "selection": compact, "recommended": {k: v.get("families") for k, v in state.get("validation_plan", {}).get("scenarios", {}).items()},
                "validation": ctx.vault.llm_view(state.get("validation", {})), "predictions_vs_results": state.get("hypothesis_check", []),
                "review_flags": flags, "candidate_cards": _unit_cards()})
        cards = _propose_cards(state, flags, proposals) if cfg.get("allow_card_proposals") else {}
        return {"review_flags": flags, "follow_ups": follow_ups, "proposals": proposals, "card_proposals": cards,
                "log": _log(state, "review", flags=len(flags), proposals=bool(proposals),
                            cards={"accepted": len(cards.get("accepted", [])), "refused": len(cards.get("refused", []))})}

    def _propose_cards(state: AgentState, flags: list, proposals: dict) -> dict:
        """Phase G: cards this run suggests. Code refuses any whose conditions it cannot evaluate; the rest wait in
        <runs_dir>/proposed_cards.json for a person (cli approve-card)."""
        facts = (state.get("protocol", {}).get("knowledge") or {}).get("facts", {})
        context = {"task": state.get("task"), "facts": facts,
                   "techniques_checked": state.get("technique_decisions", {}),
                   "repairs": [{k: r.get(k) for k in ("status", "finding", "what_it_changes")} for r in state.get("repairs", [])],
                   "data_findings": [{k: f.get(k) for k in ("check", "dataset", "severity", "message")} for f in state.get("findings", [])],
                   "recommended": {k: v.get("families") for k, v in state.get("validation_plan", {}).get("scenarios", {}).items()},
                   "validation": ctx.vault.llm_view(state.get("validation", {})), "review_flags": flags,
                   "next_steps": proposals,
                   # the whole cards, not just their names: a proposal that repeats one already in use is wasted
                   "existing_pitfalls": [{k: p.get(k) for k in ("id", "title", "description", "detect", "repair")}
                                         for p in ctx.memory.pitfalls()],
                   "existing_techniques": [{k: t.get(k) for k in ("id", "title", "kind", "rationale", "applies_if", "action")}
                                           for t in ctx.memory.technique_cards()]}
        try:
            answer = ctx.llm.propose_cards(context, card_proposals.SCHEMA) or {}
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {str(exc)[:200]}", "accepted": [], "refused": []}
        reviewed = card_proposals.review(answer, ctx.memory.pitfalls(), ctx.memory.technique_cards(), facts)
        if reviewed["accepted"] or reviewed["refused"]:
            reviewed["file"] = str(card_proposals.write(cfg["runs_dir"], state["protocol"]["registration_hash"], reviewed))
        return reviewed

    def report(state: AgentState) -> dict:
        path = Path(cfg["runs_dir"]) / state["protocol"]["registration_hash"] / "report.md"
        path.write_text(ctx.llm.write_report(state))
        return {"report_path": str(path), "status": "done", "log": _log(state, "report", path=str(path))}

    graph = StateGraph(AgentState)
    for name, fn in [("prepare", prepare), ("curate", curate), ("qc_gate", qc_gate), ("plan", plan), ("approve", approve),
                     ("featurize", featurize), ("collect_features", collect_features), ("wait_features", wait_features),
                     ("feature_gate", feature_gate), ("check_techniques", check_techniques), ("collect_techniques", collect_techniques),
                     ("wait_techniques", wait_techniques),
                     ("submit", submit), ("collect", collect), ("wait", wait), ("recommend", recommend),
                     ("submit_validation", submit_validation), ("collect_validation", collect_validation),
                     ("wait_validation", wait_validation), ("train_final", train_final), ("collect_final", collect_final),
                     ("wait_final", wait_final), ("predict_plan", predict_plan), ("predict_submit", predict_submit),
                     ("collect_predictions", collect_predictions), ("wait_predictions", wait_predictions),
                     ("review", review), ("report", report), ("draft_specs", draft_specs), ("review_specs", review_specs)]:
        graph.add_node(name, fn)
    # datasets given as a raw table and a statement: drafted specs, settled by a person when the checks cannot
    specs_settled = lambda s: all(r["status"] == "ok" for r in (s.get("spec_drafts") or {}).values())
    graph.add_edge(START, "draft_specs")
    graph.add_conditional_edges("draft_specs", lambda s: "prepare" if specs_settled(s) else "review_specs", ["prepare", "review_specs"])
    graph.add_conditional_edges("review_specs", lambda s: "prepare" if specs_settled(s) else "review_specs", ["prepare", "review_specs"])
    graph.add_edge("prepare", "curate")
    graph.add_edge("curate", "qc_gate")
    predict_mode = cfg.get("mode") == "predict"
    graph.add_conditional_edges("qc_gate", lambda s: (("predict_plan" if predict_mode else "plan") if s.get("gate_passed") else END),
                                ["plan", "predict_plan", END])
    graph.add_edge("predict_plan", "featurize")
    graph.add_edge("plan", "approve")
    graph.add_conditional_edges("approve", lambda s: "featurize" if s.get("protocol_approved") else END, ["featurize", END])
    # features for prepared datasets: stages of cluster jobs, then checks of the assembled matrices
    graph.add_edge("featurize", "collect_features")
    graph.add_conditional_edges("collect_features", lambda s: "feature_gate" if s.get("features_done") else
                                ("featurize" if s.get("feature_next") == "featurize" else "wait_features"),
                                ["feature_gate", "featurize", "wait_features"])
    graph.add_conditional_edges("wait_features", lambda s: END if s.get("status", "").startswith("stopped") else "collect_features",
                                ["collect_features", END])
    graph.add_conditional_edges("feature_gate", lambda s: END if s.get("status", "").startswith("stopped")
                                else ("predict_submit" if predict_mode else "check_techniques"), ["check_techniques", "predict_submit", END])
    graph.add_edge("check_techniques", "collect_techniques")
    graph.add_conditional_edges("collect_techniques", lambda s: "submit" if s.get("techniques_done") else "wait_techniques",
                                ["submit", "wait_techniques"])
    graph.add_conditional_edges("wait_techniques", lambda s: END if s.get("status", "").startswith("stopped") else "collect_techniques",
                                ["collect_techniques", END])
    graph.add_edge("predict_submit", "collect_predictions")
    graph.add_conditional_edges("collect_predictions", lambda s: "report" if s.get("predictions_done") else "wait_predictions",
                                ["report", "wait_predictions"])
    graph.add_edge("wait_predictions", "collect_predictions")
    graph.add_edge("submit", "collect")
    graph.add_conditional_edges("collect", lambda s: "recommend" if s.get("jobs_done") else "wait", ["recommend", "wait"])
    graph.add_edge("wait", "collect")
    # recommended combinations are checked on fixed folds and external sets before the review
    graph.add_conditional_edges("recommend", lambda s: "submit_validation" if s["validation_plan"].get("evaluations") else "train_final",
                                ["submit_validation", "train_final"])
    graph.add_edge("submit_validation", "collect_validation")
    graph.add_conditional_edges("collect_validation", lambda s: "train_final" if s.get("validation_done")
                                else ("collect_validation" if s.get("validation_poll_now") else "wait_validation"),
                                ["train_final", "collect_validation", "wait_validation"])
    graph.add_edge("train_final", "collect_final")
    graph.add_conditional_edges("collect_final", lambda s: "review" if s.get("final_done") else "wait_final", ["review", "wait_final"])
    graph.add_edge("wait_final", "collect_final")
    graph.add_edge("wait_validation", "collect_validation")
    graph.add_edge("review", "report")
    graph.add_edge("report", END)
    return graph.compile(checkpointer=checkpointer)
