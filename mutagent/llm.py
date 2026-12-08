"""LLM interface and a rule-based placeholder used until a real model is connected.

Whatever model is plugged in, its outputs are validated here: a decision must use one of
ALLOWED_ACTIONS, and editing code is not among them (a needed code change becomes a ticket for people).
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Protocol

from .state import AgentState, Decision, Finding

ALLOWED_ACTIONS = (
    "accept",             # finding is understood and harmless; keep going
    "exclude_rows",       # drop the affected rows and record why
    "flag_for_human",     # stop at the gate until a person decides
    "rerun_tool",         # repeat a deterministic tool (e.g. after a transient failure)
    "propose_code_fix",   # write a diagnosis and a proposed fix; people make the change
)

# Checks whose blocking findings point at the feature code itself rather than at individual rows.
CODE_LEVEL_CHECKS = {"far_atom_invariance", "reproduction", "prediction_sanity"}


METRIC_LABEL = {"pearson": "Pearson", "spearman": "Spearman", "balanced_accuracy": "balanced accuracy"}


class LLM(Protocol):
    def decide_findings(self, findings: list[Finding], pitfalls: list[dict]) -> list[Decision]: ...
    def draft_protocol(self, task: str, template: dict, priors: list[dict], budget: dict) -> dict: ...
    def review(self, results: dict, protocol: dict, selection: dict) -> list[dict]: ...
    def predict_relevance(self, task: dict, units: dict[str, list[str]], cards: dict[str, dict]) -> dict: ...
    def propose_next(self, task: dict, context: dict) -> dict: ...
    def draft_spec(self, prompt: str, schema: dict) -> dict: ...
    def write_repair(self, finding: dict, rows: list[dict], context: dict) -> dict: ...
    def propose_cards(self, context: dict, schema: dict) -> dict: ...
    def write_report(self, state: AgentState) -> str: ...


def candidate_families(protocol: dict) -> list[str]:
    """The families the selection chooses from (family level), else the protocol's family list."""
    for level in protocol.get("selection", {}).get("levels", []):
        if level.get("level") == "family":
            return list(level["candidates"])
    return list(protocol.get("families", []))


SCENARIOS = {"cluster": "new proteins (40% sequence-identity clusters kept apart)", "random": "proteins seen in training (random split)"}

# How a task's report names its two scenarios when they are not two sets of proteins. A ProteinGym scan is one protein
# held out position by position (protocols/fitness.json), and its intervals resample positions, so the report
# says so; the selection keys and flags in the state keep the shared wording, and other tasks' reports are unchanged.
REPORT_WORDING = {
    "fitness": {"splits": {"cluster": "unseen positions", "random": "seen positions"},
                "phrases": {"new protein families (40% identity clusters)": "unseen positions (mutated positions held out)",
                            "seen proteins (random split)": "seen positions (random split)",
                            "| Pearson | 95% CI (protein bootstrap) |": "| Spearman | 95% CI (position bootstrap) |"}},
}


def reworded(text: str, wording: dict) -> str:
    """The report's text in the task's own scenario names (REPORT_WORDING); unchanged for a task without any."""
    for old, new in wording.get("phrases", {}).items():
        text = text.replace(old, new)
    return text


def validate_decisions(decisions: list[Decision], n_findings: int) -> list[Decision]:
    """Reject anything outside the allowed action list; code changes always need people."""
    for d in decisions:
        if d.get("action") not in ALLOWED_ACTIONS:
            raise ValueError(f"action {d.get('action')!r} is not allowed")
        if not 0 <= d.get("finding", -1) < n_findings:
            raise ValueError(f"decision refers to unknown finding {d.get('finding')}")
        if d["action"] in ("propose_code_fix", "flag_for_human"):
            d["requires_human"] = True
    return decisions


class PlaceholderLLM:
    """Deterministic stand-in for the LLM, so the graph, gates and tools can be tested end to end."""

    def decide_findings(self, findings: list[Finding], pitfalls: list[dict]) -> list[Decision]:
        known = {p["id"]: p for p in pitfalls}
        decisions: list[Decision] = []
        for i, f in enumerate(findings):
            pitfall = known.get(f.get("pitfall_id", ""))
            hint = f" Known pitfall: {pitfall['title']}." if pitfall else ""
            if f["severity"] == "block" and f["check"] in CODE_LEVEL_CHECKS:
                action, why = "propose_code_fix", f"{f['message']}{hint} Needs a change in the feature code."
            elif f["severity"] == "block":
                action, why = "flag_for_human", f"{f['message']}{hint}"
            elif f["severity"] == "warn" and f["check"] == "mapping":
                action, why = "exclude_rows", f"{f['message']} Rows cannot be featurized; excluded with reason."
            else:
                action, why = "accept", f"{f['message']}{hint}"
            decisions.append({"finding": i, "action": action, "rationale": why, "decided_by": "llm"})
        return decisions

    def draft_protocol(self, task: str, template: dict, priors: list[dict], budget: dict) -> dict:
        protocol = copy.deepcopy(template)
        protocol["task"] = task
        # Priors only change the order in which families are tried, never which ones are kept.
        families = candidate_families(protocol)
        order = [p["family"] for p in sorted(priors, key=lambda p: -p.get("score", 0)) if p["family"] in families]
        protocol["family_order"] = order + [f for f in families if f not in order]
        protocol["budget"] = budget
        return protocol

    def predict_relevance(self, task: dict, units: dict[str, list[str]], cards: dict[str, dict]) -> dict:
        return {}   # rules make no predictions; a language model does (see GuardedLLM)

    def propose_next(self, task: dict, context: dict) -> dict:
        return {}

    def draft_spec(self, prompt: str, schema: dict) -> dict:
        return {}   # rules cannot read a new table; a language model drafts (tools/spec_draft.py), a person otherwise

    def write_repair(self, finding: dict, rows: list[dict], context: dict) -> dict:
        return {}   # the rules repair only what tools/repair.py knows; a language model writes the rest

    def propose_cards(self, context: dict, schema: dict) -> dict:
        return {}   # the rules propose no knowledge; a language model does (tools/card_proposals.py)

    def review(self, results: dict, protocol: dict, selection: dict | None = None) -> list[dict]:
        flags = []
        for level, s in (selection or {}).items():
            if s.get("exploratory"):
                flags.append({"type": "exploratory_result", "where": level,
                              "message": "post-hoc stop rule; report separately from the pre-registered selection"})
            for fam, freq in s["selection_frequency"].items():
                if 0.3 <= freq <= 0.7:
                    flags.append({"type": "unstable_selection", "where": f"{level}:{fam}",
                                  "message": f"selected in {freq:.0%} of outer folds; report it as uncertain"})
        if selection and protocol.get("selection", {}).get("costs_have_estimates", True):
            flags.append({"type": "estimated_costs", "where": "cost table",
                          "message": "some costs are estimates; budget curves change once they are measured"})
        for key, r in results.items():
            if r.get("max_abs_prediction", 0) > 50:
                flags.append({"type": "suspected_bug", "where": key,
                              "message": f"predictions up to {r['max_abs_prediction']:.3g}; check scaling and inputs"})
            if r.get("pearson") is not None and r["pearson"] < 0.1:
                flags.append({"type": "suspected_bug", "where": key, "message": f"Pearson {r['pearson']:.3f} is near zero"})
        for fs in {k.split("|")[0] for k in results}:
            rnd, grp = results.get(f"{fs}|random"), results.get(f"{fs}|protein")
            if rnd and grp and rnd["pearson"] - grp["pearson"] > 0.1:
                flags.append({"type": "seen_protein_gap", "where": fs,
                              "message": f"random {rnd['pearson']:.3f} vs protein split {grp['pearson']:.3f}: "
                                         "random CV rewards recognising proteins"})
        return flags

    def write_report(self, state: AgentState) -> str:
        lines = [f"# MutAgent run report: {state.get('task', '?')}", "", "## Data checks", ""]
        wording = REPORT_WORDING.get(state.get("protocol", {}).get("task", state.get("task")), {})
        for f, d in zip(state.get("findings", []), state.get("decisions", [])):
            lines.append(f"- [{f['severity']}] {f['dataset']} / {f['check']}: {f['message']} -> {d['action']} ({d.get('decided_by')})")
        if state.get("tickets"):
            lines += ["", "## Code-change tickets for the team", ""]
            lines += [f"- {t['title']}: {t['proposal']}" for t in state["tickets"]]
        knowledge = state.get("protocol", {}).get("knowledge")
        if knowledge:
            from .tools.techniques import summary_lines
            lines += ["", "## Knowledge cards used", "", f"Knowledge version {knowledge['version']} (mutagent/knowledge).", ""]
            lines += [f"- {line}" for line in summary_lines(knowledge.get("techniques", []))]
            lines += [f"- test {name}: primary scenario = {SCENARIOS.get(s, s)}" for name, s in knowledge.get("scenarios", {}).items()]
        if state.get("technique_decisions"):
            lines += ["", "## Technique check (training rows, all candidate families, before selection)", "",
                      "| technique | scenario | change with the technique | 95% CI | adopted |", "|---|---|---|---|---|"]
            for t, by_split in state["technique_decisions"].items():
                for split, d in by_split.items():
                    lines.append(f"| {t} ({d['kind']}) | {split} | {d['difference']:+.3f} | [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}] | "
                                 f"{'yes' if d['adopted'] else 'no'} |")
        lines += ["", "## Results (aggregate only)", "",
                  reworded("| feature set | evaluation | Pearson | 95% CI (protein bootstrap) |", wording), "|---|---|---|---|"]
        for key, r in sorted(state.get("results", {}).items()):
            fs, ev = key.split("|")
            ci = f"[{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]" if r.get("ci") else "-"
            lines.append(f"| {fs} | {ev} | {r['pearson']:.3f} | {ci} |")
        for level, s in state.get("selection", {}).items():
            score = s.get("final_score_mean", s.get("final_pearson_mean"))
            label = METRIC_LABEL.get(s.get("metric", "pearson"), s.get("metric", "score"))
            final = "n/a" if score is None else f"{score:.3f}"
            lines += ["", f"## Nested cost-aware selection: {reworded(level, wording)} level ({s['repeats']} repeats)", ""]
            if s.get("exploratory"):
                lines += ["> Exploratory analysis: this stop rule was added after the pre-registered results were seen; "
                          "it does not replace the main result.", ""]
            lines += [f"Outer-fold {label} of the selected sets: {final}", "", "| unit | selected in |", "|---|---|"]
            lines += [f"| {fam} | {freq:.0%} of outer folds |" for fam, freq in s["selection_frequency"].items()]
            lines += ["", f"| budget (s per mutation) | {label} |", "|---|---|"]
            for p in s["budget_curve_mean"]:
                point = p.get("score", p.get("pearson"))
                value = "n/a (some folds have no affordable unit)" if point is None else format(point, ".3f")
                lines.append(f"| {p['budget_s_per_mutation']:g} | {value} |")
        for split, rec in state.get("validation_plan", {}).get("scenarios", {}).items():
            named = f" ({wording['splits'][split]})" if split in wording.get("splits", {}) else ""
            lines += ["", f"## Recommended combination: {split} split{named}", "", f"Rule: {rec['rule']}.", "",
                      f"Recommended: {' + '.join(rec['families']) or '(none)'}", "",
                      "| unit | selected in | representative | members |", "|---|---|---|---|"]
            for u in rec["units"]:
                members = ", ".join(f"{f} {p:.0%}" for f, p in u["members"].items())
                lines.append(f"| {u['unit']}{' (recommended)' if u['recommended'] else ''} | {u['frequency']:.0%} | {u['representative']} | {members} |")
            settled = [b for b in state.get("validation_plan", {}).get("borderline", []) if b["split"] == split]
            levels = [b for b in settled if b.get("levels")]
            if levels:
                lines += ["", "Selection level, settled on the training rows (both recommendations cross-validated "
                              "there; the higher score wins):", ""]
                lines += ["- " + ", ".join(f"{lv}: {sc:.3f}" if sc is not None else f"{lv}: n/a"
                                            for lv, sc in b["levels"].items())
                          + f" -> {b['unit'].split(':')[-1] if b['in_recommendation'] else rec.get('level', 'family')}"
                          for b in levels]
            settled = [b for b in settled if b.get("ci")]
            if settled:
                lines += ["", "Borderline units (selected in 40-60% of outer folds), settled on the training rows "
                              "(paired CV gain with the unit, kept when the 95% CI is above 0):", ""]
                lines += [f"- {b['unit']} ({b['family']}): {b['gain_with_unit']:+.3f} [{b['ci'][0]:+.3f}, {b['ci'][1]:+.3f}] -> "
                          f"{'in' if b['in_recommendation'] else 'out'}" for b in settled]
                if rec.get("selected_families") and rec["selected_families"] != rec["families"]:
                    lines += ["", f"Final recommendation: {' + '.join(rec['families'])}"]
        if state.get("repairs"):
            lines += ["", "## Repair programs written for this run", "",
                      "Each ran in a sandbox on a copy of the table; a repair was kept only when the checks passed "
                      "(labels unchanged, no invented rows, at most 2% dropped, the problem gone afterwards).", "",
                      "| finding | outcome | what it changed |", "|---|---|---|"]
            for r in state["repairs"]:
                changed = (", ".join(f"{k} in {n} rows" for k, n in (r.get("fields_changed") or {}).items())
                           or r.get("reason", "")[:120] or "-")
                lines.append(f"| {r.get('finding', '')[:90]} | {r['status']} | {changed[:120]} |")
            kept = [r for r in state["repairs"] if r["status"] == "repaired"]
            if kept:
                lines += ["", "The programs are recorded as proposed; a person reads one before it is used again: "
                              + ", ".join(r["program_id"] for r in kept)]
        cards = state.get("card_proposals") or {}
        if cards.get("accepted") or cards.get("refused"):
            lines += ["", "## Knowledge cards this run proposes (nothing is in use until a person approves it)", ""]
            for c in cards.get("accepted", []):
                lines.append(f"- [{c['type']}] **{c['id']}**: {c.get('title', '')} - "
                             f"{(c.get('description') or c.get('rationale', ''))[:200]}")
            for c in cards.get("refused", []):
                lines.append(f"- [refused by the checks] {c.get('id')}: {'; '.join(c.get('problems', []))[:160]}")
            if cards.get("file"):
                lines += ["", f"Waiting in {cards['file']} (`python -m mutagent.cli cards --config ...`)."]
        if state.get("validation"):
            first = next((v for e in state["validation"].values() for v in e.values()), {})
            label = METRIC_LABEL.get(first.get("metric", "pearson"), first.get("metric", "score"))
            lines += ["", "## Validation of the recommended combinations (fixed folds and external tests)", "",
                      f"| evaluation | feature set | role | {label} | 95% CI | difference to baseline (95% CI) |", "|---|---|---|---|---|---|"]
            for where, entry in state["validation"].items():
                for fs, v in entry.items():
                    diff = "; ".join(f"{d['difference']:+.3f} ({d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}) vs {b}"
                                     for b, d in v.get("vs_baseline", {}).items()) or "-"
                    lines.append(f"| {where} | {fs} | {v['role']} | {v.get('score', v.get('pearson')):.3f} | "
                                 f"[{v['ci'][0]:.3f}, {v['ci'][1]:.3f}] | {diff} |")
            anti = [(where, fs, v["antisymmetry"]) for where, entry in state["validation"].items() for fs, v in entry.items()
                    if v.get("antisymmetry")]
            if anti:
                lines += ["", "Test sets scored in both directions (models trained with reverse mutations):", "",
                          "| test | feature set | forward | reverse | total | r(forward, reverse) | <delta> |", "|---|---|---|---|---|---|---|"]
                lines += [f"| {w} | {fs} | {a['forward']:.3f} | {a['reverse']:.3f} | {a['total']:.3f} | {a['r_fr']:+.2f} | {a['delta']:+.2f} |"
                          for w, fs, a in anti]
        if state.get("final_models"):
            lines += ["", "## Final models (trained on every usable training row)", "", "| scenario | families | model folder | trained |", "|---|---|---|---|"]
            lines += [f"| {k} | {' + '.join(v['families'])} | {v['model_dir']} | {'yes' if v['ok'] else 'FAILED'} |"
                      for k, v in state["final_models"].items()]
        if state.get("predictions"):
            lines += ["", "## Predictions", "", "| dataset | rows | predicted | table |", "|---|---|---|---|"]
            lines += [f"| {k} | {v['rows']} | {v['predicted']} | {v['path']} |" for k, v in state["predictions"].items()]
        if state.get("review_flags"):
            lines += ["", "## Review flags", ""] + [f"- {f['type']} ({reworded(f['where'], wording)}): {reworded(f['message'], wording)}"
                                                    for f in state["review_flags"]]
        if state.get("follow_ups"):
            lines += ["", "## Proposed follow-ups (exploratory, need approval)", ""] + [f"- {x['description']}" for x in state["follow_ups"]]
        hyp = state.get("protocol", {}).get("hypotheses")
        if hyp:
            lines += ["", f"## Predictions sealed with the protocol before selection ({hyp.get('model')}), checked against the results", "",
                      hyp.get("summary", ""), "", "| unit | scenario | predicted | selected in | agrees | reason given |", "|---|---|---|---|---|---|"]
            for c in state.get("hypothesis_check", []):
                freq = "-" if c["frequency"] is None else f"{c['frequency']:.0%}"
                agree = {True: "yes", False: "no", None: "-"}[c["agrees"]]
                lines.append(f"| {c['unit']} | {c['scenario']} | {c['expected']} | {freq} | {agree} | {c['reason']} |")
        proposals = state.get("proposals") or {}
        if proposals.get("experiments") or proposals.get("descriptors"):
            lines += ["", f"## Proposed next steps ({proposals.get('model')}; for people to decide, nothing was run)", ""]
            lines += [f"- Experiment: {e['title']} -- {e['change']} ({e['reason']})" for e in proposals.get("experiments", [])]
            lines += [f"- New descriptor: {d['name']} -- {d['encodes']}; why: {d['why']}; how: {d['how_to_compute']}"
                      for d in proposals.get("descriptors", [])]
        return "\n".join(lines) + "\n"


def summarize_for_llm(value: Any, limit: int = 2000) -> str:
    """Keep what is sent to a real LLM short; the state holds summaries, not raw logs."""
    text = str(value)
    return text if len(text) <= limit else text[:limit] + " ...[truncated]"


SYSTEM = ("You assist a pre-registered benchmark of descriptors for protein mutation-effect prediction. Numbers decide "
          "which features are kept; you explain, check and plan. You never change the feature-computation code, the "
          "protocol once it is sealed, or any measured label or result. You may repair how the input data is written "
          "when you are asked for a repair program: it runs on a copy in a sandbox and code checks what it changed, "
          "so write the repair rather than declining one the rows do settle. Be concise and concrete, and say when "
          "evidence is weak.")


PROVIDERS = {"anthropic": ("ANTHROPIC_API_KEY", "anthropic-api-key"), "openai": ("OPENAI_API_KEY", "openai-api-key")}


KEY_DIR = Path(os.environ.get("MUTAGENT_KEY_DIR", "~/.config/mutagent")).expanduser()


def api_key(provider: str = "openai") -> str | None:
    """The provider's API key, never printed or written anywhere: its environment variable if set; else a private key
    file <KEY_DIR>/<item> (Linux / clusters; it must be readable by its owner only, chmod 600, or it is refused); else
    the macOS Keychain item named in PROVIDERS (added with `security add-generic-password -a "$USER" -s <item> -w`)."""
    variable, service = PROVIDERS[provider]
    if os.environ.get(variable):
        return os.environ[variable]
    path = KEY_DIR / service
    if path.exists():
        if path.stat().st_mode & 0o077:
            raise PermissionError(f"{path} can be read by other users; run: chmod 600 {path}")
        return path.read_text().strip() or None
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.run(["security", "find-generic-password", "-s", service, "-w"],
                             capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() or None if out.returncode == 0 else None


def _require_key(provider: str) -> str:
    key = api_key(provider)
    if not key:
        variable, service = PROVIDERS[provider]
        raise RuntimeError(f"no {provider} API key: set {variable}, create {KEY_DIR / service} (chmod 600) "
                           f"or add the Keychain item '{service}'")
    return key


class GuardedLLM:
    """A language model behind the same interface as the placeholder, held by the rules. Every answer comes back as a
    forced structured (tool / function) call and is checked against the rule-based placeholder: blocking findings
    cannot be downgraded, the family order must be a permutation of the protocol's families, and the model's review
    notes are added to, never replace, the deterministic flags. Subclasses only implement _ask for their provider.

    An unusable answer normally falls back to the rule-based one. With strict=True (shadow mode) the error is raised
    instead, so the shadow log records a failure rather than an apparent agreement."""

    def __init__(self, model: str, client: Any, max_tokens: int = 2000, strict: bool = False) -> None:
        self.model, self.client, self.max_tokens, self.strict = model, client, max_tokens, strict
        self.base = PlaceholderLLM()

    def _ask(self, prompt: str, tool: str, schema: dict) -> dict:
        raise NotImplementedError

    def decide_findings(self, findings: list[Finding], pitfalls: list[dict]) -> list[Decision]:
        base = self.base.decide_findings(findings, pitfalls)
        if not findings:
            return base
        schema = {"type": "object", "required": ["decisions"], "properties": {"decisions": {"type": "array", "items": {
            "type": "object", "required": ["finding", "action", "rationale"],
            "properties": {"finding": {"type": "integer"}, "action": {"type": "string", "enum": list(ALLOWED_ACTIONS)},
                           "rationale": {"type": "string"}}}}}}
        prompt = ("Data-check findings (index: finding):\n" + "\n".join(f"{i}: {summarize_for_llm(f, 600)}" for i, f in enumerate(findings))
                  + f"\n\nKnown pitfalls:\n{summarize_for_llm(pitfalls, 3000)}\n\nAllowed actions: {', '.join(ALLOWED_ACTIONS)}. "
                  "A problem in the feature code needs propose_code_fix (people make the change). Decide one action per finding.")
        try:
            answer = {d["finding"]: d for d in self._ask(prompt, "finding_decisions", schema)["decisions"]}
        except Exception as exc:   # an unusable answer leaves the rule-based decisions in place
            if self.strict:
                raise
            return [{**d, "rationale": d["rationale"] + f" ({self.model} unavailable: {exc})"} for d in base]
        decisions = []
        for i, (f, b) in enumerate(zip(findings, base)):
            d = answer.get(i)
            if d is None or d["action"] not in ALLOWED_ACTIONS or (f["severity"] == "block" and d["action"] in ("accept", "exclude_rows")):
                decisions.append(b)   # blocking findings always stop for a person
            else:
                decisions.append({"finding": i, "action": d["action"], "rationale": d["rationale"], "decided_by": f"llm:{self.model}"})
        return decisions

    def draft_protocol(self, task: str, template: dict, priors: list[dict], budget: dict) -> dict:
        protocol = self.base.draft_protocol(task, template, priors, budget)
        schema = {"type": "object", "required": ["family_order", "rationale"],
                  "properties": {"family_order": {"type": "array", "items": {"type": "string"}}, "rationale": {"type": "string"}}}
        prompt = (f"Task: {task}. Families: {candidate_families(protocol)}. Priors from earlier tasks (with source datasets): "
                  f"{summarize_for_llm(priors, 3000)}. Propose the order in which families should be tried and explain it. "
                  "The order changes only what is tried first; the selection rule decides what is kept.")
        try:
            answer = self._ask(prompt, "family_order", schema)
        except Exception:
            if self.strict:
                raise
            return protocol
        if sorted(answer["family_order"]) == sorted(candidate_families(protocol)):
            protocol["family_order"], protocol["planning_rationale"] = answer["family_order"], answer["rationale"]
        return protocol

    def review(self, results: dict, protocol: dict, selection: dict | None = None) -> list[dict]:
        flags = self.base.review(results, protocol, selection)
        schema = {"type": "object", "required": ["notes"], "properties": {"notes": {"type": "array", "items": {
            "type": "object", "required": ["where", "message"],
            "properties": {"where": {"type": "string"}, "message": {"type": "string"}}}}}}
        compact = {k: {x: v[x] for x in ("repeats", "metric", "final_score_mean", "final_pearson_mean", "selection_frequency",
                                         "split", "stop_rule") if x in v}
                   for k, v in (selection or {}).items()}
        prompt = (f"Aggregate results: {summarize_for_llm(results, 3000)}\nSelection summaries: {summarize_for_llm(compact, 3000)}\n"
                  f"Rule-based flags already raised: {summarize_for_llm(flags, 2000)}\n"
                  "Add at most five review notes: inconsistencies, weak evidence, or checks a reviewer would ask for.")
        try:
            notes = self._ask(prompt, "review_notes", schema)["notes"][:5]
        except Exception:
            if self.strict:
                raise
            return flags
        return flags + [{"type": "llm_note", "where": n["where"], "message": n["message"]} for n in notes]

    def predict_relevance(self, task: dict, units: dict[str, list[str]], cards: dict[str, dict]) -> dict:
        """Before any result exists: which units the model expects the selection to keep in each scenario, and why.
        The answer is sealed with the protocol and compared with the results afterwards; it never steers selection."""
        all_units = sorted({u for us in units.values() for u in us})
        schema = {"type": "object", "required": ["predictions", "summary"], "properties": {
            "summary": {"type": "string"},
            "predictions": {"type": "array", "items": {"type": "object", "required": ["unit", "scenario", "expected", "reason"], "properties": {
                "unit": {"type": "string", "enum": all_units}, "scenario": {"type": "string", "enum": list(SCENARIOS)},
                "expected": {"type": "string", "enum": ["selected", "not_selected", "uncertain"]}, "reason": {"type": "string"}}}}}}
        described = {u: cards.get(u, {}).get("encodes") or ", ".join(sorted(m for m in (cards.get(u, {}).get("members") or [])))
                     for u in all_units}
        prompt = (f"Prediction task: {summarize_for_llm(task, 1500)}\n"
                  f"Units the forward selection can choose (by level): {units}\nWhat each unit encodes: {summarize_for_llm(described, 6000)}\n"
                  f"Scenarios: {SCENARIOS}. A unit counts as selected when it is chosen in at least half of the outer folds; "
                  "it is chosen only when its gain in grouped inner cross-validation has a 95% CI above zero.\n"
                  "Before seeing any result, predict for every unit and scenario whether it will be selected, with a one-sentence "
                  "physical or statistical reason. Say uncertain where you cannot tell.")
        try:
            answer = self._ask(prompt, "relevance_predictions", schema)
        except Exception:
            if self.strict:
                raise
            return {}
        valid = [p for p in answer.get("predictions", []) if p.get("unit") in all_units and p.get("scenario") in SCENARIOS]
        return {"model": self.model, "made": time.strftime("%Y-%m-%d %H:%M:%S"), "summary": answer.get("summary", ""),
                "predictions": valid}

    def propose_next(self, task: dict, context: dict) -> dict:
        """After the results: concrete next experiments and new descriptors worth adding, for people to decide on."""
        schema = {"type": "object", "required": ["experiments", "descriptors"], "properties": {
            "experiments": {"type": "array", "items": {"type": "object", "required": ["title", "change", "reason"], "properties": {
                "title": {"type": "string"}, "change": {"type": "string"}, "reason": {"type": "string"}}}},
            "descriptors": {"type": "array", "items": {"type": "object", "required": ["name", "encodes", "why", "how_to_compute"], "properties": {
                "name": {"type": "string"}, "encodes": {"type": "string"}, "why": {"type": "string"}, "how_to_compute": {"type": "string"}}}}}}
        prompt = (f"Prediction task: {summarize_for_llm(task, 1500)}\nResults of this run: {summarize_for_llm(context, 9000)}\n"
                  "Propose at most three next experiments (what to change in the protocol and why) and at most three new "
                  "descriptor families that the physics of this task suggests and the current families lack (what each encodes, "
                  "why it should help, how to compute it). New descriptors would enter the same pre-registered selection; "
                  "nothing you propose is run without people approving it.")
        try:
            answer = self._ask(prompt, "next_steps", schema)
        except Exception:
            if self.strict:
                raise
            return {}
        return {"model": self.model, "experiments": answer.get("experiments", [])[:3], "descriptors": answer.get("descriptors", [])[:3]}

    def draft_spec(self, prompt: str, schema: dict) -> dict:
        """A dataset spec for a new table (tools/spec_draft.py builds the prompt and checks every answer against the
        whole table); errors are raised, so the drafting loop can stop for a person."""
        return self._ask(prompt, "dataset_spec", schema)

    REPAIR_SCHEMA = {"type": "object", "required": ["program", "explanation", "what_it_changes"], "properties": {
        "program": {"type": "string", "description": "a Python file defining repair(table, context) -> list of rows"},
        "explanation": {"type": "string"}, "what_it_changes": {"type": "string"},
        "cannot_fix": {"type": "boolean", "description": "true when this finding cannot be repaired from the rows alone"}}}

    def propose_cards(self, context: dict, schema: dict) -> dict:
        """Pitfall and technique cards this run suggests. They change nothing: code refuses any card whose
        conditions it cannot evaluate, and a person approves the rest (tools/card_proposals.py)."""
        prompt = ("A finished run of the benchmark:\n" + summarize_for_llm(context, 9000) + "\n\n"
                  "The agent's knowledge is in cards. A pitfall card describes a problem, how to detect, repair and "
                  "verify it. A technique card describes a method, the conditions under which it applies (as "
                  "conditions on the run facts listed above, which code evaluates) and what it changes, plus how it "
                  "is checked on the training rows (kind 'theory' is kept unless it harms, 'empirical' needs a "
                  "measured gain, 'rule' always applies).\n"
                  "Propose at most three of each for things this run met that the existing cards do not cover. Read "
                  "those cards first: a card that repeats one already in use, in other words, is refused. Use only "
                  "facts that appear above in applies_if. Propose nothing rather than something vague.")
        return self._ask(prompt, "proposed_cards", schema)

    def write_repair(self, finding: dict, rows: list[dict], context: dict) -> dict:
        """A small program that repairs the rows of one data-check finding. It runs in a sandbox on a copy and its
        result is checked by code (tools/sandbox.py, tools/repair_check.py); nothing here is trusted."""
        prompt = (f"A data check found this problem:\n{summarize_for_llm(finding, 1500)}\n\n"
                  f"Context: {summarize_for_llm(context, 2000)}\n"
                  f"Example rows (the table is a list of dictionaries like these):\n{summarize_for_llm(rows[:8], 2500)}\n\n"
                  "Write a Python file defining repair(table, context) that returns the rows, repaired. Rules checked "
                  "afterwards by code, which refuse the result otherwise: labels are never changed; every returned row "
                  "keeps a row_id of the input; no row is invented or duplicated; protein, chain and residues are not "
                  "rewritten; at most 2% of rows may be dropped. Repair the fields that are wrong and leave the "
                  "'status' column alone: what the repaired fields mean for a row's status is recomputed by the "
                  "agent's own code afterwards. The program gets no network, cannot write files or start other "
                  "programs, and has a few seconds to run. Use only the standard library. Set cannot_fix when the "
                  "rows alone do not contain what the repair would need.")
        return self._ask(prompt, "repair_program", self.REPAIR_SCHEMA)

    def write_report(self, state: AgentState) -> str:
        report = self.base.write_report(state)
        schema = {"type": "object", "required": ["summary"], "properties": {"summary": {"type": "string"}}}
        try:
            summary = self._ask(f"Write a plain-language summary (under 250 words) of this run report:\n{summarize_for_llm(report, 12000)}",
                                "report_summary", schema)["summary"]
        except Exception:
            if self.strict:
                raise
            return report
        return report + f"\n## Plain-language summary (written by {self.model}; numbers above are authoritative)\n\n{summary}\n"




UNSUPPORTED_SCHEMA_KEYS = ("minItems", "maxItems", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
                           "multipleOf", "minLength", "maxLength")


def json_output_schema(schema: dict) -> dict:
    """A tool schema in the subset Claude's structured outputs accept: every object closed (additionalProperties
    false), count, size and range constraints dropped (the rules check answers afterwards), a map (an object whose
    additionalProperties is a schema) written as a list of {key, value} pairs, and a free-form object as a JSON string.
    from_json_output turns an answer back into the shape the original schema describes."""
    if not isinstance(schema, dict):
        return schema
    out = {k: v for k, v in schema.items() if k not in UNSUPPORTED_SCHEMA_KEYS}
    if out.get("type") == "object" and not out.get("properties"):
        extra, note = out.get("additionalProperties"), out.get("description", "")
        if isinstance(extra, dict):
            return {"type": "array", "description": note, "items": {
                "type": "object", "required": ["key", "value"], "additionalProperties": False,
                "properties": {"key": {"type": "string"}, "value": json_output_schema(extra)}}}
        return {"type": "string", "description": f"{note} (a JSON object, written as a string)".strip()}
    if out.get("type") == "object":
        out["properties"] = {k: json_output_schema(v) for k, v in out["properties"].items()}
        out["additionalProperties"] = False
    if isinstance(out.get("items"), dict):
        out["items"] = json_output_schema(out["items"])
    for key in ("anyOf", "allOf"):
        if key in out:
            out[key] = [json_output_schema(s) for s in out[key]]
    return out


def from_json_output(value: Any, schema: dict) -> Any:
    """An answer to json_output_schema(schema) in the shape of schema itself: pairs back into a map, JSON strings back
    into objects."""
    if not isinstance(schema, dict):
        return value
    if schema.get("type") == "object" and not schema.get("properties"):
        extra = schema.get("additionalProperties")
        if isinstance(extra, dict) and isinstance(value, list):
            return {str(p["key"]): from_json_output(p.get("value"), extra) for p in value if isinstance(p, dict) and "key" in p}
        if isinstance(value, str):
            try:
                return json.loads(value)
            except json.JSONDecodeError:
                return value   # left for the rules to refuse
        return value
    if schema.get("type") == "object" and isinstance(value, dict):
        props = schema["properties"]
        return {k: from_json_output(v, props.get(k, {})) for k, v in value.items()}
    if schema.get("type") == "array" and isinstance(value, list):
        return [from_json_output(v, schema.get("items", {})) for v in value]
    return value


class ClaudeLLM(GuardedLLM):
    """Claude (Anthropic Messages API). The answer comes back as structured output (output_config.format with a JSON
    schema): the current models (Opus 5.5, Sonnet 5.5, Fable 5.1) refuse a forced tool call, and the call only ever
    existed to get JSON back. Thinking is adaptive at the given effort (Opus 5.5 would otherwise default to medium).
    No server-side fallback to another model is requested: an answer has to come from the model named, so a refusal
    or a cut-off answer is an error (the rules then decide, or the shadow log records the failure)."""

    def __init__(self, model: str = "claude-opus-5-5", client: Any = None, max_tokens: int = 16000, strict: bool = False,
                 effort: str | None = "high") -> None:
        if client is None:
            import anthropic   # optional dependency, only needed when Claude is used
            client = anthropic.Anthropic(api_key=_require_key("anthropic"))
        super().__init__(model, client, max_tokens, strict)
        self.effort = effort

    def _ask(self, prompt: str, tool: str, schema: dict) -> dict:
        output_config: dict = {"format": {"type": "json_schema", "schema": json_output_schema(schema)}}
        if self.effort:
            output_config["effort"] = self.effort
        response = self.client.messages.create(
            model=self.model, max_tokens=self.max_tokens, system=SYSTEM, output_config=output_config,
            messages=[{"role": "user", "content": f"{prompt}\n\nReturn the {tool.replace('_', ' ')} as JSON."}])
        if response.stop_reason in ("refusal", "max_tokens"):
            details = getattr(response, "stop_details", None)
            raise ValueError(f"{self.model} stopped ({response.stop_reason}"
                             f"{': ' + str(getattr(details, 'category', '')) if details else ''}) before the {tool}")
        text = next((b.text for b in response.content if getattr(b, "type", None) == "text"), None)
        if text is None:
            raise ValueError(f"no {tool} in the response")
        return from_json_output(json.loads(text), schema)


class OpenAILLM(GuardedLLM):
    """An OpenAI model (Responses API, forced function call). The model name comes from the run config. Reasoning models
    (GPT-6 Astra / Sol) accept function tools only through the Responses API, and their reasoning counts against
    max_output_tokens, hence the larger default."""

    def __init__(self, model: str, client: Any = None, max_tokens: int = 16000, strict: bool = False) -> None:
        if not model:
            raise ValueError("an OpenAI model name is needed (config llm.model)")
        if client is None:
            import openai   # optional dependency, only needed when an OpenAI model is used
            client = openai.OpenAI(api_key=_require_key("openai"))
        super().__init__(model, client, max_tokens, strict)

    def _ask(self, prompt: str, tool: str, schema: dict) -> dict:
        response = self.client.responses.create(
            model=self.model, instructions=SYSTEM, input=prompt, max_output_tokens=self.max_tokens,
            tools=[{"type": "function", "name": tool, "description": f"Return the {tool.replace('_', ' ')}.", "parameters": schema}],
            tool_choice={"type": "function", "name": tool})
        for item in response.output or []:
            if getattr(item, "type", None) == "function_call" and item.name == tool:
                return json.loads(item.arguments)
        raise ValueError(f"no {tool} function call in the response (status {getattr(response, 'status', '?')})")


class ShadowLLM:
    """Shadow mode: the rule-based placeholder decides; a language model answers the same questions alongside, and
    both answers go to a JSON-lines log and a section of the report, so the model's judgement can be compared before
    it is trusted. A failing model call (network, key, malformed answer) is logged and never changes or stops the run."""

    def __init__(self, primary: Any, shadow: Any, log_path: str | Path) -> None:
        self.primary, self.shadow, self.log_path = primary, shadow, Path(log_path)

    def _log(self, step: str, primary: Any, shadow: Any = None, error: str | None = None) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "step": step, "rules": primary, "shadow": shadow, "error": error,
                 "model": getattr(self.shadow, "model", None)}
        with open(self.log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, default=str) + "\n")

    def _both(self, step: str, call: str, *args):
        result = getattr(self.primary, call)(*args)
        try:
            self._log(step, result, getattr(self.shadow, call)(*args))
        except Exception as exc:   # the shadow never affects the run
            self._log(step, result, error=f"{type(exc).__name__}: {exc}"[:500])
        return result

    def decide_findings(self, findings: list[Finding], pitfalls: list[dict]) -> list[Decision]:
        return self._both("decide_findings", "decide_findings", findings, pitfalls)

    def draft_protocol(self, task: str, template: dict, priors: list[dict], budget: dict) -> dict:
        return self._both("draft_protocol", "draft_protocol", task, template, priors, budget)

    def review(self, results: dict, protocol: dict, selection: dict | None = None) -> list[dict]:
        return self._both("review", "review", results, protocol, selection)

    def _shadow_answer(self, step: str, call: str, *args):
        """Predictions and proposals decide nothing, so in shadow mode the model's answer is kept (and logged)."""
        try:
            answer = getattr(self.shadow, call)(*args)
            self._log(step, {}, answer)
            return answer
        except Exception as exc:
            self._log(step, {}, error=f"{type(exc).__name__}: {exc}"[:500])
            return getattr(self.primary, call)(*args)

    def predict_relevance(self, task: dict, units: dict[str, list[str]], cards: dict[str, dict]) -> dict:
        return self._shadow_answer("predict_relevance", "predict_relevance", task, units, cards)

    def propose_next(self, task: dict, context: dict) -> dict:
        return self._shadow_answer("propose_next", "propose_next", task, context)

    def draft_spec(self, prompt: str, schema: dict) -> dict:
        """The rules cannot draft a spec, so the model's draft is used; code checks it against the table."""
        return self._shadow_answer("draft_spec", "draft_spec", prompt, schema)

    def write_repair(self, finding: dict, rows: list[dict], context: dict) -> dict:
        """The rules write no programs, so the model's is used; the sandbox and the checks decide whether it is kept."""
        return self._shadow_answer("write_repair", "write_repair", finding, rows, context)

    def propose_cards(self, context: dict, schema: dict) -> dict:
        """Proposals decide nothing, so the model's are kept (and logged); a person approves them."""
        return self._shadow_answer("propose_cards", "propose_cards", context, schema)

    def write_report(self, state: AgentState) -> str:
        return self.primary.write_report(state) + "\n" + shadow_section(self.log_path)


def shadow_section(log_path: str | Path) -> str:
    """Report section comparing the rule-based answers with the shadow model's, one block per logged step. The log
    keeps the model's answer under "shadow" whichever provider gave it; the section names the logged model."""
    path = Path(log_path)
    entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    who = next((e["model"] for e in reversed(entries) if e.get("model")), None) or "Language model"
    lines = [f"## {who} in shadow mode (rules decided; {who}'s answers are for comparison only)", ""]
    if not entries:
        return "\n".join(lines + ["No shadow calls were logged.", ""])
    for e in entries:
        head = f"- {e['time']} {e['step']}"
        if e.get("error"):
            lines.append(f"{head}: {who} failed ({e['error']})")
        elif e["step"] == "decide_findings":
            rules = [d.get("action") for d in e["rules"] or []]
            theirs = [d.get("action") for d in e["shadow"] or []]
            same = sum(a == b for a, b in zip(rules, theirs))
            lines.append(f"{head}: {same} of {len(rules)} actions agree" + (f"; rules {rules}, {who} {theirs}" if same < len(rules) else ""))
        elif e["step"] == "predict_relevance":
            lines.append(f"{head}: {len((e['shadow'] or {}).get('predictions', []))} predictions sealed with the protocol")
        elif e["step"] == "propose_next":
            c = e["shadow"] or {}
            lines.append(f"{head}: {len(c.get('experiments', []))} experiments and {len(c.get('descriptors', []))} descriptors proposed")
        elif e["step"] == "review":
            key = lambda flags: {(f.get("type"), f.get("where")) for f in flags or []}
            extra = sorted(key(e["shadow"]) - key(e["rules"]))
            lines.append(f"{head}: {who} added {len(extra)} flags" + (f": {extra[:6]}" if extra else ""))
        else:
            changed = sorted(k for k in set(e["rules"] or {}) | set(e["shadow"] or {})
                             if (e["rules"] or {}).get(k) != (e["shadow"] or {}).get(k))
            lines.append(f"{head}: fields {who} would change: {changed[:10] or 'none'}")
    return "\n".join(lines + [""])
