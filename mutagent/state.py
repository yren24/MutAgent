"""Short-term memory: the state passed between graph nodes during one run (checkpointed, so a run can pause)."""
from __future__ import annotations

from typing import Any, TypedDict


class Finding(TypedDict, total=False):
    check: str            # name of the QC tool that produced it
    dataset: str
    severity: str         # "block" stops the run at the gate, "warn" is reported, "info" is logged
    message: str
    evidence: dict[str, Any]
    pitfall_id: str       # matching entry of the long-term pitfall catalog, if any


class Decision(TypedDict, total=False):
    finding: int          # index into AgentState["findings"]
    action: str           # one of llm.ALLOWED_ACTIONS
    rationale: str
    requires_human: bool
    decided_by: str       # "llm" or "human"


class AgentState(TypedDict, total=False):
    task: str                         # "stability", "melting_temperature", "fitness", ...
    datasets: dict[str, dict]         # dataset name -> paths and role ("train" or "test")
    spec_drafts: dict[str, dict]      # dataset name -> drafted spec status, questions, checks (tools/spec_draft.py)
    findings: list[Finding]
    decisions: list[Decision]
    card_proposals: dict              # pitfall / technique cards this run proposes, for a person to approve
    repairs: list[dict]               # repair programs written for this run: what was tried, checked and kept
    tickets: list[dict]               # code-change proposals for the human team (the agent never edits code)
    gate_passed: bool
    protocol: dict                    # drafted, then frozen once approved (pre-registration)
    protocol_approved: bool
    feature_stage: int               # index of the feature-job stage being run
    feature_stage_count: int
    feature_failures_accepted: int
    failures_accepted: dict          # stage -> True once a person has accepted its failed jobs
    technique_checks: list           # techniques checked on the training rows before selection
    technique_jobs: list
    technique_decisions: dict        # technique -> scenario -> {adopted, difference, ci, n}
    techniques_done: bool
    validation_phase: str            # "cv" (training rows) then "test" (test sets, opened once)
    validation_poll_now: bool
    hypothesis_check: list[dict]     # the sealed predictions against the selection results
    proposals: dict                  # next experiments and descriptors suggested by the model (people decide)   # stage whose failed jobs a person has reviewed (then the matrix checks decide)
    feature_jobs: list[dict]
    feature_next: str
    features_done: bool
    feature_files: dict              # "<dataset>:<family>" -> local copy of the assembled matrix
    feature_findings: list[Finding]
    jobs: list[dict]
    jobs_done: bool
    wait_reason: dict                 # why the run is paused: jobs still running, or SSH login needed
    results: dict                     # aggregate metrics only; per-row test labels never enter the state
    selection: dict                   # per level: outer-fold score, selection frequency, accuracy vs. budget
    validation_plan: dict             # recommended combination per scenario and the evaluations that check it
    validation_jobs: list[dict]
    validation_done: bool
    validation: dict                  # Pearson, CI and paired difference to the baselines, per evaluation
    data: dict                        # cluster paths of the prepared training / test sets (selection, validation, models)
    final_jobs: list[dict]
    final_done: bool
    final_models: dict                # scenario -> model folder on the cluster and its families
    prediction_jobs: list[dict]
    predictions_done: bool
    predictions: dict                 # dataset -> local prediction table and counts (prediction mode)
    review_flags: list[dict]
    follow_ups: list[dict]            # proposed extra experiments, always marked exploratory
    report_path: str
    status: str
    log: list[dict]                   # one entry per node: what it did and why
