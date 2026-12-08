"""Command line: run a thread from the data to the report, answer a pause, or show where a run stands.

  python -m mutagent.cli run    --config configs/runs/stability.json --thread stability            # one command, automatic
  python -m mutagent.cli run    --config configs/runs/stability.json --thread stability --review   # stop for protocol approval
  python -m mutagent.cli resume --config configs/runs/stability.json --thread stability --answer '{"approved": true}'
  python -m mutagent.cli show   --config configs/runs/stability.json --thread stability
  python -m mutagent.cli draft-spec --config configs/x.json --name S1626 --table data/S1626.xlsx --role train
                                      --statement "dTm in degrees C, Tm(mutant) - Tm(wild type); PDB codes and chains"

`run` continues a thread that already exists (after a stop, a resume, or a crash) and stops only where a person is
needed (runner.py); `resume` answers that one pause, after which `run` carries on. `draft-spec` lets the configured
language model draft a dataset spec for a raw table (tools/spec_draft.py) and writes it to <runs_dir>/specs for review;
a run does the same for datasets given as {"draft": {"table", "statement"}}.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from .graph import AgentContext, build_graph
from .llm import PlaceholderLLM
from .memory import LongTermMemory
from .registry import ExperimentRegistry
from .tools.hpc import DryRunExecutor, SSHExecutor


def make_context(config: dict) -> AgentContext:
    ex = config["executor"]
    if ex["mode"] == "dry_run":
        executor = DryRunExecutor(ex["results_dirs"])
    elif ex["mode"] == "slurm":   # the agent runs on the cluster itself (run_agent.slurm): sbatch / sacct directly
        from .tools.executors import SlurmExecutor
        executor = SlurmExecutor(config["remote_root"])
    elif ex["mode"] == "local":   # one machine without a scheduler
        from .tools.executors import LocalExecutor
        executor = LocalExecutor(config["remote_root"], ex.get("state_dir"), ex.get("parallel", 4))
    else:   # "ssh": a cluster reached over SSH from this computer
        executor = SSHExecutor(ex["host"], ex["control_path"], config["remote_root"])
    llm_cfg = config.get("llm", {"provider": "placeholder"})

    def model_llm(provider: str, strict: bool = False):
        from .llm import ClaudeLLM, OpenAILLM
        if provider == "claude":
            return ClaudeLLM(model=llm_cfg.get("model", "claude-opus-5-5"), strict=strict)
        if provider == "openai":
            return OpenAILLM(model=llm_cfg.get("model", ""), strict=strict)
        raise ValueError(f"unknown llm provider {provider!r}")

    if llm_cfg["provider"] in ("claude", "openai"):
        llm = model_llm(llm_cfg["provider"])
    elif llm_cfg["provider"] == "shadow":   # rules decide; the model's answers are logged next to them
        from pathlib import Path
        from .llm import ShadowLLM
        llm = ShadowLLM(PlaceholderLLM(), model_llm(llm_cfg.get("shadow", "openai"), strict=True),
                        Path(config["runs_dir"]) / "shadow_llm.jsonl")
    else:
        llm = PlaceholderLLM()
    return AgentContext(config=config, llm=llm, executor=executor,
                        memory=LongTermMemory(config["memory_dir"]), registry=ExperimentRegistry(config["registry"]))


def resolve_paths(config: dict) -> dict:
    """Absolute paths for what the jobs read from their own working folder: remote_root when the jobs run on this
    file system (executor slurm or local), and a fitness run's group table, which is copied there."""
    if config.get("executor", {}).get("mode") in ("slurm", "local") and config.get("remote_root"):
        config["remote_root"] = str(Path(config["remote_root"]).expanduser().resolve())
    selection = config.get("protocol_overrides", {}).get("selection", {})
    if selection.get("group_table") and not Path(selection["group_table"]).is_absolute():
        selection["group_table"] = str(Path(selection["group_table"]).resolve())
    return config


def print_result(result: dict) -> None:
    if "__interrupt__" in result:
        for item in result["__interrupt__"]:
            print("PAUSED:", json.dumps(item.value, indent=2, ensure_ascii=False, default=str)[:4000])
    else:
        print("status:", result.get("status"), "| report:", result.get("report_path"))


def draft_spec_command(config: dict, args) -> int:
    """Draft, check and write one spec; 0 when it passed every check, 2 when a person has to settle it."""
    from .tools import spec_draft
    if not (args.name and args.table and args.statement):
        raise SystemExit("draft-spec needs --name, --table and --statement")
    ctx = make_context(config)
    folder = Path(config["runs_dir"]) / "specs"
    folder.mkdir(parents=True, exist_ok=True)
    request = {"name": args.name, "statement": args.statement, "role": args.role,
               "table": str(spec_draft.text_table(args.table, folder)),
               "structures_dir": str(Path(config["runs_dir"]) / "raw_structures" / args.name)}
    result = spec_draft.draft_spec(ctx.llm, request, ctx.memory.task_cards())
    if result["spec"]:
        (folder / f"{args.name}.json").write_text(json.dumps(result["spec"], indent=2, ensure_ascii=False))
    if result.get("task_card"):
        (folder / f"task_card_{result['spec']['task']}.json").write_text(json.dumps(result["task_card"], indent=2, ensure_ascii=False))
    (folder / f"{args.name}_draft_record.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    check = result.get("check") or {}
    print(json.dumps({"status": result["status"], "attempts": len(result["attempts"]), "questions": result["questions"],
                      "settled_by_checks": result.get("settled_by_checks", []), "notes": result.get("notes", []),
                      "errors": check.get("errors"), "warnings": check.get("warnings"), "summary": check.get("summary"),
                      "files": str(folder)}, indent=2, ensure_ascii=False, default=str))
    return 0 if result["status"] == "ok" else 2


def cards_command(config: dict, args) -> int:
    """List the cards runs have proposed, or put one into the knowledge base after a person has read it."""
    from .tools import card_proposals
    path = Path(config["runs_dir"]) / "proposed_cards.json"
    if not path.exists():
        print("no proposed cards in", path)
        return 1
    entries = json.loads(path.read_text())
    waiting = {c["id"]: (run, c) for run in entries for c in run.get("accepted", []) if c.get("status") == "proposed"}
    if args.command == "cards":
        for run, card in waiting.values():
            print(f"[{card['type']}] {card['id']}: {card.get('title', '')}\n    from run {run.get('run')}: "
                  f"{card.get('description') or card.get('rationale', '')}"[:400])
        refused = [(c["id"], c.get("problems")) for run in entries for c in run.get("refused", [])]
        if refused:
            print("\nrefused by the checks:")
            for cid, problems in refused:
                print(f"  {cid}: {'; '.join(problems or [])[:200]}")
        if not waiting:
            print("nothing is waiting for approval")
        return 0
    if not args.card or args.card not in waiting:
        print("give --card with one of:", ", ".join(waiting) or "(nothing waiting)")
        return 1
    run, card = waiting[args.card]
    added = card_proposals.approve(LongTermMemory(config["memory_dir"]), card)
    card["status"] = "approved"
    path.write_text(json.dumps(entries, indent=2, ensure_ascii=False) + "\n")
    print(f"added {added['id']} to {config['memory_dir']}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "resume", "show", "draft-spec", "cards", "approve-card"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--thread", help="run / resume / show: the thread")
    parser.add_argument("--name", help="draft-spec: dataset name")
    parser.add_argument("--table", help="draft-spec: the raw table (csv / tsv / txt / xlsx)")
    parser.add_argument("--statement", help="draft-spec: one or two sentences on what the table holds")
    parser.add_argument("--role", default="train", choices=["train", "test"], help="draft-spec: role of the dataset")
    parser.add_argument("--card", help="approve-card: the id of a proposed card to put into the knowledge base")
    parser.add_argument("--answer", default='{"poll": true}', help="JSON answer for the current pause (never empty: LangGraph treats an empty dict as no answer)")
    parser.add_argument("--review", action="store_true", help="run: stop at protocol approval for a person")
    parser.add_argument("--poll-minutes", type=float, default=10, help="run: minutes between job checks")
    args = parser.parse_args()

    config = resolve_paths(json.loads(Path(args.config).read_text()))
    Path(config["runs_dir"]).mkdir(parents=True, exist_ok=True)
    if args.command == "draft-spec":
        raise SystemExit(draft_spec_command(config, args))
    if args.command in ("cards", "approve-card"):
        raise SystemExit(cards_command(config, args))
    if not args.thread:
        parser.error("--thread is needed")
    saver = SqliteSaver(sqlite3.connect(Path(config["runs_dir"]) / "checkpoints.sqlite", check_same_thread=False))
    ctx = make_context(config)
    app = build_graph(ctx, saver)
    run_config = {"configurable": {"thread_id": args.thread}}

    if args.command == "run":
        from .runner import drive
        result = drive(app, run_config, {"task": config["task"], "datasets": config["datasets"], "log": []}, ctx.executor,
                       config["executor"].get("login_host"), review=args.review, poll_seconds=int(args.poll_minutes * 60),
                       log=lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True))
        raise SystemExit(0 if result["status"] not in ("needs_person", "stopped_after_errors") else 2)
    elif args.command == "resume":
        print_result(app.invoke(Command(resume=json.loads(args.answer)), run_config))
    else:
        snapshot = app.get_state(run_config)
        print("next:", snapshot.next)
        for entry in snapshot.values.get("log", []):
            print(" ", entry)


if __name__ == "__main__":
    main()
