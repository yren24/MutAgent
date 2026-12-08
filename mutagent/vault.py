"""Test-set vault: test labels are only read by the evaluation tools, never placed in the agent state.

Datasets whose role is "test" are registered here. Nodes that talk to the LLM receive aggregate metrics
(Pearson, CI) only, and priors derived from vaulted datasets are excluded from planning.
"""
from __future__ import annotations


class TestVault:
    def __init__(self, datasets: dict[str, dict]) -> None:
        self.test_sets = {name for name, cfg in datasets.items() if cfg.get("role") == "test"}

    def is_vaulted(self, dataset: str) -> bool:
        return dataset in self.test_sets

    @staticmethod
    def llm_view(results: dict) -> dict:
        """Strip anything row-level before results are shown to the LLM."""
        allowed = {"pearson", "spearman", "rmse", "ci", "n", "max_abs_prediction"}
        return {k: {m: v for m, v in r.items() if m in allowed} for k, r in results.items()}
