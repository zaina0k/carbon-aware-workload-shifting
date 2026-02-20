"""CLI entry point for the carbon-aware workload scheduling simulator.

Orchestrates a single simulation run: parses configuration, loads
carbon and task data, selects the scheduling policy, runs the
simulation, writes results, and optionally generates visualisations.
"""

from __future__ import annotations

from src.carbon_data import load_carbon_trace
from src.config import parse_config
from src.output import write_details, write_summary
from src.policy import POLICY_REGISTRY
from src.simulator import run_simulation
from src.workload import load_tasks


def main(argv: list[str] | None = None) -> None:
    """Run a single simulation and write CSV results to the output directory.

    Args:
        argv: CLI argument list. Defaults to sys.argv[1:] when None.

    Raises:
        ValueError: If config.policy_name is not in POLICY_REGISTRY.
    """
    config = parse_config(argv)

    if config.policy_name not in POLICY_REGISTRY:
        raise ValueError(
            f"Unknown policy: {config.policy_name!r}. "
            f"Available policies: {sorted(POLICY_REGISTRY)}"
        )

    carbon_trace = load_carbon_trace(config)
    tasks = load_tasks(config)
    policy = POLICY_REGISTRY[config.policy_name]()

    summary, results = run_simulation(config, carbon_trace, tasks, policy)

    write_summary(summary, config.output_dir)
    write_details(results, config.output_dir)


if __name__ == "__main__":
    main()
