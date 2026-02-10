"""YAML-driven experiment runner for multi-run automation.

Parses experiment configuration from YAML files, enumerates all run
combinations (policies x traces x parameters), executes each run
using the simulation engine, collects results for cross-run evaluation,
and invokes visualisation for aggregate comparison charts.
"""
