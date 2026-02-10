"""Simulation engine — tick-by-tick discrete-event loop.

Drives the simulation by iterating tick-by-tick, coordinating task
arrivals, scheduling decisions, execution, and completion. Manages
the simulation clock and handles early termination when all work
is complete. Returns SimulationSummary and per-task TaskResult records.
"""
