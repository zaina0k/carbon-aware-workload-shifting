"""CSV output writing for simulation results.

Writes simulation results to CSV files with consistent schemas:
summary CSV (one row per run with aggregate metrics) and details
CSV (one row per task with full execution metadata). Organises
output directories by experiment and run.
"""
