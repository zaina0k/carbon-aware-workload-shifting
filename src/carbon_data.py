"""Carbon trace loading and processing.

Loads carbon-intensity CSV data, validates schema (required columns,
numeric types, non-negative values), slices the requested time window,
and expands hourly values to per-tick resolution. Provides efficient
subtrace access for policy evaluation.
"""
