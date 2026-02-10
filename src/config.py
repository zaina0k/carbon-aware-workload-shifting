"""Configuration parsing and validation.

Parses CLI arguments via argparse, optionally loads YAML experiment
configuration files, validates all parameters for ranges and mutual
consistency, and produces a frozen SimulationConfig dataclass consumed
by all other components.
"""
