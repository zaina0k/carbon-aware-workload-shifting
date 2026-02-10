"""Scheduling policy interface and implementations.

Defines the abstract SchedulingPolicy base class (ABC) and all
concrete policy implementations: BaselinePolicy, LowestIntensityPolicy,
WindowOptimalPolicy, ThresholdDeferralPolicy, and HybridAdaptivePolicy.
Provides the POLICY_REGISTRY for runtime policy discovery and selection.
"""
