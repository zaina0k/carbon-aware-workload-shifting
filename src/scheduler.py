"""Dispatch queue and release logic.

Accepts tasks from the simulation loop, invokes the selected policy
to determine start offsets, converts relative offsets to absolute
scheduled ticks, holds pending tasks in a priority queue, and releases
ready tasks to the accounting engine when their scheduled time arrives.
"""
