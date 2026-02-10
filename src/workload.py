"""Task trace loading and classification.

Loads task trace CSV data, validates schema and value ranges,
normalises all times from seconds to ticks, filters tasks below
the minimum duration threshold, classifies tasks by duration and
resource requirements, and assigns waiting windows.
"""
