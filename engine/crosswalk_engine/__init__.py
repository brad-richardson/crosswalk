# SPDX-License-Identifier: MIT
"""Match road lines to each other: alignment, features and model scoring for one pair at a time.

This package never imports ``crosswalk`` (the lab), and importing it loads nothing heavy.
"""

# The engine's own version, carried by every score row (``engine_version``). Raise it with
# any change to what the engine returns or takes. ``pyproject.toml`` reads it from here.
__version__ = "0.3.1"
