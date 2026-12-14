from __future__ import annotations

import numpy as np

AnyRandom = int | np.random.RandomState | None


def str2list(value: str | list) -> list:
    """Check whether value is a string. If so, converts into a list containing value."""
    return [value] if isinstance(value, str) else value
