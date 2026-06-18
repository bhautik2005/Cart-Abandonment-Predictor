"""
compat.py
---------
Pandas compatibility shim — import this FIRST in any module that touches
pandas, purely for its side effect (no functions/classes to call).

Why this exists
----------------
Recent pandas changed how string columns are stored internally:
  - pandas 2.1+ added an OPT-IN `future.infer_string` setting.
  - pandas 3.0+ made PyArrow-backed string storage (ArrowStringArray) the
    DEFAULT for every string column, whenever pyarrow is installed.

On this project's target environment (Windows + Anaconda, pandas 3.x with
pyarrow installed) that default caused two separate real failures:

  1. `pyarrow.lib.ArrowMemoryError: malloc of size 16777216 failed` raised
     directly out of pandas' CSV parser while constructing a string
     column. This is a known PyArrow allocator quirk on some Windows
     builds, NOT a genuine out-of-memory condition — the failing
     allocation (16MB) is far too small for that.
  2. Shuffling an array of unique session IDs (for the train/test split)
     degraded from linear to near-quadratic time, because in-place
     element swaps on an Arrow array's immutable buffers are expensive.
     At 100k+ sessions this looked exactly like a frozen process.

Forcing classic, plain numpy object-dtype string storage globally — as
early as possible, before any CSV is read — avoids both problems
regardless of the pandas version or Anaconda's defaults. Disabling the
option is harmless on older pandas where it doesn't exist (or wasn't on by
default) — the try/except below just makes this a no-op there.
"""

import pandas as pd

_OPTIONS_TO_DISABLE = (
    ("future.infer_string", False),
    ("mode.string_storage", "python"),
)

for _option_name, _desired_value in _OPTIONS_TO_DISABLE:
    try:
        pd.set_option(_option_name, _desired_value)
    except Exception:
        # Option doesn't exist on this pandas version (e.g. pandas < 2.1
        # has no 'future.infer_string' at all) — nothing to disable.
        pass
