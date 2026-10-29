# commsubspace/__init__.py
# Public API of the commsubspace package (communication subspaces between two neural populations).

from .communication_subspace import CrossDecomposition, ReducedRankRegress
from .contrastive_communication_subspace import cCS

# Keep in sync with ``version`` in pyproject.toml (checked by tests/test_packaging.py).
__version__ = "0.1.0"

__all__ = ["cCS", "CrossDecomposition", "ReducedRankRegress", "__version__"]
