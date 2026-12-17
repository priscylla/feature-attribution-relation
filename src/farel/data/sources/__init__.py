"""Dataset sources. Importing this package registers the built-in sources."""

from farel.data.sources import openml_source, synthetic, uci_source  # noqa: F401  (registration)
from farel.data.sources.base import SOURCES, RawData

__all__ = ["SOURCES", "RawData"]
