"""Format-specific readers, one module per source dataset (no format conversion on read).

Importing this package registers every reader (see :func:`base.get_reader`).
"""

from oilspill.data.readers import dartis  # noqa: F401  (registers "dartis")
