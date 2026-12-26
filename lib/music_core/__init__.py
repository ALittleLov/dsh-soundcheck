"""Offline music knowledge and evidence compatibility checks."""
__version__ = "0.1.30a1"
from .core import DATA_ROOT
from .core import MusicCore
from .bridge import MusicBridge
from .adapter_catalog import DataAdapterCatalog

__all__ = ['MusicCore', 'MusicBridge', 'DataAdapterCatalog']

from .reasoning import build_reasoning_context
from .reported_timeline import import_reported_timeline
__all__ += ["build_reasoning_context", "import_reported_timeline"]

from .context_packet import assemble_context
__all__ += ["assemble_context"]

__all__ += ["DATA_ROOT", "__version__"]
