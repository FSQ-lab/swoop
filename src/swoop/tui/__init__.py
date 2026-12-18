"""Primary-screen omp-style TUI package for swoop."""

from swoop.tui.app import SwoopApp, canonical_provider
from swoop.tui.osc import emit_osc_7501, format_osc_7501

__all__ = ["SwoopApp", "canonical_provider", "emit_osc_7501", "format_osc_7501"]
