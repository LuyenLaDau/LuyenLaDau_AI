"""
Backward-compatibility proxy for app.common.config.
"""
from app.common.config import Settings, settings, Config

__all__ = ["Settings", "settings", "Config"]
