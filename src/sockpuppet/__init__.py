"""Sock Puppet: privacy-preserving stand-in tables for building pipelines."""

from .config import ColumnSpec, PuppetConfig
from .engine import PuppetResult, default_config, make_puppet
from .io import read_table, write_table

__all__ = [
    "ColumnSpec",
    "PuppetConfig",
    "PuppetResult",
    "default_config",
    "make_puppet",
    "read_table",
    "write_table",
]
__version__ = "0.1.0"
