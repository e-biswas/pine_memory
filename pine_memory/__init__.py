"""
Pine Memory - A simplified wrapper for mem0 with sync/async support.

A clean interface for memory operations with message validation.
"""

from .wrapper import MemoryWrapper
from .validator import MessageValidator
from .mem0.configs.base import MemoryConfig, LlmConfig, EmbedderConfig, VectorStoreConfig

__version__ = "0.1.0"
__author__ = "Enam"
__credits__ = "https://github.com/mem0ai/mem0"
__description__ = "A simplified wrapper for mem0 with sync/async support with Pinecone (namespace support)"

__all__ = [
    "MemoryWrapper",
    "MessageValidator",
    "__version__",
    "__author__",
    "__credits__",
    "__description__",
    "MemoryConfig",
    "LlmConfig",
    "EmbedderConfig",
    "VectorStoreConfig",
]