"""
Memory wrapper for Pine Memory.

Provides a clean interface for mem0 with sync and async support.
"""

import os
from typing import List, Dict, Union, Optional, Any

from mem0 import Memory, AsyncMemory
from mem0.configs.base import MemoryConfig, LlmConfig, EmbedderConfig, VectorStoreConfig

from .validator import MessageValidator


class MemoryWrapper:
    """
    A wrapper class for mem0 Memory with sync and async support.
    Provides simplified add and search operations with message validation.
    """

    def __init__(self, config: Optional[MemoryConfig] = None):
        """
        Initialize the MemoryWrapper.
        
        Args:
            config: Optional MemoryConfig. If None, uses default configuration.
        """
        if config is None:
            config = self._get_default_config()

        self.config = config
        self._memory = None
        self._async_memory = None
        self.validator = MessageValidator()

    def _get_default_config(self) -> MemoryConfig:
        """Get default configuration using environment variables."""
        llm_config = LlmConfig(
            provider="openai",
            config={
                "model": "gpt-4.1-mini",
                "api_key": os.getenv("OPENAI_API_KEY")
            }
        )

        embedder_config = EmbedderConfig(
            provider="gemini",
            config={
                "model": "gemini-embedding-001",
                "embedding_dims": 1536,
                "api_key": os.getenv("GEMINI_API_KEY")
            }
        )

        vector_store_config = VectorStoreConfig(
            provider="pinecone",
            config={
                "api_key": os.getenv("PINECONE_API_KEY"),
                "collection_name": "testing",
                "embedding_model_dims": 1536,
                "namespace": "default",
                "serverless_config": {
                    "cloud": "gcp",
                    "region": "eu-west-1"
                },
                "metric": "cosine"
            }
        )

        return MemoryConfig(
            llm=llm_config,
            embedder=embedder_config,
            vector_store=vector_store_config
        )

    @property
    def memory(self) -> Memory:
        """Get or create sync Memory instance."""
        if self._memory is None:
            self._memory = Memory(config=self.config)
        return self._memory

    @property
    def async_memory(self) -> AsyncMemory:
        """Get or create async Memory instance."""
        if self._async_memory is None:
            self._async_memory = AsyncMemory(config=self.config)
        return self._async_memory

    def add(
        self,
        messages: Union[str, List[Dict[str, str]]],
        user_id: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Any:
        """
        Add messages to memory (sync).
        
        Args:
            messages: String or list of message dictionaries with 'role' and 'content'
            user_id: User identifier
            metadata: Optional metadata dictionary
            
        Returns:
            Result from memory.add()
            
        Raises:
            ValueError: If messages format is invalid
        """
        validated_messages = self.validator.validate_messages(messages)

        if metadata is None:
            metadata = {"user_id": user_id}
        elif "user_id" not in metadata:
            metadata["user_id"] = user_id

        return self.memory.add(validated_messages, user_id=user_id, metadata=metadata)

    async def add_async(
        self,
        messages: Union[str, List[Dict[str, str]]],
        user_id: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Any:
        """
        Add messages to memory (async).
        
        Args:
            messages: String or list of message dictionaries with 'role' and 'content'
            user_id: User identifier
            metadata: Optional metadata dictionary
            
        Returns:
            Result from async_memory.add()
            
        Raises:
            ValueError: If messages format is invalid
        """
        validated_messages = self.validator.validate_messages(messages)

        if metadata is None:
            metadata = {"user_id": user_id}
        elif "user_id" not in metadata:
            metadata["user_id"] = user_id

        return await self.async_memory.add(validated_messages, user_id=user_id, metadata=metadata)

    def search(
        self,
        query: str,
        user_id: str,
        limit: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> Any:
        """
        Search memories (sync).
        
        Args:
            query: Search query string
            user_id: User identifier
            limit: Maximum number of results to return
            filters: Optional filters dictionary
            
        Returns:
            Search results from memory.search()
        """
        if filters is None:
            filters = {"user_id": user_id}
        elif "user_id" not in filters:
            filters["user_id"] = user_id

        return self.memory.search(
            query=query,
            limit=limit,
            filters=filters,
            user_id=user_id
        )

    async def search_async(
        self,
        query: str,
        user_id: str,
        limit: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> Any:
        """
        Search memories (async).
        
        Args:
            query: Search query string
            user_id: User identifier
            limit: Maximum number of results to return
            filters: Optional filters dictionary
            
        Returns:
            Search results from async_memory.search()
        """
        if filters is None:
            filters = {"user_id": user_id}
        elif "user_id" not in filters:
            filters["user_id"] = user_id

        return await self.async_memory.search(
            query=query,
            limit=limit,
            filters=filters,
            user_id=user_id
        )
