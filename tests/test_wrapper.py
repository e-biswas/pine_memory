"""
Tests for MemoryWrapper.
"""

import os
import pytest
from unittest.mock import MagicMock, AsyncMock, patch

from pine_memory.wrapper import MemoryWrapper
from mem0.configs.base import MemoryConfig, LlmConfig, EmbedderConfig, VectorStoreConfig

# Constants for testing
TEST_USER_ID = "test-user"
TEST_QUERY = "What is the meaning of life?"


@pytest.fixture
def mock_memory_config():
    """Fixture for a mock MemoryConfig."""
    return MemoryConfig(
        llm=LlmConfig(provider="openai", config={"model": "gpt-4"}),
        embedder=EmbedderConfig(provider="openai", config={"model": "text-embedding-ada-002"}),
        vector_store=VectorStoreConfig(provider="qdrant", config={"collection_name": "test"}),
    )


@pytest.fixture
def mock_validator():
    """Fixture for a mock MessageValidator."""
    with patch("pine_memory.wrapper.MessageValidator", autospec=True) as mock:
        instance = mock.return_value
        instance.validate_messages.side_effect = lambda m: [{"role": "user", "content": str(m)}]
        yield instance


@pytest.fixture
def mock_mem0_memory():
    """Fixture for a mock mem0.Memory instance."""
    with patch("pine_memory.wrapper.Memory", autospec=True) as mock:
        instance = mock.return_value
        instance.add.return_value = "sync_add_success"
        instance.search.return_value = "sync_search_success"
        yield instance


@pytest.fixture
def mock_mem0_async_memory():
    """Fixture for a mock mem0.AsyncMemory instance."""
    with patch("pine_memory.wrapper.AsyncMemory", autospec=True) as mock:
        instance = mock.return_value
        instance.add = AsyncMock(return_value="async_add_success")
        instance.search = AsyncMock(return_value="async_search_success")
        yield instance


@pytest.fixture
def memory_wrapper(mock_memory_config, mock_validator, mock_mem0_memory, mock_mem0_async_memory):
    """Fixture for a MemoryWrapper instance with all dependencies mocked."""
    wrapper = MemoryWrapper(config=mock_memory_config)
    # Manually inject mocks since __init__ would have already run
    wrapper.validator = mock_validator
    wrapper._memory = mock_mem0_memory
    wrapper._async_memory = mock_mem0_async_memory
    return wrapper


class TestMemoryWrapper:
    """Test suite for the MemoryWrapper class."""

    def test_init_with_default_config(self):
        """Should initialize with a default config if none is provided."""
        # Mock environment variables
        with patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "test_key",
                "GEMINI_API_KEY": "test_key",
                "PINECONE_API_KEY": "test_key",
            },
        ):
            wrapper = MemoryWrapper()
            assert isinstance(wrapper.config, MemoryConfig)
            assert wrapper.config.llm.provider == "openai"
            assert wrapper.config.embedder.provider == "gemini"
            assert wrapper.config.vector_store.provider == "pinecone"

    def test_init_with_custom_config(self, mock_memory_config):
        """Should initialize with a provided custom config."""
        wrapper = MemoryWrapper(config=mock_memory_config)
        assert wrapper.config == mock_memory_config

    def test_memory_property_creates_instance_once(self, mock_memory_config):
        """Should create a sync Memory instance only on first access."""
        with patch("pine_memory.wrapper.Memory", autospec=True) as mock_memory_class:
            wrapper = MemoryWrapper(config=mock_memory_config)
            
            # Access property first time
            mem1 = wrapper.memory
            mock_memory_class.assert_called_once_with(config=mock_memory_config)

            # Access property second time
            mem2 = wrapper.memory
            # Should not be called again
            mock_memory_class.assert_called_once()
            
            assert mem1 is mem2

    def test_async_memory_property_creates_instance_once(self, mock_memory_config):
        """Should create an async Memory instance only on first access."""
        with patch("pine_memory.wrapper.AsyncMemory", autospec=True) as mock_async_memory_class:
            wrapper = MemoryWrapper(config=mock_memory_config)

            # Access property first time
            mem1 = wrapper.async_memory
            mock_async_memory_class.assert_called_once_with(config=mock_memory_config)

            # Access property second time
            mem2 = wrapper.async_memory
            # Should not be called again
            mock_async_memory_class.assert_called_once()

            assert mem1 is mem2
            
    # --- Sync Add Method Tests ---
    def test_add_sync_with_no_metadata(self, memory_wrapper):
        """Should call sync add with user_id injected into new metadata."""
        messages = "test message"
        result = memory_wrapper.add(messages, user_id=TEST_USER_ID)

        memory_wrapper.validator.validate_messages.assert_called_once_with(messages)
        memory_wrapper.memory.add.assert_called_once()
        
        # Check call arguments
        args, kwargs = memory_wrapper.memory.add.call_args
        assert kwargs["user_id"] == TEST_USER_ID
        assert kwargs["metadata"] == {"user_id": TEST_USER_ID}
        assert result == "sync_add_success"
    
    def test_add_sync_with_existing_metadata(self, memory_wrapper):
        """Should call sync add, injecting user_id into existing metadata."""
        messages = "test message"
        metadata = {"source": "test"}
        memory_wrapper.add(messages, user_id=TEST_USER_ID, metadata=metadata)
        
        expected_metadata = {"source": "test", "user_id": TEST_USER_ID}
        memory_wrapper.memory.add.assert_called_once_with(
            [{'role': 'user', 'content': 'test message'}],
            user_id=TEST_USER_ID,
            metadata=expected_metadata
        )

    def test_add_sync_with_metadata_already_containing_user_id(self, memory_wrapper):
        """Should call sync add without overwriting existing user_id in metadata."""
        messages = "test message"
        metadata = {"user_id": "original-user"}
        memory_wrapper.add(messages, user_id=TEST_USER_ID, metadata=metadata)
        
        # user_id in metadata should not be overwritten by the user_id parameter
        memory_wrapper.memory.add.assert_called_once_with(
            [{'role': 'user', 'content': 'test message'}],
            user_id=TEST_USER_ID,
            metadata=metadata
        )

    def test_add_sync_validation_failure(self, memory_wrapper):
        """Should raise ValueError if message validation fails."""
        memory_wrapper.validator.validate_messages.side_effect = ValueError("Invalid format")
        
        with pytest.raises(ValueError, match="Invalid format"):
            memory_wrapper.add("bad message", user_id=TEST_USER_ID)
        
        memory_wrapper.memory.add.assert_not_called()

    # --- Async Add Method Tests ---
    async def test_add_async_with_no_metadata(self, memory_wrapper):
        """Should call async add with user_id injected into new metadata."""
        messages = "test message"
        result = await memory_wrapper.add_async(messages, user_id=TEST_USER_ID)

        memory_wrapper.validator.validate_messages.assert_called_once_with(messages)
        memory_wrapper.async_memory.add.assert_awaited_once()

        args, kwargs = memory_wrapper.async_memory.add.call_args
        assert kwargs["user_id"] == TEST_USER_ID
        assert kwargs["metadata"] == {"user_id": TEST_USER_ID}
        assert result == "async_add_success"

    # --- Sync Search Method Tests ---
    def test_search_sync_with_no_filters(self, memory_wrapper):
        """Should call sync search with user_id injected into new filters."""
        result = memory_wrapper.search(query=TEST_QUERY, user_id=TEST_USER_ID, limit=10)
        
        memory_wrapper.memory.search.assert_called_once_with(
            query=TEST_QUERY,
            limit=10,
            filters={"user_id": TEST_USER_ID},
            user_id=TEST_USER_ID
        )
        assert result == "sync_search_success"

    def test_search_sync_with_existing_filters(self, memory_wrapper):
        """Should call sync search, injecting user_id into existing filters."""
        filters = {"tag": "urgent"}
        memory_wrapper.search(query=TEST_QUERY, user_id=TEST_USER_ID, filters=filters)

        expected_filters = {"tag": "urgent", "user_id": TEST_USER_ID}
        memory_wrapper.memory.search.assert_called_once_with(
            query=TEST_QUERY,
            limit=5, # Default limit
            filters=expected_filters,
            user_id=TEST_USER_ID
        )

    def test_search_sync_with_filters_already_containing_user_id(self, memory_wrapper):
        """Should call sync search without overwriting existing user_id in filters."""
        filters = {"user_id": "original-user"}
        memory_wrapper.search(query=TEST_QUERY, user_id=TEST_USER_ID, filters=filters)

        memory_wrapper.memory.search.assert_called_once_with(
            query=TEST_QUERY,
            limit=5,
            filters=filters,
            user_id=TEST_USER_ID
        )

    # --- Async Search Method Tests ---
    async def test_search_async_with_no_filters(self, memory_wrapper):
        """Should call async search with user_id injected into new filters."""
        result = await memory_wrapper.search_async(query=TEST_QUERY, user_id=TEST_USER_ID)

        memory_wrapper.async_memory.search.assert_awaited_once_with(
            query=TEST_QUERY,
            limit=5,
            filters={"user_id": TEST_USER_ID},
            user_id=TEST_USER_ID
        )
        assert result == "async_search_success"

    async def test_search_async_with_existing_filters(self, memory_wrapper):
        """Should call async search, injecting user_id into existing filters."""
        filters = {"tag": "urgent"}
        await memory_wrapper.search_async(query=TEST_QUERY, user_id=TEST_USER_ID, filters=filters)

        expected_filters = {"tag": "urgent", "user_id": TEST_USER_ID}
        memory_wrapper.async_memory.search.assert_awaited_once_with(
            query=TEST_QUERY,
            limit=5,
            filters=expected_filters,
            user_id=TEST_USER_ID
        ) 