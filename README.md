# Pine Memory

A simplified Python wrapper for `mem0` with synchronous and asynchronous support, built-in message validation, and easy configuration. `pine-memory` is designed to provide a streamlined interface for managing AI memory, making it easier to build robust and intelligent applications.

This project is based on and includes the source code for [mem0](https://github.com/mem0ai/mem0).

## Features

- **Simplified API**: Clean and intuitive methods (`add`, `search`) for memory operations.
- **Sync & Async Support**: Seamlessly switch between synchronous (`MemoryWrapper`) and asynchronous (`MemoryWrapper.add_async`, `MemoryWrapper.search_async`) operations to fit your application's needs.
- **Message Validation**: Automatically validates and normalizes message formats (`str` or `List[Dict]`) to prevent common errors.
- **Easy Configuration**: Comes with a sensible default configuration using popular services (OpenAI for LLMs, Gemini for embeddings, and Pinecone for vector storage), easily configurable via environment variables.
- **User-centric Design**: Automatically manages `user_id` for adding and filtering memories, simplifying the development of multi-tenant applications.

## Installation

You can install `pine-memory` using pip:

```bash
pip install pine-memory
```

## Quick Start

### 1. Set Environment Variables

The default configuration requires API keys for OpenAI, Gemini, and Pinecone.

```bash
export OPENAI_API_KEY="your-openai-api-key"
export GEMINI_API_KEY="your-gemini-api-key"
export PINECONE_API_KEY="your-pinecone-api-key"
```

### 2. Use in your code

Here's a simple example demonstrating both sync and async operations:

```python
import asyncio
from pine_memory import MemoryWrapper

# Initialize the wrapper (uses default config from env vars)
memory_wrapper = MemoryWrapper()

user_id = "user-123"

# --- Synchronous Example ---
print("--- Running Sync Example ---")

# Add a simple string message
memory_wrapper.add("The user's favorite color is blue.", user_id=user_id)

# Add a list of messages
memory_wrapper.add(
    messages=[
        {"role": "user", "content": "I live in New York."},
        {"role": "assistant", "content": "Okay, I'll remember that."}
    ],
    user_id=user_id
)

# Search for relevant memories
results = memory_wrapper.search(query="Where does the user live?", user_id=user_id)
print("Search results:", results)


# --- Asynchronous Example ---
async def main():
    print("\n--- Running Async Example ---")
    
    # Add messages asynchronously
    await memory_wrapper.add_async("The user has a dog named Sparky.", user_id=user_id)

    # Search asynchronously
    async_results = await memory_wrapper.search_async(query="What is the user's pet's name?", user_id=user_id)
    print("Async search results:", async_results)

if __name__ == "__main__":
    asyncio.run(main())
```

## API Reference

### Initialization

You can initialize `MemoryWrapper` with the default configuration or provide a custom one.

**Default Initialization**

This will use the configuration from environment variables.

```python
from pine_memory import MemoryWrapper

wrapper = MemoryWrapper()
```

**Custom Initialization**

You can provide your own `MemoryConfig` for more control over the LLM, embedder, and vector store.

```python
from pine_memory import MemoryWrapper
from pine_memory import MemoryConfig, LlmConfig, EmbedderConfig, VectorStoreConfig

# Example of a custom configuration
custom_config = MemoryConfig(
    llm=LlmConfig(
        provider="openai", 
        config={"model": "gpt-3.5-turbo", "api_key": "YOUR_KEY"}
    ),
    embedder=EmbedderConfig(
        provider="openai", 
        config={"model": "text-embedding-ada-002", "api_key": "YOUR_KEY"}
    ),
    vector_store=VectorStoreConfig(
        provider="qdrant", 
        config={"collection_name": "my_memories", "host": "localhost", "port": 6333}
    )
)

custom_wrapper = MemoryWrapper(config=custom_config)
```

### Adding Memories

Use `.add()` for synchronous operations and `.add_async()` for asynchronous ones.

```python
# Sync
wrapper.add(messages, user_id, metadata=None)

# Async
await wrapper.add_async(messages, user_id, metadata=None)
```

- `messages` (Union[str, List[Dict[str, str]]]): A single message string or a list of message dictionaries. Each dictionary must have a "role" (`user` or `assistant`) and a "content" (`str`).
- `user_id` (str): A unique identifier for the user.
- `metadata` (Optional[Dict]): An optional dictionary of metadata to store with the memory. `user_id` is automatically included.

### Searching Memories

Use `.search()` for synchronous queries and `.search_async()` for asynchronous ones.

```python
# Sync
wrapper.search(query, user_id, limit=5, filters=None)

# Async
await wrapper.search_async(query, user_id, limit=5, filters=None)
```

- `query` (str): The search query.
- `user_id` (str): The user's memories to search within.
- `limit` (int): The maximum number of results to return. Defaults to 5.
- `filters` (Optional[Dict]): Additional filters for the search. `user_id` is automatically added as a filter.

## Development

To set up a development environment:

1.  Clone the repository.
2.  Install the package with development dependencies:
    ```bash
    pip install -e ".[dev]"
    ```
3.  Run tests and linters:
    ```bash
    # Run tests
    pytest

    # Check formatting and linting
    ruff check .
    isort .
    ```

## Credits

This project is a wrapper around the powerful [mem0](https://github.com/mem0ai/mem0) library. A big thank you to the `mem0` team for their excellent work in the open-source community.
