# Getting Started with Atlas Core

Atlas Core is a powerful framework for building AI-powered applications with Retrieval Augmented Generation (RAG), Dense Passage Retrieval (DPR), and flexible LLM integration.

## Installation

### Basic Installation

```bash
pip install atlas-core
```

### With Optional Dependencies

```bash
# For Qdrant vector database support
pip install atlas-core[qdrant]

# For OpenAI integration
pip install atlas-core[openai]

# Install everything
pip install atlas-core[all]
```

### Development Installation

```bash
git clone https://github.com/yourusername/atlas-core.git
cd atlas-core
pip install -e ".[dev]"
```

## Quick Start

### Basic RAG System

```python
import asyncio
from atlas_core import AtlasCore

async def main():
    # Initialize Atlas Core
    atlas = AtlasCore()
    
    # Index some documents
    documents = [
        "Python is a high-level programming language.",
        "Machine learning is a subset of artificial intelligence.",
        "RAG combines retrieval with generation for better AI responses."
    ]
    
    await atlas.index_documents(documents)
    
    # Query the system
    result = await atlas.query("What is Python?")
    print(result.content)

asyncio.run(main())
```

### Using Different LLMs

```python
# Use OpenAI
atlas = AtlasCore(llm="gpt-3.5-turbo")

# Use a local model
atlas = AtlasCore(llm="google/flan-t5-large")

# Pass LLM configuration
atlas = AtlasCore(
    llm="gpt-4",
    config={"llm_config": {"temperature": 0.7, "max_tokens": 512}}
)
```

### Using Different Vector Databases

```python
from atlas_core import AtlasCore
from atlas_core.vector_db import QdrantVectorDB

# Use Qdrant
vector_db = QdrantVectorDB(url="localhost:6333")
atlas = AtlasCore(vector_db=vector_db)

# Use in-memory database (default)
atlas = AtlasCore()
```

## Core Concepts

### 1. Documents

Documents are the basic unit of information in Atlas Core:

```python
from atlas_core import Document

# Create a document
doc = Document.create(
    content="Your text content here",
    metadata={"source": "manual", "category": "example"}
)

# Index documents with metadata
await atlas.index_documents([
    {"content": "Text 1", "metadata": {"type": "A"}},
    {"content": "Text 2", "metadata": {"type": "B"}}
])
```

### 2. Chunking

Atlas Core automatically chunks long documents for optimal retrieval:

```python
# Configure chunking
atlas = AtlasCore()
pipeline = atlas.create_rag_pipeline(
    chunk_size=512,      # Characters per chunk
    chunk_overlap=50     # Overlap between chunks
)
```

### 3. Retrieval Strategies

Choose between different retrieval strategies:

```python
# Use DPR (Dense Passage Retrieval)
atlas = AtlasCore(use_dpr=True)

# Use standard embeddings
atlas = AtlasCore(use_dpr=False, embedding_model="all-MiniLM-L6-v2")
```

### 4. Search and Generation

```python
# Search only (no generation)
results = await atlas.search("your query", top_k=5)

# Full RAG (search + generation)
answer = await atlas.query("your question", top_k=3)
```

## Advanced Usage

### Custom System Prompts

```python
result = await atlas.query(
    "What is machine learning?",
    system_prompt="You are an ML expert. Provide detailed technical answers."
)
```

### Filtered Search

```python
# Search with metadata filters
results = await atlas.search(
    "python programming",
    filters={"category": "tutorial", "level": "beginner"}
)
```

### Using the Reasoning Pipeline

```python
from atlas_core.pipelines.reasoning import ReasoningPipeline, ReasoningTask

reasoning = ReasoningPipeline(llm=atlas.llm)

# Summarization
summary = await reasoning.process_query(
    "Long text to summarize...",
    task=ReasoningTask.SUMMARIZATION
)

# Question answering with context
answer = await reasoning.process_query(
    "What is the capital of France?",
    task=ReasoningTask.QUESTION_ANSWERING,
    context=["France is a country in Europe.", "Paris is the capital city of France."]
)
```

## Building Domain-Specific Modules

See the [Customer Support Example](../examples/customer_support.py) for a complete domain implementation.

Basic pattern:

```python
class YourDomain:
    def __init__(self, atlas_core: AtlasCore):
        self.atlas = atlas_core
        # Create domain-specific collections
        self.collection = "your_domain_data"
        
    async def process_domain_specific_task(self, input_data):
        # Use Atlas Core capabilities
        results = await self.atlas.search(input_data)
        # Add domain logic
        return process_results(results)
```

## Performance Tips

1. **Batch Processing**: Index documents in batches for better performance
2. **Async Operations**: Use async/await for non-blocking operations
3. **Caching**: Reuse AtlasCore instance across requests
4. **Model Selection**: Choose appropriate model sizes for your use case

## Next Steps

- Explore the [examples](../examples/) directory
- Read the [API documentation](api-reference.md)
- Learn about [deployment options](deployment.md)
- Join our [community](https://github.com/yourusername/atlas-core/discussions)