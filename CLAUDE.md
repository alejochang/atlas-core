# CLAUDE.md - Atlas Core AI Assistant Guide

This document provides AI assistants (like Claude) with a comprehensive understanding of the Atlas Core codebase structure, development workflows, and conventions to follow when working with this project.

## Project Overview

**Atlas Core** is a production-ready Python framework for building AI-powered applications with:
- **RAG (Retrieval Augmented Generation)**: Context-aware response generation
- **DPR (Dense Passage Retrieval)**: State-of-the-art neural retrieval
- **Flexible LLM Integration**: Support for both local and API-based language models
- **Vector Database Abstraction**: Pluggable storage backends (Qdrant, in-memory)

**Purpose**: Enable developers to build sophisticated AI applications with semantic search, contextual understanding, and intelligent response generation.

**Status**: Alpha (v0.1.0) - Active development

## Codebase Structure

```
atlas-core/
├── src/                          # Main source code
│   ├── __init__.py              # Package exports
│   ├── core/                    # Core framework components
│   │   ├── atlas_core.py        # Main orchestrator class
│   │   ├── interfaces.py        # Abstract base classes and data models
│   │   ├── dpr/                 # Dense Passage Retrieval implementation
│   │   │   ├── encoders.py      # Query and passage encoders
│   │   │   ├── retriever.py     # DPR retrieval logic
│   │   │   └── training.py      # DPR model training
│   │   ├── embeddings/          # Embedding models
│   │   │   ├── base.py          # Abstract embedding interface
│   │   │   └── sentence_transformer.py  # Sentence-BERT implementation
│   │   └── llm/                 # Language model integrations
│   │       ├── base.py          # Abstract LLM interface
│   │       ├── factory.py       # LLM creation factory
│   │       ├── local.py         # Local model (Hugging Face)
│   │       └── openai.py        # OpenAI API integration
│   ├── pipelines/               # Processing pipelines
│   │   ├── rag/                 # RAG pipeline components
│   │   │   ├── pipeline.py      # Main RAG orchestration
│   │   │   ├── chunking.py      # Document chunking strategies
│   │   │   └── retrieval.py     # Retrieval coordination
│   │   └── reasoning/           # Advanced reasoning pipelines
│   │       └── pipeline.py      # Reasoning tasks (summarization, QA)
│   ├── vector_db/               # Vector database implementations
│   │   ├── base.py              # Abstract VectorDB interface
│   │   ├── memory_db.py         # In-memory implementation
│   │   └── qdrant_db.py         # Qdrant integration
│   └── examples/                # Domain-specific example implementations
│       └── customer_support.py  # Customer support use case
├── examples/                     # Standalone examples
│   └── simple_rag.py            # Basic RAG demonstration
├── tests/                       # Test suite
│   ├── __init__.py
│   └── test_basic.py            # Basic functionality tests
├── docs/                        # Documentation
│   └── getting-started.md       # User guide
├── pyproject.toml               # Project configuration and dependencies
├── requirements.txt             # Core dependencies
├── CONTRIBUTING.md              # Contribution guidelines
└── README.md                    # Project overview
```

## Key Components

### 1. AtlasCore (`src/core/atlas_core.py`)
**Purpose**: Main orchestrator that ties all components together.

**Key Methods**:
- `__init__()`: Initialize with vector DB, LLM, and embedding configuration
- `create_rag_pipeline()`: Create a configured RAG pipeline
- `index_documents()`: Index documents into vector database
- `query()`: Full RAG query with retrieval + generation
- `search()`: Retrieval-only without generation
- `health_check()`: System health verification

**Usage Pattern**:
```python
atlas = AtlasCore(
    vector_db=QdrantVectorDB(url="localhost:6333"),
    llm="gpt-3.5-turbo",
    use_dpr=True
)
```

### 2. Interfaces (`src/core/interfaces.py`)
**Purpose**: Define contracts and data models for the framework.

**Key Classes**:
- `Document`: Document data model with metadata
- `ProcessingResult`: Query processing result with metrics
- `ContextItem`: Retrieved context with relevance score
- `Pipeline`: Abstract pipeline base class
- `ProcessingStep`: Individual pipeline step
- `VectorDB`: Abstract vector database interface
- `EmbeddingModel`: Abstract embedding interface
- `LLM`: Abstract language model interface

**Pattern**: All implementations must inherit from these abstractions.

### 3. RAG Pipeline (`src/pipelines/rag/pipeline.py`)
**Purpose**: Orchestrate retrieval-augmented generation workflow.

**Key Methods**:
- `index_documents()`: Chunk and index documents
- `search()`: Retrieve relevant documents
- `process_query()`: Full RAG (retrieve + generate)
- `update_document()`: Update existing documents
- `delete_document()`: Remove documents from index

**Pipeline Flow**:
1. Document chunking (TextChunker)
2. Embedding generation (DPR or SentenceTransformer)
3. Vector storage (VectorDB)
4. Query embedding
5. Retrieval (top-k similar documents)
6. Context assembly
7. LLM generation with context

### 4. Vector Database Abstraction (`src/vector_db/`)
**Purpose**: Provide pluggable vector storage backends.

**Implementations**:
- `InMemoryVectorDB`: Simple in-memory storage for development/testing
- `QdrantVectorDB`: Production Qdrant integration

**Interface Methods**:
- `search()`: Vector similarity search
- `upsert()`: Insert or update vectors
- `delete()`: Remove vectors
- `create_collection()`: Initialize collections

## Development Workflows

### Setting Up Development Environment

```bash
# Clone repository
git clone https://github.com/yourusername/atlas-core.git
cd atlas-core

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install in development mode
pip install -e ".[dev]"
```

### Code Quality Workflow

**Before committing**:
```bash
# Format code
black src tests --line-length 100
isort src tests --profile black

# Type checking
mypy src

# Run tests
pytest tests -v

# Check coverage
coverage run -m pytest tests
coverage report
```

### Testing Strategy

**Test Location**: `tests/` directory
**Framework**: pytest with pytest-asyncio
**Pattern**: Test files mirror source structure

**Key Test Types**:
- Unit tests for individual components
- Integration tests for pipelines
- Async tests for I/O operations

**Example Test**:
```python
@pytest.mark.asyncio
async def test_basic_indexing_and_search():
    atlas = AtlasCore()
    documents = ["Python is a programming language"]

    result = await atlas.index_documents(documents)
    assert result["status"] == "success"

    search_results = await atlas.search("Python", top_k=2)
    assert len(search_results) <= 2
```

## Coding Conventions

### Style Guidelines

1. **Code Formatting**:
   - Black formatter with 100 character line length
   - isort for import sorting (black profile)
   - Follow PEP 8

2. **Type Hints**:
   - Use type hints for function signatures
   - Import from `typing` module
   - Example: `def process(data: Dict[str, Any]) -> List[str]:`

3. **Async/Await**:
   - Use async/await for all I/O operations
   - Mark async functions with `async def`
   - Use `asyncio.run()` for entry points

4. **Docstrings**:
   - Google-style docstrings for all public functions/classes
   - Include Args, Returns, and Raises sections
   - Example:
   ```python
   async def query(self, query: str, top_k: int = 5) -> ProcessingResult:
       """
       Query the system and get an answer.

       Args:
           query: User query
           top_k: Number of documents to retrieve

       Returns:
           ProcessingResult with answer and metadata
       """
   ```

5. **Logging**:
   - Use Python's logging module
   - Pattern: `logger = logging.getLogger(__name__)`
   - Log levels: DEBUG, INFO, WARNING, ERROR
   - Log important operations, errors, and state changes

6. **Error Handling**:
   - Use try/except for recoverable errors
   - Provide meaningful error messages
   - Log errors with context
   - Don't silently swallow exceptions

### Naming Conventions

- **Classes**: PascalCase (e.g., `AtlasCore`, `RAGPipeline`)
- **Functions/Methods**: snake_case (e.g., `index_documents`, `process_query`)
- **Variables**: snake_case (e.g., `vector_db`, `top_k`)
- **Constants**: UPPER_SNAKE_CASE (e.g., `DEFAULT_CHUNK_SIZE`)
- **Private members**: Prefix with `_` (e.g., `_ensure_collection`)

### Architecture Patterns

1. **Dependency Injection**: Pass dependencies through constructors
2. **Abstract Base Classes**: Use ABC for interfaces
3. **Factory Pattern**: Use for creating LLMs (`create_llm()`)
4. **Async-First**: Default to async for I/O-bound operations
5. **Modularity**: Keep components loosely coupled
6. **Configuration**: Use dictionaries for flexible configuration

## Important Files and Their Purposes

### Configuration Files

- **`pyproject.toml`**: Primary project configuration
  - Build system (setuptools)
  - Dependencies and optional packages
  - Tool configuration (black, isort, mypy, pytest)
  - Project metadata

- **`requirements.txt`**: Core runtime dependencies
  - Used for production installations
  - Keep synchronized with pyproject.toml

- **`.gitignore`**: Version control exclusions
  - Python artifacts (__pycache__, *.pyc)
  - Virtual environments
  - Data/model files
  - Credentials and secrets
  - Vector database data directories

### Documentation Files

- **`README.md`**: Project overview and quick start
- **`CONTRIBUTING.md`**: Developer contribution guide
- **`docs/getting-started.md`**: Detailed user documentation
- **`LICENSE`**: MIT License

### Entry Points

- **`src/__init__.py`**: Package exports (AtlasCore, RAGPipeline, etc.)
- **`examples/simple_rag.py`**: Basic usage demonstration

## Dependencies

### Core Dependencies
- **numpy**: Numerical operations and array handling
- **torch**: Deep learning framework (for DPR and local models)
- **transformers**: Hugging Face transformers (LLM and encoder models)
- **sentence-transformers**: Sentence embeddings
- **pydantic**: Data validation
- **python-dotenv**: Environment variable management

### Optional Dependencies
- **qdrant-client**: Qdrant vector database integration
- **openai**: OpenAI API integration

### Development Dependencies
- **pytest**: Test framework
- **pytest-asyncio**: Async test support
- **black**: Code formatter
- **isort**: Import sorter
- **flake8**: Linting
- **mypy**: Type checking
- **coverage**: Code coverage

## Best Practices for AI Assistants

### When Modifying Code

1. **Read First**: Always read existing code before suggesting changes
2. **Maintain Patterns**: Follow existing architectural patterns
3. **Preserve Interfaces**: Don't break abstract base class contracts
4. **Update Tests**: Add/modify tests for new functionality
5. **Document Changes**: Update docstrings and comments
6. **Check Types**: Ensure type hints are correct and consistent

### When Adding Features

1. **Check Interfaces**: See if existing abstractions support the feature
2. **Minimize Changes**: Make focused, minimal changes
3. **Follow Structure**: Place code in appropriate modules
4. **Add Examples**: Provide usage examples when appropriate
5. **Consider Async**: Use async/await for I/O operations
6. **Error Handling**: Add appropriate error handling and logging

### When Debugging

1. **Read Error Messages**: Parse stack traces carefully
2. **Check Logs**: Look for logger.debug/info/warning/error calls
3. **Verify Async**: Ensure async functions are awaited
4. **Check Imports**: Verify all imports resolve correctly
5. **Test Incrementally**: Test changes in isolation

### Common Pitfalls to Avoid

1. **Blocking I/O in Async**: Don't use blocking calls in async functions
2. **Missing Awaits**: Always await async function calls
3. **Type Mismatches**: Check Document vs str vs dict conversions
4. **Import Cycles**: Avoid circular imports between modules
5. **Hardcoded Values**: Use configuration parameters
6. **Silent Failures**: Always log errors and exceptions
7. **Breaking Changes**: Maintain backward compatibility when possible

### Code Review Checklist

- [ ] Code follows black formatting (100 char line length)
- [ ] Imports sorted with isort
- [ ] Type hints present and correct
- [ ] Docstrings for public functions/classes
- [ ] Async/await used appropriately
- [ ] Error handling implemented
- [ ] Logging statements added
- [ ] Tests written/updated
- [ ] No breaking changes to interfaces
- [ ] Performance considered (batching, caching)

## Common Tasks

### Adding a New Vector Database

1. Create new file in `src/vector_db/your_db.py`
2. Inherit from `VectorDB` abstract class
3. Implement all abstract methods: `search`, `upsert`, `delete`, `create_collection`
4. Add health_check method
5. Update `src/vector_db/__init__.py` exports
6. Add optional dependency to pyproject.toml
7. Write tests in `tests/test_your_db.py`
8. Document usage in docs/

### Adding a New LLM Provider

1. Create file in `src/core/llm/your_provider.py`
2. Inherit from `LLM` abstract class
3. Implement `generate()` and `generate_with_context()`
4. Add to factory in `src/core/llm/factory.py`
5. Update `__init__.py` exports
6. Add optional dependency to pyproject.toml
7. Write tests
8. Document configuration

### Adding a New Retrieval Strategy

1. Update `src/pipelines/rag/retrieval.py`
2. Add strategy to Retriever class
3. Update RAGPipeline to support new strategy
4. Write tests for new strategy
5. Document usage patterns

### Modifying the Pipeline

1. Check `src/core/interfaces.py` for Pipeline and ProcessingStep
2. Either extend existing pipeline or create new one
3. Implement `process_query()` method
4. Add to appropriate pipeline module
5. Update AtlasCore if needed
6. Write comprehensive tests
7. Add examples

## Environment and Configuration

### Environment Variables

Projects using Atlas Core may use:
- `OPENAI_API_KEY`: OpenAI API authentication
- `QDRANT_URL`: Qdrant server URL
- `QDRANT_API_KEY`: Qdrant API key
- `LOG_LEVEL`: Logging level (DEBUG, INFO, WARNING, ERROR)

### Runtime Configuration

Configuration passed via dictionaries:
```python
config = {
    "llm_config": {
        "temperature": 0.7,
        "max_tokens": 512
    },
    "retrieval_config": {
        "top_k": 5,
        "rerank": True
    }
}
atlas = AtlasCore(config=config)
```

## Version Control Practices

### Commit Messages
- Use clear, descriptive commit messages
- Format: "Add feature X", "Fix bug in Y", "Update Z documentation"
- Reference issues when applicable

### Branching
- Main branch: `main` (or `master`)
- Feature branches: `feature/feature-name`
- Bug fixes: `fix/bug-description`
- AI assistant branches: `claude/claude-md-*` (auto-generated)

### Pull Requests
- Write descriptive PR titles and descriptions
- Ensure all tests pass
- Code must be formatted (black + isort)
- Update documentation if needed

## Performance Considerations

1. **Batch Processing**: Process documents in batches for indexing
2. **Async Operations**: Use async/await for concurrent operations
3. **Model Caching**: Reuse AtlasCore instance across requests
4. **Vector DB Selection**: Choose appropriate vector DB for scale
5. **Chunk Size**: Balance between context and retrieval precision
6. **Top-K Selection**: Retrieve only necessary documents

## Security Considerations

1. **API Keys**: Never commit API keys (use .env files)
2. **Input Validation**: Validate user inputs
3. **Sanitization**: Sanitize queries before processing
4. **Multi-tenancy**: Use tenant_id for data isolation
5. **Rate Limiting**: Implement rate limiting for production APIs
6. **Model Access**: Control access to local model files

## Testing Guidelines

### Test Structure
```python
import pytest
from src import AtlasCore

@pytest.mark.asyncio
async def test_feature_name():
    # Arrange
    atlas = AtlasCore()

    # Act
    result = await atlas.some_method()

    # Assert
    assert result is not None
```

### Test Coverage Goals
- Core components: >80% coverage
- Pipelines: >70% coverage
- Utilities: >60% coverage

### Running Tests
```bash
# All tests
pytest tests -v

# Specific test file
pytest tests/test_basic.py -v

# With coverage
pytest tests --cov=src --cov-report=html
```

## Troubleshooting Common Issues

### Import Errors
- Check Python path includes `src/`
- Verify package structure has `__init__.py` files
- Check for circular imports

### Async Errors
- Ensure async functions are awaited: `await atlas.query()`
- Use `asyncio.run()` for top-level entry points
- Don't mix sync and async code without proper handling

### Model Loading Issues
- Verify model names are correct
- Check internet connectivity for downloading models
- Ensure sufficient disk space and memory

### Vector DB Connection Issues
- Verify vector DB is running (e.g., Qdrant server)
- Check connection URL and credentials
- Ensure network accessibility

## Additional Resources

- **Transformers Docs**: https://huggingface.co/docs/transformers
- **Sentence Transformers**: https://www.sbert.net/
- **Qdrant Docs**: https://qdrant.tech/documentation/
- **pytest-asyncio**: https://pytest-asyncio.readthedocs.io/

---

**Last Updated**: 2025-11-23
**Framework Version**: 0.1.0
**Maintained By**: Atlas Core Contributors

This guide should be updated as the codebase evolves. When in doubt, refer to the source code and existing tests as the source of truth.
