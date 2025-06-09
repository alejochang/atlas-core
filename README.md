# Atlas Core

A powerful, production-ready framework for building AI-powered applications with Retrieval Augmented Generation (RAG), Dense Passage Retrieval (DPR), and flexible LLM integration.

## Overview

Atlas Core provides a modular, extensible framework for building intelligent applications that can:
- Perform semantic search over large document collections
- Generate contextually-aware responses using LLMs
- Implement sophisticated retrieval strategies (dense, sparse, hybrid)
- Evaluate and optimize performance with built-in metrics

## Features

### 🚀 Core Capabilities
- **Dense Passage Retrieval (DPR)**: State-of-the-art neural retrieval
- **Hybrid Search**: Combine dense and sparse retrieval methods
- **Multiple RAG Strategies**: Standard, semantic, reranked, and enhanced pipelines
- **LLM Integration**: Support for local and API-based models
- **Vector Database Abstraction**: Pluggable vector storage backends
- **Advanced Chunking**: Semantic and hierarchical document chunking
- **Query Enhancement**: HyDE, multi-query generation, and query expansion

### 🔧 Production Features
- **Multi-tenancy Support**: Isolated data spaces for different users/organizations
- **Performance Monitoring**: Built-in metrics and observability
- **A/B Testing Framework**: Compare different strategies in production
- **Evaluation Metrics**: RAGAS-based quality assessment
- **Error Handling**: Comprehensive error management and recovery
- **Security**: API key management and request sanitization

## Installation

```bash
pip install atlas-core
```

For development:
```bash
git clone https://github.com/yourusername/atlas-core.git
cd atlas-core
pip install -e ".[dev]"
```

## Quick Start

```python
from atlas_core import AtlasCore, RAGPipeline
from atlas_core.vector_db import QdrantVectorDB

# Initialize Atlas Core
atlas = AtlasCore(
    vector_db=QdrantVectorDB(url="localhost:6333"),
    embedding_model="sentence-transformers/all-MiniLM-L6-v2"
)

# Create a RAG pipeline
rag_pipeline = RAGPipeline(atlas)

# Index documents
documents = [
    {"content": "Python is a high-level programming language.", "metadata": {"source": "wiki"}},
    {"content": "Machine learning is a subset of artificial intelligence.", "metadata": {"source": "textbook"}}
]
rag_pipeline.index_documents(documents)

# Query the system
response = rag_pipeline.query("What is Python?")
print(response.answer)
```

## Architecture

```
atlas-core/
├── src/
│   ├── core/           # Core components
│   │   ├── dpr/        # Dense Passage Retrieval
│   │   ├── embeddings/ # Embedding models
│   │   ├── chunking/   # Document chunking strategies
│   │   └── ...
│   ├── pipelines/      # RAG and reasoning pipelines
│   ├── vector_db/      # Vector database interfaces
│   └── api/            # REST API layer
├── examples/           # Example applications
└── tests/              # Test suite
```

## Documentation

Full documentation is available at [https://atlas-core.readthedocs.io](https://atlas-core.readthedocs.io)

## Examples

Check out the `examples/` directory for:
- Basic RAG implementation
- Custom domain adaptation
- Multi-tenant application
- Performance optimization techniques

## Contributing

We welcome contributions! Please see our [Contributing Guide](CONTRIBUTING.md) for details.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use Atlas Core in your research, please cite:

```bibtex
@software{atlas-core,
  title = {Atlas Core: A Framework for Production RAG Applications},
  year = {2024},
  url = {https://github.com/yourusername/atlas-core}
}
```