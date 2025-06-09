"""Basic tests for Atlas Core."""

import pytest
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src import AtlasCore
from src.core.interfaces import Document
from src.vector_db.memory_db import InMemoryVectorDB


@pytest.mark.asyncio
async def test_atlas_core_initialization():
    """Test basic initialization of Atlas Core."""
    atlas = AtlasCore()
    assert atlas is not None
    assert atlas.vector_db is not None
    assert atlas.llm is not None


@pytest.mark.asyncio
async def test_document_creation():
    """Test document creation."""
    doc = Document.create(
        content="Test content",
        metadata={"key": "value"}
    )
    
    assert doc.content == "Test content"
    assert doc.metadata["key"] == "value"
    assert doc.id is not None
    assert doc.created_at is not None


@pytest.mark.asyncio
async def test_basic_indexing_and_search():
    """Test basic document indexing and search."""
    atlas = AtlasCore()
    
    # Index documents
    documents = [
        "Python is a programming language",
        "JavaScript is also a programming language",
        "Machine learning uses Python extensively"
    ]
    
    result = await atlas.index_documents(documents)
    assert result["status"] == "success"
    assert result["documents_indexed"] == 3
    
    # Search
    search_results = await atlas.search("Python", top_k=2)
    assert len(search_results) <= 2
    assert all("text" in result for result in search_results)


@pytest.mark.asyncio
async def test_query_with_generation():
    """Test full RAG query with generation."""
    atlas = AtlasCore()
    
    # Index some content
    documents = [
        "The capital of France is Paris.",
        "France is a country in Western Europe.",
        "Paris is known for the Eiffel Tower."
    ]
    
    await atlas.index_documents(documents)
    
    # Query
    result = await atlas.query("What is the capital of France?")
    
    assert result.content is not None
    assert result.execution_path == "RAG"
    assert result.confidence > 0
    assert result.retrieval_results is not None