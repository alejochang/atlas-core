"""
Core RAG (Retrieval-Augmented Generation) Pipeline.
"""

import uuid
import logging
from typing import List, Dict, Any, Optional, Union
import asyncio

from ...core.interfaces import Pipeline, ProcessingResult, Document
from ...core.dpr import DPRRetriever, DPRQueryEncoder, DPRPassageEncoder
from ...core.llm import LLM
from ...vector_db.base import VectorDB
from .chunking import TextChunker
from .retrieval import Retriever

logger = logging.getLogger(__name__)


class RAGPipeline(Pipeline):
    """
    RAG Pipeline for document indexing and retrieval-augmented generation.
    
    This pipeline orchestrates:
    1. Document chunking and processing
    2. Embedding generation (using DPR or other models)
    3. Vector storage and retrieval
    4. Context-aware text generation
    """
    
    def __init__(
        self,
        vector_db: VectorDB,
        llm: LLM,
        retriever: Optional[Retriever] = None,
        chunker: Optional[TextChunker] = None,
        collection_name: str = "documents",
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        **kwargs
    ):
        """
        Initialize RAG pipeline.
        
        Args:
            vector_db: Vector database for storage
            llm: Language model for generation
            retriever: Document retriever (creates DPR retriever if not provided)
            chunker: Text chunking strategy
            collection_name: Default collection name
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
            **kwargs: Additional configuration
        """
        super().__init__(name="RAGPipeline")
        
        self.vector_db = vector_db
        self.llm = llm
        self.collection_name = collection_name
        
        # Initialize chunker
        self.chunker = chunker or TextChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        
        # Initialize retriever
        if retriever:
            self.retriever = retriever
        else:
            # Create default DPR retriever
            query_encoder = DPRQueryEncoder()
            passage_encoder = DPRPassageEncoder()
            dpr_retriever = DPRRetriever(
                query_encoder=query_encoder,
                passage_encoder=passage_encoder,
                vector_db=vector_db,
                collection_name=collection_name
            )
            self.retriever = Retriever(dpr_retriever=dpr_retriever)
        
        # Ensure collection exists
        asyncio.create_task(self._ensure_collection())
        
        logger.info(f"RAG Pipeline initialized with collection: {collection_name}")
    
    async def _ensure_collection(self):
        """Ensure the vector collection exists."""
        try:
            await self.vector_db.create_collection(
                collection_name=self.collection_name,
                dimension=768,  # DPR dimension
                distance_metric="dot"
            )
        except Exception as e:
            logger.warning(f"Collection may already exist: {e}")
    
    async def index_documents(
        self,
        documents: Union[List[str], List[Document], List[Dict[str, Any]]],
        metadata: Optional[List[Dict[str, Any]]] = None,
        batch_size: int = 32,
        show_progress: bool = False
    ) -> Dict[str, Any]:
        """
        Index documents into the vector database.
        
        Args:
            documents: List of documents (strings, Document objects, or dicts)
            metadata: Optional metadata for each document
            batch_size: Batch size for processing
            show_progress: Whether to show progress
            
        Returns:
            Dictionary with indexing results
        """
        # Normalize documents to Document objects
        doc_objects = []
        for i, doc in enumerate(documents):
            if isinstance(doc, str):
                doc_metadata = metadata[i] if metadata and i < len(metadata) else {}
                doc_obj = Document.create(content=doc, metadata=doc_metadata)
            elif isinstance(doc, dict):
                doc_obj = Document.create(
                    content=doc.get("content", ""),
                    metadata=doc.get("metadata", {})
                )
            else:
                doc_obj = doc
            doc_objects.append(doc_obj)
        
        # Chunk all documents
        all_chunks = []
        chunk_metadata = []
        
        for doc in doc_objects:
            chunks = self.chunker.chunk_text(doc.content)
            for chunk_idx, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                # Combine document metadata with chunk information
                chunk_meta = {
                    **doc.metadata,
                    "document_id": doc.id,
                    "chunk_index": chunk_idx,
                    "chunk_total": len(chunks)
                }
                chunk_metadata.append(chunk_meta)
        
        # Index chunks using retriever
        if hasattr(self.retriever, 'index_passages'):
            chunk_ids = await self.retriever.index_passages(
                passages=all_chunks,
                metadata=chunk_metadata,
                batch_size=batch_size,
                show_progress=show_progress
            )
        else:
            # Fallback to direct vector DB indexing
            logger.warning("Retriever does not support indexing, using direct vector DB")
            chunk_ids = []
            # This would need implementation based on your vector DB interface
        
        return {
            "status": "success",
            "documents_indexed": len(doc_objects),
            "chunks_created": len(all_chunks),
            "chunk_ids": chunk_ids
        }
    
    async def search(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        Search for relevant documents.
        
        Args:
            query: Search query
            top_k: Number of results
            filters: Optional metadata filters
            **kwargs: Additional search parameters
            
        Returns:
            List of search results with text and metadata
        """
        results = await self.retriever.search(
            query=query,
            top_k=top_k,
            filters=filters,
            **kwargs
        )
        return results
    
    async def process_query(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> ProcessingResult:
        """
        Process a query through the full RAG pipeline.
        
        Args:
            query: User query
            top_k: Number of documents to retrieve
            filters: Optional metadata filters
            system_prompt: Optional system prompt for LLM
            **kwargs: Additional parameters
            
        Returns:
            ProcessingResult with generated answer and metadata
        """
        start_time = asyncio.get_event_loop().time()
        
        # Retrieve relevant documents
        search_results = await self.search(
            query=query,
            top_k=top_k,
            filters=filters
        )
        
        # Extract context from results
        context = []
        retrieval_results = []
        
        for result in search_results:
            context.append(result.get("passage", result.get("text", "")))
            retrieval_results.append({
                "text": result.get("passage", result.get("text", "")),
                "score": result.get("score", 0.0),
                "metadata": result.get("metadata", {})
            })
        
        # Generate answer using LLM
        if not system_prompt:
            system_prompt = (
                "You are a helpful assistant. Answer the question based on the "
                "provided context. If the answer cannot be found in the context, "
                "say so clearly."
            )
        
        answer = await self.llm.generate_with_context(
            query=query,
            context=context,
            system_prompt=system_prompt,
            **kwargs
        )
        
        # Calculate performance metrics
        end_time = asyncio.get_event_loop().time()
        
        return ProcessingResult(
            content=answer,
            execution_path="RAG",
            confidence=0.85,  # Could be calculated based on retrieval scores
            metadata={
                "query": query,
                "top_k": top_k,
                "documents_retrieved": len(search_results),
                "model": self.llm.model_name
            },
            retrieval_results=retrieval_results,
            performance_metrics={
                "total_time": end_time - start_time,
                "retrieval_count": len(search_results)
            }
        )
    
    async def update_document(
        self,
        document_id: str,
        new_content: str,
        new_metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Update a document in the index.
        
        This involves removing old chunks and adding new ones.
        
        Args:
            document_id: ID of the document to update
            new_content: New document content
            new_metadata: New metadata (optional)
            
        Returns:
            True if successful
        """
        # Delete existing chunks
        delete_filter = {"document_id": document_id}
        if hasattr(self.retriever, 'delete_by_metadata'):
            await self.retriever.delete_by_metadata(delete_filter)
        
        # Index new content
        result = await self.index_documents(
            documents=[new_content],
            metadata=[new_metadata] if new_metadata else None
        )
        
        return result["status"] == "success"
    
    async def delete_document(
        self,
        document_id: str
    ) -> bool:
        """
        Delete a document from the index.
        
        Args:
            document_id: ID of the document to delete
            
        Returns:
            True if successful
        """
        delete_filter = {"document_id": document_id}
        if hasattr(self.retriever, 'delete_by_metadata'):
            return await self.retriever.delete_by_metadata(delete_filter)
        return False