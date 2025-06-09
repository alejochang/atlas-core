"""
Main Atlas Core class that orchestrates all components.
"""

import logging
from typing import Optional, Dict, Any, List, Union

from .interfaces import Document, ProcessingResult
from .dpr import DualEncoder
from .embeddings import SentenceTransformerEmbedding
from .llm import create_llm, LLM
from ..vector_db import VectorDB, QdrantVectorDB, InMemoryVectorDB
from ..pipelines.rag import RAGPipeline

logger = logging.getLogger(__name__)


class AtlasCore:
    """
    Main orchestrator for Atlas Core framework.
    
    Provides a high-level interface for building RAG applications
    with flexible configuration options.
    """
    
    def __init__(
        self,
        vector_db: Optional[VectorDB] = None,
        llm: Optional[Union[str, LLM]] = None,
        embedding_model: Optional[str] = None,
        use_dpr: bool = True,
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize Atlas Core.
        
        Args:
            vector_db: Vector database instance (creates in-memory if not provided)
            llm: Language model name or instance
            embedding_model: Embedding model name (for non-DPR)
            use_dpr: Whether to use DPR for retrieval
            config: Additional configuration
        """
        self.config = config or {}
        
        # Initialize vector DB
        if vector_db is None:
            logger.info("No vector DB provided, using in-memory database")
            self.vector_db = InMemoryVectorDB()
        else:
            self.vector_db = vector_db
        
        # Initialize LLM
        if llm is None:
            # Default to a local model
            self.llm = create_llm("google/flan-t5-base")
        elif isinstance(llm, str):
            self.llm = create_llm(llm, **self.config.get("llm_config", {}))
        else:
            self.llm = llm
        
        # Initialize embeddings
        self.use_dpr = use_dpr
        if use_dpr:
            self.encoder = DualEncoder()
            self.embedding_model = None
        else:
            model_name = embedding_model or "sentence-transformers/all-MiniLM-L6-v2"
            self.embedding_model = SentenceTransformerEmbedding(model_name)
            self.encoder = None
        
        # Initialize pipelines
        self.rag_pipeline = None
        
        logger.info(f"Atlas Core initialized with {type(self.vector_db).__name__} and {self.llm.model_name}")
    
    def create_rag_pipeline(
        self,
        collection_name: str = "documents",
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        **kwargs
    ) -> RAGPipeline:
        """
        Create a RAG pipeline with current configuration.
        
        Args:
            collection_name: Name of the vector collection
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
            **kwargs: Additional pipeline configuration
            
        Returns:
            Configured RAG pipeline
        """
        from ..pipelines.rag import RAGPipeline, Retriever
        from .dpr import DPRRetriever
        
        # Create retriever based on configuration
        if self.use_dpr and self.encoder:
            dpr_retriever = DPRRetriever(
                query_encoder=self.encoder.query_encoder,
                passage_encoder=self.encoder.passage_encoder,
                vector_db=self.vector_db,
                collection_name=collection_name
            )
            retriever = Retriever(dpr_retriever=dpr_retriever)
        else:
            retriever = Retriever(
                vector_db=self.vector_db,
                embedding_model=self.embedding_model,
                retrieval_strategy="dense"
            )
        
        # Create pipeline
        pipeline = RAGPipeline(
            vector_db=self.vector_db,
            llm=self.llm,
            retriever=retriever,
            collection_name=collection_name,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            **kwargs
        )
        
        self.rag_pipeline = pipeline
        return pipeline
    
    async def index_documents(
        self,
        documents: Union[List[str], List[Document], List[Dict[str, Any]]],
        collection_name: str = "documents",
        **kwargs
    ) -> Dict[str, Any]:
        """
        Index documents into the vector database.
        
        Args:
            documents: Documents to index
            collection_name: Target collection
            **kwargs: Additional parameters
            
        Returns:
            Indexing results
        """
        if not self.rag_pipeline:
            self.rag_pipeline = self.create_rag_pipeline(collection_name=collection_name)
        
        return await self.rag_pipeline.index_documents(documents, **kwargs)
    
    async def query(
        self,
        query: str,
        collection_name: str = "documents",
        top_k: int = 5,
        **kwargs
    ) -> ProcessingResult:
        """
        Query the system and get an answer.
        
        Args:
            query: User query
            collection_name: Collection to search
            top_k: Number of documents to retrieve
            **kwargs: Additional parameters
            
        Returns:
            Processing result with answer
        """
        if not self.rag_pipeline:
            self.rag_pipeline = self.create_rag_pipeline(collection_name=collection_name)
        
        return await self.rag_pipeline.process_query(
            query=query,
            top_k=top_k,
            **kwargs
        )
    
    async def search(
        self,
        query: str,
        collection_name: str = "documents",
        top_k: int = 5,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        Search for relevant documents without generation.
        
        Args:
            query: Search query
            collection_name: Collection to search
            top_k: Number of results
            **kwargs: Additional parameters
            
        Returns:
            List of search results
        """
        if not self.rag_pipeline:
            self.rag_pipeline = self.create_rag_pipeline(collection_name=collection_name)
        
        return await self.rag_pipeline.search(
            query=query,
            top_k=top_k,
            **kwargs
        )
    
    def set_llm(self, llm: Union[str, LLM]):
        """Change the language model."""
        if isinstance(llm, str):
            self.llm = create_llm(llm)
        else:
            self.llm = llm
        
        # Update pipeline if exists
        if self.rag_pipeline:
            self.rag_pipeline.llm = self.llm
    
    def set_retrieval_strategy(self, use_dpr: bool):
        """Switch between DPR and standard retrieval."""
        if use_dpr != self.use_dpr:
            self.use_dpr = use_dpr
            
            # Reinitialize encoders
            if use_dpr:
                self.encoder = DualEncoder()
                self.embedding_model = None
            else:
                self.embedding_model = SentenceTransformerEmbedding()
                self.encoder = None
            
            # Clear pipeline to force recreation
            self.rag_pipeline = None
    
    async def health_check(self) -> Dict[str, Any]:
        """Check health of all components."""
        results = {
            "status": "healthy",
            "components": {}
        }
        
        # Check vector DB
        try:
            db_health = await self.vector_db.health_check()
            results["components"]["vector_db"] = db_health
        except Exception as e:
            results["components"]["vector_db"] = {
                "status": "unhealthy",
                "error": str(e)
            }
            results["status"] = "degraded"
        
        # Check LLM
        try:
            llm_health = await self.llm.health_check()
            results["components"]["llm"] = llm_health
        except Exception as e:
            results["components"]["llm"] = {
                "status": "unhealthy",
                "error": str(e)
            }
            results["status"] = "degraded"
        
        # Check embeddings
        embedding_type = "dpr" if self.use_dpr else "sentence_transformer"
        results["components"]["embeddings"] = {
            "status": "healthy",
            "type": embedding_type
        }
        
        return results