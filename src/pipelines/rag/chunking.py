"""
Text chunking strategies for RAG pipelines.
"""

from typing import List, Dict, Any, Optional
from enum import Enum
import re
import logging

logger = logging.getLogger(__name__)


class ChunkingStrategy(Enum):
    """Available chunking strategies."""
    FIXED_SIZE = "fixed_size"
    SENTENCE = "sentence"
    PARAGRAPH = "paragraph"
    SEMANTIC = "semantic"
    RECURSIVE = "recursive"


class TextChunker:
    """
    Text chunking utility for preparing documents for embedding.
    
    Supports multiple chunking strategies to optimize for different
    types of content and use cases.
    """
    
    def __init__(
        self,
        strategy: ChunkingStrategy = ChunkingStrategy.RECURSIVE,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        separators: Optional[List[str]] = None
    ):
        """
        Initialize text chunker.
        
        Args:
            strategy: Chunking strategy to use
            chunk_size: Target size for chunks (in characters)
            chunk_overlap: Overlap between consecutive chunks
            separators: Custom separators for recursive splitting
        """
        self.strategy = strategy
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Default separators for recursive strategy
        self.separators = separators or [
            "\n\n",  # Double newline (paragraphs)
            "\n",    # Single newline
            ". ",    # Sentence ending
            "! ",    # Exclamation
            "? ",    # Question
            "; ",    # Semicolon
            ", ",    # Comma
            " ",     # Space
            ""       # Character level
        ]
    
    def chunk_text(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[str]:
        """
        Chunk text according to the configured strategy.
        
        Args:
            text: Text to chunk
            metadata: Optional metadata to help with chunking
            
        Returns:
            List of text chunks
        """
        if self.strategy == ChunkingStrategy.FIXED_SIZE:
            return self._fixed_size_chunking(text)
        elif self.strategy == ChunkingStrategy.SENTENCE:
            return self._sentence_chunking(text)
        elif self.strategy == ChunkingStrategy.PARAGRAPH:
            return self._paragraph_chunking(text)
        elif self.strategy == ChunkingStrategy.RECURSIVE:
            return self._recursive_chunking(text)
        elif self.strategy == ChunkingStrategy.SEMANTIC:
            return self._semantic_chunking(text, metadata)
        else:
            logger.warning(f"Unknown strategy {self.strategy}, using fixed size")
            return self._fixed_size_chunking(text)
    
    def _fixed_size_chunking(self, text: str) -> List[str]:
        """Simple fixed-size chunking with overlap."""
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            end = start + self.chunk_size
            
            # Try to find a good break point
            if end < text_length:
                # Look for space near the end
                space_idx = text.rfind(' ', start + self.chunk_size - 50, end)
                if space_idx > start:
                    end = space_idx
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            # Move start position with overlap
            start = end - self.chunk_overlap
            if start >= text_length:
                break
        
        return chunks
    
    def _sentence_chunking(self, text: str) -> List[str]:
        """Chunk by sentences, respecting size limits."""
        # Simple sentence splitting
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        chunks = []
        current_chunk = []
        current_size = 0
        
        for sentence in sentences:
            sentence_size = len(sentence)
            
            if current_size + sentence_size > self.chunk_size and current_chunk:
                # Save current chunk
                chunks.append(' '.join(current_chunk))
                
                # Start new chunk with overlap
                if self.chunk_overlap > 0 and len(current_chunk) > 1:
                    # Include last sentence(s) for overlap
                    overlap_size = 0
                    overlap_sentences = []
                    for sent in reversed(current_chunk):
                        overlap_size += len(sent)
                        overlap_sentences.insert(0, sent)
                        if overlap_size >= self.chunk_overlap:
                            break
                    current_chunk = overlap_sentences
                    current_size = overlap_size
                else:
                    current_chunk = []
                    current_size = 0
            
            current_chunk.append(sentence)
            current_size += sentence_size
        
        # Add final chunk
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        return chunks
    
    def _paragraph_chunking(self, text: str) -> List[str]:
        """Chunk by paragraphs, combining small ones."""
        paragraphs = text.split('\n\n')
        
        chunks = []
        current_chunk = []
        current_size = 0
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            para_size = len(para)
            
            if current_size + para_size > self.chunk_size and current_chunk:
                chunks.append('\n\n'.join(current_chunk))
                current_chunk = []
                current_size = 0
            
            current_chunk.append(para)
            current_size += para_size
        
        if current_chunk:
            chunks.append('\n\n'.join(current_chunk))
        
        return chunks
    
    def _recursive_chunking(self, text: str) -> List[str]:
        """
        Recursively split text using multiple separators.
        
        This is the most sophisticated strategy, trying to keep
        semantic units together while respecting size limits.
        """
        return self._recursive_split(text, self.separators)
    
    def _recursive_split(
        self,
        text: str,
        separators: List[str]
    ) -> List[str]:
        """Helper for recursive splitting."""
        final_chunks = []
        
        # Base case: text is small enough
        if len(text) <= self.chunk_size:
            return [text.strip()] if text.strip() else []
        
        # Try each separator
        for separator in separators:
            if separator and separator in text:
                splits = text.split(separator)
                
                # Reconstruct with separator
                current_chunk = []
                current_size = 0
                
                for i, split in enumerate(splits):
                    split_size = len(split)
                    separator_size = len(separator) if i < len(splits) - 1 else 0
                    
                    if current_size + split_size + separator_size > self.chunk_size and current_chunk:
                        # Process current chunk
                        chunk_text = separator.join(current_chunk)
                        if len(chunk_text) > self.chunk_size:
                            # Still too big, recursively split
                            sub_chunks = self._recursive_split(
                                chunk_text,
                                separators[separators.index(separator) + 1:]
                            )
                            final_chunks.extend(sub_chunks)
                        else:
                            final_chunks.append(chunk_text)
                        
                        # Start new chunk with overlap
                        current_chunk = []
                        current_size = 0
                    
                    current_chunk.append(split)
                    current_size += split_size + separator_size
                
                # Handle final chunk
                if current_chunk:
                    chunk_text = separator.join(current_chunk)
                    if len(chunk_text) > self.chunk_size and separator != separators[-1]:
                        sub_chunks = self._recursive_split(
                            chunk_text,
                            separators[separators.index(separator) + 1:]
                        )
                        final_chunks.extend(sub_chunks)
                    else:
                        final_chunks.append(chunk_text)
                
                return final_chunks
        
        # No separator found or last separator
        # Split by character count as last resort
        return self._fixed_size_chunking(text)
    
    def _semantic_chunking(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[str]:
        """
        Semantic chunking based on content structure.
        
        This is a placeholder for more advanced semantic chunking
        that could use NLP models to identify semantic boundaries.
        """
        # For now, fall back to recursive chunking
        # In a full implementation, this could:
        # - Use sentence transformers to find semantic boundaries
        # - Identify topic shifts
        # - Preserve document structure (headings, lists, etc.)
        logger.info("Semantic chunking not fully implemented, using recursive strategy")
        return self._recursive_chunking(text)
    
    def chunk_documents(
        self,
        documents: List[str],
        metadata_list: Optional[List[Dict[str, Any]]] = None
    ) -> List[Dict[str, Any]]:
        """
        Chunk multiple documents and track their origins.
        
        Args:
            documents: List of documents to chunk
            metadata_list: Optional metadata for each document
            
        Returns:
            List of chunks with metadata including source document info
        """
        all_chunks = []
        
        for doc_idx, doc in enumerate(documents):
            doc_metadata = {}
            if metadata_list and doc_idx < len(metadata_list):
                doc_metadata = metadata_list[doc_idx]
            
            chunks = self.chunk_text(doc, doc_metadata)
            
            for chunk_idx, chunk in enumerate(chunks):
                chunk_info = {
                    "text": chunk,
                    "metadata": {
                        **doc_metadata,
                        "source_document_index": doc_idx,
                        "chunk_index": chunk_idx,
                        "total_chunks": len(chunks)
                    }
                }
                all_chunks.append(chunk_info)
        
        return all_chunks