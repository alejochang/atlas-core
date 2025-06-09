"""
Simple RAG Example

This example demonstrates basic usage of Atlas Core for a simple Q&A system.
"""

import asyncio
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src import AtlasCore


async def main():
    """Run a simple RAG example."""
    
    # Initialize Atlas Core with default settings
    atlas = AtlasCore()
    
    # Sample documents about planets
    documents = [
        "Mercury is the smallest planet in our Solar System and the closest to the Sun.",
        "Venus is the second planet from the Sun and is Earth's closest planetary neighbor.",
        "Earth is the third planet from the Sun and the only astronomical object known to harbor life.",
        "Mars is the fourth planet from the Sun and is often called the Red Planet due to iron oxide on its surface.",
        "Jupiter is the fifth planet from the Sun and the largest in the Solar System.",
        "Saturn is the sixth planet from the Sun and is famous for its prominent ring system.",
        "Uranus is the seventh planet from the Sun and has the third-largest planetary radius.",
        "Neptune is the eighth and farthest planet from the Sun in the Solar System."
    ]
    
    # Index documents
    print("Indexing documents...")
    result = await atlas.index_documents(documents)
    print(f"Indexed {result['documents_indexed']} documents into {result['chunks_created']} chunks")
    
    # Ask questions
    questions = [
        "Which planet is closest to the Sun?",
        "What makes Mars appear red?",
        "Which planet has rings?",
        "What is special about Earth?"
    ]
    
    print("\n" + "="*50 + "\n")
    
    for question in questions:
        print(f"Question: {question}")
        
        # Get answer
        result = await atlas.query(question, top_k=3)
        
        print(f"Answer: {result.content}")
        print(f"Confidence: {result.confidence:.2f}")
        
        # Show retrieved documents
        if result.retrieval_results:
            print("Retrieved contexts:")
            for i, doc in enumerate(result.retrieval_results[:2], 1):
                print(f"  {i}. {doc['text'][:100]}... (score: {doc['score']:.3f})")
        
        print("\n" + "-"*50 + "\n")


if __name__ == "__main__":
    asyncio.run(main())