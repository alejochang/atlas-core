"""
Example: Customer Support Domain Module

This example shows how to build a domain-specific module on top of Atlas Core
for a customer support use case.
"""

import logging
from typing import List, Dict, Any, Optional
from enum import Enum
from datetime import datetime

from ..core import AtlasCore, Document, ProcessingResult
from ..pipelines.reasoning import ReasoningPipeline, ReasoningTask

logger = logging.getLogger(__name__)


class TicketPriority(Enum):
    """Ticket priority levels."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class TicketCategory(Enum):
    """Support ticket categories."""
    TECHNICAL = "technical"
    BILLING = "billing"
    PRODUCT = "product"
    GENERAL = "general"


class CustomerSupportDomain:
    """
    Domain-specific module for customer support.
    
    This module demonstrates how to:
    1. Structure domain-specific data
    2. Implement custom processing logic
    3. Use Atlas Core for intelligent responses
    4. Maintain domain context
    """
    
    def __init__(self, atlas_core: AtlasCore):
        """
        Initialize customer support domain.
        
        Args:
            atlas_core: Atlas Core instance
        """
        self.atlas = atlas_core
        
        # Create domain-specific collections
        self.kb_collection = "support_knowledge_base"
        self.tickets_collection = "support_tickets"
        self.faq_collection = "support_faq"
        
        # Initialize domain-specific pipeline
        self.support_pipeline = self.atlas.create_rag_pipeline(
            collection_name=self.kb_collection,
            chunk_size=512,
            chunk_overlap=50
        )
        
        # Create reasoning pipeline for ticket analysis
        self.reasoning = ReasoningPipeline(
            llm=self.atlas.llm,
            default_task=ReasoningTask.ANALYSIS
        )
        
        logger.info("Customer Support Domain initialized")
    
    async def load_knowledge_base(
        self,
        documents: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Load support documentation into knowledge base.
        
        Args:
            documents: List of support documents with metadata
            
        Returns:
            Loading results
        """
        # Format documents for indexing
        formatted_docs = []
        for doc in documents:
            formatted_docs.append({
                "content": doc["content"],
                "metadata": {
                    "type": "knowledge_base",
                    "category": doc.get("category", "general"),
                    "product": doc.get("product"),
                    "version": doc.get("version"),
                    "last_updated": doc.get("last_updated", datetime.utcnow().isoformat())
                }
            })
        
        return await self.atlas.index_documents(
            documents=formatted_docs,
            collection_name=self.kb_collection
        )
    
    async def process_ticket(
        self,
        ticket_text: str,
        customer_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Process a customer support ticket.
        
        This method:
        1. Analyzes the ticket to determine category and priority
        2. Searches for relevant solutions
        3. Generates a response
        
        Args:
            ticket_text: The customer's issue description
            customer_id: Optional customer identifier
            metadata: Additional ticket metadata
            
        Returns:
            Processed ticket with analysis and suggested response
        """
        # Analyze ticket
        analysis = await self._analyze_ticket(ticket_text)
        
        # Search for relevant solutions
        search_query = await self._generate_search_query(ticket_text, analysis)
        solutions = await self.support_pipeline.search(
            query=search_query,
            top_k=5,
            filters={"category": analysis["category"]} if analysis.get("category") else None
        )
        
        # Generate response
        response = await self._generate_response(
            ticket_text=ticket_text,
            analysis=analysis,
            solutions=solutions,
            customer_id=customer_id
        )
        
        # Store ticket for future reference
        ticket_doc = Document.create(
            content=ticket_text,
            metadata={
                "type": "ticket",
                "customer_id": customer_id,
                "category": analysis.get("category"),
                "priority": analysis.get("priority"),
                "sentiment": analysis.get("sentiment"),
                "resolved": False,
                **(metadata or {})
            }
        )
        
        # Index the ticket
        await self.atlas.index_documents(
            documents=[ticket_doc],
            collection_name=self.tickets_collection
        )
        
        return {
            "ticket_id": ticket_doc.id,
            "analysis": analysis,
            "suggested_response": response,
            "relevant_solutions": solutions,
            "confidence": self._calculate_confidence(analysis, solutions)
        }
    
    async def _analyze_ticket(self, ticket_text: str) -> Dict[str, Any]:
        """Analyze ticket to extract key information."""
        analysis_prompt = f"""
        Analyze this customer support ticket and extract:
        1. Category (technical/billing/product/general)
        2. Priority (low/medium/high/critical)
        3. Main issue summary
        4. Customer sentiment (positive/neutral/negative/angry)
        5. Key entities (product names, error codes, etc.)
        
        Ticket: {ticket_text}
        
        Provide the analysis in this format:
        Category: [category]
        Priority: [priority]
        Summary: [one line summary]
        Sentiment: [sentiment]
        Entities: [comma-separated list]
        """
        
        analysis_text = await self.reasoning.llm.generate(
            prompt=analysis_prompt,
            temperature=0.3,
            max_tokens=200
        )
        
        # Parse the analysis
        analysis = self._parse_analysis(analysis_text)
        return analysis
    
    async def _generate_search_query(
        self,
        ticket_text: str,
        analysis: Dict[str, Any]
    ) -> str:
        """Generate an optimized search query for finding solutions."""
        # Use the main issue summary and entities
        summary = analysis.get("summary", ticket_text[:100])
        entities = analysis.get("entities", [])
        
        # Combine for search
        query_parts = [summary]
        if entities:
            query_parts.extend(entities[:3])  # Top 3 entities
        
        return " ".join(query_parts)
    
    async def _generate_response(
        self,
        ticket_text: str,
        analysis: Dict[str, Any],
        solutions: List[Dict[str, Any]],
        customer_id: Optional[str] = None
    ) -> str:
        """Generate a customer response based on analysis and solutions."""
        # Prepare context from solutions
        solution_context = []
        for sol in solutions[:3]:  # Top 3 solutions
            solution_context.append(sol["text"])
        
        # Generate response with appropriate tone
        sentiment = analysis.get("sentiment", "neutral")
        priority = analysis.get("priority", "medium")
        
        system_prompt = self._get_response_prompt(sentiment, priority)
        
        response = await self.atlas.llm.generate_with_context(
            query=f"Customer issue: {ticket_text}\n\nProvide a helpful response.",
            context=solution_context,
            system_prompt=system_prompt,
            temperature=0.7,
            max_tokens=300
        )
        
        return response
    
    def _parse_analysis(self, analysis_text: str) -> Dict[str, Any]:
        """Parse the analysis text into structured data."""
        analysis = {}
        
        lines = analysis_text.strip().split('\n')
        for line in lines:
            if ':' in line:
                key, value = line.split(':', 1)
                key = key.strip().lower()
                value = value.strip()
                
                if key == "category":
                    analysis["category"] = value.lower()
                elif key == "priority":
                    analysis["priority"] = value.lower()
                elif key == "summary":
                    analysis["summary"] = value
                elif key == "sentiment":
                    analysis["sentiment"] = value.lower()
                elif key == "entities":
                    analysis["entities"] = [e.strip() for e in value.split(',')]
        
        return analysis
    
    def _get_response_prompt(self, sentiment: str, priority: str) -> str:
        """Get appropriate system prompt based on sentiment and priority."""
        base_prompt = "You are a helpful customer support agent. "
        
        # Adjust tone based on sentiment
        if sentiment == "angry":
            base_prompt += "The customer is upset. Be extra empathetic and apologetic. "
        elif sentiment == "negative":
            base_prompt += "The customer is frustrated. Show understanding and patience. "
        
        # Adjust urgency based on priority
        if priority == "critical":
            base_prompt += "This is a critical issue. Provide immediate actionable steps. "
        elif priority == "high":
            base_prompt += "This is a high-priority issue. Be thorough and specific. "
        
        base_prompt += "Provide a clear, helpful response based on the available solutions."
        
        return base_prompt
    
    def _calculate_confidence(
        self,
        analysis: Dict[str, Any],
        solutions: List[Dict[str, Any]]
    ) -> float:
        """Calculate confidence score for the response."""
        confidence = 0.5  # Base confidence
        
        # Boost confidence if we found good solutions
        if solutions:
            avg_score = sum(s.get("score", 0) for s in solutions) / len(solutions)
            confidence += avg_score * 0.3
        
        # Boost confidence if analysis is complete
        if all(k in analysis for k in ["category", "priority", "summary"]):
            confidence += 0.2
        
        return min(confidence, 1.0)
    
    async def get_similar_tickets(
        self,
        ticket_text: str,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """Find similar previously resolved tickets."""
        results = await self.atlas.search(
            query=ticket_text,
            collection_name=self.tickets_collection,
            top_k=top_k,
            filters={"type": "ticket", "resolved": True}
        )
        
        return results
    
    async def generate_faq_entry(
        self,
        question: str,
        answer: str,
        category: Optional[str] = None
    ) -> str:
        """Generate a polished FAQ entry from a question and answer."""
        faq_prompt = f"""
        Create a professional FAQ entry from this Q&A:
        
        Question: {question}
        Answer: {answer}
        
        Make it clear, concise, and helpful. Include any relevant warnings or tips.
        """
        
        faq_entry = await self.reasoning.llm.generate(
            prompt=faq_prompt,
            temperature=0.5,
            max_tokens=300
        )
        
        # Store in FAQ collection
        await self.atlas.index_documents(
            documents=[{
                "content": faq_entry,
                "metadata": {
                    "type": "faq",
                    "original_question": question,
                    "category": category,
                    "created_at": datetime.utcnow().isoformat()
                }
            }],
            collection_name=self.faq_collection
        )
        
        return faq_entry


# Example usage
async def demo_customer_support():
    """Demonstrate the customer support domain module."""
    from ..vector_db import InMemoryVectorDB
    
    # Initialize Atlas Core
    atlas = AtlasCore(
        vector_db=InMemoryVectorDB(),
        llm="google/flan-t5-base",  # or any other model
        use_dpr=False  # Use standard embeddings for simplicity
    )
    
    # Create customer support domain
    support = CustomerSupportDomain(atlas)
    
    # Load some knowledge base articles
    kb_docs = [
        {
            "content": "To reset your password, go to Settings > Security > Change Password. You'll need to verify your email.",
            "category": "technical",
            "product": "web_app"
        },
        {
            "content": "Billing cycles run from the 1st to the last day of each month. Invoices are sent on the 1st.",
            "category": "billing",
            "product": "all"
        },
        {
            "content": "Error code E-401 indicates an authentication failure. Please check your credentials and try again.",
            "category": "technical",
            "product": "api"
        }
    ]
    
    await support.load_knowledge_base(kb_docs)
    
    # Process a support ticket
    ticket = "I keep getting error E-401 when trying to use the API. This is really frustrating!"
    
    result = await support.process_ticket(
        ticket_text=ticket,
        customer_id="customer_123"
    )
    
    print(f"Ticket Analysis: {result['analysis']}")
    print(f"Suggested Response: {result['suggested_response']}")
    print(f"Confidence: {result['confidence']}")
    
    return result