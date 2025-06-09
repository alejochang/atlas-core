"""
Reasoning Pipeline for advanced text generation and analysis.
"""

import logging
from typing import List, Dict, Any, Optional, Union
from enum import Enum

from ...core.interfaces import Pipeline, ProcessingResult
from ...core.llm import LLM

logger = logging.getLogger(__name__)


class ReasoningTask(Enum):
    """Types of reasoning tasks."""
    SUMMARIZATION = "summarization"
    QUESTION_ANSWERING = "question_answering"
    EXPLANATION = "explanation"
    ANALYSIS = "analysis"
    INSTRUCTION_FOLLOWING = "instruction_following"
    COMPARISON = "comparison"
    EXTRACTION = "extraction"


class ReasoningPipeline(Pipeline):
    """
    Pipeline for reasoning and synthesis tasks.
    
    Handles various reasoning tasks like summarization, Q&A,
    explanation generation, and instruction following.
    """
    
    def __init__(
        self,
        llm: LLM,
        default_task: ReasoningTask = ReasoningTask.QUESTION_ANSWERING,
        **kwargs
    ):
        """
        Initialize reasoning pipeline.
        
        Args:
            llm: Language model for generation
            default_task: Default reasoning task
            **kwargs: Additional configuration
        """
        super().__init__(name="ReasoningPipeline")
        
        self.llm = llm
        self.default_task = default_task
        self.config = kwargs
        
        # Task-specific prompts
        self.task_prompts = {
            ReasoningTask.SUMMARIZATION: {
                "system": "You are a helpful assistant that creates concise, accurate summaries.",
                "template": "Please summarize the following text:\n\n{input}\n\nSummary:"
            },
            ReasoningTask.QUESTION_ANSWERING: {
                "system": "You are a helpful assistant that answers questions accurately based on the provided context.",
                "template": "Context: {context}\n\nQuestion: {question}\n\nAnswer:"
            },
            ReasoningTask.EXPLANATION: {
                "system": "You are a helpful assistant that provides clear, detailed explanations.",
                "template": "Please explain the following:\n\n{input}\n\nExplanation:"
            },
            ReasoningTask.ANALYSIS: {
                "system": "You are an analytical assistant that provides thorough analysis.",
                "template": "Please analyze the following:\n\n{input}\n\nAnalysis:"
            },
            ReasoningTask.INSTRUCTION_FOLLOWING: {
                "system": "You are a helpful assistant that follows instructions precisely.",
                "template": "{instruction}\n\nInput: {input}\n\nOutput:"
            },
            ReasoningTask.COMPARISON: {
                "system": "You are a helpful assistant that makes detailed comparisons.",
                "template": "Please compare the following:\n\n{items}\n\nComparison:"
            },
            ReasoningTask.EXTRACTION: {
                "system": "You are a helpful assistant that extracts specific information accurately.",
                "template": "Extract {target} from the following text:\n\n{input}\n\nExtracted information:"
            }
        }
    
    async def process_query(
        self,
        query: str,
        task: Optional[ReasoningTask] = None,
        context: Optional[Union[str, List[str]]] = None,
        **kwargs
    ) -> ProcessingResult:
        """
        Process a query through the reasoning pipeline.
        
        Args:
            query: Input query or text
            task: Reasoning task to perform
            context: Optional context for the task
            **kwargs: Task-specific parameters
            
        Returns:
            ProcessingResult with generated output
        """
        task = task or self.default_task
        
        # Route to appropriate task handler
        if task == ReasoningTask.SUMMARIZATION:
            result = await self.summarize(query, **kwargs)
        elif task == ReasoningTask.QUESTION_ANSWERING:
            result = await self.answer_question(query, context, **kwargs)
        elif task == ReasoningTask.EXPLANATION:
            result = await self.explain(query, **kwargs)
        elif task == ReasoningTask.ANALYSIS:
            result = await self.analyze(query, **kwargs)
        elif task == ReasoningTask.INSTRUCTION_FOLLOWING:
            result = await self.follow_instruction(query, context, **kwargs)
        elif task == ReasoningTask.COMPARISON:
            result = await self.compare(query, **kwargs)
        elif task == ReasoningTask.EXTRACTION:
            result = await self.extract(query, **kwargs)
        else:
            raise ValueError(f"Unknown reasoning task: {task}")
        
        return ProcessingResult(
            content=result,
            execution_path="REASONING",
            confidence=0.9,  # High confidence for direct generation
            metadata={
                "task": task.value,
                "model": self.llm.model_name,
                "query_length": len(query)
            }
        )
    
    async def summarize(
        self,
        text: str,
        max_length: Optional[int] = None,
        style: str = "concise",
        **kwargs
    ) -> str:
        """
        Summarize the given text.
        
        Args:
            text: Text to summarize
            max_length: Maximum length of summary
            style: Summary style (concise, detailed, bullet_points)
            **kwargs: Additional parameters
            
        Returns:
            Summary text
        """
        prompts = self.task_prompts[ReasoningTask.SUMMARIZATION]
        
        # Customize system prompt based on style
        system_prompt = prompts["system"]
        if style == "bullet_points":
            system_prompt += " Use bullet points to organize key information."
        elif style == "detailed":
            system_prompt += " Provide a comprehensive summary covering all important points."
        
        # Format prompt
        prompt = prompts["template"].format(input=text)
        
        # Generate summary
        summary = await self.llm.generate(
            prompt=prompt,
            max_tokens=max_length or 256,
            temperature=0.3,  # Lower temperature for factual summarization
            **kwargs
        )
        
        return summary.strip()
    
    async def answer_question(
        self,
        question: str,
        context: Optional[Union[str, List[str]]] = None,
        **kwargs
    ) -> str:
        """
        Answer a question based on optional context.
        
        Args:
            question: The question to answer
            context: Optional context (string or list of strings)
            **kwargs: Additional parameters
            
        Returns:
            Answer text
        """
        prompts = self.task_prompts[ReasoningTask.QUESTION_ANSWERING]
        
        if context:
            # Format context
            if isinstance(context, list):
                context_str = "\n\n".join(context)
            else:
                context_str = context
            
            # Use context-based answering
            answer = await self.llm.generate_with_context(
                query=question,
                context=[context_str] if isinstance(context, str) else context,
                system_prompt=prompts["system"],
                **kwargs
            )
        else:
            # Direct question answering
            prompt = f"Question: {question}\n\nAnswer:"
            answer = await self.llm.generate(
                prompt=prompt,
                temperature=0.7,
                **kwargs
            )
        
        return answer.strip()
    
    async def explain(
        self,
        topic: str,
        level: str = "general",
        **kwargs
    ) -> str:
        """
        Generate an explanation for a topic.
        
        Args:
            topic: Topic to explain
            level: Explanation level (simple, general, technical)
            **kwargs: Additional parameters
            
        Returns:
            Explanation text
        """
        prompts = self.task_prompts[ReasoningTask.EXPLANATION]
        
        # Customize based on level
        system_prompt = prompts["system"]
        if level == "simple":
            system_prompt += " Explain in simple terms that anyone can understand."
        elif level == "technical":
            system_prompt += " Provide a detailed technical explanation."
        
        # Generate explanation
        prompt = prompts["template"].format(input=topic)
        
        explanation = await self.llm.generate(
            prompt=prompt,
            temperature=0.5,
            **kwargs
        )
        
        return explanation.strip()
    
    async def analyze(
        self,
        text: str,
        aspects: Optional[List[str]] = None,
        **kwargs
    ) -> str:
        """
        Analyze text from specified aspects.
        
        Args:
            text: Text to analyze
            aspects: Specific aspects to focus on
            **kwargs: Additional parameters
            
        Returns:
            Analysis text
        """
        prompts = self.task_prompts[ReasoningTask.ANALYSIS]
        
        # Customize prompt with aspects
        if aspects:
            aspect_str = ", ".join(aspects)
            prompt = f"Please analyze the following text, focusing on {aspect_str}:\n\n{text}\n\nAnalysis:"
        else:
            prompt = prompts["template"].format(input=text)
        
        analysis = await self.llm.generate(
            prompt=prompt,
            temperature=0.4,
            **kwargs
        )
        
        return analysis.strip()
    
    async def follow_instruction(
        self,
        instruction: str,
        input_text: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Follow a specific instruction.
        
        Args:
            instruction: The instruction to follow
            input_text: Optional input text
            **kwargs: Additional parameters
            
        Returns:
            Generated output following the instruction
        """
        prompts = self.task_prompts[ReasoningTask.INSTRUCTION_FOLLOWING]
        
        # Format prompt
        if input_text:
            prompt = prompts["template"].format(
                instruction=instruction,
                input=input_text
            )
        else:
            prompt = f"{instruction}\n\nOutput:"
        
        output = await self.llm.generate(
            prompt=prompt,
            temperature=0.7,
            **kwargs
        )
        
        return output.strip()
    
    async def compare(
        self,
        items: Union[List[str], str],
        criteria: Optional[List[str]] = None,
        **kwargs
    ) -> str:
        """
        Compare items based on criteria.
        
        Args:
            items: Items to compare (list or formatted string)
            criteria: Comparison criteria
            **kwargs: Additional parameters
            
        Returns:
            Comparison text
        """
        prompts = self.task_prompts[ReasoningTask.COMPARISON]
        
        # Format items
        if isinstance(items, list):
            items_str = "\n".join(f"{i+1}. {item}" for i, item in enumerate(items))
        else:
            items_str = items
        
        # Add criteria if specified
        if criteria:
            criteria_str = ", ".join(criteria)
            prompt = f"Please compare the following based on {criteria_str}:\n\n{items_str}\n\nComparison:"
        else:
            prompt = prompts["template"].format(items=items_str)
        
        comparison = await self.llm.generate(
            prompt=prompt,
            temperature=0.5,
            **kwargs
        )
        
        return comparison.strip()
    
    async def extract(
        self,
        text: str,
        target: str,
        format: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Extract specific information from text.
        
        Args:
            text: Source text
            target: What to extract (e.g., "key points", "dates", "names")
            format: Output format (e.g., "json", "list", "table")
            **kwargs: Additional parameters
            
        Returns:
            Extracted information
        """
        prompts = self.task_prompts[ReasoningTask.EXTRACTION]
        
        # Format prompt
        prompt = prompts["template"].format(
            target=target,
            input=text
        )
        
        if format:
            prompt += f"\n\nFormat the output as: {format}"
        
        extraction = await self.llm.generate(
            prompt=prompt,
            temperature=0.2,  # Low temperature for accurate extraction
            **kwargs
        )
        
        return extraction.strip()
    
    def set_default_task(self, task: ReasoningTask):
        """Set the default reasoning task."""
        self.default_task = task
        logger.info(f"Default reasoning task set to: {task.value}")