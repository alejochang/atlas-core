"""Factory for creating language model instances."""

from typing import Optional, Dict, Any
import logging

from .base import LLM, LLMConfig
from .local import LocalLLM
from .openai import OpenAILLM

logger = logging.getLogger(__name__)


def create_llm(
    model_name: str,
    model_type: Optional[str] = None,
    **kwargs
) -> LLM:
    """
    Create a language model instance.
    
    Args:
        model_name: Name of the model (e.g., "gpt-4", "google/flan-t5-base")
        model_type: Optional type hint ("openai", "local", "mistral", etc.)
        **kwargs: Additional configuration parameters
        
    Returns:
        LLM instance
        
    Examples:
        # Create OpenAI model
        llm = create_llm("gpt-4", api_key="...")
        
        # Create local model
        llm = create_llm("google/flan-t5-base")
        
        # Explicit type
        llm = create_llm("custom-model", model_type="local")
    """
    # Create config
    config = LLMConfig(model_name=model_name, **kwargs)
    
    # Determine model type if not specified
    if model_type is None:
        model_type = _infer_model_type(model_name)
    
    logger.info(f"Creating {model_type} LLM for model: {model_name}")
    
    # Create appropriate LLM instance
    if model_type == "openai":
        return OpenAILLM(config)
    elif model_type == "local":
        return LocalLLM(config)
    elif model_type == "mistral":
        # Could add MistralLLM implementation
        raise NotImplementedError("Mistral LLM not yet implemented. Use OpenAI-compatible API.")
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def _infer_model_type(model_name: str) -> str:
    """
    Infer the model type from the model name.
    
    Args:
        model_name: Name of the model
        
    Returns:
        Inferred model type
    """
    model_lower = model_name.lower()
    
    # OpenAI models
    if any(name in model_lower for name in ["gpt-3", "gpt-4", "davinci", "curie", "babbage", "ada"]):
        return "openai"
    
    # Mistral models
    elif any(name in model_lower for name in ["mistral", "mixtral"]):
        return "mistral"
    
    # Anthropic models
    elif any(name in model_lower for name in ["claude"]):
        return "anthropic"
    
    # Default to local for HuggingFace models
    else:
        return "local"


class LLMRegistry:
    """
    Registry for managing multiple LLM instances.
    
    Useful for applications that need to switch between different models.
    """
    
    def __init__(self):
        self._models: Dict[str, LLM] = {}
        self._default: Optional[str] = None
    
    def register(self, name: str, model: LLM, set_default: bool = False):
        """Register a model with a name."""
        self._models[name] = model
        if set_default or self._default is None:
            self._default = name
        logger.info(f"Registered LLM: {name}")
    
    def get(self, name: Optional[str] = None) -> LLM:
        """Get a model by name or the default model."""
        if name is None:
            name = self._default
        
        if name not in self._models:
            raise KeyError(f"Model '{name}' not found in registry")
        
        return self._models[name]
    
    def create_and_register(
        self,
        name: str,
        model_name: str,
        model_type: Optional[str] = None,
        set_default: bool = False,
        **kwargs
    ) -> LLM:
        """Create and register a model in one step."""
        model = create_llm(model_name, model_type, **kwargs)
        self.register(name, model, set_default)
        return model
    
    def list_models(self) -> List[str]:
        """List all registered model names."""
        return list(self._models.keys())
    
    def set_default(self, name: str):
        """Set the default model."""
        if name not in self._models:
            raise KeyError(f"Model '{name}' not found in registry")
        self._default = name