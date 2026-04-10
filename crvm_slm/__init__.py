"""CRVM-SLM: a small language model for the CRVM Agent domain.

Public API:
    from crvm_slm import CRVMSmallLM, ModelConfig, TrainConfig, train
    from crvm_slm import CRVMGenerator, GenerationConfig
    from crvm_slm import CRVMSLMProvider, install_into_crvm_agent
"""
from .model import CRVMSmallLM, ModelConfig
from .train import TrainConfig, train
from .generate import CRVMGenerator, GenerationConfig
from .crvm_adapter import CRVMSLMProvider, install_into_crvm_agent

__version__ = "0.1.0"
__all__ = [
    "CRVMSmallLM",
    "ModelConfig",
    "TrainConfig",
    "train",
    "CRVMGenerator",
    "GenerationConfig",
    "CRVMSLMProvider",
    "install_into_crvm_agent",
]
