"""
Week 7: Fine-tuning with LoRA/QLoRA

This package provides fine-tuning utilities for LLMs.
"""

from .dataset_generator import DatasetGenerator
from .lora_trainer import LoRATrainer
from .model_evaluator import ModelEvaluator

__version__ = "1.0.0"
__all__ = [
    'DatasetGenerator',
    'LoRATrainer',
    'ModelEvaluator'
]
