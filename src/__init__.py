"""
StellarAI - Custom AI Development Framework

A comprehensive framework for building neural networks and machine learning models 
from scratch, focusing on understanding the fundamentals of AI/ML.
"""

__version__ = "0.1.0"
__author__ = "StellarAI Team"
__email__ = "team@stellarai.dev"

from .neural_networks import *
from .algorithms import *
from .utils import *

__all__ = [
    "neural_networks",
    "algorithms", 
    "utils",
]
