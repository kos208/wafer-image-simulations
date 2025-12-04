"""
Wafer Alignment Mark Simulator

Physics-based simulator for generating realistic wafer alignment mark images.
"""

__version__ = "0.3.0"

from .parameters import SimulationParameters, sample_parameters
from .simulator import AlignmentMarkSimulator, simulate_from_params
from .mark_generator import MarkGenerator
from .optics import OpticsModel
from .camera import CameraModel
from .dataset_generator import DatasetGenerator, generate_training_dataset, load_dataset
from .evaluation import AlignmentEvaluator, evaluate_dataset
from .parameter_distributions import ParameterDistributions

__all__ = [
    "SimulationParameters",
    "sample_parameters",
    "AlignmentMarkSimulator",
    "simulate_from_params",
    "MarkGenerator",
    "OpticsModel",
    "CameraModel",
    "DatasetGenerator",
    "generate_training_dataset",
    "load_dataset",
    "AlignmentEvaluator",
    "evaluate_dataset",
    "ParameterDistributions",
]
