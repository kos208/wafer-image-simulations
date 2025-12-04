"""
Main Wafer Alignment Mark Simulator

Complete physics-based simulation pipeline: p → image
"""

import numpy as np
from typing import Tuple, Dict, Optional

try:
    from .parameters import SimulationParameters
    from .mark_generator import MarkGenerator
    from .optics import OpticsModel
    from .camera import CameraModel
except ImportError:
    from parameters import SimulationParameters
    from mark_generator import MarkGenerator
    from optics import OpticsModel
    from camera import CameraModel


class AlignmentMarkSimulator:
    """
    Complete simulator for wafer alignment marks.
    
    Pipeline:
    1. Generate mark pattern (object space)
    2. Apply deformations
    3. Apply optical effects (PSF)
    4. Apply camera sensor effects (noise, quantization)
    """
    
    def __init__(self, params: Optional[SimulationParameters] = None):
        """
        Initialize simulator.
        
        Parameters:
        -----------
        params : SimulationParameters, optional
            Simulation parameters. If None, uses defaults.
        """
        if params is None:
            params = SimulationParameters()
        self.params = params
        
        # Initialize components
        self.mark_generator = MarkGenerator(params)
        self.optics = OpticsModel(params)
        self.camera = CameraModel(params)
    
    def simulate(
        self,
        return_intermediate: bool = False,
        photons_per_pixel: float = 1000.0,
    ) -> Dict[str, np.ndarray]:
        """
        Run complete simulation pipeline.
        
        Parameters:
        -----------
        return_intermediate : bool
            If True, returns intermediate steps
        photons_per_pixel : float
            Photon count scaling
        
        Returns:
        --------
        result : dict
            Dictionary with:
            - 'final': Final camera output
            - 'object': Object space pattern (if return_intermediate)
            - 'deformed': After deformation (if return_intermediate)
            - 'optical': After optics (if return_intermediate)
        """
        result = {}
        
        # Step 1: Generate mark pattern
        object_pattern = self.mark_generator.generate()
        if return_intermediate:
            result['object'] = object_pattern.copy()
        
        # Step 2: Apply deformations
        deformed_pattern = self.mark_generator.apply_deformation(object_pattern)
        if return_intermediate:
            result['deformed'] = deformed_pattern.copy()
        
        # Step 3: Apply optical effects
        optical_image = self.optics.apply_optics(deformed_pattern)
        if return_intermediate:
            result['optical'] = optical_image.copy()
        
        # Step 4: Apply camera effects
        final_image = self.camera.simulate(optical_image, photons_per_pixel=photons_per_pixel)
        result['final'] = final_image
        
        return result
    
    def update_parameters(self, params: SimulationParameters):
        """
        Update simulation parameters.
        
        Parameters:
        -----------
        params : SimulationParameters
            New parameters
        """
        self.params = params
        self.mark_generator = MarkGenerator(params)
        self.optics = OpticsModel(params)
        self.camera = CameraModel(params)


def simulate_from_params(
    params: SimulationParameters,
    return_intermediate: bool = False,
    photons_per_pixel: float = 1000.0,
) -> Dict[str, np.ndarray]:
    """
    Convenience function to simulate from parameters.
    
    Parameters:
    -----------
    params : SimulationParameters
        Simulation parameters
    return_intermediate : bool
        Return intermediate steps
    photons_per_pixel : float
        Photon count scaling
    
    Returns:
    --------
    result : dict
        Simulation results
    """
    simulator = AlignmentMarkSimulator(params)
    return simulator.simulate(
        return_intermediate=return_intermediate,
        photons_per_pixel=photons_per_pixel,
    )
