"""
Parameter Distribution Utilities

Define realistic parameter distributions for dataset generation.
"""

import numpy as np
from typing import Dict, Callable
from scipy import stats

try:
    from .parameters import SimulationParameters
except ImportError:
    from parameters import SimulationParameters


class ParameterDistributions:
    """
    Defines realistic parameter distributions for sampling.
    """
    
    @staticmethod
    def get_default_distributions() -> Dict[str, Callable]:
        """
        Get default parameter distributions.
        
        Returns:
        --------
        distributions : dict
            Dictionary mapping parameter names to sampling functions
        """
        return {
            # Geometry - small deformations
            'dx': lambda: np.random.uniform(-0.5e-6, 0.5e-6),
            'dy': lambda: np.random.uniform(-0.5e-6, 0.5e-6),
            'theta': lambda: np.random.uniform(-0.01, 0.01),  # ~0.5 degrees
            'strain_x': lambda: np.random.uniform(-0.001, 0.001),
            'strain_y': lambda: np.random.uniform(-0.001, 0.001),
            'shear': lambda: np.random.uniform(-0.001, 0.001),
            
            # Pattern
            'pitch': lambda: np.random.uniform(0.5e-6, 2.0e-6),
            'duty_cycle': lambda: np.random.beta(5, 5),  # Centered around 0.5
            'etch_depth': lambda: np.random.uniform(0.05e-6, 0.2e-6),
            
            # Optics
            'wavelength': lambda: np.random.choice([0.4e-6, 0.5e-6, 0.6e-6]),
            'numerical_aperture': lambda: np.random.uniform(0.4, 0.7),
            'defocus': lambda: np.random.normal(0, 0.5e-6),  # Gaussian around focus
            'zernike_astigmatism': lambda: np.random.normal(0, 0.05),
            'zernike_coma': lambda: np.random.normal(0, 0.05),
            'zernike_spherical': lambda: np.random.normal(0, 0.05),
            
            # Sensor
            'read_noise_sigma': lambda: np.random.uniform(1.0, 3.0),
            'shot_noise_factor': lambda: 1.0,  # Fixed
            'exposure_time': lambda: 0.1,  # Fixed
        }
    
    @staticmethod
    def sample_from_distributions(
        distributions: Dict[str, Callable],
        mark_type: str = "grating",
    ) -> SimulationParameters:
        """
        Sample parameters from distributions.
        
        Parameters:
        -----------
        distributions : dict
            Parameter distributions
        mark_type : str
            Mark type
        
        Returns:
        --------
        params : SimulationParameters
            Sampled parameters
        """
        return SimulationParameters(
            # Geometry
            dx=distributions['dx'](),
            dy=distributions['dy'](),
            theta=distributions['theta'](),
            strain_x=distributions['strain_x'](),
            strain_y=distributions['strain_y'](),
            shear=distributions['shear'](),
            
            # Pattern
            mark_type=mark_type,
            pitch=distributions['pitch'](),
            duty_cycle=distributions['duty_cycle'](),
            etch_depth=distributions['etch_depth'](),
            
            # Optics
            wavelength=distributions['wavelength'](),
            numerical_aperture=distributions['numerical_aperture'](),
            defocus=distributions['defocus'](),
            zernike_astigmatism=distributions['zernike_astigmatism'](),
            zernike_coma=distributions['zernike_coma'](),
            zernike_spherical=distributions['zernike_spherical'](),
            
            # Sensor
            read_noise_sigma=distributions['read_noise_sigma'](),
            shot_noise_factor=distributions['shot_noise_factor'](),
            exposure_time=distributions['exposure_time'](),
        )
    
    @staticmethod
    def get_challenging_distributions() -> Dict[str, Callable]:
        """
        Get challenging parameter distributions (more noise, larger deformations).
        
        Returns:
        --------
        distributions : dict
            Challenging parameter distributions
        """
        dists = ParameterDistributions.get_default_distributions()
        
        # Override with more challenging values
        dists['dx'] = lambda: np.random.uniform(-1.0e-6, 1.0e-6)  # Larger offset
        dists['dy'] = lambda: np.random.uniform(-1.0e-6, 1.0e-6)
        dists['theta'] = lambda: np.random.uniform(-0.02, 0.02)  # Larger rotation
        dists['read_noise_sigma'] = lambda: np.random.uniform(2.0, 5.0)  # More noise
        dists['defocus'] = lambda: np.random.normal(0, 1.0e-6)  # More defocus
        
        return dists
    
    @staticmethod
    def get_high_quality_distributions() -> Dict[str, Callable]:
        """
        Get high-quality parameter distributions (low noise, small deformations).
        
        Returns:
        --------
        distributions : dict
            High-quality parameter distributions
        """
        dists = ParameterDistributions.get_default_distributions()
        
        # Override with high-quality values
        dists['dx'] = lambda: np.random.uniform(-0.1e-6, 0.1e-6)  # Smaller offset
        dists['dy'] = lambda: np.random.uniform(-0.1e-6, 0.1e-6)
        dists['theta'] = lambda: np.random.uniform(-0.002, 0.002)  # Smaller rotation
        dists['read_noise_sigma'] = lambda: np.random.uniform(0.5, 1.5)  # Less noise
        dists['defocus'] = lambda: np.random.normal(0, 0.2e-6)  # Less defocus
        dists['zernike_astigmatism'] = lambda: np.random.normal(0, 0.02)  # Less aberration
        dists['zernike_coma'] = lambda: np.random.normal(0, 0.02)
        dists['zernike_spherical'] = lambda: np.random.normal(0, 0.02)
        
        return dists

