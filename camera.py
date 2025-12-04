"""
Camera Sensor Model

Models camera with proper noise (Poisson, Gaussian, PRNU) and quantization.
"""

import numpy as np
from typing import Tuple

try:
    from .parameters import SimulationParameters
except ImportError:
    from parameters import SimulationParameters


class CameraModel:
    """
    Models camera sensor with realistic noise characteristics.
    """
    
    def __init__(self, params: SimulationParameters):
        """
        Initialize camera model.
        
        Parameters:
        -----------
        params : SimulationParameters
            Simulation parameters
        """
        self.params = params
        
        # PRNU (Pixel Response Non-Uniformity) - multiplicative variation
        # Generate once and reuse
        np.random.seed(42)  # For reproducibility, but can be randomized
        self.prnu = 1.0 + np.random.normal(0, 0.02, size=params.resolution)  # 2% variation
        self.prnu = np.clip(self.prnu, 0.95, 1.05)
        
    def simulate(self, optical_image: np.ndarray, photons_per_pixel: float = 1000.0) -> np.ndarray:
        """
        Complete camera simulation pipeline.
        
        Parameters:
        -----------
        optical_image : np.ndarray
            Image after optics (normalized 0-1)
        photons_per_pixel : float
            Scaling factor for photon counts
        
        Returns:
        --------
        camera_image : np.ndarray
            Final camera output (quantized)
        """
        # Normalize input
        if optical_image.max() > 1.0:
            optical_image = optical_image / optical_image.max()
        
        # Convert to photon counts
        photons = optical_image * photons_per_pixel
        
        # Apply quantum efficiency
        electrons = photons * self.params.quantum_efficiency
        
        # Apply PRNU (pixel response non-uniformity)
        electrons = electrons * self.prnu
        
        # Add shot noise (Poisson)
        electrons = np.random.poisson(np.maximum(electrons, 0))
        
        # Scale by shot noise factor
        electrons = electrons * self.params.shot_noise_factor
        
        # Add read noise (Gaussian)
        read_noise = np.random.normal(0, self.params.read_noise_sigma, size=electrons.shape)
        electrons = electrons + read_noise
        
        # Clip to full well capacity
        electrons = np.clip(electrons, 0, self.params.full_well_capacity)
        
        # Convert to ADU (assuming gain = 1 for simplicity)
        adu = electrons
        
        # Quantize
        max_adu = 2**self.params.bit_depth - 1
        adu = np.clip(adu, 0, max_adu)
        quantized = np.round(adu).astype(np.uint16)
        
        return quantized
    
    def downsample(self, image: np.ndarray) -> np.ndarray:
        """
        Downsample to sensor pixel grid if needed.
        
        Parameters:
        -----------
        image : np.ndarray
            Input image
        
        Returns:
        --------
        downsampled : np.ndarray
            Downsampled image
        """
        # For now, assume image is already at sensor resolution
        # In future, could implement proper downsampling
        return image

