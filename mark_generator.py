"""
Alignment Mark Generator

Generates alignment mark patterns (gratings, box-in-box) as binary/gray masks.
"""

import numpy as np
from typing import Tuple

try:
    from .parameters import SimulationParameters
except ImportError:
    from parameters import SimulationParameters


class MarkGenerator:
    """
    Generates alignment mark patterns in object space.
    """
    
    def __init__(self, params: SimulationParameters):
        """
        Initialize mark generator.
        
        Parameters:
        -----------
        params : SimulationParameters
            Simulation parameters
        """
        self.params = params
        self.height, self.width = params.resolution
        self.field_size = params.field_size
        
        # Physical coordinates
        self.pixel_size_phys = self.field_size / max(self.height, self.width)
        self.y_phys = np.arange(self.height) * self.pixel_size_phys - self.field_size / 2
        self.x_phys = np.arange(self.width) * self.pixel_size_phys - self.field_size / 2
        self.Y, self.X = np.meshgrid(self.y_phys, self.x_phys, indexing='ij')
    
    def generate(self) -> np.ndarray:
        """
        Generate alignment mark pattern.
        
        Returns:
        --------
        pattern : np.ndarray
            Binary/gray pattern (0-1) in object space
        """
        if self.params.mark_type == "grating":
            return self._generate_grating()
        elif self.params.mark_type == "box_in_box":
            return self._generate_box_in_box()
        else:
            raise ValueError(f"Unknown mark type: {self.params.mark_type}")
    
    def _generate_grating(self) -> np.ndarray:
        """
        Generate grating pattern (parallel lines).
        
        Returns:
        --------
        pattern : np.ndarray
            Grating pattern (0-1)
        """
        # Create grating along x-direction
        line_width = self.params.pitch * self.params.duty_cycle
        
        # Distance from nearest line center
        x_centers = np.arange(
            -self.field_size / 2,
            self.field_size / 2 + self.params.pitch,
            self.params.pitch
        )
        
        pattern = np.zeros((self.height, self.width))
        
        for xc in x_centers:
            # Distance from this line center
            dist = np.abs(self.X - xc)
            # Line profile (Gaussian for smooth edges)
            line = np.exp(-(dist**2) / (2 * (line_width / 4)**2))
            pattern = np.maximum(pattern, line)
        
        # Normalize to 0-1
        pattern = pattern / (pattern.max() + 1e-10)
        
        # Apply etch depth effect (affects contrast)
        # Deeper etch = higher contrast
        contrast = 0.5 + 0.5 * (self.params.etch_depth / 0.2e-6)  # Normalize to 0.2um
        pattern = pattern * contrast + (1 - contrast) * 0.5
        
        return np.clip(pattern, 0, 1)
    
    def _generate_box_in_box(self) -> np.ndarray:
        """
        Generate box-in-box pattern.
        
        Returns:
        --------
        pattern : np.ndarray
            Box-in-box pattern (0-1)
        """
        # Outer box size
        outer_size = self.field_size * 0.8
        inner_size = self.field_size * 0.4
        
        # Box width
        box_width = self.params.pitch * 0.5
        
        pattern = np.zeros((self.height, self.width))
        
        # Outer box
        outer_mask = (
            (np.abs(self.X) < outer_size / 2) & (np.abs(self.Y) < outer_size / 2) &
            ~(
                (np.abs(self.X) < outer_size / 2 - box_width) &
                (np.abs(self.Y) < outer_size / 2 - box_width)
            )
        )
        
        # Inner box
        inner_mask = (
            (np.abs(self.X) < inner_size / 2) & (np.abs(self.Y) < inner_size / 2) &
            ~(
                (np.abs(self.X) < inner_size / 2 - box_width) &
                (np.abs(self.Y) < inner_size / 2 - box_width)
            )
        )
        
        pattern[outer_mask] = 1.0
        pattern[inner_mask] = 1.0
        
        # Apply etch depth effect
        contrast = 0.5 + 0.5 * (self.params.etch_depth / 0.2e-6)
        pattern = pattern * contrast + (1 - contrast) * 0.5
        
        return np.clip(pattern, 0, 1)
    
    def apply_deformation(self, pattern: np.ndarray) -> np.ndarray:
        """
        Apply geometric deformations to pattern.
        
        Parameters:
        -----------
        pattern : np.ndarray
            Input pattern
        
        Returns:
        --------
        deformed : np.ndarray
            Deformed pattern
        """
        # Create transformation matrix
        # Translation
        x_new = self.X - self.params.dx
        y_new = self.Y - self.params.dy
        
        # Rotation
        cos_t = np.cos(self.params.theta)
        sin_t = np.sin(self.params.theta)
        x_rot = x_new * cos_t - y_new * sin_t
        y_rot = x_new * sin_t + y_new * cos_t
        
        # Strain and shear
        x_final = x_rot * (1 + self.params.strain_x) + y_rot * self.params.shear
        y_final = y_rot * (1 + self.params.strain_y)
        
        # Interpolate
        from scipy.ndimage import map_coordinates
        coords = np.array([y_final.ravel(), x_final.ravel()])
        # Normalize coordinates to pixel indices
        coords[0] = (coords[0] + self.field_size / 2) / self.pixel_size_phys
        coords[1] = (coords[1] + self.field_size / 2) / self.pixel_size_phys
        
        deformed = map_coordinates(
            pattern, coords, order=1, mode='constant', cval=0.5, prefilter=False
        )
        deformed = deformed.reshape(pattern.shape)
        
        return np.clip(deformed, 0, 1)

