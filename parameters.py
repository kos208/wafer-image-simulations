"""
Parameter Space Definition

Structured physics vector p that conditions the simulation.
"""

import numpy as np
from typing import Dict, Any, Tuple
from dataclasses import dataclass


@dataclass
class SimulationParameters:
    """
    Complete parameter vector for wafer alignment mark simulation.
    
    This is the conditioning vector p that the model will use.
    """
    
    # ========== Geometry / Deformation ==========
    dx: float = 0.0  # Local offset in x (meters)
    dy: float = 0.0  # Local offset in y (meters)
    theta: float = 0.0  # Local rotation (radians)
    strain_x: float = 0.0  # X-axis strain
    strain_y: float = 0.0  # Y-axis strain
    shear: float = 0.0  # Shear deformation
    
    # ========== Pattern ==========
    mark_type: str = "grating"  # "grating" or "box_in_box"
    pitch: float = 1.0e-6  # Pattern pitch (meters)
    duty_cycle: float = 0.5  # Line width / pitch ratio (0-1)
    etch_depth: float = 0.1e-6  # Etch depth (meters), affects contrast
    
    # ========== Optics ==========
    wavelength: float = 0.5e-6  # Wavelength (meters)
    numerical_aperture: float = 0.5  # NA
    defocus: float = 0.0  # Defocus (meters, positive = away from focus)
    zernike_astigmatism: float = 0.0  # Zernike coefficient for astigmatism
    zernike_coma: float = 0.0  # Zernike coefficient for coma
    zernike_spherical: float = 0.0  # Zernike coefficient for spherical aberration
    
    # ========== Sensor ==========
    pixel_size: float = 6.5e-6  # Physical pixel size (meters)
    read_noise_sigma: float = 2.0  # Read noise standard deviation (electrons)
    shot_noise_factor: float = 1.0  # Shot noise scaling factor
    exposure_time: float = 0.1  # Exposure time (seconds)
    quantum_efficiency: float = 0.7  # Quantum efficiency (0-1)
    full_well_capacity: int = 20000  # Full well capacity (electrons)
    bit_depth: int = 12  # ADC bit depth
    
    # ========== Image ==========
    resolution: Tuple[int, int] = (256, 256)  # Output resolution (height, width)
    field_size: float = 20e-6  # Field of view size (meters)
    
    def to_vector(self) -> np.ndarray:
        """
        Convert parameters to a flat vector for conditioning.
        
        Returns:
        --------
        p : np.ndarray
            Parameter vector of shape (d,)
        """
        return np.array([
            self.dx,
            self.dy,
            self.theta,
            self.strain_x,
            self.strain_y,
            self.shear,
            # Pattern (mark_type encoded as 0=grating, 1=box_in_box)
            0.0 if self.mark_type == "grating" else 1.0,
            self.pitch,
            self.duty_cycle,
            self.etch_depth,
            # Optics
            self.wavelength,
            self.numerical_aperture,
            self.defocus,
            self.zernike_astigmatism,
            self.zernike_coma,
            self.zernike_spherical,
            # Sensor
            self.pixel_size,
            self.read_noise_sigma,
            self.shot_noise_factor,
            self.exposure_time,
        ])
    
    @classmethod
    def from_vector(cls, p: np.ndarray, resolution: Tuple[int, int] = (256, 256)) -> 'SimulationParameters':
        """
        Create parameters from a vector.
        
        Parameters:
        -----------
        p : np.ndarray
            Parameter vector
        resolution : tuple
            Image resolution
        
        Returns:
        --------
        params : SimulationParameters
        """
        return cls(
            dx=p[0],
            dy=p[1],
            theta=p[2],
            strain_x=p[3],
            strain_y=p[4],
            shear=p[5],
            mark_type="grating" if p[6] < 0.5 else "box_in_box",
            pitch=p[7],
            duty_cycle=p[8],
            etch_depth=p[9],
            wavelength=p[10],
            numerical_aperture=p[11],
            defocus=p[12],
            zernike_astigmatism=p[13],
            zernike_coma=p[14],
            zernike_spherical=p[15],
            pixel_size=p[16],
            read_noise_sigma=p[17],
            shot_noise_factor=p[18],
            exposure_time=p[19],
            resolution=resolution,
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            'geometry': {
                'dx': self.dx,
                'dy': self.dy,
                'theta': self.theta,
                'strain_x': self.strain_x,
                'strain_y': self.strain_y,
                'shear': self.shear,
            },
            'pattern': {
                'mark_type': self.mark_type,
                'pitch': self.pitch,
                'duty_cycle': self.duty_cycle,
                'etch_depth': self.etch_depth,
            },
            'optics': {
                'wavelength': self.wavelength,
                'numerical_aperture': self.numerical_aperture,
                'defocus': self.defocus,
                'zernike_astigmatism': self.zernike_astigmatism,
                'zernike_coma': self.zernike_coma,
                'zernike_spherical': self.zernike_spherical,
            },
            'sensor': {
                'pixel_size': self.pixel_size,
                'read_noise_sigma': self.read_noise_sigma,
                'shot_noise_factor': self.shot_noise_factor,
                'exposure_time': self.exposure_time,
                'quantum_efficiency': self.quantum_efficiency,
                'full_well_capacity': self.full_well_capacity,
                'bit_depth': self.bit_depth,
            },
            'image': {
                'resolution': self.resolution,
                'field_size': self.field_size,
            },
        }


def sample_parameters(
    resolution: Tuple[int, int] = (256, 256),
    mark_type: str = "grating",
    distribution_type: str = "default",
) -> SimulationParameters:
    """
    Sample random parameters from realistic distributions.
    
    Parameters:
    -----------
    resolution : tuple
        Image resolution
    mark_type : str
        "grating" or "box_in_box"
    distribution_type : str
        "default", "challenging", or "high_quality"
    
    Returns:
    --------
    params : SimulationParameters
    """
    # Use parameter distributions if available
    try:
        from parameter_distributions import ParameterDistributions
        
        if distribution_type == "challenging":
            dists = ParameterDistributions.get_challenging_distributions()
        elif distribution_type == "high_quality":
            dists = ParameterDistributions.get_high_quality_distributions()
        else:
            dists = ParameterDistributions.get_default_distributions()
        
        return ParameterDistributions.sample_from_distributions(dists, mark_type)
    except ImportError:
        # Fallback to original sampling
        pass
    
    # Sample from realistic ranges (original implementation)
    return SimulationParameters(
        # Small deformations
        dx=np.random.uniform(-0.5e-6, 0.5e-6),
        dy=np.random.uniform(-0.5e-6, 0.5e-6),
        theta=np.random.uniform(-0.01, 0.01),  # ~0.5 degrees
        strain_x=np.random.uniform(-0.001, 0.001),
        strain_y=np.random.uniform(-0.001, 0.001),
        shear=np.random.uniform(-0.001, 0.001),
        
        # Pattern
        mark_type=mark_type,
        pitch=np.random.uniform(0.5e-6, 2.0e-6),
        duty_cycle=np.random.uniform(0.3, 0.7),
        etch_depth=np.random.uniform(0.05e-6, 0.2e-6),
        
        # Optics
        wavelength=np.random.choice([0.4e-6, 0.5e-6, 0.6e-6]),
        numerical_aperture=np.random.uniform(0.4, 0.7),
        defocus=np.random.uniform(-1e-6, 1e-6),
        zernike_astigmatism=np.random.uniform(-0.1, 0.1),
        zernike_coma=np.random.uniform(-0.1, 0.1),
        zernike_spherical=np.random.uniform(-0.1, 0.1),
        
        # Sensor
        pixel_size=6.5e-6,
        read_noise_sigma=np.random.uniform(1.0, 3.0),
        shot_noise_factor=1.0,
        exposure_time=0.1,
        
        resolution=resolution,
    )

