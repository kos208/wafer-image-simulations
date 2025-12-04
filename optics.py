"""
Optics Model

Computes PSF with Zernike aberrations and applies optical effects.
"""

import numpy as np
from scipy.fft import fft2, ifft2, fftshift, ifftshift
from typing import Tuple

try:
    from .parameters import SimulationParameters
except ImportError:
    from parameters import SimulationParameters


class OpticsModel:
    """
    Models optical system with PSF computation including Zernike aberrations.
    """
    
    def __init__(self, params: SimulationParameters):
        """
        Initialize optics model.
        
        Parameters:
        -----------
        params : SimulationParameters
            Simulation parameters
        """
        self.params = params
        self.height, self.width = params.resolution
        self.field_size = params.field_size
        
        # Spatial frequency coordinates
        self.pixel_size_phys = self.field_size / max(self.height, self.width)
        self.du = 1.0 / (self.width * self.pixel_size_phys)
        self.dv = 1.0 / (self.height * self.pixel_size_phys)
        
        u = np.arange(-self.width // 2, self.width // 2) * self.du
        v = np.arange(-self.height // 2, self.height // 2) * self.dv
        self.U, self.V = np.meshgrid(u, v, indexing='ij')
        self.RHO = np.sqrt(self.U**2 + self.V**2)
        self.THETA = np.arctan2(self.V, self.U)
        
        # Cutoff frequency (NA / wavelength)
        self.f_cutoff = self.params.numerical_aperture / self.params.wavelength
        
    def compute_psf(self) -> np.ndarray:
        """
        Compute Point Spread Function with Zernike aberrations.
        
        PSF = |FT{ pupil * exp(i * φ_aberration) }|^2
        
        Returns:
        --------
        psf : np.ndarray
            Normalized PSF
        """
        # Circular pupil
        pupil = (self.RHO <= self.f_cutoff).astype(float)
        
        # Phase aberrations (Zernike polynomials)
        phase = self._compute_zernike_phase()
        
        # Add defocus
        phase += self._compute_defocus_phase()
        
        # Complex pupil function
        pupil_complex = pupil * np.exp(1j * phase)
        
        # Compute PSF via FFT
        psf_complex = fftshift(fft2(ifftshift(pupil_complex)))
        psf = np.abs(psf_complex)**2
        
        # Normalize
        psf = psf / (psf.sum() + 1e-10)
        
        return psf
    
    def _compute_zernike_phase(self) -> np.ndarray:
        """
        Compute phase from Zernike coefficients.
        
        Returns:
        --------
        phase : np.ndarray
            Phase in radians
        """
        # Normalize radial coordinate to pupil radius
        rho_norm = self.RHO / (self.f_cutoff + 1e-10)
        rho_norm = np.clip(rho_norm, 0, 1)
        
        phase = np.zeros_like(rho_norm)
        
        # Zernike polynomials (simplified forms)
        # Astigmatism (Z5, Z6): r^2 * cos(2θ), r^2 * sin(2θ)
        if self.params.zernike_astigmatism != 0:
            phase += self.params.zernike_astigmatism * rho_norm**2 * np.cos(2 * self.THETA)
        
        # Coma (Z7, Z8): (3r^3 - 2r) * cos(θ), (3r^3 - 2r) * sin(θ)
        if self.params.zernike_coma != 0:
            phase += self.params.zernike_coma * (3 * rho_norm**3 - 2 * rho_norm) * np.cos(self.THETA)
        
        # Spherical (Z9): 6r^4 - 6r^2 + 1
        if self.params.zernike_spherical != 0:
            phase += self.params.zernike_spherical * (6 * rho_norm**4 - 6 * rho_norm**2 + 1)
        
        return phase
    
    def _compute_defocus_phase(self) -> np.ndarray:
        """
        Compute defocus phase.
        
        Returns:
        --------
        phase : np.ndarray
            Defocus phase in radians
        """
        if self.params.defocus == 0:
            return np.zeros_like(self.RHO)
        
        # Defocus phase: π * defocus * NA^2 * (ρ/λ)^2
        rho_norm = self.RHO / (self.f_cutoff + 1e-10)
        rho_norm = np.clip(rho_norm, 0, 1)
        
        phase = np.pi * self.params.defocus * self.params.numerical_aperture**2 * rho_norm**2 / self.params.wavelength
        
        return phase
    
    def apply_optics(self, object_image: np.ndarray) -> np.ndarray:
        """
        Apply optical effects (PSF convolution).
        
        Parameters:
        -----------
        object_image : np.ndarray
            Object space image
        
        Returns:
        --------
        image_optics : np.ndarray
            Image after optical effects
        """
        psf = self.compute_psf()
        
        # Convolve using FFT
        object_fft = fft2(object_image)
        psf_fft = fft2(fftshift(psf))
        image_fft = object_fft * psf_fft
        image_optics = np.real(ifft2(image_fft))
        
        # Normalize to preserve intensity
        image_optics = np.maximum(image_optics, 0)
        image_optics = image_optics / (image_optics.max() + 1e-10) * object_image.max()
        
        return image_optics

