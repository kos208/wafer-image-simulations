"""
Evaluation Metrics

Implements section 6: Evaluation & metrics for alignment accuracy.
"""

import numpy as np
from typing import Dict, Tuple, Optional
from scipy import ndimage
from scipy.optimize import minimize

try:
    from .parameters import SimulationParameters
except ImportError:
    from parameters import SimulationParameters


class AlignmentEvaluator:
    """
    Evaluates alignment accuracy on synthetic images.
    """
    
    def __init__(self):
        """Initialize evaluator."""
        pass
    
    def estimate_alignment(
        self,
        image: np.ndarray,
        mark_type: str = "grating",
        method: str = "correlation",
    ) -> Dict[str, float]:
        """
        Estimate alignment parameters from image.
        
        Parameters:
        -----------
        image : np.ndarray
            Input image
        mark_type : str
            Type of mark ("grating" or "box_in_box")
        method : str
            Method: "correlation" or "template_matching"
        
        Returns:
        --------
        estimates : dict
            Estimated parameters (dx, dy, theta, ...)
        """
        if method == "correlation":
            return self._correlation_based_alignment(image, mark_type)
        elif method == "template_matching":
            return self._template_matching_alignment(image, mark_type)
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def _correlation_based_alignment(
        self,
        image: np.ndarray,
        mark_type: str,
    ) -> Dict[str, float]:
        """
        Simple correlation-based alignment estimation.
        
        For gratings, estimates pitch and phase.
        """
        # Normalize image
        image_norm = (image.astype(float) - image.mean()) / (image.std() + 1e-10)
        
        # For gratings, use FFT to find dominant frequency
        if mark_type == "grating":
            # 2D FFT
            fft_image = np.fft.fft2(image_norm)
            fft_shift = np.fft.fftshift(fft_image)
            power_spectrum = np.abs(fft_shift)**2
            
            # Find peak (excluding DC)
            h, w = power_spectrum.shape
            center_y, center_x = h // 2, w // 2
            
            # Mask out center
            y, x = np.ogrid[:h, :w]
            mask = ((y - center_y)**2 + (x - center_x)**2) > 100
            power_spectrum_masked = power_spectrum * mask
            
            # Find peak
            peak_idx = np.unravel_index(
                np.argmax(power_spectrum_masked),
                power_spectrum_masked.shape
            )
            
            # Estimate pitch from frequency
            freq_y = peak_idx[0] - center_y
            freq_x = peak_idx[1] - center_x
            
            # Estimate phase shift (dx, dy)
            phase = np.angle(fft_shift[peak_idx])
            
            # Rough estimates (simplified)
            dx_est = phase * w / (2 * np.pi * freq_x) if freq_x != 0 else 0.0
            dy_est = phase * h / (2 * np.pi * freq_y) if freq_y != 0 else 0.0
            
            return {
                'dx': dx_est * 1e-6,  # Convert to meters (rough)
                'dy': dy_est * 1e-6,
                'theta': 0.0,  # Not estimated in this simple version
                'strain_x': 0.0,
                'strain_y': 0.0,
                'shear': 0.0,
            }
        
        else:
            # For box-in-box, use center of mass
            center_y, center_x = ndimage.center_of_mass(image_norm)
            h, w = image_norm.shape
            
            dx_est = (center_x - w / 2) * 1e-6  # Rough conversion
            dy_est = (center_y - h / 2) * 1e-6
            
            return {
                'dx': dx_est,
                'dy': dy_est,
                'theta': 0.0,
                'strain_x': 0.0,
                'strain_y': 0.0,
                'shear': 0.0,
            }
    
    def _template_matching_alignment(
        self,
        image: np.ndarray,
        mark_type: str,
    ) -> Dict[str, float]:
        """
        Template matching based alignment.
        
        (Simplified version - would need reference template)
        """
        # For now, fall back to correlation
        return self._correlation_based_alignment(image, mark_type)
    
    def evaluate_bias_variance(
        self,
        estimates: np.ndarray,
        ground_truth: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """
        Compute bias and variance of estimates.
        
        Parameters:
        -----------
        estimates : np.ndarray
            Shape (n_samples, n_params) - estimated parameters
        ground_truth : np.ndarray
            Shape (n_samples, n_params) - ground truth parameters
        
        Returns:
        --------
        metrics : dict
            Dictionary with bias, variance, MSE for each parameter
        """
        errors = estimates - ground_truth
        
        # Bias: E[estimate - truth]
        bias = np.mean(errors, axis=0)
        
        # Variance: Var(estimate - truth)
        variance = np.var(errors, axis=0)
        
        # MSE: E[(estimate - truth)^2]
        mse = np.mean(errors**2, axis=0)
        
        # RMSE
        rmse = np.sqrt(mse)
        
        # Parameter names
        param_names = ['dx', 'dy', 'theta', 'strain_x', 'strain_y', 'shear']
        
        metrics = {
            'bias': bias,
            'variance': variance,
            'mse': mse,
            'rmse': rmse,
            'param_names': param_names,
        }
        
        return metrics
    
    def compute_alignment_accuracy(
        self,
        images: np.ndarray,
        ground_truth: np.ndarray,
        mark_type: str = "grating",
    ) -> Dict[str, np.ndarray]:
        """
        Compute alignment accuracy on a dataset.
        
        Parameters:
        -----------
        images : np.ndarray
            Shape (n_samples, height, width) - images
        ground_truth : np.ndarray
            Shape (n_samples, n_params) - ground truth parameters
        mark_type : str
            Mark type
        
        Returns:
        --------
        metrics : dict
            Evaluation metrics
        """
        n_samples = len(images)
        estimates = []
        
        print(f"Evaluating alignment on {n_samples} images...")
        
        for i, image in enumerate(images):
            est = self.estimate_alignment(image, mark_type=mark_type)
            estimates.append([
                est['dx'],
                est['dy'],
                est['theta'],
                est['strain_x'],
                est['strain_y'],
                est['shear'],
            ])
        
        estimates = np.array(estimates)
        
        # Compute bias/variance
        metrics = self.evaluate_bias_variance(estimates, ground_truth)
        
        return metrics


def evaluate_dataset(
    dataset_path: str,
    mark_type: str = "grating",
) -> Dict[str, np.ndarray]:
    """
    Evaluate alignment accuracy on a dataset.
    
    Parameters:
    -----------
    dataset_path : str
        Path to dataset file
    mark_type : str
        Mark type
    
    Returns:
    --------
    metrics : dict
        Evaluation metrics
    """
    from dataset_generator import load_dataset
    
    # Load dataset
    dataset = load_dataset(dataset_path)
    images = dataset['images']
    ground_truth = dataset['ground_truth']
    
    # Evaluate
    evaluator = AlignmentEvaluator()
    metrics = evaluator.compute_alignment_accuracy(
        images, ground_truth, mark_type=mark_type
    )
    
    return metrics

