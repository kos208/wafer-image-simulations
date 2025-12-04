"""
Dataset Generation

Generate large synthetic datasets for training and evaluation.
Implements section 3.1: Pure synthetic data from physics model.
"""

import numpy as np
import os
import json
from typing import List, Dict, Optional, Tuple

try:
    from tqdm import tqdm
except ImportError:
    # Fallback if tqdm not available
    def tqdm(iterable, desc=""):
        return iterable

try:
    import h5py
    HAS_H5PY = True
except ImportError:
    HAS_H5PY = False

try:
    from .parameters import SimulationParameters, sample_parameters
    from .simulator import AlignmentMarkSimulator, simulate_from_params
except ImportError:
    from parameters import SimulationParameters, sample_parameters
    from simulator import AlignmentMarkSimulator, simulate_from_params


class DatasetGenerator:
    """
    Generates synthetic datasets from physics model.
    """
    
    def __init__(
        self,
        output_dir: str = "datasets",
        resolution: Tuple[int, int] = (256, 256),
        mark_type: str = "grating",
    ):
        """
        Initialize dataset generator.
        
        Parameters:
        -----------
        output_dir : str
            Directory to save datasets
        resolution : tuple
            Image resolution
        mark_type : str
            Mark type to generate
        """
        self.output_dir = output_dir
        self.resolution = resolution
        self.mark_type = mark_type
        
        os.makedirs(output_dir, exist_ok=True)
    
    def generate_dataset(
        self,
        n_samples: int,
        photons_per_pixel: float = 2000.0,
        return_intermediate: bool = False,
        save_format: str = "hdf5",  # "hdf5" or "numpy"
        filename: Optional[str] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Generate dataset of synthetic images.
        
        Parameters:
        -----------
        n_samples : int
            Number of samples to generate
        photons_per_pixel : float
            Photon count scaling
        return_intermediate : bool
            If True, also saves intermediate steps
        save_format : str
            "hdf5" or "numpy"
        filename : str, optional
            Output filename (without extension)
        
        Returns:
        --------
        dataset : dict
            Dictionary with 'images', 'parameters', 'ground_truth'
        """
        if filename is None:
            filename = f"alignment_marks_{self.mark_type}_{n_samples}"
        
        print(f"Generating {n_samples} samples...")
        print(f"  Resolution: {self.resolution}")
        print(f"  Mark type: {self.mark_type}")
        
        # Storage
        images = []
        parameters = []
        ground_truth = []
        
        if return_intermediate:
            objects = []
            deformed = []
            optical = []
        
        # Generate samples
        for i in tqdm(range(n_samples), desc="Generating"):
            # Sample parameters
            params = sample_parameters(
                resolution=self.resolution,
                mark_type=self.mark_type,
            )
            
            # Simulate
            simulator = AlignmentMarkSimulator(params)
            result = simulator.simulate(
                return_intermediate=return_intermediate,
                photons_per_pixel=photons_per_pixel,
            )
            
            # Store
            images.append(result['final'])
            parameters.append(params.to_vector())
            
            # Ground truth (deformation parameters)
            gt = np.array([
                params.dx,
                params.dy,
                params.theta,
                params.strain_x,
                params.strain_y,
                params.shear,
            ])
            ground_truth.append(gt)
            
            if return_intermediate:
                objects.append(result['object'])
                deformed.append(result['deformed'])
                optical.append(result['optical'])
        
        # Convert to arrays
        dataset = {
            'images': np.array(images),
            'parameters': np.array(parameters),
            'ground_truth': np.array(ground_truth),
        }
        
        if return_intermediate:
            dataset['objects'] = np.array(objects)
            dataset['deformed'] = np.array(deformed)
            dataset['optical'] = np.array(optical)
        
        # Save
        if save_format == "hdf5":
            if HAS_H5PY:
                self._save_hdf5(dataset, filename)
            else:
                print("  Warning: h5py not available, falling back to numpy format")
                self._save_numpy(dataset, filename)
        elif save_format == "numpy":
            self._save_numpy(dataset, filename)
        else:
            raise ValueError(f"Unknown save_format: {save_format}")
        
        # Save metadata
        self._save_metadata(dataset, filename, photons_per_pixel)
        
        print(f"\n✓ Dataset saved to {self.output_dir}/")
        print(f"  Images shape: {dataset['images'].shape}")
        print(f"  Parameters shape: {dataset['parameters'].shape}")
        print(f"  Ground truth shape: {dataset['ground_truth'].shape}")
        
        return dataset
    
    def _save_hdf5(self, dataset: Dict[str, np.ndarray], filename: str):
        """Save dataset in HDF5 format."""
        filepath = os.path.join(self.output_dir, f"{filename}.h5")
        
        with h5py.File(filepath, 'w') as f:
            for key, value in dataset.items():
                f.create_dataset(key, data=value, compression='gzip')
        
        print(f"  Saved HDF5: {filepath}")
    
    def _save_numpy(self, dataset: Dict[str, np.ndarray], filename: str):
        """Save dataset in NumPy format."""
        filepath = os.path.join(self.output_dir, f"{filename}.npz")
        np.savez_compressed(filepath, **dataset)
        print(f"  Saved NumPy: {filepath}")
    
    def _save_metadata(self, dataset: Dict[str, np.ndarray], filename: str, photons_per_pixel: float):
        """Save metadata JSON."""
        metadata = {
            'n_samples': len(dataset['images']),
            'resolution': self.resolution,
            'mark_type': self.mark_type,
            'photons_per_pixel': photons_per_pixel,
            'image_shape': list(dataset['images'].shape),
            'parameter_dim': dataset['parameters'].shape[1],
            'ground_truth_dim': dataset['ground_truth'].shape[1],
            'parameter_names': [
                'dx', 'dy', 'theta', 'strain_x', 'strain_y', 'shear',
                'mark_type', 'pitch', 'duty_cycle', 'etch_depth',
                'wavelength', 'numerical_aperture', 'defocus',
                'zernike_astigmatism', 'zernike_coma', 'zernike_spherical',
                'pixel_size', 'read_noise_sigma', 'shot_noise_factor', 'exposure_time',
            ],
            'ground_truth_names': [
                'dx', 'dy', 'theta', 'strain_x', 'strain_y', 'shear',
            ],
        }
        
        filepath = os.path.join(self.output_dir, f"{filename}_metadata.json")
        with open(filepath, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"  Saved metadata: {filepath}")


def generate_training_dataset(
    n_samples: int = 10000,
    output_dir: str = "datasets",
    resolution: Tuple[int, int] = (256, 256),
    mark_type: str = "grating",
) -> Dict[str, np.ndarray]:
    """
    Convenience function to generate training dataset.
    
    Parameters:
    -----------
    n_samples : int
        Number of samples
    output_dir : str
        Output directory
    resolution : tuple
        Image resolution
    mark_type : str
        Mark type
    
    Returns:
    --------
    dataset : dict
        Generated dataset
    """
    generator = DatasetGenerator(
        output_dir=output_dir,
        resolution=resolution,
        mark_type=mark_type,
    )
    
    return generator.generate_dataset(
        n_samples=n_samples,
        photons_per_pixel=2000.0,
        return_intermediate=False,
        save_format="hdf5",
    )


def load_dataset(filepath: str) -> Dict[str, np.ndarray]:
    """
    Load dataset from file.
    
    Parameters:
    -----------
    filepath : str
        Path to .h5 or .npz file
    
    Returns:
    --------
    dataset : dict
        Loaded dataset
    """
    if filepath.endswith('.h5'):
        if not HAS_H5PY:
            raise ImportError("h5py required to load .h5 files. Install with: pip install h5py")
        with h5py.File(filepath, 'r') as f:
            dataset = {key: np.array(f[key]) for key in f.keys()}
    elif filepath.endswith('.npz'):
        data = np.load(filepath)
        dataset = {key: data[key] for key in data.keys()}
    else:
        raise ValueError(f"Unknown file format: {filepath}")
    
    return dataset

