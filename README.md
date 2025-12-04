# Wafer Alignment Mark Simulator

A focused, physics-based simulator for generating realistic wafer alignment mark images. This tool generates synthetic images of alignment marks (gratings, box-in-box) with proper optical effects, camera noise, and geometric deformations.

## Scope

**First version focuses on:**
- 1-2 mark types: Gratings and box-in-box patterns
- Single layer/material stack
- Fixed resolution: 256×256 pixels (configurable)
- 2-3 deformation modes: Translation (dx, dy), rotation (theta), small affine warp (strain, shear)
- Grayscale images

**Product definition:**
> "A conditional generator of realistic wafer alignment mark images, given optical + deformation parameters."

## Architecture

### Parameter Space

The simulator uses a structured physics vector `p` that conditions the simulation:

- **Geometry/Deformation**: dx, dy, theta, strain_x, strain_y, shear
- **Pattern**: mark_type, pitch, duty_cycle, etch_depth
- **Optics**: wavelength, NA, defocus, Zernike coefficients (astigmatism, coma, spherical)
- **Sensor**: pixel_size, read_noise_sigma, shot_noise_factor, exposure_time

See `parameters.py` for the complete `SimulationParameters` class.

### Physics-Based Pipeline

1. **Object Generator** (`mark_generator.py`)
   - Generates alignment mark patterns as binary/gray masks
   - Supports gratings and box-in-box patterns
   - Applies geometric deformations (translation, rotation, strain, shear)

2. **Optics Model** (`optics.py`)
   - Computes PSF with Zernike aberrations
   - Uses FFT-based convolution: `PSF = |FT{ pupil * exp(i * φ_aberration) }|^2`
   - Models defocus and common aberrations (astigmatism, coma, spherical)

3. **Camera Model** (`camera.py`)
   - Downsampling to pixel grid
   - Poisson noise (shot noise)
   - Gaussian noise (read noise)
   - PRNU (Pixel Response Non-Uniformity)
   - Intensity clipping & quantization (12-16 bit)

4. **Main Simulator** (`simulator.py`)
   - Integrates all components
   - Pipeline: `p → object → deformed → optical → camera → final image`

## Quick Start

### Installation

```bash
pip install numpy scipy matplotlib
```

Optional (for HDF5 support):
```bash
pip install h5py
```

### Basic Usage

```python
from parameters import SimulationParameters
from simulator import AlignmentMarkSimulator

# Create parameters
params = SimulationParameters(
    resolution=(256, 256),
    mark_type="grating",
    pitch=1.0e-6,
    duty_cycle=0.5,
    wavelength=0.5e-6,
    numerical_aperture=0.5,
)

# Create simulator
simulator = AlignmentMarkSimulator(params)

# Generate image
result = simulator.simulate(
    return_intermediate=True,
    photons_per_pixel=2000.0,
)

# Access results
final_image = result['final']  # Final camera output
object_pattern = result['object']  # Original pattern
deformed = result['deformed']  # After deformation
optical = result['optical']  # After optics
```

### Generate Dataset

```python
from dataset_generator import generate_training_dataset

# Generate 10k samples
dataset = generate_training_dataset(
    n_samples=10000,
    output_dir="datasets",
    resolution=(256, 256),
    mark_type="grating",
)

# Dataset contains:
# - images: (n_samples, height, width)
# - parameters: (n_samples, 20) - full parameter vector
# - ground_truth: (n_samples, 6) - deformation parameters (dx, dy, theta, ...)
```

### Evaluate Alignment Accuracy

```python
from evaluation import AlignmentEvaluator

# Create evaluator
evaluator = AlignmentEvaluator()

# Evaluate on dataset
metrics = evaluator.compute_alignment_accuracy(
    images=dataset['images'],
    ground_truth=dataset['ground_truth'],
    mark_type="grating",
)

# Metrics include:
# - bias: Systematic error for each parameter
# - variance: Random error
# - rmse: Root mean squared error
```

## Examples

### Basic Demo
```bash
cd examples
python basic_demo.py
```

### Generate Dataset
```bash
python generate_dataset.py
```

### Evaluate Alignment
```bash
python evaluate_alignment.py
```

## Dataset Generation (Section 3.1)

The simulator can generate large synthetic datasets:

```python
from dataset_generator import DatasetGenerator

generator = DatasetGenerator(
    output_dir="datasets",
    resolution=(256, 256),
    mark_type="grating",
)

# Generate dataset
dataset = generator.generate_dataset(
    n_samples=10000,
    photons_per_pixel=2000.0,
    save_format="hdf5",  # or "numpy"
    filename="train_grating_10k",
)
```

**Output:**
- Images: `(n_samples, height, width)` - Final camera outputs
- Parameters: `(n_samples, 20)` - Full parameter vectors
- Ground truth: `(n_samples, 6)` - Deformation parameters (dx, dy, theta, strain_x, strain_y, shear)
- Metadata: JSON file with dataset information

## Evaluation Metrics (Section 6)

The simulator includes evaluation tools to test alignment algorithms:

```python
from evaluation import AlignmentEvaluator

evaluator = AlignmentEvaluator()

# Estimate alignment from image
estimates = evaluator.estimate_alignment(
    image, mark_type="grating", method="correlation"
)

# Compute bias and variance
metrics = evaluator.evaluate_bias_variance(estimates, ground_truth)
```

**Metrics:**
- **Bias**: `E[estimate - truth]` - Systematic error
- **Variance**: `Var(estimate - truth)` - Random error
- **RMSE**: `√E[(estimate - truth)²]` - Overall error

## Parameter Distributions

Use different parameter distributions for different scenarios:

```python
from parameter_distributions import ParameterDistributions

# Default distributions
dists = ParameterDistributions.get_default_distributions()

# Challenging (more noise, larger deformations)
dists = ParameterDistributions.get_challenging_distributions()

# High quality (low noise, small deformations)
dists = ParameterDistributions.get_high_quality_distributions()

# Sample from distributions
params = ParameterDistributions.sample_from_distributions(dists, mark_type="grating")
```

## Parameter Space

### Geometry/Deformation
- `dx, dy`: Local offset in meters (typically ±0.5 μm)
- `theta`: Rotation in radians (typically ±0.01 rad ≈ ±0.5°)
- `strain_x, strain_y`: Strain (typically ±0.001)
- `shear`: Shear deformation (typically ±0.001)

### Pattern
- `mark_type`: "grating" or "box_in_box"
- `pitch`: Pattern pitch in meters (typically 0.5-2.0 μm)
- `duty_cycle`: Line width / pitch ratio (0-1, typically 0.3-0.7)
- `etch_depth`: Etch depth in meters (affects contrast, typically 0.05-0.2 μm)

### Optics
- `wavelength`: Light wavelength in meters (typically 400-600 nm)
- `numerical_aperture`: NA (typically 0.4-0.7)
- `defocus`: Defocus in meters (typically ±1 μm)
- `zernike_astigmatism, zernike_coma, zernike_spherical`: Zernike coefficients (typically ±0.1)

### Sensor
- `pixel_size`: Physical pixel size in meters (typically 6.5 μm)
- `read_noise_sigma`: Read noise in electrons RMS (typically 1-3)
- `shot_noise_factor`: Shot noise scaling (typically 1.0)
- `exposure_time`: Exposure time in seconds
- `quantum_efficiency`: QE (0-1, typically 0.7)
- `bit_depth`: ADC bit depth (typically 12)

## Output

The simulator generates:
- **Final image**: 16-bit integer array (uint16) ready for analysis
- **Intermediate steps**: Object pattern, deformed pattern, optical image (if `return_intermediate=True`)

## Files

- `parameters.py`: Parameter space definition
- `mark_generator.py`: Alignment mark pattern generation
- `optics.py`: Optical system with PSF and Zernike aberrations
- `camera.py`: Camera sensor model with noise
- `simulator.py`: Main simulation pipeline
- `dataset_generator.py`: Dataset generation utilities
- `evaluation.py`: Alignment accuracy evaluation
- `parameter_distributions.py`: Parameter distribution definitions
- `examples/basic_demo.py`: Basic usage example
- `examples/generate_dataset.py`: Dataset generation example
- `examples/evaluate_alignment.py`: Evaluation example

## Next Steps

This is the physics-based baseline (Section 2). Future enhancements:

1. **Domain Adaptation** (Section 3.2): Fine-tune on real images when available
2. **Diffusion Model** (Section 4): Add residual diffusion model on top of physics baseline
3. **Training Pipeline** (Section 5): Integrate with ML training workflows
4. **Product Integration** (Section 7): API, Python SDK, training pipeline integration

## License

Internal ASML tool - Not for external distribution.
