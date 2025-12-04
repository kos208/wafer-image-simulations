"""
Simple Image Viewer

View generated images and dataset samples.
"""

import sys
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from parameters import SimulationParameters
from simulator import AlignmentMarkSimulator
from dataset_generator import load_dataset


def view_single_image():
    """Generate and view a single alignment mark image."""
    print("Generating single alignment mark image...")
    
    params = SimulationParameters(
        resolution=(256, 256),
        mark_type="grating",
        pitch=1.0e-6,
        duty_cycle=0.5,
        wavelength=0.5e-6,
        numerical_aperture=0.5,
    )
    
    sim = AlignmentMarkSimulator(params)
    result = sim.simulate(return_intermediate=True, photons_per_pixel=2000.0)
    
    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    
    axes[0, 0].imshow(result['object'], cmap='gray', vmin=0, vmax=1)
    axes[0, 0].set_title('1. Object Pattern\n(Alignment Mark)', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(result['deformed'], cmap='gray', vmin=0, vmax=1)
    axes[0, 1].set_title('2. After Deformation\n(dx, dy, rotation)', fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')
    
    axes[1, 0].imshow(result['optical'], cmap='gray')
    axes[1, 0].set_title('3. After Optics\n(PSF Convolution)', fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(result['final'], cmap='gray')
    axes[1, 1].set_title('4. Final Camera Output\n(With Noise)', fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')
    
    plt.suptitle('Alignment Mark Simulation Pipeline', fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    output = 'view_single_image.png'
    plt.savefig(output, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved to: {output}")
    return output


def view_dataset_samples(n_samples=9):
    """View samples from generated dataset."""
    dataset_path = "datasets/train_grating_1k.npz"
    
    if not os.path.exists(dataset_path):
        print(f"Dataset not found: {dataset_path}")
        print("Run: python examples/generate_dataset.py first")
        return None
    
    print(f"Loading dataset from {dataset_path}...")
    dataset = load_dataset(dataset_path)
    
    print(f"Showing {n_samples} samples from dataset...")
    n_samples = min(n_samples, len(dataset['images']))
    
    # Calculate grid size
    cols = 3
    rows = (n_samples + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(12, 4*rows))
    if rows == 1:
        axes = axes.reshape(1, -1)
    axes = axes.flatten()
    
    for i in range(n_samples):
        img = dataset['images'][i]
        gt = dataset['ground_truth'][i]
        
        axes[i].imshow(img, cmap='gray')
        axes[i].set_title(
            f'Sample {i+1}\n'
            f'dx={gt[0]*1e6:.2f}μm, dy={gt[1]*1e6:.2f}μm\n'
            f'θ={gt[2]*1000:.2f}mrad',
            fontsize=9
        )
        axes[i].axis('off')
    
    # Hide unused subplots
    for i in range(n_samples, len(axes)):
        axes[i].axis('off')
    
    plt.suptitle(f'Dataset Samples (showing {n_samples} of {len(dataset["images"])})', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    output = 'view_dataset_samples.png'
    plt.savefig(output, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved to: {output}")
    return output


def main():
    print("=" * 70)
    print("Image Viewer")
    print("=" * 70)
    
    # View single image
    print("\n[1/2] Generating single image...")
    single_img = view_single_image()
    
    # View dataset samples
    print("\n[2/2] Viewing dataset samples...")
    dataset_img = view_dataset_samples(n_samples=9)
    
    print("\n" + "=" * 70)
    print("✓ Images generated!")
    print("=" * 70)
    print(f"\nGenerated images:")
    if single_img:
        print(f"  • {single_img} - Single image with pipeline steps")
    if dataset_img:
        print(f"  • {dataset_img} - Dataset samples")
    print(f"\nTo view images:")
    print(f"  • Open the PNG files in any image viewer")
    print(f"  • Or run: open {single_img} (on macOS)")
    print("=" * 70)


if __name__ == "__main__":
    main()

