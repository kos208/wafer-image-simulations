"""
Basic Demo - Generate alignment mark images
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from parameters import SimulationParameters, sample_parameters
from simulator import AlignmentMarkSimulator


def main():
    print("=" * 70)
    print("Wafer Alignment Mark Simulator - Demo")
    print("=" * 70)
    
    # Create parameters
    print("\n[1/4] Setting up parameters...")
    params = SimulationParameters(
        resolution=(256, 256),
        mark_type="grating",
        pitch=1.0e-6,
        duty_cycle=0.5,
        wavelength=0.5e-6,
        numerical_aperture=0.5,
    )
    print(f"   ✓ Mark type: {params.mark_type}")
    print(f"   ✓ Resolution: {params.resolution}")
    print(f"   ✓ Pitch: {params.pitch*1e6:.2f} μm")
    
    # Create simulator
    print("\n[2/4] Initializing simulator...")
    simulator = AlignmentMarkSimulator(params)
    print("   ✓ Simulator ready")
    
    # Generate image
    print("\n[3/4] Generating alignment mark image...")
    result = simulator.simulate(
        return_intermediate=True,
        photons_per_pixel=2000.0,
    )
    print("   ✓ Image generated")
    
    # Statistics
    final_img = result['final']
    print(f"\n   Image statistics:")
    print(f"     Shape: {final_img.shape}")
    print(f"     Range: {final_img.min()} - {final_img.max()}")
    print(f"     Mean: {final_img.mean():.2f}, Std: {final_img.std():.2f}")
    
    # Visualization
    print("\n[4/4] Creating visualization...")
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    
    # Object pattern
    axes[0, 0].imshow(result['object'], cmap='gray', vmin=0, vmax=1)
    axes[0, 0].set_title('1. Object Pattern\n(Alignment Mark)', fontsize=11, fontweight='bold')
    axes[0, 0].axis('off')
    
    # After deformation
    axes[0, 1].imshow(result['deformed'], cmap='gray', vmin=0, vmax=1)
    axes[0, 1].set_title('2. After Deformation\n(dx, dy, rotation)', fontsize=11, fontweight='bold')
    axes[0, 1].axis('off')
    
    # After optics
    axes[1, 0].imshow(result['optical'], cmap='gray')
    axes[1, 0].set_title('3. After Optics\n(PSF Convolution)', fontsize=11, fontweight='bold')
    axes[1, 0].axis('off')
    
    # Final camera output
    axes[1, 1].imshow(result['final'], cmap='gray')
    axes[1, 1].set_title('4. Final Camera Output\n(With Noise)', fontsize=11, fontweight='bold')
    axes[1, 1].axis('off')
    
    plt.suptitle('Alignment Mark Simulation Pipeline', fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    output_path = 'alignment_mark_demo.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"   ✓ Saved to '{output_path}'")
    
    print("\n" + "=" * 70)
    print("✓ Demo complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()

