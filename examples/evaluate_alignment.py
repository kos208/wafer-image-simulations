"""
Alignment Evaluation Example

Test alignment algorithm on synthetic images.
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation import AlignmentEvaluator
from parameters import SimulationParameters
from simulator import AlignmentMarkSimulator


def main():
    print("=" * 70)
    print("Alignment Evaluation Example")
    print("=" * 70)
    
    # Create evaluator
    evaluator = AlignmentEvaluator()
    
    # Generate test images with known ground truth
    print("\n[1/3] Generating test images with known parameters...")
    n_test = 50
    images = []
    ground_truth = []
    
    for i in range(n_test):
        # Create parameters with known deformation
        params = SimulationParameters(
            resolution=(256, 256),
            mark_type="grating",
            pitch=1.0e-6,
            dx=np.random.uniform(-0.5e-6, 0.5e-6),
            dy=np.random.uniform(-0.5e-6, 0.5e-6),
            theta=np.random.uniform(-0.01, 0.01),
        )
        
        # Simulate
        simulator = AlignmentMarkSimulator(params)
        result = simulator.simulate(photons_per_pixel=2000.0)
        
        images.append(result['final'])
        ground_truth.append([
            params.dx,
            params.dy,
            params.theta,
            params.strain_x,
            params.strain_y,
            params.shear,
        ])
    
    images = np.array(images)
    ground_truth = np.array(ground_truth)
    
    print(f"   ✓ Generated {n_test} test images")
    
    # Evaluate alignment
    print("\n[2/3] Evaluating alignment accuracy...")
    metrics = evaluator.compute_alignment_accuracy(
        images, ground_truth, mark_type="grating"
    )
    
    # Print results
    print("\n[3/3] Results:")
    print("=" * 70)
    print(f"{'Parameter':<15} {'Bias':<15} {'Variance':<15} {'RMSE':<15}")
    print("-" * 70)
    
    for i, name in enumerate(metrics['param_names']):
        bias = metrics['bias'][i]
        var = metrics['variance'][i]
        rmse = metrics['rmse'][i]
        print(f"{name:<15} {bias:>14.2e} {var:>14.2e} {rmse:>14.2e}")
    
    print("=" * 70)
    
    # Interpretation
    print("\nInterpretation:")
    print("  • Bias: Systematic error (should be close to 0)")
    print("  • Variance: Random error (lower is better)")
    print("  • RMSE: Root mean squared error (lower is better)")
    print("\nNote: This is a simple correlation-based algorithm.")
    print("      For production, use more sophisticated alignment methods.")
    print("=" * 70)


if __name__ == "__main__":
    main()

