"""
Dataset Generation Example

Generate synthetic dataset for training/evaluation.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataset_generator import DatasetGenerator, generate_training_dataset


def main():
    print("=" * 70)
    print("Dataset Generation Example")
    print("=" * 70)
    
    # Option 1: Use convenience function
    print("\n[Option 1] Generating small test dataset...")
    dataset = generate_training_dataset(
        n_samples=100,
        output_dir="datasets",
        resolution=(256, 256),
        mark_type="grating",
    )
    
    print("\n✓ Test dataset generated!")
    print(f"  Images: {dataset['images'].shape}")
    print(f"  Parameters: {dataset['parameters'].shape}")
    print(f"  Ground truth: {dataset['ground_truth'].shape}")
    
    # Option 2: Use generator class for more control
    print("\n[Option 2] Generating larger dataset with generator class...")
    generator = DatasetGenerator(
        output_dir="datasets",
        resolution=(256, 256),
        mark_type="grating",
    )
    
    # Generate training set
    print("\nGenerating training set (1000 samples)...")
    train_dataset = generator.generate_dataset(
        n_samples=1000,
        photons_per_pixel=2000.0,
        return_intermediate=False,
        save_format="hdf5",
        filename="train_grating_1k",
    )
    
    print("\n" + "=" * 70)
    print("✓ Dataset generation complete!")
    print("=" * 70)
    print("\nNext steps:")
    print("  1. Use dataset for training alignment algorithms")
    print("  2. Evaluate alignment accuracy using evaluation.py")
    print("  3. Generate larger datasets (10k-100k samples) for ML training")
    print("=" * 70)


if __name__ == "__main__":
    main()

