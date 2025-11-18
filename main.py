"""
Simple entry point for the pytorch-mnist-vae package.
For actual training, use run_main.py instead.
"""


def main():
    print("PyTorch MNIST VAE - v2.0 (2025)")
    print("=" * 60)
    print("📖 See README.md for full documentation and examples!")
    print("=" * 60)
    print()
    print("🚀 Quick Start:")
    print("  python run_main.py --dim_z 20 --num_epochs 60")
    print()
    print("💾 Train and save model:")
    print("  python run_main.py --dim_z 20 --num_epochs 60")
    print()
    print("🔄 Load and visualize:")
    print("  python run_main.py --load_model results/vae_model_z20_e60.pth \\")
    print("      --visualize_only --latent_interpolation --latent_arithmetic")
    print()
    print("🎨 Explore latent space:")
    print("  python run_main.py --dim_z 20 --num_epochs 60 \\")
    print("      --latent_interpolation --latent_arithmetic")
    print()
    print("📊 2D/3D manifolds:")
    print("  python run_main.py --dim_z 2 --num_epochs 60 --PMLR")
    print("  python run_main.py --dim_z 3 --num_epochs 60 --PMLR")
    print()
    print("❓ For all options:")
    print("  python run_main.py --help")


if __name__ == "__main__":
    main()
