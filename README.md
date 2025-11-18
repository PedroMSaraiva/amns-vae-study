# Variational Auto-Encoder for MNIST

A modern PyTorch implementation of Variational Auto-Encoder (VAE) for MNIST/FashionMNIST based on [Auto-Encoding Variational Bayes](https://arxiv.org/pdf/1312.6114) by Kingma et al.

## ✨ Features

* 🎨 **Latent Space Exploration**: Interpolation & arithmetic operations
* 📊 **Multiple Visualizations**: 2D/3D manifolds, t-SNE, UMAP
* 🎬 **Animated Training**: Auto-generated GIFs showing evolution
* 🎯 **Dual Datasets**: MNIST digits & FashionMNIST clothing

---

## 🚀 Quick Start

### Installation
```bash
# Using pip
git clone https://github.com/PedroMSaraiva/amns-vae-study.git

cd amns-vae-study/
# Using uv (recommended)
uv sync
# or with pip (make sure you are in a venv)
pip install -r requirements.txt
```

### Basic Training
```bash
# Train on MNIST
python run_main.py --dim_z 20 --num_epochs 60

# Train on FashionMNIST
python run_main.py --dataset FashionMNIST --dim_z 32 --num_epochs 80
```

### Advanced Examples
```bash
# 2D latent space visualization
python run_main.py --dim_z 2 --num_epochs 60 --PMLR

# 3D latent space visualization
python run_main.py --dim_z 3 --num_epochs 60 --PMLR

# Latent space interpolation
python run_main.py --dim_z 20 --num_epochs 60 --latent_interpolation

# Latent space arithmetic (e.g., "7 - 1 + 4 = ?")
python run_main.py --dim_z 20 --num_epochs 60 --latent_arithmetic

# Denoising autoencoder
python run_main.py --dim_z 20 --num_epochs 40 --add_noise

# Load pretrained model and generate visualizations
python run_main.py --load_model results/vae_model_z20_e60.pth --visualize_only --latent_interpolation --latent_arithmetic
```

---

## 📊 Results

### Reconstruction Quality
Different latent dimensions produce varying reconstruction quality:

<table align='center'>
<tr align='center'>
<td>Input</td>
<td>2-D</td>
<td>5-D</td>
<td>10-D</td>
<td>20-D</td>
</tr>
<tr>
<td><img src='res/input.jpg' height='150px'></td>
<td><img src='res/dim_2_sample.jpg' height='150px'></td>
<td><img src='res/dim_5_sample.jpg' height='150px'></td>
<td><img src='res/dim_10_sample.jpg' height='150px'></td>
<td><img src='res/dim_20_sample.jpg' height='150px'></td>
</tr>
</table>

### Denoising Performance
VAE trained with salt & pepper noise learns to restore clean images:

<table align='center'>
<tr align='center'>
<td>Original</td>
<td>Noisy Input</td>
<td>Restored</td>
</tr>
<tr>
<td><img src='res/input.jpg' height='280px'></td>
<td><img src='res/input_noise.jpg' height='280px'></td>
<td><img src='res/denoising.jpg' height='280px'></td>
</tr>
</table>

### 2D Latent Space Manifold
Visualizing the learned manifold with 2-dimensional latent space:

<table align='center'>
<tr align='center'>
<td>Generated Manifold</td>
<td>Labeled Data Clusters</td>
</tr>
<tr>
<td><img src='res/dim_2_mf.jpg' height='380px'></td>
<td><img src='res/dim_2_cluster.jpg' height='380px'></td>
</tr>
</table>

### 🎬 Training Evolution (GIFs)
Watch how the model learns over time:

<table align='center'>
<tr align='center'>
<td>Reconstruction Evolution</td>
</tr>
<tr>
<td><img src='res/PRR_evolution.gif' height='300px'></td>
</tr>
</table>

<table align='center'>
<tr align='center'>
<td>3D Manifold Grid Evolution</td>
<td>3D Latent Space Evolution</td>
</tr>
<tr>
<td><img src='res/PMLR_3D_grid_evolution.gif' height='280px'></td>
<td><img src='res/PMLR_3D_map_evolution.gif' height='280px'></td>
</tr>
</table>

### 🎨 Latent Space Exploration

#### Interpolation
Smooth transitions between different digits in latent space:

<table align='center'>
<tr align='center'>
<td>Latent Space Interpolations</td>
</tr>
<tr>
<td><img src='res/latent_interpolation.jpg' height='400px'></td>
</tr>
</table>

#### Arithmetic Operations
Vector arithmetic in latent space (e.g., "7 - 1 + 4 = ?"):

<table align='center'>
<tr align='center'>
<td>Latent Space Arithmetic</td>
</tr>
<tr>
<td><img src='res/latent_arithmetic.jpg' height='400px'></td>
</tr>
</table>

### 📈 High-Dimensional Projections
For latent spaces with `dim_z > 3`, automatic t-SNE and UMAP projections:

<table align='center'>
<tr align='center'>
<td>t-SNE Projection</td>
<td>UMAP Projection</td>
</tr>
<tr>
<td><img src='res/latent_tsne.jpg' height='280px'></td>
<td><img src='res/latent_umap.jpg' height='280px'></td>
</tr>
</table>

### 📊 Training Metrics
Automatic generation of training history plots:

<table align='center'>
<tr align='center'>
<td>Training History</td>
</tr>
<tr>
<td><img src='res/training_history.png' height='400px'></td>
</tr>
</table>

---

## ⚙️ Configuration

### Core Parameters
| Parameter | Description | Default | Recommended |
|-----------|-------------|---------|-------------|
| `--dim_z` | Latent space dimension | **REQUIRED** | 10-32 |
| `--dataset` | Dataset choice | `MNIST` | `MNIST` or `FashionMNIST` |
| `--num_epochs` | Training epochs | `20` | 40-80 |
| `--batch_size` | Batch size | `128` | 64-256 |
| `--learn_rate` | Learning rate | `1e-3` | `1e-4` to `1e-3` |
| `--n_hidden` | Hidden units | `500` | 256-512 |

### Visualization Options
| Flag | Description |
|------|-------------|
| `--PRR` | Plot reproduction results (default: True) |
| `--no-PRR` | Disable reproduction plots |
| `--PMLR` | Plot manifold learning (for `dim_z=2` or `3`) |
| `--latent_interpolation` | Generate interpolation visualizations |
| `--latent_arithmetic` | Generate arithmetic visualizations |

### Model Persistence
| Flag | Description |
|------|-------------|
| `--save_model` | Save model after training (default: True) |
| `--no-save_model` | Don't save model |
| `--load_model PATH` | Load pretrained model from PATH |
| `--visualize_only` | Only generate visualizations (requires `--load_model`) |

### Training Options
| Flag | Description |
|------|-------------|
| `--add_noise` | Add salt & pepper noise for denoising |
| `--results_path` | Output directory (default: `results/`) |

---

## 📁 Output Files

All outputs are saved to the `results/` directory:

### 📈 Metrics
- `training_history.png` - Training curves (Loss, Likelihood, KL-Div)
- `training_history.csv` - Raw training data
- `vae_model_z{dim}_e{epochs}.pth` - Saved model checkpoint

### 🎬 Animations
- `PRR_evolution.gif` - Reconstruction evolution
- `PMLR_map_evolution.gif` - 2D manifold evolution
- `PMLR_3D_grid_evolution.gif` - 3D grid evolution
- `PMLR_3D_map_evolution.gif` - 3D scatter evolution

### 🖼️ Images
- `PRR_epoch_XX.jpg` - Reconstructed images
- `PMLR_epoch_XX.jpg` - 2D manifold grid (dim_z=2)
- `PMLR_map_epoch_XX.jpg` - 2D scatter plot (dim_z=2)
- `PMLR_3D_epoch_XX.jpg` - 3D manifold grid (dim_z=3)
- `PMLR_3D_map_epoch_XX.jpg` - 3D scatter plot (dim_z=3)
- `latent_tsne.jpg` - t-SNE projection (dim_z>3)
- `latent_umap.jpg` - UMAP projection (dim_z>3)
- `latent_interpolation.jpg` - Latent interpolations
- `latent_arithmetic.jpg` - Latent arithmetic results

---

## 💡 Usage Tips

### Recommended Configurations

**Quick Test** (5 minutes):
```bash
python run_main.py --dim_z 20 --num_epochs 20
```

**Standard Training** (20 minutes):
```bash
python run_main.py --dim_z 20 --num_epochs 60 --latent_interpolation --latent_arithmetic
```

**Full Analysis** (40 minutes):
```bash
python run_main.py --dim_z 32 --num_epochs 80 --PMLR --latent_interpolation --latent_arithmetic
```

**2D Manifold Exploration**:
```bash
python run_main.py --dim_z 2 --num_epochs 60 --PMLR
```

**3D Manifold Exploration**:
```bash
python run_main.py --dim_z 3 --num_epochs 60 --PMLR
```

### Dimension Guidelines
- **dim_z = 2**: Perfect for 2D visualization, limited reconstruction quality
- **dim_z = 5-10**: Good balance, decent reconstruction
- **dim_z = 20-32**: Excellent reconstruction, use t-SNE/UMAP for visualization
- **dim_z = 50+**: High capacity, may overfit on small datasets

### Model Persistence Workflow

**1. Train and save:**
```bash
python run_main.py --dim_z 20 --num_epochs 60
# Model automatically saved to: results/vae_model_z20_e60.pth
```

**2. Load and visualize:**
```bash
python run_main.py --load_model results/vae_model_z20_e60.pth \
    --visualize_only \
    --latent_interpolation \
    --latent_arithmetic
```

**3. Resume training:**
```bash
python run_main.py --load_model results/vae_model_z20_e60.pth \
    --dim_z 20 \
    --num_epochs 40  # Will train for 40 more epochs
```

---

## 🧪 Latent Space Exploration

### Interpolation
Generates smooth transitions between different digit pairs:
- **How it works**: Linear interpolation in latent space: `z = (1-α)z₁ + αz₂`
- **Use case**: Understand continuity of learned representations
- **Output**: Grid showing 5 pairs × 10 interpolation steps

### Arithmetic
Performs vector operations in latent space:
- **How it works**: `z_result = z_A - z_B + z_C`, then decode
- **Use case**: Discover semantic relationships (similar to word embeddings)
- **Output**: Visual equations like "7 - 1 + 4 = ?"
- **Examples**: 
  - Remove characteristics: "8 - vertical_line + curve = 0"
  - Transfer style: "stylized_7 - plain_7 + plain_4 = stylized_4"

---

## 🔧 Technical Details

### Architecture
- **Encoder**: `[784] → [500] → [latent_dim × 2]` (mean & log_variance)
- **Decoder**: `[latent_dim] → [500] → [784]`
- **Activation**: ReLU
- **Output**: Sigmoid (pixel values in [0, 1])

### Loss Function
```
Total Loss = Reconstruction Loss + KL Divergence
           = -log p(x|z) + KL(q(z|x) || p(z))
```

## 📚 References

**Original Paper:**
- [Auto-Encoding Variational Bayes](https://arxiv.org/pdf/1312.6114) - Kingma & Welling (2013)

**Based on:**
- [Tensorflow-mnist-vae](https://github.com/hwalsuklee/tensorflow-mnist-VAE)
- [dl_tutorial/vae](https://github.com/oduerr/dl_tutorial/tree/master/tensorflow/vae)
- [vae-tf](https://github.com/fastforwardlabs/vae-tf)
- [variational-autoencoder](https://github.com/kvfrans/variational-autoencoder)
- [altosaar/vae](https://github.com/altosaar/vae)