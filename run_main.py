import torch
import numpy as np
import mnist_data
import os
import vae
import plot_utils
import glob
import argparse
import matplotlib.pyplot as plt
import imageio
from sklearn.manifold import TSNE
import umap

from loguru import logger

IMAGE_SIZE_MNIST = 28

"""parsing and configuration"""


def save_model(encoder, decoder, optimizer, epoch, loss, args, save_path):
    """
    Save model checkpoint.
    
    Args:
        encoder: Encoder model
        decoder: Decoder model
        optimizer: Optimizer
        epoch: Current epoch
        loss: Current loss
        args: Training arguments
        save_path: Path to save the checkpoint
    """
    checkpoint = {
        'epoch': epoch,
        'encoder_state_dict': encoder.state_dict(),
        'decoder_state_dict': decoder.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'dim_z': args.dim_z,
        'n_hidden': args.n_hidden,
        'dataset': args.dataset,
    }
    torch.save(checkpoint, save_path)
    logger.success(f'Model saved: {os.path.abspath(save_path)}')


def load_model(encoder, decoder, optimizer, checkpoint_path, device):
    """
    Load model checkpoint.
    
    Args:
        encoder: Encoder model
        decoder: Decoder model
        optimizer: Optimizer (can be None)
        checkpoint_path: Path to checkpoint
        device: Device to load to
        
    Returns:
        epoch, loss
    """
    if not os.path.exists(checkpoint_path):
        logger.error(f'Checkpoint not found: {checkpoint_path}')
        return None, None
    
    logger.info(f'Loading checkpoint: {os.path.abspath(checkpoint_path)}')
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    encoder.load_state_dict(checkpoint['encoder_state_dict'])
    decoder.load_state_dict(checkpoint['decoder_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    epoch = checkpoint.get('epoch', 0)
    loss = checkpoint.get('loss', 0)
    
    logger.success(f'Model loaded from epoch {epoch} with loss {loss:.2f}')
    
    return epoch, loss


def create_gif(image_pattern, output_path, duration=0.3):
    """
    Create animated GIF from image files.
    
    Args:
        image_pattern: Glob pattern to match images (e.g., 'results/PRR_epoch_*.jpg')
        output_path: Path to save the GIF
        duration: Duration of each frame in seconds
    """
    image_files = sorted(glob.glob(image_pattern))
    if len(image_files) == 0:
        logger.warning(f'No images found matching pattern: {image_pattern}')
        return
    
    images = []
    for filename in image_files:
        images.append(imageio.imread(filename))
    
    imageio.mimsave(output_path, images, duration=duration)
    logger.success(f'Created GIF: {os.path.abspath(output_path)}')


def visualize_latent_with_tsne(z, labels, save_path, name='latent_tsne.jpg'):
    """
    Visualize high-dimensional latent space using t-SNE.
    
    Args:
        z: Latent vectors (N x dim_z)
        labels: One-hot encoded labels (N x 10)
        save_path: Directory to save the plot
        name: Output filename
    """
    logger.info('Running t-SNE dimensionality reduction...')
    
    # Reduce to 2D
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    z_2d = tsne.fit_transform(z)
    
    # Get class labels
    class_labels = np.argmax(labels, axis=1)
    
    # Create plot
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(z_2d[:, 0], z_2d[:, 1], 
                         c=class_labels, 
                         cmap=plot_utils.discrete_cmap(10, 'jet'),
                         alpha=0.6, s=20, edgecolors='none')
    plt.colorbar(scatter, ticks=range(10), label='Digit Class')
    plt.xlabel('t-SNE Dimension 1', fontsize=12)
    plt.ylabel('t-SNE Dimension 2', fontsize=12)
    plt.title('Latent Space Visualization (t-SNE)', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    output_path = os.path.join(save_path, name)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.success(f'Saved t-SNE visualization: {os.path.abspath(output_path)}')


def interpolate_latent_space(encoder, decoder, img1, img2, device, n_steps=10):
    """
    Interpolate between two images in latent space.
    
    Args:
        encoder: Encoder model
        decoder: Decoder model
        img1, img2: Input images (torch tensors)
        device: Device to run on
        n_steps: Number of interpolation steps
        
    Returns:
        List of interpolated images
    """
    encoder.eval()
    decoder.eval()
    
    with torch.no_grad():
        # Get latent representations
        z1, _ = encoder(img1.unsqueeze(0).to(device))
        z2, _ = encoder(img2.unsqueeze(0).to(device))
        
        # Interpolate
        interpolations = []
        for alpha in np.linspace(0, 1, n_steps):
            z_interp = (1 - alpha) * z1 + alpha * z2
            img_interp = decoder(z_interp)
            interpolations.append(img_interp.squeeze(0).cpu().numpy())
    
    return interpolations


def visualize_interpolation(encoder, decoder, test_data, test_labels, save_path, device, 
                           n_pairs=5, n_steps=10, name='latent_interpolation.jpg'):
    """
    Visualize interpolations between pairs of different digits.
    
    Args:
        encoder: Encoder model
        decoder: Decoder model
        test_data: Test dataset
        test_labels: Test labels (one-hot)
        save_path: Directory to save
        device: Device
        n_pairs: Number of interpolation pairs to show
        n_steps: Steps per interpolation
        name: Output filename
    """
    logger.info(f'Generating {n_pairs} latent space interpolations...')
    
    # Get samples from each digit class
    digit_samples = {}
    for digit in range(10):
        mask = np.argmax(test_labels, axis=1) == digit
        digit_samples[digit] = test_data[mask][:10]  # Get 10 samples per digit
    
    # Create figure
    fig, axes = plt.subplots(n_pairs, n_steps, figsize=(n_steps * 1.5, n_pairs * 1.5))
    fig.suptitle('Latent Space Interpolations Between Different Digits', fontsize=16, fontweight='bold')
    
    # Generate interpolations
    for pair_idx in range(n_pairs):
        # Pick two random different digits
        digit1, digit2 = np.random.choice(10, 2, replace=False)
        
        # Pick random samples from each digit
        img1 = torch.from_numpy(digit_samples[digit1][np.random.randint(10)]).float()
        img2 = torch.from_numpy(digit_samples[digit2][np.random.randint(10)]).float()
        
        # Interpolate
        interpolations = interpolate_latent_space(encoder, decoder, img1, img2, device, n_steps)
        
        # Plot
        for step_idx, img in enumerate(interpolations):
            ax = axes[pair_idx, step_idx] if n_pairs > 1 else axes[step_idx]
            ax.imshow(img.reshape(28, 28), cmap='gray')
            ax.axis('off')
            
            if step_idx == 0:
                ax.set_title(f'{digit1}', fontsize=10, fontweight='bold', color='blue')
            elif step_idx == n_steps - 1:
                ax.set_title(f'{digit2}', fontsize=10, fontweight='bold', color='red')
    
    plt.tight_layout()
    output_path = os.path.join(save_path, name)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.success(f'Saved interpolation visualization: {os.path.abspath(output_path)}')


def latent_arithmetic(encoder, decoder, test_data, test_labels, save_path, device, 
                     operations=None, name='latent_arithmetic.jpg'):
    """
    Perform and visualize latent space arithmetic.
    
    Args:
        encoder: Encoder model
        decoder: Decoder model
        test_data: Test dataset
        test_labels: Test labels
        save_path: Directory to save
        device: Device
        operations: List of tuples (digit_add, digit_subtract, digit_base)
                   Example: [(7, 1, 4)] means "7 - 1 + 4"
        name: Output filename
    """
    logger.info('Performing latent space arithmetic...')
    
    # Default operations if none provided
    if operations is None:
        operations = [
            (7, 1, 4),  # 7 - 1 + 4
            (9, 0, 6),  # 9 - 0 + 6
            (8, 3, 1),  # 8 - 3 + 1
            (5, 2, 7),  # 5 - 2 + 7
            (6, 4, 9),  # 6 - 4 + 9
        ]
    
    # Get samples from each digit class
    digit_samples = {}
    for digit in range(10):
        mask = np.argmax(test_labels, axis=1) == digit
        digit_samples[digit] = test_data[mask][:20]
    
    encoder.eval()
    decoder.eval()
    
    # Create figure
    n_ops = len(operations)
    fig, axes = plt.subplots(n_ops, 7, figsize=(14, n_ops * 2))
    fig.suptitle('Latent Space Arithmetic: A - B + C = ?', fontsize=16, fontweight='bold')
    
    with torch.no_grad():
        for op_idx, (digit_a, digit_b, digit_c) in enumerate(operations):
            # Get multiple samples and average their latent vectors
            n_samples = 5
            z_a_list = []
            z_b_list = []
            z_c_list = []
            
            for i in range(n_samples):
                img_a = torch.from_numpy(digit_samples[digit_a][i]).float().unsqueeze(0).to(device)
                img_b = torch.from_numpy(digit_samples[digit_b][i]).float().unsqueeze(0).to(device)
                img_c = torch.from_numpy(digit_samples[digit_c][i]).float().unsqueeze(0).to(device)
                
                z_a, _ = encoder(img_a)
                z_b, _ = encoder(img_b)
                z_c, _ = encoder(img_c)
                
                z_a_list.append(z_a)
                z_b_list.append(z_b)
                z_c_list.append(z_c)
            
            # Average the latent vectors
            z_a_avg = torch.mean(torch.stack(z_a_list), dim=0)
            z_b_avg = torch.mean(torch.stack(z_b_list), dim=0)
            z_c_avg = torch.mean(torch.stack(z_c_list), dim=0)
            
            # Perform arithmetic: A - B + C
            z_result = z_a_avg - z_b_avg + z_c_avg
            
            # Decode
            img_a_recon = decoder(z_a_avg)
            img_b_recon = decoder(z_b_avg)
            img_c_recon = decoder(z_c_avg)
            img_result = decoder(z_result)
            
            # Plot
            ax = axes[op_idx] if n_ops > 1 else axes
            
            # Show A
            ax[0].imshow(img_a_recon.squeeze().cpu().numpy().reshape(28, 28), cmap='gray')
            ax[0].set_title(f'{digit_a}', fontsize=12, fontweight='bold', color='blue')
            ax[0].axis('off')
            
            # Show minus sign
            ax[1].text(0.5, 0.5, '−', fontsize=40, ha='center', va='center', fontweight='bold')
            ax[1].axis('off')
            
            # Show B
            ax[2].imshow(img_b_recon.squeeze().cpu().numpy().reshape(28, 28), cmap='gray')
            ax[2].set_title(f'{digit_b}', fontsize=12, fontweight='bold', color='red')
            ax[2].axis('off')
            
            # Show plus sign
            ax[3].text(0.5, 0.5, '+', fontsize=40, ha='center', va='center', fontweight='bold')
            ax[3].axis('off')
            
            # Show C
            ax[4].imshow(img_c_recon.squeeze().cpu().numpy().reshape(28, 28), cmap='gray')
            ax[4].set_title(f'{digit_c}', fontsize=12, fontweight='bold', color='green')
            ax[4].axis('off')
            
            # Show equals sign
            ax[5].text(0.5, 0.5, '=', fontsize=40, ha='center', va='center', fontweight='bold')
            ax[5].axis('off')
            
            # Show result
            ax[6].imshow(img_result.squeeze().cpu().numpy().reshape(28, 28), cmap='gray')
            ax[6].set_title('?', fontsize=12, fontweight='bold', color='purple')
            ax[6].axis('off')
    
    plt.tight_layout()
    output_path = os.path.join(save_path, name)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.success(f'Saved arithmetic visualization: {os.path.abspath(output_path)}')


def visualize_latent_with_umap(z, labels, save_path, name='latent_umap.jpg'):
    """
    Visualize high-dimensional latent space using UMAP.
    
    Args:
        z: Latent vectors (N x dim_z)
        labels: One-hot encoded labels (N x 10)
        save_path: Directory to save the plot
        name: Output filename
    """
    logger.info('Running UMAP dimensionality reduction...')
    
    # Reduce to 2D
    reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
    z_2d = reducer.fit_transform(z)
    
    # Get class labels
    class_labels = np.argmax(labels, axis=1)
    
    # Create plot
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(z_2d[:, 0], z_2d[:, 1], 
                         c=class_labels, 
                         cmap=plot_utils.discrete_cmap(10, 'jet'),
                         alpha=0.6, s=20, edgecolors='none')
    plt.colorbar(scatter, ticks=range(10), label='Digit Class')
    plt.xlabel('UMAP Dimension 1', fontsize=12)
    plt.ylabel('UMAP Dimension 2', fontsize=12)
    plt.title('Latent Space Visualization (UMAP)', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    output_path = os.path.join(save_path, name)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.success(f'Saved UMAP visualization: {os.path.abspath(output_path)}')


def save_training_plots(history, save_path):
    """
    Save training history plots (Loss, Likelihood, KL-Divergence).
    
    Args:
        history: Dictionary with 'epoch', 'loss', 'likelihood', 'kl_div' lists
        save_path: Directory to save the plots
    """
    epochs = history['epoch']
    
    # Create figure with 2x2 subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Training History', fontsize=16, fontweight='bold')
    
    # Plot 1: Total Loss
    axes[0, 0].plot(epochs, history['loss'], 'r-', linewidth=2, label='Total Loss')
    axes[0, 0].set_xlabel('Epoch', fontsize=12)
    axes[0, 0].set_ylabel('Loss', fontsize=12)
    axes[0, 0].set_title('Total Loss over Epochs', fontsize=14, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    
    # Plot 2: Likelihood (Reconstruction)
    axes[0, 1].plot(epochs, history['likelihood'], 'b-', linewidth=2, label='Likelihood')
    axes[0, 1].set_xlabel('Epoch', fontsize=12)
    axes[0, 1].set_ylabel('Likelihood', fontsize=12)
    axes[0, 1].set_title('Reconstruction Likelihood over Epochs', fontsize=14, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()
    
    # Plot 3: KL Divergence
    axes[1, 0].plot(epochs, history['kl_div'], 'g-', linewidth=2, label='KL Divergence')
    axes[1, 0].set_xlabel('Epoch', fontsize=12)
    axes[1, 0].set_ylabel('KL Divergence', fontsize=12)
    axes[1, 0].set_title('KL Divergence over Epochs', fontsize=14, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()
    
    # Plot 4: All metrics together (normalized)
    # Normalize for comparison
    loss_norm = np.array(history['loss']) / np.max(np.abs(history['loss']))
    like_norm = np.array(history['likelihood']) / np.max(np.abs(history['likelihood']))
    kl_norm = np.array(history['kl_div']) / np.max(np.abs(history['kl_div']))
    
    axes[1, 1].plot(epochs, loss_norm, 'r-', linewidth=2, label='Loss (normalized)')
    axes[1, 1].plot(epochs, like_norm, 'b-', linewidth=2, label='Likelihood (normalized)')
    axes[1, 1].plot(epochs, kl_norm, 'g-', linewidth=2, label='KL-Div (normalized)')
    axes[1, 1].set_xlabel('Epoch', fontsize=12)
    axes[1, 1].set_ylabel('Normalized Value', fontsize=12)
    axes[1, 1].set_title('All Metrics (Normalized)', fontsize=14, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()
    
    plt.tight_layout()
    
    # Save the plot
    plot_path = os.path.join(save_path, 'training_history.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.success(f'Saved training plots: {os.path.abspath(plot_path)}')
    
    # Also save a CSV with the data
    csv_path = os.path.join(save_path, 'training_history.csv')
    with open(csv_path, 'w') as f:
        f.write('epoch,loss,likelihood,kl_divergence\n')
        for i in range(len(epochs)):
            f.write(f'{epochs[i]},{history["loss"][i]},{history["likelihood"][i]},{history["kl_div"][i]}\n')
    logger.success(f'Saved training data: {os.path.abspath(csv_path)}')


def parse_args():
    desc = "Pytorch implementation of 'Variational AutoEncoder (VAE)'"
    parser = argparse.ArgumentParser(description=desc)

    parser.add_argument('--results_path', type=str, default='results',
                        help='File path of output images')

    parser.add_argument('--add_noise', action='store_true',
                        help='Boolean for adding salt & pepper noise to input image')

    parser.add_argument('--dim_z', type=int, default=20, help='Dimension of latent vector', required=True)

    parser.add_argument('--n_hidden', type=int, default=500, help='Number of hidden units in MLP')

    parser.add_argument('--learn_rate', type=float, default=1e-3, help='Learning rate for Adam optimizer')

    parser.add_argument('--num_epochs', type=int, default=20, help='The number of epochs to run')

    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')

    parser.add_argument('--dataset', type=str, default='MNIST', choices=['MNIST', 'FashionMNIST'],
                        help='Dataset to use: MNIST or FashionMNIST')

    parser.add_argument('--PRR', action='store_true', default=True,
                        help='Boolean for plot-reproduce-result')
    
    parser.add_argument('--no-PRR', dest='PRR', action='store_false',
                        help='Disable plot-reproduce-result')

    parser.add_argument('--PRR_n_img_x', type=int, default=10,
                        help='Number of images along x-axis')

    parser.add_argument('--PRR_n_img_y', type=int, default=10,
                        help='Number of images along y-axis')

    parser.add_argument('--PRR_resize_factor', type=float, default=1.0,
                        help='Resize factor for each displayed image')

    parser.add_argument('--PMLR', action='store_true',
                        help='Boolean for plot-manifold-learning-result')

    parser.add_argument('--PMLR_n_img_x', type=int, default=20,
                        help='Number of images along x-axis')

    parser.add_argument('--PMLR_n_img_y', type=int, default=20,
                        help='Number of images along y-axis')

    parser.add_argument('--PMLR_resize_factor', type=float, default=1.0,
                        help='Resize factor for each displayed image')

    parser.add_argument('--PMLR_z_range', type=float, default=2.0,
                        help='Range for unifomly distributed latent vector')

    parser.add_argument('--PMLR_n_samples', type=int, default=5000,
                        help='Number of samples in order to get distribution of labeled data')
    
    parser.add_argument('--latent_interpolation', action='store_true',
                        help='Generate latent space interpolation visualizations')
    
    parser.add_argument('--latent_arithmetic', action='store_true',
                        help='Generate latent space arithmetic visualizations')
    
    parser.add_argument('--save_model', action='store_true', default=True,
                        help='Save model after training')
    
    parser.add_argument('--no-save_model', dest='save_model', action='store_false',
                        help='Do not save model after training')
    
    parser.add_argument('--load_model', type=str, default=None,
                        help='Path to load pretrained model checkpoint')
    
    parser.add_argument('--visualize_only', action='store_true',
                        help='Only generate visualizations (requires --load_model)')

    return check_args(parser.parse_args())



def check_args(args):
    # --results_path
    try:
        os.mkdir(args.results_path)
    except(FileExistsError):
        pass
    # delete all existing files
    files = glob.glob(args.results_path + '/*')
    for f in files:
        os.remove(f)

    # --add_noise is now a boolean flag via action='store_true', no validation needed

    # --dim-z
    try:
        assert args.dim_z > 0
    except:
        print('dim_z must be positive integer')
        return None

    # --n_hidden
    try:
        assert args.n_hidden >= 1
    except:
        print('number of hidden units must be larger than one')

    # --learn_rate
    try:
        assert args.learn_rate > 0
    except:
        print('learning rate must be positive')

    # --num_epochs
    try:
        assert args.num_epochs >= 1
    except:
        print('number of epochs must be larger than or equal to one')

    # --batch_size
    try:
        assert args.batch_size >= 1
    except:
        print('batch size must be larger than or equal to one')

    # --PRR is now a boolean flag, no validation needed

    if args.PRR:
        # --PRR_n_img_x, --PRR_n_img_y
        try:
            assert args.PRR_n_img_x >= 1 and args.PRR_n_img_y >= 1
        except:
            print('PRR : number of images along each axis must be larger than or equal to one')

        # --PRR_resize_factor
        try:
            assert args.PRR_resize_factor > 0
        except:
            print('PRR : resize factor for each displayed image must be positive')

    # --PMLR is now a boolean flag, no validation needed

    if args.PMLR:
        try:
            assert args.dim_z == 2
        except:
            print('PMLR : dim_z must be two')

        # --PMLR_n_img_x, --PMLR_n_img_y
        try:
            assert args.PMLR_n_img_x >= 1 and args.PMLR_n_img_y >= 1
        except:
            print('PMLR : number of images along each axis must be larger than or equal to one')

        # --PMLR_resize_factor
        try:
            assert args.PMLR_resize_factor > 0
        except:
            print('PMLR : resize factor for each displayed image must be positive')

        # --PMLR_z_range
        try:
            assert args.PMLR_z_range > 0
        except:
            print('PMLR : range for unifomly distributed latent vector must be positive')

        # --PMLR_n_samples
        try:
            assert args.PMLR_n_samples > 100
        except:
            print('PMLR : Number of samples in order to get distribution of labeled data must be large enough')

    return args





def main(args):
    # Configure loguru for better logging
    import sys
    logger.remove()  # Remove default handler
    logger.add(
        sys.stderr,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
        level="INFO",
        colorize=True
    )
    
    # Set random seeds for reproducibility
    # torch.manual_seed(222)
    # if torch.cuda.is_available():
    #     torch.cuda.manual_seed_all(222)
    # np.random.seed(222)

    # Use CUDA if available, otherwise fallback to CPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Using device: {device}')
    logger.info(f'Dataset: {args.dataset}')

    RESULTS_DIR = args.results_path
    ADD_NOISE = args.add_noise
    n_hidden = args.n_hidden
    dim_img = IMAGE_SIZE_MNIST ** 2  # number of pixels for a MNIST image
    dim_z = args.dim_z
    
    # Log output directory
    logger.info(f'Results will be saved to: {os.path.abspath(RESULTS_DIR)}/')

    # train
    n_epochs = args.num_epochs
    batch_size = args.batch_size
    learn_rate = args.learn_rate

    # Plot
    PRR = args.PRR  # Plot Reproduce Result
    PRR_n_img_x = args.PRR_n_img_x  # number of images along x-axis in a canvas
    PRR_n_img_y = args.PRR_n_img_y  # number of images along y-axis in a canvas
    PRR_resize_factor = args.PRR_resize_factor  # resize factor for each image in a canvas

    PMLR = args.PMLR  # Plot Manifold Learning Result
    PMLR_n_img_x = args.PMLR_n_img_x  # number of images along x-axis in a canvas
    PMLR_n_img_y = args.PMLR_n_img_y  # number of images along y-axis in a canvas
    PMLR_resize_factor = args.PMLR_resize_factor  # resize factor for each image in a canvas
    PMLR_z_range = args.PMLR_z_range  # range for random latent vector
    PMLR_n_samples = args.PMLR_n_samples  # number of labeled samples to plot a map from input data space to the latent space

    """ prepare MNIST/FashionMNIST data """
    logger.info(f'Preparing {args.dataset} dataset...')
    train_total_data, train_size, _, _, test_data, test_labels = mnist_data.prepare_MNIST_data(args.dataset)
    n_samples = train_size
    logger.success(f'Dataset loaded: {n_samples} training samples')

    """ create network """
    keep_prob = 0.99
    logger.info(f'Creating VAE model (latent_dim={dim_z}, hidden={n_hidden}, keep_prob={keep_prob})')
    encoder = vae.Encoder(dim_img, n_hidden, dim_z, keep_prob).to(device)
    decoder = vae.Decoder(dim_z, n_hidden, dim_img, keep_prob).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in encoder.parameters()) + sum(p.numel() for p in decoder.parameters())
    logger.info(f'Total parameters: {total_params:,}')
    
    # + operator will return but .extend is inplace no return.
    optimizer = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=learn_rate)
    logger.info(f'Optimizer: Adam (lr={learn_rate})')
    
    # Load pretrained model if specified
    start_epoch = 0
    if args.load_model:
        loaded_epoch, loaded_loss = load_model(encoder, decoder, optimizer, args.load_model, device)
        if loaded_epoch is not None:
            start_epoch = loaded_epoch + 1
            logger.info(f'Resuming from epoch {start_epoch}')
    
    # vae.init_weights(encoder, decoder)

    """ training """
    # Plot for reproduce performance
    if PRR:
        PRR = plot_utils.Plot_Reproduce_Performance(RESULTS_DIR, PRR_n_img_x, PRR_n_img_y, IMAGE_SIZE_MNIST,
                                                    IMAGE_SIZE_MNIST, PRR_resize_factor)

        x_PRR = test_data[0:PRR.n_tot_imgs, :]

        x_PRR_img = x_PRR.reshape(PRR.n_tot_imgs, IMAGE_SIZE_MNIST, IMAGE_SIZE_MNIST)
        PRR.save_images(x_PRR_img, name='input.jpg')
        logger.success('Saved: input.jpg')

        if ADD_NOISE:
            x_PRR = x_PRR * np.random.randint(2, size=x_PRR.shape)
            x_PRR += np.random.randint(2, size=x_PRR.shape)

            x_PRR_img = x_PRR.reshape(PRR.n_tot_imgs, IMAGE_SIZE_MNIST, IMAGE_SIZE_MNIST)
            PRR.save_images(x_PRR_img, name='input_noise.jpg')
            logger.success('Saved: input_noise.jpg')

        x_PRR = torch.from_numpy(x_PRR).float().to(device)

    # Plot for manifold learning result (2D)
    if PMLR and dim_z == 2:
        logger.info('=' * 80)
        logger.info('Manifold Learning Visualization ENABLED (dim_z=2)')
        logger.info(f'Manifold plots will be saved to: {os.path.abspath(RESULTS_DIR)}/')
        logger.info('Looking for files: PMLR_epoch_XX.jpg and PMLR_map_epoch_XX.jpg')
        logger.info('=' * 80)

        PMLR = plot_utils.Plot_Manifold_Learning_Result(RESULTS_DIR, PMLR_n_img_x, PMLR_n_img_y, IMAGE_SIZE_MNIST,
                                                        IMAGE_SIZE_MNIST, PMLR_resize_factor, PMLR_z_range)

        x_PMLR = test_data[0:PMLR_n_samples, :]
        id_PMLR = test_labels[0:PMLR_n_samples, :]

        if ADD_NOISE:
            x_PMLR = x_PMLR * np.random.randint(2, size=x_PMLR.shape)
            x_PMLR += np.random.randint(2, size=x_PMLR.shape)


        z_ = torch.from_numpy(PMLR.z).float().to(device)
        x_PMLR = torch.from_numpy(x_PMLR).float().to(device)
    
    # Plot for manifold learning result (3D)
    PMLR_3D = None
    if PMLR and dim_z == 3:
        logger.info('=' * 80)
        logger.info('3D Manifold Learning Visualization ENABLED (dim_z=3)')
        logger.info(f'3D manifold plots will be saved to: {os.path.abspath(RESULTS_DIR)}/')
        logger.info('Looking for files: PMLR_3D_epoch_XX.jpg (grid), PMLR_3D_map_epoch_XX.jpg and PMLR_3D_views_epoch_XX.jpg')
        logger.info('=' * 80)
        
        PMLR_3D = plot_utils.Plot_Manifold_Learning_Result_3D(
            RESULTS_DIR, PMLR_n_img_x, PMLR_n_img_y, IMAGE_SIZE_MNIST,
            IMAGE_SIZE_MNIST, PMLR_resize_factor, PMLR_z_range
        )
        
        x_PMLR_3D = test_data[0:PMLR_n_samples, :]
        id_PMLR_3D = test_labels[0:PMLR_n_samples, :]
        
        if ADD_NOISE:
            x_PMLR_3D = x_PMLR_3D * np.random.randint(2, size=x_PMLR_3D.shape)
            x_PMLR_3D += np.random.randint(2, size=x_PMLR_3D.shape)
        
        x_PMLR_3D = torch.from_numpy(x_PMLR_3D).float().to(device)
        
        # Generate grid samples from latent space
        z_3d_grid = torch.from_numpy(PMLR_3D.z).float().to(device)


    # Skip training if visualize_only mode
    if args.visualize_only:
        logger.info('=' * 80)
        logger.info('VISUALIZE ONLY MODE - Skipping training')
        logger.info('=' * 80)
        # Create empty history
        training_history = {
            'epoch': [],
            'loss': [],
            'likelihood': [],
            'kl_div': []
        }
    else:
        # train
        total_batch = int(n_samples / batch_size)
        min_tot_loss = np.inf
        
        # Initialize training history
        training_history = {
            'epoch': [],
            'loss': [],
            'likelihood': [],
            'kl_div': []
        }
        
        logger.info('=' * 80)
        logger.info(f'Starting training for {n_epochs} epochs')
        logger.info(f'Batch size: {batch_size}, Total batches per epoch: {total_batch}')
        logger.info('=' * 80)
        
        for epoch in range(n_epochs):

            # Random shuffling
            np.random.shuffle(train_total_data)
            train_data_ = train_total_data[:, :-mnist_data.NUM_LABELS]

            # Loop over all batches
            encoder.train()
            decoder.train()
            for i in range(total_batch):
                # Compute the offset of the current minibatch in the data.
                offset = (i * batch_size) % (n_samples)
                batch_xs_input = train_data_[offset:(offset + batch_size), :]

                batch_xs_target = batch_xs_input

                # add salt & pepper noise
                if ADD_NOISE:
                    batch_xs_input = batch_xs_input * np.random.randint(2, size=batch_xs_input.shape)
                    batch_xs_input += np.random.randint(2, size=batch_xs_input.shape)

                batch_xs_input, batch_xs_target = torch.from_numpy(batch_xs_input).float().to(device), \
                                                  torch.from_numpy(batch_xs_target).float().to(device)

                assert not torch.isnan(batch_xs_input).any()
                assert not torch.isnan(batch_xs_target).any()

                y, z, tot_loss, loss_likelihood, loss_divergence = \
                                            vae.get_loss(encoder, decoder, batch_xs_input, batch_xs_target)

                optimizer.zero_grad()
                tot_loss.backward()
                optimizer.step()



            # print cost every epoch
            # Record training history
            training_history['epoch'].append(epoch + 1)
            training_history['loss'].append(tot_loss.item())
            training_history['likelihood'].append(loss_likelihood.item())
            training_history['kl_div'].append(loss_divergence.item())
            
            # Create colored log message using logger's markup
            from colorama import Fore, Style
            epoch_str = f"{Fore.CYAN}Epoch {epoch+1:3d}/{n_epochs}{Style.RESET_ALL}"
            loss_str = f"{Fore.RED}Loss: {tot_loss.item():7.2f}{Style.RESET_ALL}"
            like_str = f"{Fore.YELLOW}Likelihood: {loss_likelihood.item():7.2f}{Style.RESET_ALL}"
            kl_str = f"{Fore.MAGENTA}KL-Div: {loss_divergence.item():7.2f}{Style.RESET_ALL}"
            
            epoch_msg = f"{epoch_str} | {loss_str} | {like_str} | {kl_str}"
            
            # Use different log levels for visual variety
            if (epoch + 1) % 10 == 0:
                logger.success(epoch_msg)
            else:
                logger.opt(colors=True).info(epoch_msg)




            encoder.eval()
            decoder.eval()
            # if minimum loss is updated or final epoch, plot results
            if min_tot_loss > tot_loss.item() or epoch + 1 == n_epochs:
                min_tot_loss = tot_loss.item()

                # Plot for reproduce performance
                if PRR:
                    y_PRR = vae.get_ae(encoder, decoder, x_PRR)

                    y_PRR_img = y_PRR.reshape(PRR.n_tot_imgs, IMAGE_SIZE_MNIST, IMAGE_SIZE_MNIST)
                    PRR.save_images(y_PRR_img.detach().cpu().numpy(), name="/PRR_epoch_%02d" % (epoch) + ".jpg")
                    logger.success(f'Saved: PRR_epoch_{epoch:02d}.jpg')

                # Plot for manifold learning result
                if PMLR and dim_z == 2:
                    y_PMLR = decoder(z_)

                    y_PMLR_img = y_PMLR.reshape(PMLR.n_tot_imgs, IMAGE_SIZE_MNIST, IMAGE_SIZE_MNIST)
                    manifold_file = f"/PMLR_epoch_{epoch:02d}.jpg"
                    PMLR.save_images(y_PMLR_img.detach().cpu().numpy(), name=manifold_file)
                    logger.success(f'Saved Manifold Grid: {os.path.abspath(RESULTS_DIR)}{manifold_file}')

                    # plot distribution of labeled images
                    z_PMLR = vae.get_z(encoder, x_PMLR)
                    map_file = f"/PMLR_map_epoch_{epoch:02d}.jpg"
                    PMLR.save_scattered_image(z_PMLR.detach().cpu().numpy(), id_PMLR, name=map_file)
                    logger.success(f'Saved Latent Map: {os.path.abspath(RESULTS_DIR)}{map_file}')
                
                # Plot for 3D manifold learning result
                if PMLR_3D and dim_z == 3:
                    # Generate grid of images from latent space
                    y_PMLR_3D = decoder(z_3d_grid)
                    y_PMLR_3D_img = y_PMLR_3D.reshape(PMLR_3D.n_tot_imgs, IMAGE_SIZE_MNIST, IMAGE_SIZE_MNIST)
                    grid_file_3d = f"/PMLR_3D_epoch_{epoch:02d}.jpg"
                    PMLR_3D.save_images(y_PMLR_3D_img.detach().cpu().numpy(), name=grid_file_3d)
                    logger.success(f'Saved 3D Manifold Grid: {os.path.abspath(RESULTS_DIR)}{grid_file_3d}')
                    
                    # Get latent representations
                    z_PMLR_3D = vae.get_z(encoder, x_PMLR_3D)
                    z_np = z_PMLR_3D.detach().cpu().numpy()
                    
                    # Save single view 3D plot
                    map_file_3d = f"/PMLR_3D_map_epoch_{epoch:02d}.jpg"
                    PMLR_3D.save_scattered_image_3d(z_np, id_PMLR_3D, name=map_file_3d)
                    logger.success(f'Saved 3D Latent Map: {os.path.abspath(RESULTS_DIR)}{map_file_3d}')
                    
                    # Save multiple views (every 10 epochs to save time)
                    if (epoch + 1) % 10 == 0 or epoch + 1 == n_epochs:
                        views_file_3d = f"/PMLR_3D_views_epoch_{epoch:02d}.jpg"
                        PMLR_3D.save_multiple_views_3d(z_np, id_PMLR_3D, name=views_file_3d)
                        logger.success(f'Saved 3D Multiple Views: {os.path.abspath(RESULTS_DIR)}{views_file_3d}')
        
        # Save model after training
        if args.save_model:
            model_path = os.path.join(RESULTS_DIR, f'vae_model_z{dim_z}_e{n_epochs}.pth')
            save_model(encoder, decoder, optimizer, n_epochs-1, min_tot_loss, args, model_path)
    
    # Save training plots at the end
    if not args.visualize_only:
        logger.info('=' * 80)
        logger.info('Training completed! Generating training history plots...')
        save_training_plots(training_history, RESULTS_DIR)
    else:
        logger.info('=' * 80)
        logger.info('Generating visualizations from loaded model...')
        logger.info('=' * 80)
    
    # Create animated GIFs
    logger.info('Creating animated GIFs...')
    
    # GIF for reconstruction (PRR)
    if PRR:
        create_gif(
            f'{RESULTS_DIR}/PRR_epoch_*.jpg',
            f'{RESULTS_DIR}/PRR_evolution.gif',
            duration=0.3
        )
    
    # GIF for 2D manifold map
    if PMLR and dim_z == 2:
        create_gif(
            f'{RESULTS_DIR}/PMLR_map_epoch_*.jpg',
            f'{RESULTS_DIR}/PMLR_map_evolution.gif',
            duration=0.3
        )
    
    # GIFs for 3D manifold
    if PMLR_3D and dim_z == 3:
        # GIF for 3D grid
        create_gif(
            f'{RESULTS_DIR}/PMLR_3D_epoch_*.jpg',
            f'{RESULTS_DIR}/PMLR_3D_grid_evolution.gif',
            duration=0.3
        )
        # GIF for 3D scatter plot
        create_gif(
            f'{RESULTS_DIR}/PMLR_3D_map_epoch_*.jpg',
            f'{RESULTS_DIR}/PMLR_3D_map_evolution.gif',
            duration=0.3
        )
    
    # Generate t-SNE and UMAP visualizations for high-dimensional latent spaces
    if dim_z > 3:
        logger.info(f'Generating dimensionality reduction visualizations for dim_z={dim_z}...')
        
        # Get latent representations of test data
        encoder.eval()
        with torch.no_grad():
            test_sample = torch.from_numpy(test_data[0:5000, :]).float().to(device)
            z_test = vae.get_z(encoder, test_sample).detach().cpu().numpy()
        
        # t-SNE visualization
        visualize_latent_with_tsne(z_test, test_labels[0:5000, :], RESULTS_DIR)
        
        # UMAP visualization
        visualize_latent_with_umap(z_test, test_labels[0:5000, :], RESULTS_DIR)
    
    # Latent space interpolation
    if args.latent_interpolation:
        logger.info('=' * 80)
        logger.info('Generating latent space interpolations...')
        visualize_interpolation(encoder, decoder, test_data, test_labels, RESULTS_DIR, device,
                               n_pairs=5, n_steps=10)
        logger.info('=' * 80)
    
    # Latent space arithmetic
    if args.latent_arithmetic:
        logger.info('=' * 80)
        logger.info('Performing latent space arithmetic...')
        latent_arithmetic(encoder, decoder, test_data, test_labels, RESULTS_DIR, device)
        logger.info('=' * 80)
    
    logger.info('=' * 80)


if __name__ == '__main__':

    # parse arguments
    args = parse_args()
    if args is None:
        exit()

    # main
    main(args)
