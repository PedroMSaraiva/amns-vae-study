import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from mpl_toolkits.mplot3d import Axes3D


class Plot_Reproduce_Performance():
    def __init__(self, DIR, n_img_x=8, n_img_y=8, img_w=28, img_h=28, resize_factor=1.0):
        self.DIR = DIR

        assert n_img_x > 0 and n_img_y > 0

        self.n_img_x = n_img_x
        self.n_img_y = n_img_y
        self.n_tot_imgs = n_img_x * n_img_y

        assert img_w > 0 and img_h > 0

        self.img_w = img_w
        self.img_h = img_h

        assert resize_factor > 0

        self.resize_factor = resize_factor

    def save_images(self, images, name='result.jpg'):
        images = images.reshape(self.n_img_x * self.n_img_y, self.img_h, self.img_w)
        merged_img = self._merge(images, [self.n_img_y, self.n_img_x])
        Image.fromarray(merged_img.astype(np.uint8)).save(self.DIR + "/" + name)

    def _merge(self, images, size):
        h, w = images.shape[1], images.shape[2]

        h_ = int(h * self.resize_factor)
        w_ = int(w * self.resize_factor)

        img = np.zeros((h_ * size[0], w_ * size[1]))

        for idx, image in enumerate(images):
            i = int(idx % size[1])
            j = int(idx / size[1])

            # Convert to uint8 for PIL, then resize, then back to float
            image_pil = Image.fromarray((image * 255).astype(np.uint8))
            image_resized = image_pil.resize((w_, h_), Image.BICUBIC)
            image_ = np.array(image_resized).astype(float)

            img[j * h_:j * h_ + h_, i * w_:i * w_ + w_] = image_

        return img


class Plot_Manifold_Learning_Result():
    def __init__(self, DIR, n_img_x=20, n_img_y=20, img_w=28, img_h=28, resize_factor=1.0, z_range=4):
        self.DIR = DIR

        assert n_img_x > 0 and n_img_y > 0

        self.n_img_x = n_img_x
        self.n_img_y = n_img_y
        self.n_tot_imgs = n_img_x * n_img_y

        assert img_w > 0 and img_h > 0

        self.img_w = img_w
        self.img_h = img_h

        assert resize_factor > 0

        self.resize_factor = resize_factor

        assert z_range > 0
        self.z_range = z_range

        self._set_latent_vectors()

    def _set_latent_vectors(self):
        # z1 = np.linspace(-self.z_range, self.z_range, self.n_img_y)
        # z2 = np.linspace(-self.z_range, self.z_range, self.n_img_x)
        #
        # z = np.array(np.meshgrid(z1, z2))
        # z = z.reshape([-1, 2])

        # borrowed from https://github.com/fastforwardlabs/vae-tf/blob/master/plot.py
        z = np.rollaxis(
            np.mgrid[self.z_range:-self.z_range:self.n_img_y * 1j, self.z_range:-self.z_range:self.n_img_x * 1j], 0, 3)
        # z1 = np.rollaxis(np.mgrid[1:-1:self.n_img_y * 1j, 1:-1:self.n_img_x * 1j], 0, 3)
        # z = z1**2
        # z[z1<0] *= -1
        #
        # z = z*self.z_range

        self.z = z.reshape([-1, 2])

    def save_images(self, images, name='result.jpg'):
        images = images.reshape(self.n_img_x * self.n_img_y, self.img_h, self.img_w)
        merged_img = self._merge(images, [self.n_img_y, self.n_img_x])
        Image.fromarray(merged_img.astype(np.uint8)).save(self.DIR + "/" + name)

    def _merge(self, images, size):
        h, w = images.shape[1], images.shape[2]

        h_ = int(h * self.resize_factor)
        w_ = int(w * self.resize_factor)

        img = np.zeros((h_ * size[0], w_ * size[1]))

        for idx, image in enumerate(images):
            i = int(idx % size[1])
            j = int(idx / size[1])

            # Convert to uint8 for PIL, then resize, then back to float
            image_pil = Image.fromarray((image * 255).astype(np.uint8))
            image_resized = image_pil.resize((w_, h_), Image.BICUBIC)
            image_ = np.array(image_resized).astype(float)

            img[j * h_:j * h_ + h_, i * w_:i * w_ + w_] = image_

        return img

    # borrowed from https://github.com/ykwon0407/variational_autoencoder/blob/master/variational_bayes.ipynb
    def save_scattered_image(self, z, id, name='scattered_image.jpg'):
        N = 10
        plt.figure(figsize=(8, 6))
        plt.scatter(z[:, 0], z[:, 1], c=np.argmax(id, 1), marker='o', edgecolor='none', cmap=discrete_cmap(N, 'jet'))
        plt.colorbar(ticks=range(N))
        axes = plt.gca()
        axes.set_xlim([-self.z_range - 2, self.z_range + 2])
        axes.set_ylim([-self.z_range - 2, self.z_range + 2])
        plt.grid(True)
        plt.savefig(self.DIR + "/" + name)


# borrowed from https://gist.github.com/jakevdp/91077b0cae40f8f8244a
def discrete_cmap(N, base_cmap=None):
    """Create an N-bin discrete colormap from the specified input map"""

    # Note that if base_cmap is a string or None, you can simply do
    #    return plt.cm.get_cmap(base_cmap, N)
    # The following works for string, None, or a colormap instance:

    base = plt.cm.get_cmap(base_cmap)
    color_list = base(np.linspace(0, 1, N))
    cmap_name = base.name + str(N)
    return base.from_list(cmap_name, color_list, N)


class Plot_Manifold_Learning_Result_3D():
    """3D Manifold visualization for latent dimension = 3"""
    
    def __init__(self, DIR, n_img_x=10, n_img_y=10, img_w=28, img_h=28, resize_factor=1.0, z_range=4):
        self.DIR = DIR
        self.n_img_x = n_img_x
        self.n_img_y = n_img_y
        self.n_tot_imgs = n_img_x * n_img_y
        self.img_w = img_w
        self.img_h = img_h
        self.resize_factor = resize_factor
        self.z_range = z_range
        self._set_latent_vectors_3d()
    
    def _set_latent_vectors_3d(self):
        """Generate grid of latent vectors for 3D space sampling"""
        # Sample from a 3D grid
        # We'll create a grid in a slice of the 3D space
        n_points = int(np.sqrt(self.n_tot_imgs))
        z1 = np.linspace(-self.z_range, self.z_range, n_points)
        z2 = np.linspace(-self.z_range, self.z_range, n_points)
        z3 = np.zeros(1)  # Fix z3 at 0 for visualization
        
        # Create meshgrid
        Z1, Z2 = np.meshgrid(z1, z2)
        Z1 = Z1.flatten()
        Z2 = Z2.flatten()
        Z3 = np.zeros_like(Z1)
        
        self.z = np.column_stack([Z1, Z2, Z3])
        
    def save_images(self, images, name='result.jpg'):
        """Save grid of generated images"""
        images = images.reshape(self.n_tot_imgs, self.img_h, self.img_w)
        merged_img = self._merge(images, [self.n_img_y, self.n_img_x])
        Image.fromarray(merged_img.astype(np.uint8)).save(self.DIR + "/" + name)
    
    def _merge(self, images, size):
        """Merge images into a grid"""
        h, w = images.shape[1], images.shape[2]
        h_ = int(h * self.resize_factor)
        w_ = int(w * self.resize_factor)
        img = np.zeros((h_ * size[0], w_ * size[1]))
        
        for idx, image in enumerate(images):
            i = int(idx % size[1])
            j = int(idx / size[1])
            
            image_pil = Image.fromarray((image * 255).astype(np.uint8))
            image_resized = image_pil.resize((w_, h_), Image.BICUBIC)
            image_ = np.array(image_resized).astype(float)
            
            img[j * h_:j * h_ + h_, i * w_:i * w_ + w_] = image_
        
        return img
        
    def save_scattered_image_3d(self, z, id, name='scattered_image_3d.jpg'):
        """
        Create 3D scatter plot of latent space for dim_z=3.
        
        Args:
            z: Latent vectors (N x 3)
            id: One-hot encoded labels (N x 10)
            name: Output filename
        """
        N = 10  # Number of classes
        
        # Create figure with 3D subplot
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        # Get class labels from one-hot encoding
        labels = np.argmax(id, 1)
        
        # Create scatter plot
        scatter = ax.scatter(
            z[:, 0], z[:, 1], z[:, 2],
            c=labels,
            marker='o',
            s=20,
            alpha=0.6,
            cmap=discrete_cmap(N, 'jet'),
            edgecolors='none'
        )
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax, ticks=range(N), pad=0.1)
        cbar.set_label('Digit Class', fontsize=12)
        
        # Set labels and title
        ax.set_xlabel('Latent Dimension 1', fontsize=12, labelpad=10)
        ax.set_ylabel('Latent Dimension 2', fontsize=12, labelpad=10)
        ax.set_zlabel('Latent Dimension 3', fontsize=12, labelpad=10)
        ax.set_title('3D Latent Space Visualization', fontsize=14, fontweight='bold', pad=20)
        
        # Set limits
        ax.set_xlim([-self.z_range - 2, self.z_range + 2])
        ax.set_ylim([-self.z_range - 2, self.z_range + 2])
        ax.set_zlim([-self.z_range - 2, self.z_range + 2])
        
        # Add grid
        ax.grid(True, alpha=0.3)
        
        # Rotate for better view
        ax.view_init(elev=20, azim=45)
        
        plt.tight_layout()
        plt.savefig(self.DIR + "/" + name, dpi=150, bbox_inches='tight')
        plt.close()
        
    def save_multiple_views_3d(self, z, id, name='manifold_3d_views.jpg'):
        """
        Create multiple viewpoints of the 3D latent space.
        
        Args:
            z: Latent vectors (N x 3)
            id: One-hot encoded labels (N x 10)
            name: Output filename
        """
        N = 10
        labels = np.argmax(id, 1)
        
        # Create figure with 4 subplots showing different angles
        fig = plt.figure(figsize=(16, 12))
        
        views = [
            (20, 45, 'View 1: Elevation 20°, Azimuth 45°'),
            (20, 135, 'View 2: Elevation 20°, Azimuth 135°'),
            (60, 45, 'View 3: Elevation 60°, Azimuth 45°'),
            (10, 90, 'View 4: Top View')
        ]
        
        for idx, (elev, azim, title) in enumerate(views, 1):
            ax = fig.add_subplot(2, 2, idx, projection='3d')
            
            scatter = ax.scatter(
                z[:, 0], z[:, 1], z[:, 2],
                c=labels,
                marker='o',
                s=15,
                alpha=0.6,
                cmap=discrete_cmap(N, 'jet'),
                edgecolors='none'
            )
            
            ax.set_xlabel('Dim 1', fontsize=10)
            ax.set_ylabel('Dim 2', fontsize=10)
            ax.set_zlabel('Dim 3', fontsize=10)
            ax.set_title(title, fontsize=11, fontweight='bold')
            
            ax.set_xlim([-self.z_range - 2, self.z_range + 2])
            ax.set_ylim([-self.z_range - 2, self.z_range + 2])
            ax.set_zlim([-self.z_range - 2, self.z_range + 2])
            
            ax.grid(True, alpha=0.3)
            ax.view_init(elev=elev, azim=azim)
        
        # Add a single colorbar for all subplots
        fig.subplots_adjust(right=0.9)
        cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
        cbar = fig.colorbar(scatter, cax=cbar_ax, ticks=range(N))
        cbar.set_label('Digit Class', fontsize=12)
        
        plt.suptitle('3D Latent Space - Multiple Viewpoints', fontsize=16, fontweight='bold', y=0.98)
        plt.savefig(self.DIR + "/" + name, dpi=150, bbox_inches='tight')
        plt.close()
