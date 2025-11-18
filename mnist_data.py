# Modernized to use torchvision datasets instead of manual download

import os
import numpy
from scipy import ndimage

try:
    from torchvision import datasets, transforms
    TORCHVISION_AVAILABLE = True
except ImportError:
    TORCHVISION_AVAILABLE = False

DATA_DIRECTORY = "data"

# Params for MNIST
IMAGE_SIZE = 28
NUM_CHANNELS = 1
PIXEL_DEPTH = 255
NUM_LABELS = 10
VALIDATION_SIZE = 5000  # Size of the validation set.


def download_mnist_torchvision(dataset_name='MNIST'):
    """Download MNIST or FashionMNIST using torchvision (modern approach)."""
    if not TORCHVISION_AVAILABLE:
        raise ImportError("torchvision is required. Install with: pip install torchvision")
    
    # Select dataset class
    if dataset_name == 'FashionMNIST':
        dataset_class = datasets.FashionMNIST
    else:
        dataset_class = datasets.MNIST
    
    # Download training data
    train_dataset = dataset_class(
        root=DATA_DIRECTORY,
        train=True,
        download=True,
        transform=None
    )
    
    # Download test data
    test_dataset = dataset_class(
        root=DATA_DIRECTORY,
        train=False,
        download=True,
        transform=None
    )
    
    return train_dataset, test_dataset


def dataset_to_numpy(dataset, norm_shift=False, norm_scale=True):
    """Convert PyTorch dataset to numpy arrays."""
    # Extract all images and labels
    images = []
    labels = []
    
    for img, label in dataset:
        # Convert PIL image to numpy
        img_array = numpy.array(img, dtype=numpy.float32)
        images.append(img_array.flatten())
        labels.append(label)
    
    images = numpy.array(images)
    labels = numpy.array(labels)
    
    # Normalize
    if norm_shift:
        images = images - (PIXEL_DEPTH / 2.0)
    if norm_scale:
        images = images / PIXEL_DEPTH
    
    # Convert labels to one-hot encoding
    num_labels_data = len(labels)
    one_hot_labels = numpy.zeros((num_labels_data, NUM_LABELS))
    one_hot_labels[numpy.arange(num_labels_data), labels] = 1
    
    return images, one_hot_labels


# Augment training data
def expend_training_data(images, labels):
    expanded_images = []
    expanded_labels = []

    j = 0  # counter
    for x, y in zip(images, labels):
        j = j + 1
        if j % 100 == 0:
            print('expanding data : %03d / %03d' % (j, numpy.size(images, 0)))

        # register original data
        expanded_images.append(x)
        expanded_labels.append(y)

        # get a value for the background
        # zero is the expected value, but median() is used to estimate background's value
        bg_value = numpy.median(x)  # this is regarded as background's value
        image = numpy.reshape(x, (-1, 28))

        for i in range(4):
            # rotate the image with random degree
            angle = numpy.random.randint(-15, 15, 1)
            new_img = ndimage.rotate(image, angle, reshape=False, cval=bg_value)

            # shift the image with random distance
            shift = numpy.random.randint(-2, 2, 2)
            new_img_ = ndimage.shift(new_img, shift, cval=bg_value)

            # register new training data
            expanded_images.append(numpy.reshape(new_img_, 784))
            expanded_labels.append(y)

    # images and labels are concatenated for random-shuffle at each epoch
    # notice that pair of image and label should not be broken
    expanded_train_total_data = numpy.concatenate((expanded_images, expanded_labels), axis=1)
    numpy.random.shuffle(expanded_train_total_data)

    return expanded_train_total_data


# Prepare MNIST data
def prepare_MNIST_data(dataset_name='MNIST', use_norm_shift=False, use_norm_scale=True, use_data_augmentation=False):
    """
    Download and prepare MNIST data using torchvision.
    
    Returns:
        train_total_data: Combined training data and labels
        train_size: Number of training samples
        validation_data: Validation images
        validation_labels: Validation labels
        test_data: Test images
        test_labels: Test labels
    """
    # Download using torchvision
    train_dataset, test_dataset = download_mnist_torchvision(dataset_name)
    
    # Convert to numpy arrays
    train_data, train_labels = dataset_to_numpy(train_dataset, use_norm_shift, use_norm_scale)
    test_data, test_labels = dataset_to_numpy(test_dataset, use_norm_shift, use_norm_scale)

    # Generate a validation set
    validation_data = train_data[:VALIDATION_SIZE, :]
    validation_labels = train_labels[:VALIDATION_SIZE, :]
    train_data = train_data[VALIDATION_SIZE:, :]
    train_labels = train_labels[VALIDATION_SIZE:, :]

    # Concatenate train_data & train_labels for random shuffle
    if use_data_augmentation:
        train_total_data = expend_training_data(train_data, train_labels)
    else:
        train_total_data = numpy.concatenate((train_data, train_labels), axis=1)

    train_size = train_total_data.shape[0]

    return train_total_data, train_size, validation_data, validation_labels, test_data, test_labels
