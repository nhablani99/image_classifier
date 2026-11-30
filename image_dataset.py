"""Image dataset for the hand gesture classifier.

This lives in a .py module instead of a notebook cell because DataLoader workers
on macOS are started with "spawn": each worker is a fresh Python process that
re-imports the dataset class by module name, and a class defined in a notebook
only exists in the kernel's __main__, which workers cannot import.
"""

from PIL import Image
from torch.utils.data import Dataset


class ImageDataset(Dataset):
    """
    A PyTorch Dataset class for handling images.

    This class extends PyTorch's Dataset and is designed to work with image data.
    It supports loading images, and applying transformations.

    Attributes:
        img_paths (list): List of image file paths.
        class_to_idx (dict): Dictionary mapping class names to class indices.
        transforms (callable, optional): Transformations to be applied to the images.
    """

    # Store the image paths, class-to-index mapping, and optional transforms.
    def __init__(self, img_paths, class_to_idx, transforms=None):
        """
        Initializes the ImageDataset with image keys and other relevant information.

        Args:
            img_paths (list): List of image file paths.
            class_to_idx (dict): Dictionary mapping class names to class indices.
            transforms (callable, optional): Transformations to be applied to the images.
        """
        super().__init__()

        self._img_paths = img_paths
        self._class_to_idx = class_to_idx
        self._transforms = transforms

    # Return the number of images in the dataset.
    def __len__(self):
        """
        Returns the number of items in the dataset.

        Returns:
            int: Number of items in the dataset.
        """
        return len(self._img_paths)

    # Load the image at the given index, apply transforms, and return it with its label.
    def __getitem__(self, index):
        """
        Retrieves an item from the dataset at the specified index.

        Args:
            index (int): Index of the item to retrieve.

        Returns:
            tuple: A tuple containing the image and its corresponding label.
        """
        img_path = self._img_paths[index]
        image, label = self._load_image(img_path)

        # Applying transformations if specified
        if self._transforms:
            image = self._transforms(image)

        return image, label

    # Open an image as RGB and look up its label from the parent folder name.
    def _load_image(self, img_path):
        """
        Loads an image from the provided image path.

        Args:
            img_path (Path): Image path.

        Returns:
            tuple: A tuple containing the loaded image and its corresponding label.
        """
        # Load the image from the file path
        image = Image.open(img_path).convert('RGB')

        return image, self._class_to_idx[img_path.parent.name]
