"""
Data loading and splitting for the CIFAR-10H project.

CIFAR-10H provides soft labels (annotator vote distributions) for the
10,000 images of the CIFAR-10 *test* set. We use these as our supervised
training data for human-disagreement prediction.
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, Subset, DataLoader
from torchvision import datasets, transforms


# CIFAR-10 normalization stats (standard values used in literature)
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2470, 0.2435, 0.2616)

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


def get_eval_transform():
    """Deterministic transform — used for the CIFAR-10H dataset and for evaluation."""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])


def get_train_transform():
    """Augmentation transform — used only for CIFAR-10 hard-label pretraining."""
    return transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])


class CIFAR10HDataset(Dataset):
    """
    Pairs each CIFAR-10 test image with its CIFAR-10H soft label.

    Returns (image_tensor, soft_label_tensor) where:
        image_tensor: shape (3, 32, 32), normalized
        soft_label_tensor: shape (10,), sums to 1
    """

    def __init__(self, data_root="data", probs_path="data/cifar10h-probs.npy",
                 transform=None, download=True):
        # Load CIFAR-10 test set (10k images, in default deterministic order)
        self.cifar = datasets.CIFAR10(
            root=data_root, train=False, download=download, transform=None
        )
        # Load CIFAR-10H soft labels (10000 x 10), aligned by index
        self.soft_labels = np.load(probs_path).astype(np.float32)
        self.transform = transform if transform is not None else get_eval_transform()

        assert len(self.cifar) == self.soft_labels.shape[0] == 10000, \
            "Mismatch between CIFAR-10 test set and CIFAR-10H labels"

    def __len__(self):
        return len(self.cifar)

    def __getitem__(self, idx):
        image, _hard_label = self.cifar[idx]   # PIL image, hard label ignored
        image = self.transform(image)
        soft_label = torch.from_numpy(self.soft_labels[idx])
        return image, soft_label

    def get_hard_labels(self):
        """Return the original CIFAR-10 hard labels for all 10k test images."""
        return np.array([self.cifar[i][1] for i in range(len(self.cifar))])

    def get_argmax_labels(self):
        """Return the argmax of each soft label (modal human choice)."""
        return self.soft_labels.argmax(axis=1)


def make_splits(dataset, train_size=6000, val_size=2000, test_size=2000,
                seed=42, save_dir="splits"):
    """
    Stratified split of CIFAR-10H into train/val/test by argmax class.

    Saves index arrays to disk so every experiment uses the same splits.
    """
    assert train_size + val_size + test_size == len(dataset), \
        "Split sizes must sum to dataset length"

    labels = dataset.get_argmax_labels()
    rng = np.random.default_rng(seed)

    train_idx, val_idx, test_idx = [], [], []

    # For each class, allocate a proportional number of indices to each split
    for c in range(10):
        class_indices = np.where(labels == c)[0]
        rng.shuffle(class_indices)
        n_total = len(class_indices)

        # Proportional sizes for this class
        n_train = int(round(train_size / len(dataset) * n_total))
        n_val   = int(round(val_size   / len(dataset) * n_total))
        # Test gets the remainder for this class
        n_test  = n_total - n_train - n_val

        train_idx.extend(class_indices[:n_train])
        val_idx.extend(class_indices[n_train:n_train + n_val])
        test_idx.extend(class_indices[n_train + n_val:])

    train_idx = np.array(train_idx)
    val_idx   = np.array(val_idx)
    test_idx  = np.array(test_idx)

    # Save to disk
    os.makedirs(save_dir, exist_ok=True)
    np.save(os.path.join(save_dir, "train_idx.npy"), train_idx)
    np.save(os.path.join(save_dir, "val_idx.npy"),   val_idx)
    np.save(os.path.join(save_dir, "test_idx.npy"),  test_idx)

    return (
        Subset(dataset, train_idx),
        Subset(dataset, val_idx),
        Subset(dataset, test_idx),
    )


def load_splits(dataset, save_dir="splits"):
    """Load previously saved splits from disk."""
    train_idx = np.load(os.path.join(save_dir, "train_idx.npy"))
    val_idx   = np.load(os.path.join(save_dir, "val_idx.npy"))
    test_idx  = np.load(os.path.join(save_dir, "test_idx.npy"))
    return (
        Subset(dataset, train_idx),
        Subset(dataset, val_idx),
        Subset(dataset, test_idx),
    )


def get_pretrain_loader(data_root="data", batch_size=128, num_workers=2,
                        download=True):
    """DataLoader for the CIFAR-10 training set (50k hard-label images)."""
    train_set = datasets.CIFAR10(
        root=data_root, train=True, download=download,
        transform=get_train_transform()
    )
    return DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )