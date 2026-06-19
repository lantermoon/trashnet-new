import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np


CLASSES = {
    'glass': 0,
    'paper': 1,
    'cardboard': 2,
    'plastic': 3,
    'metal': 4,
    'trash': 5
}


def load_file_list(file_path):
    """Load file list from index file"""
    file_paths = []
    labels = []

    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            filename = parts[0]
            label = int(parts[1]) - 1  # Convert to 0-indexed

            file_paths.append(filename)
            labels.append(label)

    return file_paths, labels


class TrashDataset(Dataset):
    """Dataset for trash classification"""

    def __init__(self, data_folder, file_list, transform=None):
        self.data_folder = data_folder
        self.file_paths, self.labels = load_file_list(file_list)
        self.transform = transform

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        filename = self.file_paths[idx]
        label = self.labels[idx]

        # Get class name from label
        class_name = [k for k, v in CLASSES.items() if v == label][0]
        img_path = os.path.join(self.data_folder, class_name, filename)

        # Load image
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, label


def get_data_loaders(train_list, val_list, test_list, data_folder,
                     batch_size=32, num_workers=4, scaled_height=256, scaled_width=256):
    """Create data loaders for train, val, and test splits"""

    # Data augmentation for training
    train_transform = transforms.Compose([
        transforms.Resize((scaled_height, scaled_width)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(scaled_height, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_test_transform = transforms.Compose([
        transforms.Resize((scaled_height, scaled_width)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Create datasets
    train_dataset = TrashDataset(data_folder, train_list, transform=train_transform)
    val_dataset = TrashDataset(data_folder, val_list, transform=val_test_transform)
    test_dataset = TrashDataset(data_folder, test_list, transform=val_test_transform)

    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader


def compute_mean_std(train_loader):
    """Compute mean and std of training data for normalization"""
    mean = torch.zeros(3)
    std = torch.zeros(3)
    total_samples = 0

    for images, _ in train_loader:
        batch_samples = images.size(0)
        images = images.view(batch_samples, images.size(1), -1)
        mean += images.mean(2).sum(0)
        std += images.std(2).sum(0)
        total_samples += batch_samples

    mean /= total_samples
    std /= total_samples

    return mean, std
