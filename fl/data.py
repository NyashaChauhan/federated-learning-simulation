
import torch
from torchvision import datasets, transforms
from torch.utils.data import Subset
import numpy as np


def load_mnist():
    """Download and load the MNIST training and testing datasets."""

    transform = transforms.ToTensor()

    train_dataset = datasets.MNIST(
        root="./data",
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.MNIST(
        root="./data",
        train=False,
        download=True,
        transform=transform
    )

    return train_dataset, test_dataset


def iid_partition(dataset, num_clients=5):
    """Randomly distribute dataset samples among clients."""

    indices = np.random.permutation(len(dataset))

    client_indices = np.array_split(indices, num_clients)

    clients = {}

    for i in range(num_clients):
        clients[i] = Subset(dataset, client_indices[i].tolist())

    return clients


def non_iid_partition(dataset, num_clients=5):
    """Give each client two distinct digit classes."""

    targets = dataset.targets.numpy()
    clients = {}

    for i in range(num_clients):
        classes = [2 * i, 2 * i + 1]

        indices = np.where(np.isin(targets, classes))[0]

        clients[i] = Subset(dataset, indices.tolist())

    return clients
