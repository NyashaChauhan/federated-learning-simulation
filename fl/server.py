
import torch


def fedavg_aggregate(client_weights, client_sizes):
    """
    Aggregate client model weights using Federated Averaging (FedAvg).

    Args:
        client_weights: List of client state dictionaries.
        client_sizes: Number of training samples belonging to each client.

    Returns:
        Aggregated global model state dictionary.
    """

    if not client_weights or len(client_weights) != len(client_sizes):
        raise ValueError("Client weights and sizes must be non-empty and equal in length.")

    if any(size <= 0 for size in client_sizes):
        raise ValueError("Client sizes must be positive.")

    total_samples = sum(client_sizes)

    global_weights = {}

    for key in client_weights[0].keys():

        # Start with a zero tensor
        global_weights[key] = torch.zeros_like(client_weights[0][key])

        # Calculate weighted average
        for weights, size in zip(client_weights, client_sizes):
            contribution = size / total_samples
            global_weights[key] += weights[key] * contribution

    return global_weights
