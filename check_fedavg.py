
import torch
from fl.server import fedavg_aggregate

# Simulate weights from three clients
client_weights = [
    {"weight": torch.tensor([1.0, 2.0])},
    {"weight": torch.tensor([3.0, 4.0])},
    {"weight": torch.tensor([5.0, 6.0])}
]

# Number of samples per client
client_sizes = [100, 200, 300]

# Perform FedAvg
global_weights = fedavg_aggregate(client_weights, client_sizes)

print("Aggregated global weights:")
print(global_weights["weight"])

# Expected weighted average:
# First: (1*100 + 3*200 + 5*300) / 600 = 3.67
# Second: (2*100 + 4*200 + 6*300) / 600 = 4.67

expected = torch.tensor([3.666667, 4.666667])

assert torch.allclose(
    global_weights["weight"],
    expected,
    atol=1e-5
)

print("\nFedAvg verification successful!")
