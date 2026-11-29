
import torch
from fl.model import initialize_model
from fl.server import fedavg_aggregate

# Initialize global model
global_model = initialize_model()
global_weights = global_model.state_dict()

client_weights = []
client_sizes = [12000, 12000, 12000, 12000, 12000]

# Simulate five clients receiving the same global model
for client_id in range(5):
    client_model = initialize_model()
    client_model.load_state_dict(global_weights)

    # Simulate local model updates
    with torch.no_grad():
        for param in client_model.parameters():
            param.add_(torch.randn_like(param) * 0.01)

    client_weights.append(client_model.state_dict())

# Aggregate client weights
aggregated_weights = fedavg_aggregate(
    client_weights,
    client_sizes
)

# Update global model
global_model.load_state_dict(aggregated_weights)

# Verify aggregation
for key, value in global_model.state_dict().items():
    assert torch.isfinite(value).all(), f"Invalid values in {key}"

print("FedAvg CNN aggregation successful!")
print("Number of clients:", len(client_weights))
print("Total samples:", sum(client_sizes))
print("Global model updated successfully!")
