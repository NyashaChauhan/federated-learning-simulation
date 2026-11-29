
from torch.utils.data import Subset

from fl.data import load_mnist, iid_partition
from fl.model import initialize_model
from fl.client import train_local_model

# Load MNIST
train_dataset, _ = load_mnist()

# Create five IID clients
clients = iid_partition(train_dataset, num_clients=5)

# Select client 0
client_dataset = clients[0]

# Initialize CNN
model = initialize_model()

# Train locally
results = train_local_model(
    model,
    client_dataset,
    epochs=1,
    batch_size=32,
    learning_rate=0.01
)

print("Client 0 training completed!")
print("Training loss:", results["loss"])
print("Training accuracy:", results["accuracy"])
print("Updated weights:", len(results["model_state_dict"]))
