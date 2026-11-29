
from fl.data import load_mnist, iid_partition
from fl.model import initialize_model
from fl.client import train_local_model

# Load dataset and partition among 5 clients
train_dataset, _ = load_mnist()
clients = iid_partition(train_dataset, num_clients=5)

print("Starting local training for 5 clients...\n")

for client_id, client_dataset in clients.items():

    # Each client gets its own independently initialized model
    model = initialize_model()

    results = train_local_model(
        model,
        client_dataset,
        epochs=1,
        batch_size=32,
        learning_rate=0.01
    )

    print(f"Client {client_id}:")
    print(f"Samples: {len(client_dataset)}")
    print(f"Loss: {results['loss']:.4f}")
    print(f"Accuracy: {results['accuracy']:.2f}%")
    print("-" * 35)

print("\nAll clients completed local training!")
