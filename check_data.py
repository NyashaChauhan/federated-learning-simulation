
from fl.data import load_mnist, iid_partition, non_iid_partition

# Load MNIST
train_dataset, test_dataset = load_mnist()

print("Training samples:", len(train_dataset))
print("Testing samples:", len(test_dataset))

# Create IID clients
iid_clients = iid_partition(train_dataset)

print("\nIID Distribution:")
for client_id, subset in iid_clients.items():
    labels = train_dataset.targets[subset.indices]
    print(f"Client {client_id}: {len(subset)} samples")
    print("Digit distribution:", labels.bincount(minlength=10).tolist())

# Create non-IID clients
non_iid_clients = non_iid_partition(train_dataset)

print("\nNon-IID Distribution:")
for client_id, subset in non_iid_clients.items():
    labels = train_dataset.targets[subset.indices]
    print(f"Client {client_id}: {len(subset)} samples")
    print("Digit distribution:", labels.bincount(minlength=10).tolist())


# Verify partition coverage

for name, clients in [("IID", iid_clients), ("Non-IID", non_iid_clients)]:

    all_indices = []

    for subset in clients.values():
        all_indices.extend(subset.indices)

    print(f"\n{name} verification:")
    print("Total samples:", len(all_indices))
    print("Unique samples:", len(set(all_indices)))

    assert len(all_indices) == 60000
    assert len(set(all_indices)) == 60000

    print("Partition verification passed!")