
from fl.data import load_mnist
from fl.federated import run_federated_training

# Load MNIST
train_dataset, test_dataset = load_mnist()

# Run federated training
global_model, history = run_federated_training(
    train_dataset,
    test_dataset,
    num_clients=5,
    rounds=5,
    local_epochs=1,
    batch_size=32,
    learning_rate=0.01,
    partition_type="non_iid"
)

# Display training history
print("\nFinal Training History:")

for i in range(len(history["round"])):
    print(
        f"Round {history['round'][i]} | "
        f"Train Loss: {history['loss'][i]:.4f} | "
        f"Train Accuracy: {history['accuracy'][i]:.2f}% | "
        f"Test Loss: {history['test_loss'][i]:.4f} | "
        f"Test Accuracy: {history['test_accuracy'][i]:.2f}%"
    )

print("\nFederated learning simulation successful!")
