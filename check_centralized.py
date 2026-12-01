
from fl.data import load_mnist
from fl.centralized import run_centralized_training

# Load MNIST
train_dataset, test_dataset = load_mnist()

# Run centralized training
model, history = run_centralized_training(
    train_dataset,
    test_dataset,
    epochs=5,
    batch_size=32,
    learning_rate=0.01
)

# Display training history
print("\nFinal Centralized Training History:")

for i in range(len(history["epoch"])):
    print(
        f"Epoch {history['epoch'][i]} | "
        f"Train Loss: {history['loss'][i]:.4f} | "
        f"Train Accuracy: {history['accuracy'][i]:.2f}% | "
        f"Test Loss: {history['test_loss'][i]:.4f} | "
        f"Test Accuracy: {history['test_accuracy'][i]:.2f}%"
    )

print("\nCentralized learning simulation successful!")