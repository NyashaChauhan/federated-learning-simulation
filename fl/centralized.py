
import torch
from torch.utils.data import DataLoader

from fl.model import initialize_model

def run_centralized_training(
    train_dataset,
    test_dataset,
    epochs=5,
    batch_size=32,
    learning_rate=0.01
):
    """Train a CNN centrally using the complete MNIST dataset."""

    model = initialize_model()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=learning_rate
    )

    history = {
        "epoch": [],
        "loss": [],
        "accuracy": [],
        "test_loss": [],
        "test_accuracy": []
    }

    print(f"Starting Centralized Training: {epochs} epochs")

    for epoch in range(1, epochs + 1):

        model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)

            predictions = torch.argmax(outputs, dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        train_loss = total_loss / total
        train_accuracy = (correct / total) * 100

        # Evaluate on unseen test data
        model.eval()

        test_loss_total = 0.0
        test_correct = 0
        test_total = 0

        with torch.no_grad():
            for images, labels in test_loader:

                outputs = model(images)
                loss = criterion(outputs, labels)

                test_loss_total += loss.item() * labels.size(0)

                predictions = torch.argmax(outputs, dim=1)
                test_correct += (predictions == labels).sum().item()
                test_total += labels.size(0)

        test_loss = test_loss_total / test_total
        test_accuracy = (test_correct / test_total) * 100

        history["epoch"].append(epoch)
        history["loss"].append(train_loss)
        history["accuracy"].append(train_accuracy)
        history["test_loss"].append(test_loss)
        history["test_accuracy"].append(test_accuracy)

        print(f"\nEpoch {epoch}/{epochs}")
        print(f"Training Loss: {train_loss:.4f}")
        print(f"Training Accuracy: {train_accuracy:.2f}%")
        print(f"Test Loss: {test_loss:.4f}")
        print(f"Test Accuracy: {test_accuracy:.2f}%")

    print("\nCentralized training completed!")

    return model, history