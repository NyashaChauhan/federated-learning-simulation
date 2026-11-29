
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def train_local_model(
    model,
    client_dataset,
    epochs=1,
    batch_size=32,
    learning_rate=0.01
):
    """
    Train a model locally using a client's dataset.
    """

    device = torch.device("cpu")
    model.to(device)
    model.train()

    loader = DataLoader(
        client_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=learning_rate
    )

    total_loss = 0.0
    correct = 0
    total = 0

    for epoch in range(epochs):
        epoch_loss = 0.0

        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        total_loss += epoch_loss

    average_loss = total_loss / (len(client_dataset) * epochs)
    accuracy = 100 * correct / total

    return {
        "model_state_dict": model.state_dict(),
        "loss": average_loss,
        "accuracy": accuracy
    }
