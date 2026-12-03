
import torch
from torch.utils.data import DataLoader

from fl.model import initialize_model
from fl.client import train_local_model
from fl.server import fedavg_aggregate
from fl.data import iid_partition, non_iid_partition


def evaluate_model(model, test_dataset, batch_size=32):
    """Evaluate the global model on unseen test data."""

    model.eval()

    loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    criterion = torch.nn.CrossEntropyLoss()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)

            predictions = torch.argmax(outputs, dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    average_loss = total_loss / total
    accuracy = (correct / total) * 100

    return average_loss, accuracy


def run_federated_training(
    train_dataset,
    test_dataset,
    num_clients=5,
    rounds=5,
    local_epochs=1,
    batch_size=32,
    learning_rate=0.01,
    partition_type="iid",
    progress_callback=None
):
    """Run multi-round Federated Learning using FedAvg."""

    global_model = initialize_model()

    if partition_type == "iid":
        clients = iid_partition(train_dataset, num_clients)

    elif partition_type == "non_iid":
        clients = non_iid_partition(train_dataset, num_clients)

    else:
        raise ValueError("partition_type must be 'iid' or 'non_iid'")

    print(f"Data distribution: {partition_type.upper()}")
    
    client_sizes = [len(clients[i]) for i in range(num_clients)]

    history = {
        "round": [],
        "loss": [],
        "accuracy": [],
        "test_loss": [],
        "test_accuracy": []
    }

    print(f"Starting Federated Training: {num_clients} clients, {rounds} rounds")

    for round_num in range(1, rounds + 1):

        client_weights = []
        round_loss = 0.0
        round_accuracy = 0.0

        print(f"\nRound {round_num}/{rounds}")

        if progress_callback is not None:
            progress_callback({
                "event": "round_started",
                "round": round_num
            })

        for client_id in range(num_clients):

            client_model = initialize_model()
            client_model.load_state_dict(global_model.state_dict())

            if progress_callback is not None:
                progress_callback({
                    "event": "client_started",
                    "round": round_num,
                    "client": client_id
                })

            result = train_local_model(
                client_model,
                clients[client_id],
                epochs=local_epochs,
                batch_size=batch_size,
                learning_rate=learning_rate
            )

            weights = {
                key: value.detach().clone()
                for key, value in result["model_state_dict"].items()
            }

            client_weights.append(weights)
            if progress_callback is not None:
                progress_callback({
                    "event": "client_completed",
                    "round": round_num,
                    "client": client_id,
                    "loss": result["loss"],
                    "accuracy": result["accuracy"]
                })

            round_loss += result["loss"] * client_sizes[client_id]
            round_accuracy += result["accuracy"] * client_sizes[client_id]

            print(
                f"Client {client_id}: "
                f"Loss={result['loss']:.4f}, "
                f"Accuracy={result['accuracy']:.2f}%"
            )

        # Aggregate client weights using FedAvg
        global_weights = fedavg_aggregate(
            client_weights,
            client_sizes
        )

        global_model.load_state_dict(global_weights)

        # Calculate weighted training metrics
        average_loss = round_loss / sum(client_sizes)
        average_accuracy = round_accuracy / sum(client_sizes)

        # Evaluate aggregated global model on unseen test data
        test_loss, test_accuracy = evaluate_model(
            global_model,
            test_dataset,
            batch_size
        )

        history["round"].append(round_num)
        history["loss"].append(average_loss)
        history["accuracy"].append(average_accuracy)
        history["test_loss"].append(test_loss)
        history["test_accuracy"].append(test_accuracy)

        if progress_callback is not None:
            progress_callback({
                "round": round_num,
                "loss": average_loss,
                "accuracy": average_accuracy,
                "test_loss": test_loss,
                "test_accuracy": test_accuracy,
                "event": "round_completed"
            })

        print(f"Global Training Loss: {average_loss:.4f}")
        print(f"Global Training Accuracy: {average_accuracy:.2f}%")
        print(f"Global Test Loss: {test_loss:.4f}")
        print(f"Global Test Accuracy: {test_accuracy:.2f}%")
        print("Global model updated successfully!")

    print("\nFederated training completed!")

    return global_model, history
