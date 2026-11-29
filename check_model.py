
import torch
from torch.utils.data import DataLoader

from fl.data import load_mnist
from fl.model import initialize_model

# Load MNIST dataset
train_dataset, test_dataset = load_mnist()

# Create a batch of 32 images
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

images, labels = next(iter(train_loader))

# Initialize CNN
model = initialize_model()

# Forward pass
outputs = model(images)

# Calculate loss
criterion = torch.nn.CrossEntropyLoss()
loss = criterion(outputs, labels)

# Display results
print("Input shape:", images.shape)
print("Labels shape:", labels.shape)
print("Output shape:", outputs.shape)
print("Loss:", loss.item())
print("CNN forward pass successful!")
