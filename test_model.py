
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

from model import CNN

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load test dataset
test_data = torchvision.datasets.CIFAR10(
    root="./dataset",
    train=False,
    download=False,
    transform=transforms.ToTensor()
)

test_loader = DataLoader(
    test_data,
    batch_size=64,
    shuffle=False
)

# Load trained model
model = CNN().to(device)
model.load_state_dict(torch.load("cnn_model.pth", map_location=device))
model.eval()

# Test accuracy
correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

accuracy = 100 * correct / total

print(f"Test Accuracy: {accuracy:.2f}%")
print(f"Correct predictions: {correct}/{total}")
