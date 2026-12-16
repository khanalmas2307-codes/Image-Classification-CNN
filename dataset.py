
import torchvision
import torchvision.transforms as transforms

# Convert images into tensors
transform = transforms.ToTensor()

# Download training dataset
train_data = torchvision.datasets.CIFAR10(
    root='./dataset',
    train=True,
    download=True,
    transform=transform
)

# Download testing dataset
test_data = torchvision.datasets.CIFAR10(
    root='./dataset',
    train=False,
    download=True,
    transform=transform
)

print("Dataset downloaded successfully!")

print("Training images:", len(train_data))
print("Testing images:", len(test_data))
print("Image size:", train_data[0][0].shape)

print("Classes:", train_data.classes)
