
import matplotlib.pyplot as plt
import torchvision
import torchvision.transforms as transforms

# Load CIFAR-10 dataset
transform = transforms.ToTensor()

dataset = torchvision.datasets.CIFAR10(
    root="./dataset",
    train=True,
    download=False,
    transform=transform
)

# Display 10 images
classes = dataset.classes

fig, axes = plt.subplots(2, 5, figsize=(12, 5))

for i, ax in enumerate(axes.flat):
    image, label = dataset[i]

    # Convert tensor to image format
    ax.imshow(image.permute(1, 2, 0))
    ax.set_title(classes[label])
    ax.axis("off")

plt.tight_layout()
plt.show()

