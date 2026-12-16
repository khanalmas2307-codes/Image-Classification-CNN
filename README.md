# Image Classification with CNN using PyTorch (CIFAR-10)

## About the Project
This project implements a Convolutional Neural Network (CNN) using PyTorch to classify images from the CIFAR-10 dataset into 10 different categories.

It is a beginner-friendly deep learning project developed to understand image classification, CNN architecture, model training, and evaluation.

## Dataset
- **Dataset:** CIFAR-10
- **Training Images:** 50,000
- **Testing Images:** 10,000
- **Image Size:** 32 × 32 pixels
- **Classes:** Airplane, Automobile, Bird, Cat, Deer, Dog, Frog, Horse, Ship, Truck.

## Technologies Used
- Python
- PyTorch
- Torchvision
- Matplotlib

## CNN Architecture
The model consists of:
- 3 Convolutional Layers
- ReLU Activation
- Max Pooling Layers
- 2 Fully Connected Layers
- Softmax probabilities for prediction during evaluation

## Model Performance
- **Training Epochs:** 5
- **Optimizer:** Adam
- **Learning Rate:** 0.001
- **Loss Function:** CrossEntropyLoss
- **Test Accuracy:** 73.67%

## Project Structure
```text
Image_CNN/
├── model.py
├── dataset.py
├── visualize.py
├── train.py
├── test_model.py
├── requirements.txt
├── .gitignore
└── README.md
```

## How to Run

1. Clone this repository:
```bash
git clone YOUR_REPOSITORY_URL
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download the CIFAR-10 dataset:
```bash
python dataset.py
```

4. Train the model:
```bash
python train.py
```

5. Test the model:
```bash
python test_model.py
```

## Learning Outcomes
- Understanding CNN architecture.
- Working with image datasets using PyTorch.
- Training a deep learning model.
- Evaluating classification accuracy.

## Author
Developed as a learning project by a second-year Computer Science student.