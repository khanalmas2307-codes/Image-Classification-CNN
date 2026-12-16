# 🧠 NeuroVision AI
### Image Classification using Convolutional Neural Networks (CNN)

NeuroVision AI is a deep learning project that classifies images into 10 different categories using a Convolutional Neural Network (CNN) built with **PyTorch**.

It also features a modern, interactive web dashboard developed using **Streamlit**, where users can upload images and view predictions, confidence scores and probability analysis.

---

## ✨ Features

- 📤 Upload images in JPG, JPEG and PNG formats.
- 🧠 CNN-based image classification.
- 🎯 Predicted class and confidence score.
- 📊 Probability chart for all 10 categories.
- 🏆 Top 3 predicted classes.
- 🌙 Modern dark-themed AI dashboard.

## 🖥️ Dashboard Preview

The application provides an interactive dashboard where users can upload an image, analyze it and view the model's predictions.

## 🧰 Technologies Used

<table>
  <tr><th>Technology</th><th>Purpose</th></tr>
  <tr><td>Python</td><td>Programming language</td></tr>
  <tr><td>PyTorch</td><td>Deep learning framework</td></tr>
  <tr><td>Torchvision</td><td>Dataset and image processing</td></tr>
  <tr><td>Streamlit</td><td>Interactive web dashboard</td></tr>
  <tr><td>Pandas</td><td>Probability data handling</td></tr>
  <tr><td>Matplotlib</td><td>Data visualization</td></tr>
  <tr><td>Pillow</td><td>Image processing</td></tr>
</table>
## 📚 Dataset – CIFAR-10

The project uses the CIFAR-10 dataset.

- **Training images:** 50,000
- **Testing images:** 10,000
- **Image dimensions:** 32 × 32 pixels
- **Number of classes:** 10

### Categories

Airplane, Automobile, Bird, Cat, Deer, Dog, Frog, Horse, Ship and Truck.

## 🏗️ CNN Architecture

The CNN model consists of:

1. Three convolutional layers.
2. ReLU activation functions.
3. Max pooling layers.
4. Fully connected layers.
5. Ten output classes.

## 📈 Model Performance

<table>
  <tr><th>Metric</th><th>Result</th></tr>
  <tr><td>Training Epochs</td><td>5</td></tr>
  <tr><td>Test Accuracy</td><td><b>73.67%</b></td></tr>
  <tr><td>Optimizer</td><td>Adam</td></tr>
  <tr><td>Learning Rate</td><td>0.001</td></tr>
  <tr><td>Loss Function</td><td>CrossEntropyLoss</td></tr>
</table>

*Test accuracy was measured on the CIFAR-10 test dataset.*

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/khanalmas2307-codes/Image-Classification-CNN.git
```

### 2. Navigate to the project folder

```bash
cd Image-Classification-CNN
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment (Windows)

```bash
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
python -m streamlit run app.py
```

The dashboard will open in your browser.

## 📁 Project Structure

```text
Image-Classification-CNN/
│
├── app.py              # Streamlit dashboard
├── model.py            # CNN architecture
├── dataset.py          # CIFAR-10 dataset loading
├── visualize.py        # Dataset visualization
├── train.py            # Model training
├── test_model.py       # Model evaluation
├── cnn_model.pth       # Trained model weights
├── requirements.txt    # Project dependencies
├── README.md           # Project documentation
└── .gitignore          # Git ignored files
```

## 🎓 Learning Outcomes

Through this project, I explored:

- Fundamentals of Convolutional Neural Networks.
- Image classification using deep learning.
- Model training and evaluation with PyTorch.
- Image preprocessing using Torchvision.
- Building interactive applications using Streamlit.
- Integrating a trained deep learning model into a web interface.

## 🔮 Future Improvements

- Improve model accuracy through hyperparameter tuning.
- Experiment with data augmentation.
- Deploy the dashboard online.
- Explore more advanced CNN architectures.

## 👨‍💻 Author

Developed as a second-year Computer Science Engineering project.

**If you find this project interesting, don't forget to give it a ⭐!**
