# CNN Feature Visualization

This project visualizes feature maps from convolutional layers of a Convolutional Neural Network (CNN).

The goal is to understand how CNNs detect patterns such as edges, textures, and shapes inside an image.

## How it works

1. Load an input image.
2. Pass the image through a CNN convolution layer.
3. Extract the feature maps produced by the filters.
4. Visualize the feature maps using Matplotlib.

Each feature map represents how a particular filter responds to the image.

## Technologies Used

* Python
* PyTorch
* Torchvision
* Matplotlib
* NumPy

## Project Structure

cnn-feature-visualization
│
├── model.py
├── visualize_features.py
├── sample_image.png
├── requirements.txt
└── README.md
