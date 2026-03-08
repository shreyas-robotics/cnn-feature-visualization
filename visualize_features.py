import torch
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt

from model import SimpleCNN

# load model
model = SimpleCNN()
model.eval()

# load image
image = Image.open(r"C:\Users\wrest\OneDrive\Documents\cnn-feature-visualization\sample_image.png").convert("RGB")

transform = transforms.Compose([
    transforms.Resize((64,64)),
    transforms.ToTensor()
])

image = transform(image)
image = image.unsqueeze(0)

# get feature maps
with torch.no_grad():
    x = model.conv1(image)
    feature_maps = x.squeeze()

# plot feature maps
num_maps = feature_maps.shape[0]

plt.figure(figsize=(10,10))

for i in range(num_maps):
    plt.subplot(4,4,i+1)
    plt.imshow(feature_maps[i], cmap="gray")
    plt.axis("off")

plt.show()