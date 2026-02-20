
import torch
import torch.nn as nn
import torchvision
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

"""
transform = transforms.Compose([
        transforms.Resize((32,32)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5))
])
"""

#Train transform
train_transform = transforms.Compose([
    transforms.Resize(256),                # keep aspect ratio
    transforms.RandomResizedCrop(224),      # random crop (data augmentation)
    transforms.RandomHorizontalFlip(p=0.5), # dogs are left-right symmetric
    transforms.ToTensor(),                  # -> [0,1], (C,H,W)
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],         # good generic RGB stats
        std=[0.229, 0.224, 0.225],
    ),
])

#Test transform
test_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),             # deterministic
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

batch_size = 4

image_train = datasets.ImageFolder(root="C:/Users/LUCAS/Desktop/Coisas/CNN/MultiClassClassification/data/train",
                                   transform=train_transform)
image_test = datasets.ImageFolder(root="C:/Users/LUCAS/Desktop/Coisas/CNN/MultiClassClassification/data/test",
                                                                          transform=test_transform)
#Get data size
print(f"train size: {len(image_train)}")

print(f"test size: {len(image_test)}")
#Get class names
print(image_train.classes)
print(image_test.classes)

print(image_train.class_to_idx)

#img, label = image_train[0]
#print(label)
#print(image_train.classes[label])

import matplotlib.pyplot as plt

img, label = image_train[1]
plt.imshow(img.permute(1, 2, 0))  # C,H,W → H,W,C
plt.title(image_train.classes[label])
plt.show()

train_loader = DataLoader(image_train, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(image_test, batch_size=batch_size, shuffle=True)

for images, labels in train_loader:
    print(images.shape)
    print(labels)
    break
#data_iter = iter(train_loader)
#x, y = next(data_iter)
#print(x)