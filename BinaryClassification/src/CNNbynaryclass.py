import torch
import torchvision
import torchvision.transforms  as transforms
import torch.nn as nn
import torch.nn.functional as F
import os
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader, Dataset
os.getcwd()


transform = transforms.Compose([
    transforms.Resize(32),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5))
])

batch_size= 4

image_train = torchvision.datasets.ImageFolder(root='C:/Users/LUCAS/Desktop/Coisas/CNN/BinaryClassification/data/train',
                                               transform=transform)
image_test = torchvision.datasets.ImageFolder(root='C:/Users/LUCAS/Desktop/Coisas/CNN/BinaryClassification/data/test',
                                                transform=transform)

trainLoader = DataLoader(image_train, batch_size=batch_size, shuffle=True)
testLoader = DataLoader(image_test, batch_size=batch_size, shuffle=True)
classes = ['Positive', 'Negative']
def imshow(img):
    img = img / 2+0.5 # unormalize
    npimg = img.numpy()
    plt.imshow(np.transpose(npimg, (1,2,0)))
    plt.show()

dataiter = iter(trainLoader)
images, labels = next(dataiter)
imshow(torchvision.utils.make_grid(images, nrow=2))

#The image start with 30x30 dim
class ImageClassificationNet(nn.Module):
    def __init__(self) -> None:
        super().__init__() #gray, featuremap size, kernelsize
        self.conv1 = nn.Conv2d(1,6,3) #out batch_size, 6, 30 ,30
        self.pool = nn.MaxPool2d(2,2) # out batch_size, 6, 15 ,15
        self.conv2 = nn.Conv2d(6,16,3) # out: batch_size, 6, 13,13
        self.fc1 = nn.Linear(16*6*6, 128) #after next pool: BS, 16, 6, 6
        self.fc2 = nn.Linear(128,64)
        self.fc3 = nn.Linear(64,1)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.conv1(x) #out bs, 6, 30,30
        x = self.relu(x) 
        x = self.pool(x) # BS, 6,15,15
        x = self.conv2(x) # BS 16,13,13
        x = self.relu(x)
        x = self.pool(x) #BS, 16, 6, 6
        x = torch.flatten(x,1) #BS 16*6*6
        x = self.fc1(x) #BS, 128
        x = self.relu(x)
        x = self.fc2(x) #out BS, 64
        x = self.relu(x)
        x = self.fc3(x)
        x = self.sigmoid(x)
        return x
    
model = ImageClassificationNet()

epochs = 10
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fun = nn.BCELoss()
for epoch in range(epochs):
    for i, data in enumerate(trainLoader,0):
        inputs, labels = data
        #zero gradients
        optimizer.zero_grad()

        #forward pass
        logits = model(inputs)
        
        loss = loss_fun(logits, labels.reshape(-1,1).float())

        loss.backward()
        

        optimizer.step()

        if i % 100 == 0:
            print(f"Epoch {epoch}/{epochs}, Step {i+1}/{len(trainLoader)},"f"Loss: {loss.item():.4f}")

y_test =[]
y_test_pred=[]
for i, data in enumerate(testLoader,0):
    inputs, y_test_temp =data
    with torch.no_grad():
        y_test_hat_temp = model(inputs).round()

    y_test.extend(y_test_temp.numpy())
    y_test_pred.extend(y_test_hat_temp.numpy())


acc = accuracy_score(y_test, y_test_pred)
print(f"Accuracy: {acc*100:.2f} %")