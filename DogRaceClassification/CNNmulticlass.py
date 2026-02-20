import torch
import torch.nn as nn
import torchvision
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np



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

train_loader = DataLoader(image_train, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(image_test, batch_size=batch_size, shuffle=True)

class DOGconvNET(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3,16,3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16,32,3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32,64,3 ,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )

        self.gap = nn.AdaptiveAvgPool2d((1,1))
        self.classifier = nn.Sequential(
            nn.Linear(128,64), nn.ReLU(),
            nn.Linear(64,num_classes)
        )


        #self.conv1 = nn.Conv2d(3, 16, 3) #256 -2 = 254
        #self.pool = nn.MaxPool2d(2,2) #254/2 127
        #self.conv2 = nn.Conv2d(16,64,3) #127-2= 125
        #self.conv3 = nn.Conv2d(64,128,3)#125/2 = 62
        #self.conv4 = nn.Conv2d(128,256,3)# 62-2 =60
        #self.fc1 = nn.Linear(128 * 60 * 60,256)
        #self.fc2 = nn.Linear(256,128)
        #self.fc3 = nn.Linear(128,3)
        #self.relu = nn.ReLU()

    def forward(self,x):
        x = self.features(x)
        x = self.gap(x)
        x = torch.flatten(x,1)
        return self.classifier(x)
       #x = self.relu(self.conv1(x))
        #x = self.pool(x)
        #x = self.relu(self.conv2(x))
        #x = self.pool(x)
        #x = self.relu(self.conv3(x))
        #x = self.pool(x)
        #x = self.relu(self.conv4(x))
        #x = self.pool(x)
        #x = torch.flatten(x)
        #x = self.relu(self.fc1(x))
        #x = self.relu(self.fc2(x))
        #x = self.fc3(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


model = DOGconvNET()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fun = nn.CrossEntropyLoss()

def train_one_epoch(model, loader):
    model.train()
    correct, total, running_loss = 0,0,0

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        logits = model(x)
        loss = loss_fun(logits, y)
        loss.backward()
        optimizer.step()

        #loss.item() compute avg loss for each batch, but since we want the avg for the entire datset we "undo" the avg per batch
        #CrossEntropyLoss calculate the avg loss per batch internally by dividing by the batch size, so to undo we just muliply by it
        running_loss += loss.item() * x.size(0)
        preds = logits.argmax(dim=1)
        correct +=(preds == y).sum().item()
        total += y.size(0)
    return running_loss/ total, correct / total


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct, total, running_loss = 0,0,0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = loss_fun(logits, y)

        running_loss += loss.item() * x.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    return running_loss / total, correct / total

for epoch in range(30):
    train_loss, train_acc = train_one_epoch(model, train_loader)
    test_loss, test_acc = evaluate(model, test_loader)
    print(f"Epoch {epoch+1}: train acc={train_acc:.4f} | test acc={test_acc:.4f}")

print(f"Test accuracy: {test_acc:.3f}")