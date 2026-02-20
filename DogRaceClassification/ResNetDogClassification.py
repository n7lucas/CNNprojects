from torchvision import transforms

train_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

test_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

from torchvision import datasets
from torch.utils.data import DataLoader


image_train = datasets.ImageFolder(root="C:/Users/LUCAS/Desktop/Coisas/CNN/MultiClassClassification/data/train",
                                   transform=train_transform)
image_test = datasets.ImageFolder(root="C:/Users/LUCAS/Desktop/Coisas/CNN/MultiClassClassification/data/test",
                                                                          transform=test_transform)

train_loader = DataLoader(image_train, batch_size=32, shuffle=True,  num_workers=0, pin_memory=True)
test_loader  = DataLoader(image_test,  batch_size=64, shuffle=False, num_workers=0, pin_memory=True)

print(image_train.class_to_idx)  # sanity check mapping

x, y = next(iter(train_loader))
print(x.shape, y.shape)  # should be (B, 3, 224, 224), (B,)


import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

num_classes = 3
model = resnet18(weights=ResNet18_Weights.DEFAULT)

# Replace final layer (ResNet18 has fc.in_features == 512)
model.fc = nn.Linear(model.fc.in_features, num_classes)
model = model.to(device)

for param in model.parameters():
    param.requires_grad = False
for param in model.fc.parameters():
    param.requires_grad = True

optimizer = torch.optim.Adam(model.fc.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    total, correct, running_loss = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)

        running_loss += loss.item() * x.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    return running_loss / total, correct / total

def train_one_epoch(model, loader):
    model.train()
    total, correct, running_loss = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * x.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    return running_loss / total, correct / total

for epoch in range(5):
    train_loss, train_acc = train_one_epoch(model, train_loader)
    test_loss, test_acc = evaluate(model, test_loader)
    print(f"Epoch {epoch+1}: train_acc={train_acc:.3f} test_acc={test_acc:.3f}")


for param in model.layer4.parameters():
    param.requires_grad = True

optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-4
)
