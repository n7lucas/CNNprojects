import soundfile as sf
import torch
import torchaudio
import torchaudio.transforms as T
import matplotlib.pyplot as plt
#*---------------------2) Load an audio file → waveform tensor----------------------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device used", device)

path = r"C:/Users/LUCAS/Desktop/Coisas/CNN/HearBeatClassification/data/set_a/artifact__201012172012.wav"

def audio_to_logmel(path:str):
    audio, sr = sf.read(path, dtype="float32")  # audio: (T,) or (T, C)

    audio = torch.from_numpy(audio)
    if audio.ndim == 1:
        waveform = audio.unsqueeze(0)          # (1, T)
    else:
        waveform = audio.transpose(0, 1)       # (C, T)


    #mono
    if waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    #Resample
    target_sr = 2000
    if sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)


    #fixed length (5s)
    num_samples = target_sr * 5
    if waveform.shape[1] < num_samples:
        waveform = torch.nn.functional.pad(
            waveform, (0, num_samples - waveform.shape[1])
        )
    else:
        waveform = waveform[:, :num_samples]

    mel = T.MelSpectrogram(
        sample_rate=target_sr,
        n_fft=512,
        win_length=400,
        hop_length=160,
        n_mels=64,
    )(waveform)
    x = torch.log(mel + 1e-6)
    x = (x - x.mean()) / (x.std() + 1e-6)
    return x

# ---------------- Dataset Creation ---------------------

from torchvision.datasets import DatasetFolder

dataset = DatasetFolder(
    root="C:/Users/LUCAS/Desktop/Coisas/CNN/HearBeatClassification/data/organized_set_a",
    loader=audio_to_logmel,
    extensions=(".wav",),
)

#Now we have:

#dataset[i][0] → [1, n_mels, time]

#dataset[i][1] → integer label

#dataset.class_to_idx → class mapping


from torch.utils.data import DataLoader

train_loader = DataLoader(dataset, batch_size=32, shuffle=True)

xb, yb = next(iter(train_loader))
print(xb.shape)
print(dataset.class_to_idx)

import torch.nn as nn

class HearConvmodel(nn.Module):
    def __init__(self, num_outputs=5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16,32,3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32,64,3), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.gap = nn.AdaptiveAvgPool2d((1,1))

        self.fc = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_outputs)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.gap(x)
        x = torch.flatten(x,1)
        return self.fc(x)
    

model = HearConvmodel()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fun = nn.CrossEntropyLoss()

def train_one_epoch(loader, model):

    model.train()
    correct, total, running_loss = 0,0,0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = loss_fun(logits, y)

        loss.backward()
        optimizer.step()

        running_loss = loss.item() * x.size(0)
        preds = logits.argmax(dim=1)
        correct +=(preds == y).sum().item()
        total += y.size(0)

    return running_loss/total, correct /total
    

for epoch in range(100):
    train_loss, train_acc = train_one_epoch(train_loader, model)

    print(f"Epoch {epoch+1}: train_acc={train_acc:.4f}")