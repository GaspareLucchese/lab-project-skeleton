import torch
from torch import nn

# Ogni modello PyTorch eredita da nn.Module:
# - __init__ definisce i layer (i "mattoncini" con i pesi da addestrare)
# - forward definisce come i dati attraversano questi layer
class CustomNet(nn.Module):
    def __init__(self):
        super(CustomNet, self).__init__()

        # Blocco 1: 3 canali RGB -> 64 feature maps
        # kernel_size=3, padding=1, stride=1 mantiene invariate altezza e larghezza dell'immagine
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1, stride=1)
        # BatchNorm2d normalizza le attivazioni per ogni canale: stabilizza e velocizza il training
        self.bn1 = nn.BatchNorm2d(64)
        
        # Blocco 2: 64 -> 128 feature maps (estrae pattern visivi più complessi)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1, stride=1)
        self.bn2 = nn.BatchNorm2d(128)
        
        # Blocco 3: 128 -> 256 feature maps
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1, stride=1)
        self.bn3 = nn.BatchNorm2d(256)
        
        # Blocco 4: 256 -> 256 feature maps (ulteriore astrazione delle caratteristiche)
        self.conv4 = nn.Conv2d(256, 256, kernel_size=3, padding=1, stride=1)
        self.bn4 = nn.BatchNorm2d(256)

        # MaxPool2d dimezza altezza e larghezza (H/2, W/2) tenendo il valore massimo in ogni finestra 2x2
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Global Average Pooling: fa la media spaziale di ogni canale riducendo HxW a 1x1.
        # Rende la rete indipendente dalla risoluzione dell'immagine in ingresso (funziona sia a 224x224 che a 64x64)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Flatten trasforma il tensore 4D [B, 256, 1, 1] in un vettore 2D [B, 256] per il layer lineare
        self.flatten = nn.Flatten()

        # Classificatore finale (Fully Connected): mappa le 256 feature estratte nei 200 punteggi (logits) delle classi
        self.fc1 = nn.Linear(256, 200)

    def forward(self, x):
        # Input: B x 3 x 224 x 224 (oppure B x 3 x 64 x 64 senza Resize)

        # Ogni blocco applica: Convoluzione -> BatchNorm -> ReLU (non-linearità) -> MaxPool (dimezza H e W)
        x = self.pool(self.bn1(self.conv1(x)).relu()) # B x 64 x 112 x 112
        x = self.pool(self.bn2(self.conv2(x)).relu()) # B x 128 x 56 x 56
        x = self.pool(self.bn3(self.conv3(x)).relu()) # B x 256 x 28 x 28
        x = self.pool(self.bn4(self.conv4(x)).relu()) # B x 256 x 14 x 14
        
        # Compressione spaziale e classificazione finale
        x = self.avgpool(x)                           # B x 256 x 1 x 1
        x = self.flatten(x)                           # B x 256
        x = self.fc1(x)                               # B x 200 (logits grezzi, senza Softmax perché lo fa CrossEntropyLoss)

        return x