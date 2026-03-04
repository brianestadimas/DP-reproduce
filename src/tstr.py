import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18
from torch.utils.data import TensorDataset, DataLoader

def build_resnet18(num_classes: int, in_channels: int = 1):
    model = resnet18(weights=None)
    model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

class MLP(nn.Module):
    def __init__(self, img_dim=784, num_classes=10):
        super(MLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(img_dim, 100),
            nn.ReLU(),
            nn.Linear(100, num_classes),
        )

    def forward(self, x):
        x = x.reshape(x.shape[0], -1)
        return self.net(x)  # Raw logits for nn.CrossEntropyLoss

    def pred(self, x):
        x = x.reshape(x.shape[0], -1)
        return F.softmax(self.net(x), dim=1)

def train_classifier(model_clf, train_loader, device, epochs=5):
    """Trains ONCE on real MNIST data."""
    model_clf = model_clf.to(device)
    optimizer = torch.optim.Adam(model_clf.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    
    model_clf.train()
    for epoch in range(epochs):
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model_clf(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            
    return model_clf

def evaluate_classifier(model_clf, syn_loader, device):
    """Evaluates repeatedly on synthetic data."""
    model_clf.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in syn_loader:
            x, y = x.to(device), y.to(device)
            out = model_clf(x)
            _, preds = torch.max(out, 1)
            correct += (preds == y).sum().item()
            total += y.size(0)
            
    return correct / total if total > 0 else 0.0