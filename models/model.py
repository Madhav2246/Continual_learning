import torch
import torch.nn as nn
from torchvision import models
from models.backbone import MNISTBackbone, CIFARBackbone

class Backbone(nn.Module):
    def __init__(self, dataset):
        super().__init__()

        if dataset == "mnist":
            self.net = nn.Sequential(
                nn.Flatten(),
                nn.Linear(28*28, 256),
                nn.ReLU(),
                nn.Linear(256, 128),
                nn.ReLU()
            )
            self.out_dim = 128

        elif dataset == "cifar":
            base = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            self.net = nn.Sequential(*list(base.children())[:-1])
            self.out_dim = base.fc.in_features

        elif dataset == "tiny":
            base = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)  # 🔥 stronger
            self.net = nn.Sequential(*list(base.children())[:-1])
            self.out_dim = base.fc.in_features

        else:
            raise ValueError("Unknown dataset")

    def forward(self, x):
        x = self.net(x)
        return x.view(x.size(0), -1)

class ContinualModel(nn.Module):
    def __init__(self, dataset, n_classes):
        super().__init__()

        if dataset == "mnist":
            self.backbone = MNISTBackbone()
        else:
            self.backbone = CIFARBackbone()
            self.layer4 = self.backbone.layer4
            self.avgpool = self.backbone.avgpool

        self.classifier = nn.Linear(self.backbone.out_dim, n_classes)

    def forward(self, x, return_features=False):

        features = self.backbone(x)
        out = self.classifier(features)

        if return_features:
            return out, features

        return out
