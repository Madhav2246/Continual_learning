import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from pathlib import Path
from sklearn.manifold import TSNE
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

# Springer publication fonts
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.serif'] = ['DejaVu Serif', 'Times New Roman', 'Computer Modern Roman']

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
FIGURES_ROOT = PROJECT_ROOT / "figures"
CHECKPOINT_ROOT = PROJECT_ROOT / "checkpoints"

TASK1_CLASSES = tuple(range(10))

class CIFARBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import resnet18
        base = resnet18(weights=None)
        base.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        base.maxpool = nn.Identity()
        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        self.avgpool = base.avgpool
        self.out_dim = base.fc.in_features

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)

class ContinualCIFARModel(nn.Module):
    def __init__(self, num_classes=100):
        super().__init__()
        self.backbone = CIFARBackbone()
        self.classifier = nn.Linear(self.backbone.out_dim, num_classes)

    def forward(self, x):
        features = self.backbone(x)
        return self.classifier(features), features

def load_model(method: str, seed: int, task: int, device):
    path = CHECKPOINT_ROOT / method / f"seed{seed}" / f"task{task}_model.pth"
    if not path.exists():
        return None
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = ContinualCIFARModel(100)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    cleaned = {k.replace("module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(cleaned, strict=False)
    model = model.to(device)
    model.eval()
    return model

def extract_features(model, dataloader, device):
    feats, labels = [], []
    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
            _, f = model(x)
            feats.append(f.cpu().numpy())
            labels.append(y.numpy())
    return np.concatenate(feats, axis=0), np.concatenate(labels, axis=0)

def main():
    FIGURES_ROOT.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using {device}")

    transform = transforms.ToTensor()
    dataset = datasets.CIFAR100(root=str(DATA_ROOT), train=False, download=False, transform=transform)
    task1_indices = [i for i, target in enumerate(dataset.targets) if target in TASK1_CLASSES]
    subset = Subset(dataset, task1_indices)
    loader = DataLoader(subset, batch_size=128, shuffle=False)

    methods = ["derpp", "ours"]
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 7.5), dpi=300)
    colors = plt.cm.tab10(np.linspace(0, 1, 10))

    for row_idx, method in enumerate(methods):
        for col_idx, task in enumerate([1, 10]):
            ax = axes[row_idx, col_idx]
            model = load_model(method, seed=1, task=task, device=device)
            if model is None:
                print(f"Skipping {method} Task {task} (checkpoint not found)")
                continue

            feats, labels = extract_features(model, loader, device)
            tsne = TSNE(n_components=2, random_state=42, perplexity=30)
            emb = tsne.fit_transform(feats)

            for cls_idx in range(10):
                mask = (labels == cls_idx)
                ax.scatter(emb[mask, 0], emb[mask, 1], color=colors[cls_idx], label=f"Class {cls_idx}", s=10, alpha=0.75, edgecolors='none')

            method_name = "DER++ (Baseline)" if method == "derpp" else "FAKD Framework (Ours)"
            ax.set_title(f"({chr(97 + row_idx*2 + col_idx)}) {method_name} — Task {task}", fontsize=10, fontweight='bold')
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(True, linestyle=":", alpha=0.3)

    plt.suptitle("t-SNE Feature Visualizations of Task 1 Classes (Before vs After Task 10)", fontsize=11, fontweight='bold', y=0.98)
    handles, labels_list = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels_list, loc='lower center', ncol=5, bbox_to_anchor=(0.5, 0.01), frameon=True, fontsize=8.5)
    plt.tight_layout(rect=[0, 0.06, 1, 0.95])
    
    out_path = FIGURES_ROOT / "tsne_feature_preservation.png"
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[t-SNE] Saved Springer-style plot: {out_path}")

if __name__ == "__main__":
    main()
