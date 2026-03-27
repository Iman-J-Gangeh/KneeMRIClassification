import os
import random
from typing import Tuple, List, Optional

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights
from sklearn.metrics import roc_auc_score, f1_score


# CONFIG
DATA_DIR = "."
TASK = "abnormal"          # 'acl', 'meniscus', 'abnormal'
PLANE = "sagittal"         # 'axial', 'coronal', 'sagittal'

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BACKBONE_LR = 1e-5
CLASSIFIER_LR = 5e-5
EPOCHS = 20
WEIGHT_DECAY = 1e-4
PATIENCE = 5
SEED = 42

USE_WEIGHTED_SAMPLER = True


#reproducability
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


class MRNetDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        task: str,
        plane: str,
        train: bool = True,
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        self.root_dir = root_dir
        self.task = task
        self.plane = plane
        self.transform = transform
        self.train = train

        if self.train:
            self.folder_path = os.path.join(self.root_dir, "train", plane)
            csv_path = os.path.join(self.root_dir, f"train-{task}.csv")
        else:
            self.folder_path = os.path.join(self.root_dir, "valid", plane)
            csv_path = os.path.join(self.root_dir, f"valid-{task}.csv")

        self.records = pd.read_csv(csv_path, header=None, names=["id", "label"])
        self.records["id"] = self.records["id"].apply(lambda x: str(x).zfill(4))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        case_id = self.records.iloc[idx]["id"]
        label = float(self.records.iloc[idx]["label"])

        file_path = os.path.join(self.folder_path, f"{case_id}.npy")
        series = np.load(file_path)  # (slices, 256, 256)

        series = torch.tensor(series, dtype=torch.float32)
        series = torch.stack((series,) * 3, dim=1)  # (slices, 3, H, W)

        if self.transform:
            series = torch.stack([self.transform(slice_) for slice_ in series])

        label = torch.tensor(label, dtype=torch.float32)
        return series, label


class MRNet(nn.Module):
    # slice CNN -> avgpool -> feature vector per slice -> max pool across slices -> classifier

    def __init__(self) -> None:
        super().__init__()

        base = models.resnet18(weights=ResNet18_Weights.DEFAULT)

        self.conv_backbone = nn.Sequential(*list(base.children())[:-2])  # [N, 512, 7, 7]
        self.avgpool = base.avgpool
        self.classifier = nn.Linear(512, 1)

        self._activations = None
        self._gradients = None

    def _save_gradients(self, grad: torch.Tensor) -> None:
        self._gradients = grad

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        
        x = x.squeeze(0) 

        conv_maps = self.conv_backbone(x)         
        self._activations = conv_maps

        if conv_maps.requires_grad:
            conv_maps.register_hook(self._save_gradients)

        pooled = self.avgpool(conv_maps)          
        pooled = pooled.view(pooled.size(0), -1)  

        pooled_features = torch.max(pooled, dim=0, keepdim=True)[0]  
        output = self.classifier(pooled_features)                    
        return output

    def get_activations(self):
        return self._activations

    def get_gradients(self):
        return self._gradients



def build_train_transform():
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.RandomRotation(degrees=7),
        transforms.RandomAffine(degrees=0, translate=(0.03, 0.03), scale=(0.95, 1.05)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])


def build_valid_transform():
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])


def get_pos_weight(dataset: MRNetDataset) -> torch.Tensor:
    labels = dataset.records["label"].astype(float).values
    pos = labels.sum()
    neg = len(labels) - pos

    if pos == 0:
        return torch.tensor([1.0], dtype=torch.float32, device=DEVICE)

    pos_weight = neg / max(pos, 1.0)
    return torch.tensor([pos_weight], dtype=torch.float32, device=DEVICE)


def make_weighted_sampler(dataset: MRNetDataset) -> WeightedRandomSampler:
    labels = dataset.records["label"].astype(int).values
    class_counts = np.bincount(labels, minlength=2)
    class_weights = 1.0 / np.maximum(class_counts, 1)
    sample_weights = class_weights[labels]
    sample_weights = torch.DoubleTensor(sample_weights)

    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )


def calculate_metrics(
    labels: List[float],
    probs: List[float],
    preds: List[int],
    loss: float
) -> Tuple[float, float, float, float]:
    try:
        auc = roc_auc_score(labels, probs)
    except ValueError:
        auc = 0.5

    try:
        f1 = f1_score(labels, preds)
    except ValueError:
        f1 = 0.0

    acc = (np.array(preds) == np.array(labels)).mean()
    return loss, acc, auc, f1



def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: Optional[optim.Optimizer],
    criterion: nn.Module,
    is_train: bool = True
) -> Tuple[float, float, float, float]:
    model.train() if is_train else model.eval()

    total_loss = 0.0
    all_labels = []
    all_probs = []
    all_preds = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for i, (data, label) in enumerate(loader):
            data, label = data.to(DEVICE), label.to(DEVICE)

            if is_train and optimizer is not None:
                optimizer.zero_grad()

            output = model(data)
            loss = criterion(output.view(-1), label.view(-1))

            if is_train and optimizer is not None:
                loss.backward()
                optimizer.step()

            prob = torch.sigmoid(output).item()
            pred = 1 if prob > 0.5 else 0

            all_probs.append(prob)
            all_preds.append(pred)
            all_labels.append(label.item())
            total_loss += loss.item()

            if i % 20 == 0:
                print(f"{'Train' if is_train else 'Valid'} Step {i}/{len(loader)} | Loss: {loss.item():.4f}")

    avg_loss = total_loss / max(len(loader), 1)
    return calculate_metrics(all_labels, all_probs, all_preds, avg_loss)


def train_loop(
    model: nn.Module,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    optimizer: optim.Optimizer,
    scheduler,
    criterion: nn.Module
) -> None:
    best_val_auc = 0.0
    patience_counter = 0

    for epoch in range(EPOCHS):
        train_loss, train_acc, train_auc, train_f1 = run_epoch(
            model, train_loader, optimizer, criterion, is_train=True
        )
        print(
            f"Epoch {epoch+1} | Train Loss: {train_loss:.4f} | "
            f"Acc: {train_acc:.4f} | AUC: {train_auc:.4f} | F1: {train_f1:.4f}"
        )

        val_loss, val_acc, val_auc, val_f1 = run_epoch(
            model, valid_loader, None, criterion, is_train=False
        )
        print(
            f"Epoch {epoch+1} | Valid Loss: {val_loss:.4f} | "
            f"Acc: {val_acc:.4f} | AUC: {val_auc:.4f} | F1: {val_f1:.4f}"
        )

        scheduler.step(val_auc)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            patience_counter = 0
            torch.save(model.state_dict(), f"mrnet_{TASK}_{PLANE}.pth")
            print(f"Saved Best Model (AUC: {best_val_auc:.4f})")
        else:
            patience_counter += 1
            print(f"No improvement. Patience: {patience_counter}/{PATIENCE}")

        current_lrs = [pg["lr"] for pg in optimizer.param_groups]
        print(f"Current LRs: {current_lrs}")

        if patience_counter >= PATIENCE:
            print("Early stopping triggered.")
            break



def unnormalize_slice(img_tensor: torch.Tensor) -> np.ndarray:
    mean = torch.tensor([0.485, 0.456, 0.406], device=img_tensor.device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=img_tensor.device).view(3, 1, 1)

    img = img_tensor * std + mean
    img = img.clamp(0, 1)
    return img.detach().cpu().permute(1, 2, 0).numpy()


def generate_gradcam_volume(model: MRNet, volume: torch.Tensor):
    model.eval()
    model.zero_grad()

    volume = volume.to(DEVICE)
    output = model(volume)

    prob = torch.sigmoid(output).item()
    pred = 1 if prob > 0.5 else 0

    score = output[0, 0]
    score.backward(retain_graph=True)

    activations = model.get_activations()
    gradients = model.get_gradients()

    if activations is None or gradients is None:
        raise RuntimeError("Grad-CAM activations/gradients were not captured.")

    weights = gradients.mean(dim=(2, 3), keepdim=True)
    cams = (weights * activations).sum(dim=1)
    cams = F.relu(cams)

    cams = F.interpolate(
        cams.unsqueeze(1),
        size=(224, 224),
        mode="bilinear",
        align_corners=False
    ).squeeze(1)

    cam_list = []
    for cam in cams:
        cam = cam.detach().cpu()
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()
        cam_list.append(cam.numpy())

    cams_np = np.stack(cam_list, axis=0)
    return cams_np, prob, pred

def build_transform():
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])


def main() -> None:
    set_seed(SEED)

    train_transform = build_train_transform()
    valid_transform = build_valid_transform()

    print(f"Initializing Dataset for Task: {TASK}, Plane: {PLANE}...")
    train_dataset = MRNetDataset(DATA_DIR, TASK, PLANE, train=True, transform=train_transform)
    valid_dataset = MRNetDataset(DATA_DIR, TASK, PLANE, train=False, transform=valid_transform)

    if USE_WEIGHTED_SAMPLER:
        train_sampler = make_weighted_sampler(train_dataset)
        train_loader = DataLoader(train_dataset, batch_size=1, sampler=train_sampler, num_workers=0)
    else:
        train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True, num_workers=0)

    valid_loader = DataLoader(valid_dataset, batch_size=1, shuffle=False, num_workers=0)

    print("Initializing Model...")
    model = MRNet().to(DEVICE)

    pos_weight = get_pos_weight(train_dataset)
    print(f"Using pos_weight = {pos_weight.item():.4f}")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = optim.AdamW([
        {"params": model.conv_backbone.parameters(), "lr": BACKBONE_LR},
        {"params": model.classifier.parameters(), "lr": CLASSIFIER_LR},
    ], weight_decay=WEIGHT_DECAY)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
        min_lr=1e-7
    )

    print("Starting Training...")
    train_loop(model, train_loader, valid_loader, optimizer, scheduler, criterion)
    print("Training Complete.")


def test() -> None:
    valid_transform = build_valid_transform()

    model = MRNet().to(DEVICE)
    model.load_state_dict(torch.load(f"mrnet_{TASK}_{PLANE}.pth", map_location=DEVICE))
    model.eval()

    valid_dataset = MRNetDataset(DATA_DIR, TASK, PLANE, train=False, transform=valid_transform)
    valid_loader = DataLoader(valid_dataset, batch_size=1, shuffle=False, num_workers=0)

    criterion = nn.BCEWithLogitsLoss()
    val_loss, val_acc, val_auc, val_f1 = run_epoch(model, valid_loader, None, criterion, is_train=False)
    print(f"Validation Results: Loss={val_loss:.4f}, Acc={val_acc:.4f}, AUC={val_auc:.4f}, F1={val_f1:.4f}")


if __name__ == "__main__":
    main()