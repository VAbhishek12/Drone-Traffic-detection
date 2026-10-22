import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import copy

# -- CONFIG --------------------------------------------------
# Paths from Data.yaml  all 3 splits used (no labels needed)
DATA_ROOT  = Path("/data/DRASHTI_HAOBB")
SPLITS     = ["train/images", "valid/images", "test/images"]
CKPT_DIR   = Path("/data/DRASHTI_HAOBB/byol_checkpoints")

BACKBONE   = "resnet50"
IMG_SIZE   = 1024
BATCH_SIZE = 8       
EPOCHS     = 100 
LR         = 3e-4
EMB_DIM    = 256
HIDDEN_DIM = 4096
MOMENTUM   = 0.996
SAVE_EVERY = 10
NUM_WORKERS = 4
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

CKPT_DIR.mkdir(parents=True, exist_ok=True)

# -- AUGMENTATION --------------------------------------------
def get_augmentation(size=IMG_SIZE):
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.4, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(degrees=90),
        transforms.ColorJitter(0.4, 0.4, 0.4, 0.1),
        transforms.RandomGrayscale(p=0.1),
        transforms.GaussianBlur(kernel_size=15, sigma=(0.1, 2.0)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

# -- DATASET  combines all splits ---------------------------
class DristiFrameDataset(Dataset):
    def __init__(self, data_root, splits, transform):
        self.files = []
        for split in splits:
            split_dir = Path(data_root) / split
            found = sorted(split_dir.glob("*.jpg")) + sorted(split_dir.glob("*.png"))
            self.files.extend(found)
        if not self.files:
            raise FileNotFoundError(f"No images found under {data_root} in {splits}")
        self.transform = transform
        print(f"Dataset: {len(self.files)} images across {len(splits)} splits")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert("RGB")
        return self.transform(img), self.transform(img)

# -- BACKBONE ------------------------------------------------
def get_backbone(name):
    if name == "resnet50":
        net = models.resnet50(weights="IMAGENET1K_V1")
        feat_dim = 2048
    else:
        net = models.resnet18(weights="IMAGENET1K_V1")
        feat_dim = 512
    return nn.Sequential(*list(net.children())[:-1]), feat_dim

# -- MLP -----------------------------------------------------
class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )
    def forward(self, x): return self.net(x)

# -- BYOL ----------------------------------------------------
class BYOL(nn.Module):
    def __init__(self, backbone_name=BACKBONE, emb_dim=EMB_DIM,
                 hidden_dim=HIDDEN_DIM, momentum=MOMENTUM):
        super().__init__()
        backbone, feat_dim = get_backbone(backbone_name)
        self.momentum = momentum

        self.online_encoder   = backbone
        self.online_projector = MLP(feat_dim, hidden_dim, emb_dim)
        self.predictor        = MLP(emb_dim,  hidden_dim, emb_dim)

        self.target_encoder   = copy.deepcopy(self.online_encoder)
        self.target_projector = copy.deepcopy(self.online_projector)
        for p in self.target_encoder.parameters():   p.requires_grad_(False)
        for p in self.target_projector.parameters(): p.requires_grad_(False)

    @torch.no_grad()
    def update_target(self):
        for o, t in zip(self.online_encoder.parameters(),
                        self.target_encoder.parameters()):
            t.data = self.momentum * t.data + (1 - self.momentum) * o.data
        for o, t in zip(self.online_projector.parameters(),
                        self.target_projector.parameters()):
            t.data = self.momentum * t.data + (1 - self.momentum) * o.data

    def forward(self, x1, x2):
        z1 = self.online_projector(self.online_encoder(x1).flatten(1))
        z2 = self.online_projector(self.online_encoder(x2).flatten(1))
        p1 = self.predictor(z1)
        p2 = self.predictor(z2)
        with torch.no_grad():
            t1 = self.target_projector(self.target_encoder(x1).flatten(1))
            t2 = self.target_projector(self.target_encoder(x2).flatten(1))
        loss = (2 - 2 * (F.normalize(p1) * F.normalize(t2)).sum(dim=-1)).mean() + \
               (2 - 2 * (F.normalize(p2) * F.normalize(t1)).sum(dim=-1)).mean()
        return loss / 2

# -- TRAINING ------------------------------------------------
def train():
    print(f"Device: {DEVICE} | IMG_SIZE: {IMG_SIZE} | Batch: {BATCH_SIZE} | Epochs: {EPOCHS}")
    aug     = get_augmentation()
    dataset = DristiFrameDataset(DATA_ROOT, SPLITS, aug)
    loader  = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == "cuda"),
        drop_last=True,
        persistent_workers=(NUM_WORKERS > 0),
        prefetch_factor=2 if NUM_WORKERS > 0 else None,
    )

    model     = BYOL().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scaler    = torch.amp.GradScaler("cuda")

    start_epoch = 1
    best_loss   = float("inf")
    latest_ckpts = sorted(CKPT_DIR.glob("byol_epoch_*.pt"))
    if latest_ckpts:
        ckpt = torch.load(latest_ckpts[-1], map_location=DEVICE)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        best_loss   = ckpt.get("best_loss", float("inf"))
        start_epoch = ckpt["epoch"] + 1
        print(f"Resumed from epoch {ckpt['epoch']} | best_loss: {best_loss:.4f}")

    for epoch in range(start_epoch, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        pbar = tqdm(loader, desc=f"Epoch {epoch}/{EPOCHS}")
        for x1, x2 in pbar:
            x1, x2 = x1.to(DEVICE), x2.to(DEVICE)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda"):
                loss = model(x1, x2)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            model.update_target()
            total_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = total_loss / len(loader)
        print(f"Epoch {epoch:03d} | Avg Loss: {avg_loss:.4f} | Best: {best_loss:.4f}")

        if epoch % SAVE_EVERY == 0:
            torch.save({
                "epoch": epoch, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "loss": avg_loss, "best_loss": best_loss,
            }, CKPT_DIR / f"byol_epoch_{epoch:03d}.pt")
            print(f"  Checkpoint saved: byol_epoch_{epoch:03d}.pt")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                "epoch": epoch, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "loss": avg_loss, "best_loss": best_loss,
            }, CKPT_DIR / "byol_best.pt")
            print(f"  Best model updated at epoch {epoch} | loss: {best_loss:.4f}")

    torch.save(model.online_encoder.state_dict(),
               CKPT_DIR / "byol_backbone_final.pt")
    print(f"\nDone. Backbone saved ? {CKPT_DIR}/byol_backbone_final.pt")

if __name__ == "__main__":
    train()