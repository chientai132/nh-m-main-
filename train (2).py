import os
import time
import random
import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, Subset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "dataset")
OUT_DIR = os.path.join(BASE_DIR, "checkpoints")
os.makedirs(OUT_DIR, exist_ok=True)

IMG_SIZE = 224
BATCH_SIZE = 32       # Nếu báo Out of Memory trên RTX 4050, đổi thành 16
EPOCHS = 50
PATIENCE = 10
LR = 2e-4
NUM_WORKERS = 4       # Nếu Windows báo lỗi multiprocessing, đổi thành 0
SEED = 42


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    assert torch.cuda.is_available(), "Không thấy GPU CUDA. Hãy kiểm tra bản PyTorch CUDA."
    set_seed(SEED)

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.15),
    ])

    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    try:
        train_full = datasets.ImageFolder(DATA_DIR, transform=train_tf)
        val_full = datasets.ImageFolder(DATA_DIR, transform=val_tf)
    except FileNotFoundError:
        print(f"Lỗi: Không tìm thấy thư mục dataset tại '{DATA_DIR}'.")
        return

    total_images = len(train_full)
    classes = train_full.classes
    if total_images < 10 or len(classes) == 0:
        print("Lỗi: Dataset đang trống hoặc thiếu thư mục con các loại rác.")
        return

    print(f"Tìm thấy {total_images} ảnh thuộc {len(classes)} lớp: {classes}")

    indices = list(range(total_images))
    random.shuffle(indices)
    split = int(0.8 * total_images)
    train_indices = indices[:split]
    val_indices = indices[split:]

    train_ds = Subset(train_full, train_indices)
    val_ds = Subset(val_full, val_indices)

    persistent = NUM_WORKERS > 0
    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=persistent,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=persistent,
    )

    model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, len(classes))
    model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    last_ckpt = os.path.join(OUT_DIR, "last_checkpoint.pt")
    best_ckpt = os.path.join(OUT_DIR, "best_waste_model.pt")

    start_epoch = 1
    best_acc = 0.0
    no_improve = 0

    if os.path.exists(last_ckpt):
        ckpt = torch.load(last_ckpt, map_location=device)
        if ckpt.get("classes") == classes:
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            best_acc = ckpt.get("best_acc", 0.0)
            start_epoch = ckpt["epoch"] + 1
            print(f"Tiếp tục từ epoch {start_epoch} (best_acc={best_acc:.4f})")
        else:
            print("Danh sách lớp đã đổi so với checkpoint cũ -> huấn luyện lại từ đầu.")

    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    for epoch in range(start_epoch, EPOCHS + 1):
        t0 = time.time()
        model.train()
        train_loss = 0.0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = model(x)
                loss = criterion(logits, y)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * y.size(0)

        train_loss /= max(1, len(train_ds))

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    preds = model(x).argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)

        val_acc = correct / max(1, total)
        scheduler.step()
        dt = time.time() - t0
        print(f"[{epoch:02d}/{EPOCHS}] loss={train_loss:.4f} val_acc={val_acc:.4f} ({dt:.1f}s)")

        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_acc": max(best_acc, val_acc),
            "classes": classes,
            "img_size": IMG_SIZE,
            "arch": "convnext_tiny",
        }, last_ckpt)

        if val_acc > best_acc:
            best_acc = val_acc
            no_improve = 0
            torch.save({
                "arch": "convnext_tiny",
                "model": model.state_dict(),
                "classes": classes,
                "img_size": IMG_SIZE,
                "val_acc": best_acc,
            }, best_ckpt)
            print(f"  -> Lưu best model mới (val_acc={best_acc:.4f})")
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print("Dừng sớm do val_acc không cải thiện.")
                break


if __name__ == "__main__":
    main()