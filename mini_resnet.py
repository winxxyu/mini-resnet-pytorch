import copy
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

class ResBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride=1, use_residual: bool = True):
        super().__init__()
        self.modelmain = nn.Sequential(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),

            nn.Conv2d(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
        )
        
        if (stride != 1 or in_channels != out_channels):
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=1,
                    stride=stride,
                    padding=0,
                    bias=False
                ),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

        self.use_residual = use_residual

    def forward(self, x):
        if self.use_residual:
            return torch.relu(self.modelmain(x)+self.shortcut(x))
        else:
            return torch.relu(self.modelmain(x))

class MiniResNet(nn.Module):
    def __init__(self, in_channels=1, num_classes=10, blocks_per_stage: int = 2, use_residual: bool = True):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=16,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )

        self.layer1 = self._make_stage(16, 16, 1, blocks_per_stage, use_residual)
        self.layer2 = self._make_stage(16, 32, 2, blocks_per_stage, use_residual)
        self.layer3 = self._make_stage(32, 64, 2, blocks_per_stage, use_residual)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, num_classes)

        self.use_residual = use_residual

    def _make_stage(self, in_channels, out_channels, stride, num_blocks, use_residual):
        layers = [
            ResBlock(
                in_channels=in_channels,
                out_channels=out_channels,
                stride=stride,
                use_residual=use_residual
            ),
        ]
        for _ in range(num_blocks - 1):
            layers.append(
                ResBlock(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    use_residual=use_residual
                )
            )   
        return nn.Sequential(*layers)
        
    
    def forward(self, x):
        return self.fc(
            torch.flatten(self.pool(self.layer3(self.layer2(self.layer1(self.stem(x))))), start_dim=1)
        )
    
def run_experiment(blocks_per_stage, use_residual: bool, device: str):
    torch.manual_seed(42)
    print(f"\n=== use_residual={use_residual} ===")
    epochs = 8
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    train_data = datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)
    test_data = datasets.FashionMNIST(root="./data", train=False, download=True, transform=transform)
    train_sub = Subset(train_data, range(0, 8000))
    val_sub = Subset(train_data, range(8000, 10000))
    train_set = DataLoader(train_sub, batch_size=128, shuffle=True)
    val_set = DataLoader(val_sub, batch_size=128, shuffle=False)
    test_set = DataLoader(test_data, batch_size=128, shuffle=False)
    model = MiniResNet(blocks_per_stage=blocks_per_stage, use_residual=use_residual).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
        eta_min = 1e-5
    )

    best_val_loss = float("inf")
    best_state = None
    train_losses = []
    val_accs = []

    for epoch in range(epochs):
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0
        for Xb, yb in train_set:
            optimizer.zero_grad()
            Xb, yb = Xb.to(device), yb.to(device)
            logits = model(Xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * Xb.size(0)
            preds = logits.argmax(dim=1)
            train_correct += (preds == yb).sum().item()
            train_total += Xb.size(0)

        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for Xb, yb in val_set:
                Xb, yb = Xb.to(device), yb.to(device)
                val_logits = model(Xb)
                val_loss = criterion(val_logits, yb)
                val_loss_sum += val_loss.item() * Xb.size(0)
                val_preds = val_logits.argmax(dim=1)
                val_correct += (val_preds == yb).sum().item()
                val_total += Xb.size(0)

        train_loss = train_loss_sum / train_total
        train_acc = train_correct / train_total
        val_loss = val_loss_sum / val_total
        val_acc = val_correct / val_total

        train_losses.append(train_loss)
        val_accs.append(val_acc)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"LR: {current_lr:.6f} |"
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc*100:.2f}% | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc*100:.2f}%"
        )  

    model.load_state_dict(best_state)

    model.eval()
    test_loss_sum = 0.0
    test_correct = 0
    test_total = 0
    with torch.no_grad():
        for Xb, yb in test_set:
            Xb, yb = Xb.to(device), yb.to(device)
            test_logits = model(Xb)
            test_loss = criterion(test_logits, yb)
            test_loss_sum += test_loss.item() * Xb.size(0)
            test_preds = test_logits.argmax(dim=1)
            test_correct += (test_preds == yb).sum().item()
            test_total += Xb.size(0)

    test_loss = test_loss_sum / test_total
    test_acc = test_correct / test_total

    print(
        f"Test Loss: {test_loss:.4f}, Acc: {test_acc*100:.2f}% | "
        )

    num_params = sum(p.numel() for p in model.parameters())
    return (train_losses, val_accs, test_acc, num_params)

if __name__ == "__main__":
    x = torch.randn(8, 16, 32, 32)
    block1 = ResBlock(16, 16, stride=1)
    out1 = block1(x)
    print(f"out1.shape: {out1.shape}")
    assert out1.shape == (8, 16, 32, 32)

    block2 = ResBlock(16, 32, stride=2)
    out2 = block2(x)
    print(f"out2.shape: {out2.shape}")
    assert out2.shape == (8, 32, 16, 16)

    m = torch.randn(4, 1, 28, 28)
    out3 = MiniResNet()(m)
    print(f"out3.shape: {out3.shape}")
    assert out3.shape == (4, 10)

    n = torch.randn(4, 3, 32, 32)
    out4 = MiniResNet(in_channels=3)(n)
    print(f"out4.shape: {out4.shape}")
    assert out4.shape == (4, 10)

    print(sum(p.numel() for p in MiniResNet().parameters()))

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device:", device)

    configs = [
        (2, True,  "blocks=2, ResNet"),
        (2, False, "blocks=2, Plain"),
        (5, True,  "blocks=5, ResNet"),
        (5, False, "blocks=5, Plain"),
    ]

    results = []
    for blocks, use_res, label in configs:
        train_losses, val_accs, test_acc, num_params = run_experiment(
            blocks, use_residual=use_res, device=device
        )
        results.append((label, train_losses, val_accs, test_acc, num_params))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    epochs_range = range(1, 9)

    for label, train_losses, val_accs, test_acc, _ in results:
        axes[0].plot(epochs_range, train_losses, marker="o", label=label)
        axes[1].plot(
            epochs_range,
            val_accs,
            marker="o",
            label=f"{label} (Test: {test_acc*100:.1f}%)"
        )

    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend()

    axes[1].set_title("Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("results_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
