import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay


def set_seed(seed: int = 123) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_sequences(csv_path: str = "data.csv", seq_len: int = 30) -> tuple[np.ndarray, np.ndarray, list[str]]:
    df = pd.read_csv(csv_path, low_memory=False)
    labels_raw = df["label"].astype(str).to_numpy()
    classes = sorted(np.unique(labels_raw).tolist())
    label_to_idx = {c: i for i, c in enumerate(classes)}
    y = np.array([label_to_idx[c] for c in labels_raw], dtype=np.int64)

    cols = []
    for t in range(seq_len):
        for lm in range(21):
            for axis in ("x", "y", "z"):
                col_name = f"f{t}_lm{lm}_{axis}"
                if col_name not in df.columns:
                    raise KeyError(f"Не найдена колонка {col_name}")
                cols.append(col_name)

    x_flat = df[cols].to_numpy(dtype=np.float32)
    X = x_flat.reshape(len(df), seq_len, 63)
    return X, y, classes


class SignGRU(nn.Module):
    def __init__(self, input_size: int = 63, hidden_size: int = 128, num_classes: int = 26):
        super().__init__()
        self.norm = nn.LayerNorm(input_size)
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq_len, 63]
        x = self.norm(x)
        _, h_n = self.gru(x)
        last_hidden = h_n[-1]      # [batch, hidden_size]
        return self.fc(last_hidden)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> dict:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds = []
    all_targets = []

    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = criterion(logits, yb)

        batch_size = yb.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.append(preds)
        all_targets.append(yb.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    return {
        "loss": total_loss / max(total_samples, 1),
        "acc": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "y_true": y_true,
        "y_pred": y_pred,
    }


def save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str], out_path: str = "confusion_matrix.png") -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    fig, ax = plt.subplots(figsize=(10, 10))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
    ax.set_title("Test Confusion Matrix (Baseline GRU)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    set_seed(123)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    X, y, classes = load_sequences("data.csv", seq_len=30)
    print(f"X shape: {X.shape}, y shape: {y.shape}, num_classes: {len(classes)}")

    idx_all = np.arange(len(X))
    idx_train, idx_temp, y_train, y_temp = train_test_split(
        idx_all, y, test_size=0.30, random_state=42, stratify=y
    )
    idx_val, idx_test, _, _ = train_test_split(
        idx_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )
    print(f"Split sizes -> train: {len(idx_train)}, val: {len(idx_val)}, test: {len(idx_test)}")

    train_ds = TensorDataset(torch.from_numpy(X[idx_train]), torch.from_numpy(y[idx_train]))
    val_ds = TensorDataset(torch.from_numpy(X[idx_val]), torch.from_numpy(y[idx_val]))
    test_ds = TensorDataset(torch.from_numpy(X[idx_test]), torch.from_numpy(y[idx_test]))

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)

    model = SignGRU(input_size=63, hidden_size=128, num_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_val_loss = float("inf")
    best_weights = None
    patience = 7
    wait = 0
    max_epochs = 60

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss = 0.0
        train_n = 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * yb.size(0)
            train_n += yb.size(0)

        train_loss /= max(train_n, 1)
        val_metrics = evaluate(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch:02d} | train_loss: {train_loss:.4f} | "
            f"val_loss: {val_metrics['loss']:.4f} | val_acc: {val_metrics['acc']:.4f} | "
            f"val_f1: {val_metrics['f1_macro']:.4f}"
        )

        if val_metrics["loss"] < best_val_loss - 1e-4:
            best_val_loss = val_metrics["loss"]
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping на эпохе {epoch} (лучший val_loss={best_val_loss:.4f})")
                break

    if best_weights is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_weights.items()})

    test_metrics = evaluate(model, test_loader, criterion, device)
    print(
        f"\nTEST | loss: {test_metrics['loss']:.4f} | "
        f"acc: {test_metrics['acc']:.4f} | macro_f1: {test_metrics['f1_macro']:.4f}"
    )

    save_confusion_matrix(test_metrics["y_true"], test_metrics["y_pred"], classes, "confusion_matrix.png")
    print("Сохранена матрица ошибок: confusion_matrix.png")


if __name__ == "__main__":
    main()