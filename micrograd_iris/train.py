import random
import matplotlib.pyplot as plt
import numpy as np

from data import load_iris_splits
from engine import Value
from nn import MLP


def cross_entropy_loss(logits, target_idx):
    max_logit = max(z.data for z in logits)
    shifted = [z - max_logit for z in logits]
    exps = [z.exp() for z in shifted]
    sum_exp = sum(exps, Value(0.0))
    log_probs = [z - sum_exp.log() for z in shifted]
    return -log_probs[target_idx]


def predict_idx(model, x_row):
    logits = model([Value(v) for v in x_row])
    return max(range(len(logits)), key=lambda i: logits[i].data)


def eval_loss_and_acc(model, X_s, y_arr):
    total_loss = 0.0
    correct = 0
    for x_row, y_val in zip(X_s, y_arr):
        y_int = int(y_val)
        logits = model([Value(v) for v in x_row])
        total_loss += cross_entropy_loss(logits, y_int).data
        pred = max(range(len(logits)), key=lambda i: logits[i].data)
        if pred == y_int:
            correct += 1
    n = len(y_arr)
    return total_loss / n, correct / n


def plot_curves(train_losses, val_losses, train_accs, val_accs, out_path="iris_micrograd_curves.png"):
    epochs_range = range(1, len(train_losses) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot(epochs_range, train_losses, label="Train loss")
    ax1.plot(epochs_range, val_losses, label="Val loss")
    ax1.set_title("Cross-Entropy Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(epochs_range, train_accs, label="Train acc")
    ax2.plot(epochs_range, val_accs, label="Val acc")
    ax2.set_title("Classification Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0, 1.05)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    random.seed(42)
    np.random.seed(42)

    splits = load_iris_splits(random_state=42)
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]
    X_test, y_test = splits["X_test"], splits["y_test"]

    model = MLP(4, [12, 3])
    epochs = 40
    batch_size = 16
    lr = 0.05
    n_train = len(X_train)

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    for epoch in range(1, epochs + 1):
        indices = list(range(n_train))
        random.shuffle(indices)

        epoch_loss = 0.0
        for start in range(0, n_train, batch_size):
            batch_idx = indices[start : start + batch_size]
            batch_losses = [
                cross_entropy_loss(model([Value(v) for v in X_train[idx]]), int(y_train[idx]))
                for idx in batch_idx
            ]
            loss = sum(batch_losses, Value(0.0)) * (1.0 / len(batch_idx))
            epoch_loss += loss.data * len(batch_idx)

            model.zero_grad()
            loss.backward()
            for p in model.parameters():
                p.data -= lr * p.grad

        tr_loss = epoch_loss / n_train
        va_loss, va_acc = eval_loss_and_acc(model, X_val, y_val)
        _, tr_acc = eval_loss_and_acc(model, X_train, y_train)

        train_losses.append(tr_loss)
        val_losses.append(va_loss)
        train_accs.append(tr_acc)
        val_accs.append(va_acc)

        if epoch % 5 == 0 or epoch == 1:
            print(
                f"epoch {epoch:2d} | train loss {tr_loss:.4f} | val loss {va_loss:.4f} "
                f"| train acc {tr_acc:.3f} | val acc {va_acc:.3f}"
            )

    plot_curves(train_losses, val_losses, train_accs, val_accs)

    test_loss, test_acc = eval_loss_and_acc(model, X_test, y_test)
    print(f"\nFinal test loss: {test_loss:.4f} | test acc: {test_acc:.3f} ({int(round(test_acc * len(y_test)))}/{len(y_test)})")

    cm = np.zeros((3, 3), dtype=int)
    for x_row, y_true in zip(X_test, y_test):
        y_pred = predict_idx(model, x_row)
        cm[int(y_true), y_pred] += 1

    print("Confusion matrix (rows=true, cols=pred):")
    print(cm)


if __name__ == "__main__":
    main()