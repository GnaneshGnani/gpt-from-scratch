from pathlib import Path

import matplotlib.pyplot as plt


def save_training_plots(history, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents = True, exist_ok = True)

    saved = []
    steps = [item["step"] for item in history]
    train_losses = [item.get("train_loss") for item in history]
    val_losses = [item.get("val_loss") for item in history]

    if steps:
        plt.figure(figsize = (8, 5))
        if any(value is not None for value in train_losses):
            plt.plot(steps, train_losses, label = "train")
        if any(value is not None for value in val_losses):
            plt.plot(steps, val_losses, label = "validation")
        plt.xlabel("step")
        plt.ylabel("loss")
        plt.legend()
        plt.tight_layout()
        loss_path = output_dir / "loss_curve.png"
        plt.savefig(loss_path, dpi = 150)
        plt.close()
        saved.append(str(loss_path))

    lrs = [item.get("lr") for item in history]
    if steps and any(value is not None for value in lrs):
        plt.figure(figsize = (8, 5))
        plt.plot(steps, lrs)
        plt.xlabel("step")
        plt.ylabel("learning rate")
        plt.tight_layout()
        lr_path = output_dir / "lr_curve.png"
        plt.savefig(lr_path, dpi = 150)
        plt.close()
        saved.append(str(lr_path))

    return saved
