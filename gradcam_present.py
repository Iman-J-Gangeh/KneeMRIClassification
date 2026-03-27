import os
import math
import numpy as np
import matplotlib.pyplot as plt
import torch

from mrnet import (
    MRNet,
    MRNetDataset,
    build_transform,
    generate_gradcam_volume,
    unnormalize_slice,
    DATA_DIR,
    TASK,
    PLANE,
    DEVICE,
)


def create_presentation_figure(
    case_index: int = 0,
    split: str = "valid",
    top_k: int = 6,
    output_dir: str = "gradcam_presentations"
) -> None:
    
    os.makedirs(output_dir, exist_ok=True)

    transform = build_transform()
    train_flag = split == "train"

    dataset = MRNetDataset(DATA_DIR, TASK, PLANE, train=train_flag, transform=transform)

    model = MRNet().to(DEVICE)
    ckpt_path = f"mrnet_{TASK}_{PLANE}.pth"
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    model.eval()

    volume, label = dataset[case_index]
    case_id = dataset.records.iloc[case_index]["id"]
    true_label = int(label.item())

    volume = volume.unsqueeze(0)  

    cams, prob, pred = generate_gradcam_volume(model, volume)

    slices = volume.squeeze(0)  
    # Rank slices by average CAM intensity
    scores = cams.reshape(cams.shape[0], -1).mean(axis=1)
    top_indices = np.argsort(scores)[::-1][:top_k]

    cols = 2
    rows = len(top_indices)

    fig, axes = plt.subplots(rows, cols, figsize=(10, 4 * rows))

    if rows == 1:
        axes = np.array([axes])

    for r, idx in enumerate(top_indices):
        img = unnormalize_slice(slices[idx].to(DEVICE))   
        cam = cams[idx]

        # Left: original
        ax1 = axes[r, 0]
        ax1.imshow(img, cmap="gray")
        ax1.axis("off")
        ax1.set_title(f"Slice {idx} - Original", fontsize=12)

        # Right: overlay
        ax2 = axes[r, 1]
        ax2.imshow(img, cmap="gray")
        ax2.imshow(cam, cmap="jet", alpha=0.40)
        ax2.axis("off")
        ax2.set_title(
            f"Slice {idx} - Grad-CAM Overlay\nActivation Score: {scores[idx]:.4f}",
            fontsize=12
        )

    pred_text = "abnormal" if pred == 1 else "normal"
    true_text = "abnormal" if true_label == 1 else "normal"

    fig.suptitle(
        f"MRNet Grad-CAM Presentation Figure\n"
        f"Case ID: {case_id} | Split: {split} | Plane: {PLANE} | Task: {TASK}\n"
        f"True Label: {true_text} ({true_label}) | Predicted: {pred_text} ({pred}) | Probability: {prob:.4f}",
        fontsize=16,
        y=0.995
    )

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    out_path = os.path.join(output_dir, f"{split}_{case_id}_presentation.png")
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()

    print(f"Saved presentation figure to: {out_path}")


if __name__ == "__main__":
    create_presentation_figure(case_index=0, split="valid", top_k=6)