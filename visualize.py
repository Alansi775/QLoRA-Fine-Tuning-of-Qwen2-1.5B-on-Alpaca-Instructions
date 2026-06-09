import numpy as np
import matplotlib.pyplot as plt

TRAINING_LOGS = [
    {'step': 25,  'loss': 1.556},
    {'step': 50,  'loss': 1.406},
    {'step': 75,  'loss': 1.312},
    {'step': 100, 'loss': 1.229},
    {'step': 125, 'loss': 1.245},
    {'step': 150, 'loss': 1.241},
    {'step': 175, 'loss': 1.256},
    {'step': 200, 'loss': 1.246},
    {'step': 225, 'loss': 1.205},
    {'step': 250, 'loss': 1.236},
    {'step': 275, 'loss': 1.229},
    {'step': 300, 'loss': 1.264},
    {'step': 325, 'loss': 1.242},
    {'step': 350, 'loss': 1.263},
    {'step': 375, 'loss': 1.219},
    {'step': 400, 'loss': 1.208},
    {'step': 425, 'loss': 1.231},
    {'step': 450, 'loss': 1.240},
    {'step': 475, 'loss': 1.227},
    {'step': 500, 'loss': 1.244, 'label': 'Checkpoint Saved'},
    {'step': 525, 'loss': 1.239},
    {'step': 550, 'loss': 1.237},
    {'step': 575, 'loss': 1.208},
    {'step': 600, 'loss': 1.208},
    {'step': 625, 'loss': 1.181},
    {'step': 650, 'loss': 1.196},
    {'step': 675, 'loss': 1.164},
    {'step': 700, 'loss': 1.169},
    {'step': 725, 'loss': 1.181},
    {'step': 750, 'loss': 1.199},
    {'step': 775, 'loss': 1.171},
    {'step': 800, 'loss': 1.170},
    {'step': 825, 'loss': 1.205},
    {'step': 850, 'loss': 1.140, 'label': 'Final Loss'},
]


def plot_loss(output_path='qwen2_lora_loss_plot.png'):
    steps  = [int(e['step']) for e in TRAINING_LOGS]
    losses = [e['loss'] for e in TRAINING_LOGS]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(steps, losses, marker='o', linestyle='-', color='#1e40af',
            linewidth=2, markersize=4, label='Training Loss')

    for entry in TRAINING_LOGS:
        if 'label' not in entry:
            continue
        s, l, lbl = int(entry['step']), entry['loss'], entry['label']
        ax.scatter([s], [l], color='#121211', s=150, zorder=5,
                   edgecolor='black', linewidth=1)
        offset_y = 0.05 if s == 500 else -0.05
        ax.annotate(
            f"{lbl}\nLoss: {l:.4f}",
            xy=(s, l),
            xytext=(s + 50, l + offset_y),
            arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=6),
            fontsize=10, fontweight='bold',
        )

    ax.set_title('Training Loss — Qwen2-1.5B QLoRA Fine-Tuning',
                 fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Training Steps', fontsize=14)
    ax.set_ylabel('Training Loss', fontsize=14)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.set_xticks(np.arange(0, max(steps) + 100, 100))
    ax.set_ylim(min(losses) - 0.1, max(losses) + 0.1)
    ax.legend(loc='upper right')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_path}")
    plt.show()


if __name__ == "__main__":
    plot_loss()
