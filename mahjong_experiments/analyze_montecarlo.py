import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv("aggression_summary.csv")
df = df[df["status"] == "ok"]

conservative = df[df["policy"] == "pass"]
aggressive = df[df["policy"] == "call"]

def heatmap(matrix, title, filename, fmt=".1f"):
    fig, ax = plt.subplots(figsize=(9, 8))

    im = ax.imshow(
        matrix.values,
        aspect="auto",
        cmap="viridis"
    )

    ax.set_xticks(range(len(matrix.columns)))
    ax.set_xticklabels(matrix.columns)

    ax.set_yticks(range(len(matrix.index)))
    ax.set_yticklabels(matrix.index)

    ax.set_xlabel("Starting Jokers")
    ax.set_ylabel("Starting Distance to Mahjong")
    ax.set_title(title)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix.iloc[i, j]

            if np.isfinite(value):
                ax.text(
                    j, i, format(value, fmt),
                    ha="center",
                    va="center",
                    color="white"
                )

    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.show()


p_conservative = conservative.pivot(
    index="distance",
    columns="jokers",
    values="completion_rate"
)

p_aggressive = aggressive.pivot(
    index="distance",
    columns="jokers",
    values="completion_rate"
)

speed = aggressive.pivot(
    index="distance",
    columns="jokers",
    values="restricted_mean_events"
)

heatmap(
    p_aggressive * 100,
    "Mahjong Completion Probability (%)",
    "completion_probability.png"
)

heatmap(
    speed,
    "Restricted Mean Events to Mahjong",
    "completion_speed.png"
)

heatmap(
    (p_aggressive - p_conservative) * 100,
    "Benefit of Aggressive Calling (Percentage Points)",
    "aggression_advantage.png"
)