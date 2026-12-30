"""The figure in the README, from results/evaluation.json.

    python3 scripts/plot.py        (after evaluate.py)
"""

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODELS = {"early-100": ("after 100 steps", "#f29900"), "early-300": ("after 300 steps", "#1a73e8"), "trained": ("fully trained", "#188038")}
SETS = ("names seen in training", "names never seen")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=pathlib.Path, default=ROOT / "results/evaluation.json")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "docs/overview.png")
    arguments = parser.parse_args()
    results = json.loads(arguments.results.read_text())
    runs = results["runs"]

    def line(model, people, decoding, key):
        rows = sorted((r for r in runs if r["model"] == model and r["people"] == people and r["decoding"] == decoding), key=lambda r: r["temperature"])
        return [r["temperature"] for r in rows], [100 * r[key] for r in rows]

    figure, axes = plt.subplots(2, 2, figsize=(12.5, 8.6))
    for column, people in enumerate(SETS):
        axis = axes[0, column]
        for model, (name, colour) in MODELS.items():
            axis.plot(*line(model, people, "free", "valid"), "o--", color=colour, lw=1.6, ms=5, mfc="white", label=f"{name}, free")
            axis.plot(*line(model, people, "constrained", "valid"), "o-", color=colour, lw=2, ms=5, label=f"{name}, constrained")
        axis.set_title(f"Valid records, people with {people}")
        axis.set_ylabel("valid JSON of the right shape (%)")
    axis = axes[1, 0]
    for model, (name, colour) in MODELS.items():
        axis.plot(*line(model, SETS[0], "free", "correct"), "o--", color=colour, lw=1.6, ms=5, mfc="white")
        axis.plot(*line(model, SETS[0], "constrained", "correct"), "o-", color=colour, lw=2, ms=5)
    axis.set_title(f"Right records, people with {SETS[0]}")
    axis.set_ylabel("exactly the right record (%)")
    for axis in (axes[0, 0], axes[0, 1], axes[1, 0]):
        axis.set_ylim(-3, 103)
        axis.set_xticks([0.0, 0.7, 1.0, 1.3])
        axis.set_xlabel("temperature (0 is greedy)")

    axis = axes[1, 1]
    fields = list(runs[0]["fields"])
    for offset, (people, colour) in enumerate(zip(SETS, ("#188038", "#a8dab5"))):
        row = next(r for r in runs if r["model"] == "trained" and r["people"] == people and r["decoding"] == "constrained" and r["temperature"] == 0.0)
        bars = axis.bar([i + 0.38 * (offset - 0.5) for i in range(len(fields))], [100 * row["fields"][f] for f in fields], width=0.36, color=colour, label=people)
        for bar in bars:
            axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, f"{bar.get_height():.0f}", ha="center", fontsize=8.5)
    axis.set_xticks(range(len(fields)))
    axis.set_xticklabels(fields)
    axis.set_ylim(0, 124)
    axis.set_yticks(range(0, 101, 20))
    axis.set_ylabel("answers with the field right (%)")
    axis.set_title("Fully trained model, constrained, greedy: which fields are right")
    axis.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=2)
    for axis in axes.ravel():
        axis.grid(alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0, 1].legend(frameon=False, fontsize=8.5, loc="center left", bbox_to_anchor=(0.0, 0.42))
    figure.tight_layout()
    arguments.out.parent.mkdir(exist_ok=True)
    figure.savefig(arguments.out, dpi=120, metadata={"Software": None})


if __name__ == "__main__":
    main()
