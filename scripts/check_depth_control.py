"""Compare the two rankings on cached training examples without training a model."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cogadapt.depth_control import select_blocks


def main():
    examples = json.loads((ROOT / "results/rq3/selection_examples.json").read_text())
    print("Cached examples only. Each row keeps the original difficulty and budget.")
    for row in examples:
        args = row["model"], row["metrics"], row["difficulty_z"]
        full = select_blocks(*args, with_prior=True)
        control = select_blocks(*args, with_prior=False)
        if full != row["active_blocks"] or len(full) != row["width"] or len(control) != len(full):
            raise ValueError(f"Mask or budget mismatch for {row['example_id']}")
        print(f"{row['example_id']}: with={full} without={control} changed={full != control}")


if __name__ == "__main__":
    main()
