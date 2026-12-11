"""Master pipeline runner: executes Stages 1 -> 4 + MLflow logging reproducibly."""

from __future__ import annotations

from src.stage1_unsupervised import main as run_stage1
from src.stage2_generative import main as run_stage2
from src.stage3_fairness import main as run_stage3
from src.stage4_drift import main as run_stage4
from src.tracking import log_all_experiments


def main() -> None:
    print("=" * 72)
    print("Variant 7: Fashion Without a Designer — Daurenkyzy Aiym (ID: 38083)")
    print("=" * 72)
    run_stage1()
    run_stage2()
    run_stage3()
    run_stage4()
    log_all_experiments()
    print("=" * 72)
    print("All stages (1-4) and MLflow logging completed successfully!")
    print("=" * 72)


if __name__ == "__main__":
    main()
