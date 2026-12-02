# Lesson 23: MiniLLM Training Diagnostics
# Purpose: Diagnose common training patterns using loss logs.

import math


def analyze_training(name, logs):
    """
    Each log entry contains:
        step
        train_loss
        val_loss
        learning_rate
        gradient_norm
    """

    print("\n" + "=" * 65)
    print(f"TRAINING DIAGNOSTICS: {name}")
    print("=" * 65)

    if not logs:
        print("No training logs available.")
        return

    # Sort logs by training step.
    logs = sorted(logs, key=lambda item: item["step"])

    # Check for invalid numerical values.
    invalid_entries = []

    for entry in logs:
        metrics = [
            entry["train_loss"],
            entry["val_loss"],
            entry["learning_rate"],
            entry["gradient_norm"],
        ]

        if not all(math.isfinite(value) for value in metrics):
            invalid_entries.append(entry["step"])

    if invalid_entries:
        print("WARNING: Non-finite metric values detected.")
        print("Affected steps:", invalid_entries)

    # Use entries with finite loss values for loss diagnostics.
    valid_logs = [
        entry
        for entry in logs
        if math.isfinite(entry["train_loss"])
        and math.isfinite(entry["val_loss"])
    ]

    if len(valid_logs) < 2:
        print("Insufficient valid loss measurements.")
        return

    first = valid_logs[0]
    last = valid_logs[-1]

    best_val = min(valid_logs, key=lambda item: item["val_loss"])
    best_train = min(valid_logs, key=lambda item: item["train_loss"])

    generalization_gap = last["val_loss"] - last["train_loss"]

    print(f"First recorded step: {first['step']}")
    print(f"Last recorded step:  {last['step']}")

    print("\nLOSS SUMMARY")
    print(f"Initial training loss: {first['train_loss']:.4f}")
    print(f"Final training loss:   {last['train_loss']:.4f}")
    print(f"Initial validation loss: {first['val_loss']:.4f}")
    print(f"Final validation loss:   {last['val_loss']:.4f}")

    print(f"\nBest training loss: {best_train['train_loss']:.4f}")
    print(f"Best validation loss: {best_val['val_loss']:.4f}")
    print(f"Best validation step: {best_val['step']}")

    print(f"\nFinal generalization gap: {generalization_gap:.4f}")

    # Basic pattern detection.
    print("\nDIAGNOSTIC FINDINGS")

    if (
        last["train_loss"] < first["train_loss"]
        and last["val_loss"] < first["val_loss"]
    ):
        print("- Both training and validation loss improved.")

    if (
        last["train_loss"] < first["train_loss"]
        and last["val_loss"] > best_val["val_loss"] + 0.05
    ):
        print("- Possible overfitting: validation loss worsened")
        print("  after reaching its best recorded value.")

    if (
        last["train_loss"] >= first["train_loss"]
        and last["val_loss"] >= first["val_loss"]
    ):
        print("- Loss did not improve overall.")
        print("  Investigate learning rate, data, and model setup.")

    if generalization_gap > 0.5:
        print("- Large positive final generalization gap.")
        print("  Investigate possible overfitting.")

    if generalization_gap < -0.1:
        print("- Validation loss is lower than training loss.")
        print("  This can happen with regularization or sampling effects.")

    # Gradient diagnostics.
    valid_gradients = [
        entry["gradient_norm"]
        for entry in logs
        if math.isfinite(entry["gradient_norm"])
    ]

    if valid_gradients:
        max_gradient = max(valid_gradients)
        print(f"\nMaximum recorded gradient norm: {max_gradient:.4f}")

        if max_gradient > 10:
            print("- Large gradient norm observed.")
            print("  Inspect gradient clipping and learning rate.")

    # Learning-rate summary.
    valid_lrs = [
        entry["learning_rate"]
        for entry in logs
        if math.isfinite(entry["learning_rate"])
    ]

    if valid_lrs:
        print(f"Recorded learning rate: {valid_lrs[-1]:.6f}")

    print("\nRECOMMENDATION")
    print(
        f"Investigate checkpoint at step {best_val['step']} "
        "because it has the lowest recorded validation loss."
    )
    print("Also evaluate generated text and use a separate test set.")

    print("=" * 65)


# ---------------------------------------------------------
# Example 1: Training improves, then validation deteriorates.
# ---------------------------------------------------------

overfitting_logs = [
    {
        "step": 0,
        "train_loss": 3.30,
        "val_loss": 3.35,
        "learning_rate": 0.01,
        "gradient_norm": 1.07,
    },
    {
        "step": 100,
        "train_loss": 0.90,
        "val_loss": 0.95,
        "learning_rate": 0.01,
        "gradient_norm": 0.85,
    },
    {
        "step": 200,
        "train_loss": 0.32,
        "val_loss": 0.5294,
        "learning_rate": 0.01,
        "gradient_norm": 0.60,
    },
    {
        "step": 500,
        "train_loss": 0.28,
        "val_loss": 0.62,
        "learning_rate": 0.01,
        "gradient_norm": 0.45,
    },
    {
        "step": 999,
        "train_loss": 0.2642,
        "val_loss": 0.7431,
        "learning_rate": 0.01,
        "gradient_norm": 0.38,
    },
]


# ---------------------------------------------------------
# Example 2: Training and validation both improve.
# ---------------------------------------------------------

healthy_logs = [
    {
        "step": 0,
        "train_loss": 3.30,
        "val_loss": 3.35,
        "learning_rate": 0.001,
        "gradient_norm": 1.07,
    },
    {
        "step": 100,
        "train_loss": 1.80,
        "val_loss": 1.85,
        "learning_rate": 0.001,
        "gradient_norm": 0.90,
    },
    {
        "step": 300,
        "train_loss": 0.90,
        "val_loss": 0.95,
        "learning_rate": 0.001,
        "gradient_norm": 0.65,
    },
    {
        "step": 600,
        "train_loss": 0.45,
        "val_loss": 0.49,
        "learning_rate": 0.001,
        "gradient_norm": 0.42,
    },
    {
        "step": 999,
        "train_loss": 0.30,
        "val_loss": 0.34,
        "learning_rate": 0.001,
        "gradient_norm": 0.30,
    },
]


# Run both examples.
analyze_training("High Learning Rate / Possible Overfitting", overfitting_logs)

analyze_training("Healthy Learning Pattern", healthy_logs)