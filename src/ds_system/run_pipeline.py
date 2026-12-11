"""Command-line entry point for the multi-agent workflow."""


def main() -> None:
    """Report the stages that will be executed by the completed pipeline."""

    stages = (
        "load",
        "split",
        "audit",
        "eda",
        "model",
        "critic",
        "holdout",
        "report",
    )
    print("Planned stages: " + " -> ".join(stages))


if __name__ == "__main__":
    main()
