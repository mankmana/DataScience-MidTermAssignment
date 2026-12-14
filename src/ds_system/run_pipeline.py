"""Run the staged multi-agent data-science workflow with explicit gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ds_system.auditor import build_audit_report
from ds_system.critic import run_validation_critic
from ds_system.eda import build_eda_report
from ds_system.evaluator import evaluate_holdout
from ds_system.feature_engineering import build_feature_policy
from ds_system.loader import load_titanic
from ds_system.modeler import compare_models
from ds_system.reporter import build_final_reports
from ds_system.splitter import create_stratified_split


STAGE_ORDER = (
    "load",
    "split",
    "audit",
    "eda",
    "feature_engineering",
    "modeling",
    "validation_critic",
    "holdout_evaluation",
    "reporting",
)


class PipelineError(RuntimeError):
    """Raised when a stage gate blocks the workflow."""


def _stage_record(
    stage: str,
    *,
    status: str,
    artifact_paths: tuple[str, ...] = (),
    notes: tuple[str, ...] = (),
) -> dict[str, Any]:
    return {
        "stage": stage,
        "status": status,
        "artifact_paths": list(artifact_paths),
        "notes": list(notes),
    }


def _write_run_metadata(
    root: Path,
    *,
    status: str,
    stages: list[dict[str, Any]],
    gates: list[dict[str, Any]],
    error: str | None = None,
) -> dict[str, Any]:
    metadata = {
        "stage": "orchestrator",
        "status": status,
        "stage_order": list(STAGE_ORDER),
        "stages": stages,
        "gates": gates,
    }
    if error is not None:
        metadata["error"] = error
    path = root / "artifacts" / "pipeline_run.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return metadata


def run_pipeline(project_root: Path | None = None) -> dict[str, Any]:
    """Run every stage in order and stop when a safety gate fails."""

    root = project_root or Path(__file__).resolve().parents[2]
    stages: list[dict[str, Any]] = []
    gates: list[dict[str, Any]] = []
    try:
        dataframe, card = load_titanic(root)
        stages.append(
            _stage_record(
                "load",
                status="success",
                artifact_paths=("artifacts/dataset_card.json",),
                notes=(f"rows={len(dataframe)}", f"target={card['target_column']}"),
            )
        )

        train, holdout, manifest = create_stratified_split(dataframe, root)
        stages.append(
            _stage_record(
                "split",
                status="success",
                artifact_paths=("artifacts/split_manifest.json",),
                notes=(f"train_rows={len(train)}", f"holdout_rows={len(holdout)}"),
            )
        )

        audit = build_audit_report(dataframe, project_root=root)
        stages.append(
            _stage_record(
                "audit",
                status="success",
                artifact_paths=("artifacts/audit_report.json",),
                notes=(f"verdict={audit['verdict']}",),
            )
        )
        if audit["verdict"] == "STOP":
            gates.append({"after": "audit", "verdict": "STOP", "action": "blocked"})
            raise PipelineError("Audit STOP gate blocked downstream stages")

        eda = build_eda_report(dataframe, root)
        stages.append(
            _stage_record(
                "eda",
                status="success",
                artifact_paths=("artifacts/eda_report.json", "reports/eda_report.md"),
                notes=(f"training_only={eda['analysis_scope']['training_only']}",),
            )
        )

        # A FIX-FIRST audit is resolved by an explicit feature-policy stage before modeling.
        policy = build_feature_policy(dataframe, root)
        gates.append(
            {
                "after": "audit",
                "verdict": audit["verdict"],
                "action": "resolved_by_feature_policy" if audit["verdict"] == "FIX-FIRST" else "continue",
            }
        )
        stages.append(
            _stage_record(
                "feature_engineering",
                status="success",
                artifact_paths=("artifacts/feature_policy.json",),
                notes=(f"fit_scope={policy['fit_scope']}",),
            )
        )

        comparison = compare_models(dataframe, root)
        stages.append(
            _stage_record(
                "modeling",
                status="success",
                artifact_paths=("artifacts/model_comparison.json",),
                notes=(f"selected_model={comparison['selected_model']}",),
            )
        )

        critic = run_validation_critic(root)
        stages.append(
            _stage_record(
                "validation_critic",
                status="success",
                artifact_paths=("artifacts/critic_report.json",),
                notes=(f"verdict={critic['verdict']}",),
            )
        )
        if critic["verdict"] != "GO":
            gates.append(
                {
                    "after": "validation_critic",
                    "verdict": critic["verdict"],
                    "action": "blocked",
                }
            )
            raise PipelineError(f"Validation critic {critic['verdict']} gate blocked hold-out evaluation")
        gates.append({"after": "validation_critic", "verdict": "GO", "action": "authorize_holdout_once"})

        holdout_report = evaluate_holdout(dataframe, root)
        stages.append(
            _stage_record(
                "holdout_evaluation",
                status="success",
                artifact_paths=("artifacts/holdout_evaluation.json",),
                notes=(
                    f"selected_model={holdout_report['selected_model']}",
                    f"evaluation_count={holdout_report['evaluation_count']}",
                ),
            )
        )

        report_paths = build_final_reports(root)
        stages.append(
            _stage_record(
                "reporting",
                status="success",
                artifact_paths=(report_paths["final_report"], report_paths["video_script"]),
                notes=("generated_from_validated_artifacts",),
            )
        )
    except Exception as exc:
        _write_run_metadata(
            root,
            status="blocked",
            stages=stages,
            gates=gates,
            error=f"{type(exc).__name__}: {exc}",
        )
        if isinstance(exc, PipelineError):
            raise
        raise PipelineError(str(exc)) from exc

    return _write_run_metadata(root, status="success", stages=stages, gates=gates)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=None)
    args = parser.parse_args()
    try:
        metadata = run_pipeline(args.project_root)
    except PipelineError as exc:
        print(json.dumps({"status": "blocked", "error": str(exc)}, indent=2))
        raise SystemExit(1) from exc
    print(
        json.dumps(
            {
                "status": metadata["status"],
                "stages": [stage["stage"] for stage in metadata["stages"]],
                "pipeline_run": "artifacts/pipeline_run.json",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
