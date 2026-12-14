import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_required_skill_files_exist() -> None:
    skill_names = {
        "orchestrator",
        "data-loader",
        "data-auditor",
        "eda",
        "feature-engineering",
        "modeling",
        "validation-critic",
        "reporting",
    }

    for skill_name in skill_names:
        assert (ROOT / "skills" / skill_name / "SKILL.md").is_file()


def test_python_package_exists() -> None:
    assert (ROOT / "src" / "ds_system" / "__init__.py").is_file()


def test_stage_modules_and_documentation_notebooks_exist() -> None:
    for module_name in ("critic.py", "eda.py", "evaluator.py", "modeler.py", "reporter.py", "run_pipeline.py"):
        assert (ROOT / "src" / "ds_system" / module_name).is_file()
    notebook_paths = sorted((ROOT / "notebooks").glob("0*.ipynb"))
    assert len(notebook_paths) == 9
    for notebook_path in notebook_paths:
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
        assert notebook["nbformat"] == 4
        assert notebook["cells"]
