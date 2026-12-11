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
