
from registry.registry import PromptRegistry


def test_registry_has_four_prompts():
    registry = PromptRegistry()
    prompt_ids = {
        item["id"] for item in registry.list()
    }

    assert {
        "incident_extractor",
        "root_cause_classifier",
        "resolution_validator",
        "rca_report_generator",
    }.issubset(prompt_ids)


def test_extractor_renders_variable():
    registry = PromptRegistry()

    rendered = registry.render(
        "incident_extractor",
        {
            "incident_text": (
                "Payment API returned HTTP 503 "
                "after a database connection timeout."
            )
        },
    )

    assert "HTTP 503" in rendered


def test_root_cause_versions_are_retrievable():
    registry = PromptRegistry()

    baseline = registry.get(
        "root_cause_classifier", "1.0.0"
    )
    expanded = registry.get(
        "root_cause_classifier", "1.1.0"
    )

    assert baseline["version"] == "1.0.0"
    assert expanded["version"] == "1.1.0"


def test_latest_version_is_default():
    registry = PromptRegistry()

    prompt = registry.get("root_cause_classifier")

    assert prompt["version"] == "1.3.0"


def test_previous_version_is_still_retrievable():
    registry = PromptRegistry()

    prompt = registry.get("root_cause_classifier", "1.1.0")

    assert prompt["version"] == "1.1.0"
    assert prompt["default_version"] is False
