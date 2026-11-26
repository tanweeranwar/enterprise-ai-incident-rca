import pytest
from pydantic import ValidationError
from schemas.incident import ClassificationOutput, Severity, IncidentCategory

def test_p1_requires_escalation_team():
    with pytest.raises(ValidationError):
        ClassificationOutput(
            category=IncidentCategory.database,
            severity=Severity.P1,
            root_cause_status="probable",
            root_cause_hypothesis="Database connection pool exhaustion",
            confidence=0.7,
        )

def test_p1_with_escalation_is_valid():
    result = ClassificationOutput(
        category=IncidentCategory.database,
        severity=Severity.P1,
        escalation_team="Database Operations",
        root_cause_status="probable",
        root_cause_hypothesis="Database connection pool exhaustion",
        confidence=0.7,
    )
    assert result.severity == Severity.P1
