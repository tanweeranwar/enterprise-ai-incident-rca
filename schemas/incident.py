from enum import Enum
from typing import Literal
from pydantic import BaseModel, Field, model_validator

class Severity(str, Enum):
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"
    P4 = "P4"

class IncidentCategory(str, Enum):
    application = "application"
    database = "database"
    network = "network"
    infrastructure = "infrastructure"
    security = "security"
    dependency = "dependency"
    unknown = "unknown"

class IncidentInput(BaseModel):
    incident_text: str = Field(min_length=20, max_length=12000)

class EvidenceItem(BaseModel):
    evidence_id: str = Field(min_length=1, max_length=40)
    content: str = Field(min_length=1, max_length=500)
    source_type: Literal["ticket", "log", "alert", "trace", "other"]

class ExtractionOutput(BaseModel):
    incident_id: str | None = None
    service_name: str | None = None
    environment: Literal["production", "staging", "development", "unknown"]
    detected_at: str | None = None
    symptoms: list[str] = Field(default_factory=list, max_length=20)
    errors: list[str] = Field(default_factory=list, max_length=30)
    affected_components: list[str] = Field(default_factory=list, max_length=20)
    business_impact: str = Field(min_length=3, max_length=1000)
    missing_information: list[str] = Field(default_factory=list, max_length=20)
    evidence: list[EvidenceItem] = Field(default_factory=list, max_length=30)

class ClassificationInput(BaseModel):
    extracted_incident: ExtractionOutput

class ClassificationOutput(BaseModel):
    category: IncidentCategory
    severity: Severity
    escalation_team: str | None = Field(default=None, max_length=100)
    root_cause_status: Literal["confirmed", "probable", "undetermined"]
    root_cause_hypothesis: str = Field(min_length=10, max_length=1000)
    evidence_ids: list[str] = Field(default_factory=list, max_length=20)
    confidence: float = Field(ge=0.0, le=1.0)
    additional_diagnostics: list[str] = Field(default_factory=list, max_length=20)

    @model_validator(mode="after")
    def p1_requires_escalation(self):
        if self.severity == Severity.P1 and not self.escalation_team:
            raise ValueError("P1 incidents must name an escalation_team")
        return self

class ResolutionInput(BaseModel):
    incident_context: ExtractionOutput
    proposed_resolution: str = Field(min_length=10, max_length=5000)

class ResolutionOutput(BaseModel):
    validation_status: Literal["approved_for_review", "needs_revision", "rejected"]
    risk_level: Literal["low", "medium", "high", "unknown"]
    human_approval_required: bool
    findings: list[str] = Field(min_length=1, max_length=20)
    missing_safeguards: list[str] = Field(default_factory=list, max_length=20)
    rollback_plan_present: bool

    @model_validator(mode="after")
    def production_change_requires_approval(self):
        # Conservative rule: the model must set approval true unless it can
        # establish that the proposal contains no production-changing action.
        if self.risk_level in ("medium", "high", "unknown") and not self.human_approval_required:
            raise ValueError("Medium/high/unknown-risk actions require human approval")
        return self

class RCAInput(BaseModel):
    incident_data: ExtractionOutput
    classification: ClassificationOutput
    resolution_validation: ResolutionOutput

class RCAOutput(BaseModel):
    incident_summary: str = Field(min_length=20, max_length=1500)
    root_cause_status: Literal["confirmed", "probable", "undetermined"]
    root_cause_statement: str = Field(min_length=10, max_length=1500)
    evidence_ids: list[str] = Field(default_factory=list, max_length=30)
    business_impact: str = Field(min_length=3, max_length=1000)
    corrective_actions: list[str] = Field(default_factory=list, max_length=20)
    preventive_actions: list[str] = Field(default_factory=list, max_length=20)
    open_questions: list[str] = Field(default_factory=list, max_length=20)
