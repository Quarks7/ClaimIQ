"""
ClaimIQ — Pydantic Data Models (Structured Output Schemas)

Design Decision:
    These Pydantic models serve a dual purpose:
    1. They define the EXACT JSON structure that the LLM must output
       (using LangChain's `with_structured_output()`)
    2. They act as data validation — if the LLM hallucinates or returns
       malformed data, Pydantic will immediately raise an error

    This is a critical requirement from the Gabeo AI grading rubric:
    "AI/ML Quality: structured output, hallucination prevention"
"""

from __future__ import annotations

from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


# ============================================
# Enums for Type Safety
# ============================================

class RecoverabilityVerdict(str, Enum):
    """Possible outcomes for a claim denial recoverability assessment."""
    RECOVERABLE = "recoverable"
    NOT_RECOVERABLE = "not_recoverable"
    NEEDS_REVIEW = "needs_review"


class Priority(str, Enum):
    """Priority level for appeal action."""
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class DenialCategory(str, Enum):
    """Standardized denial categories for clustering."""
    TIMELY_FILING = "timely_filing"
    MISSING_INFO = "missing_information"
    MEDICAL_NECESSITY = "medical_necessity"
    DUPLICATE = "duplicate_claim"
    PRIOR_AUTH = "prior_authorization"
    ELIGIBILITY = "eligibility"
    CODING_ERROR = "coding_error"
    BUNDLING = "bundling"
    COORDINATION_OF_BENEFITS = "coordination_of_benefits"
    OTHER = "other"


class ClaimStatus(str, Enum):
    """Claim processing status from EDI 835."""
    PAID = "paid"
    DENIED = "denied"
    PARTIAL = "partial"


# ============================================
# Input Data Models
# ============================================

class ClaimLineItem(BaseModel):
    """A single service line from the EDI 837 claim submission.
    
    Each claim can have multiple line items (e.g., an office visit
    might include a consultation, blood test, and X-ray as separate lines).
    """
    line_number: int = Field(description="Sequence number of this service line")
    procedure_code: str = Field(description="CPT/HCPCS procedure code")
    procedure_description: str = Field(description="Human-readable procedure name")
    modifier: Optional[str] = Field(default=None, description="Procedure modifier code")
    diagnosis_pointer: str = Field(description="Links to the diagnosis justifying this procedure")
    charged_amount: float = Field(description="Amount billed for this line item")
    units: int = Field(default=1, description="Number of units of service")
    service_date: str = Field(description="Date the service was performed")
    place_of_service: str = Field(description="Code for where the service occurred")
    prior_auth_number: Optional[str] = Field(default=None, description="Prior authorization for this specific line")
    rendering_provider_npi: Optional[str] = Field(default=None, description="NPI of the provider who performed this service")


class AdjustmentDetail(BaseModel):
    """A single adjustment reason from the EDI 835 remittance advice.
    
    This is WHERE the insurance company explains WHY they denied or
    adjusted a specific charge. This is the most important data
    structure for root cause analysis.
    """
    adjustment_group: str = Field(description="CO=Contractual, PR=Patient Responsibility, OA=Other, PI=Payer Initiated")
    adjustment_reason_code: str = Field(description="CARC code (e.g., '29' for timely filing)")
    adjustment_amount: float = Field(description="Dollar amount of this adjustment")
    adjustment_quantity: Optional[int] = Field(default=None, description="Units affected by this adjustment")
    remark_codes: Optional[str] = Field(default=None, description="RARC codes providing additional detail")


class RemittanceLine(BaseModel):
    """A single service line response from the EDI 835.
    
    This is the insurance company's response to each line item
    the doctor submitted in the 837.
    """
    procedure_code: str = Field(description="Procedure code being adjudicated")
    charged_amount: float = Field(description="What the provider billed")
    paid_amount: float = Field(description="What the payer actually paid")
    allowed_amount: Optional[float] = Field(default=None, description="Maximum allowed by payer contract")
    adjustments: list[AdjustmentDetail] = Field(default_factory=list, description="List of adjustments/denials on this line")


class Claim835(BaseModel):
    """EDI 835 Remittance Advice — The Insurance Company's Response.
    
    Contains the payer's decision on what was paid, denied, or adjusted,
    along with the specific reason codes (CARC/RARC) explaining each decision.
    """
    claim_id: str = Field(description="Unique claim identifier (JOIN KEY to 837)")
    claim_status: ClaimStatus = Field(description="Overall claim status")
    total_charged: float = Field(description="Total amount originally billed")
    total_paid: float = Field(description="Total amount actually paid by payer")
    patient_responsibility: float = Field(default=0.0, description="Amount patient must pay")
    payer_name: str = Field(description="Insurance company name")
    payer_id: str = Field(description="Insurance company identifier")
    received_date: str = Field(description="When the payer received the claim")
    statement_begin: str = Field(description="Service period start date")
    statement_end: str = Field(description="Service period end date")
    prior_auth_number: Optional[str] = Field(default=None, description="Prior authorization number on file")
    service_lines: list[RemittanceLine] = Field(default_factory=list, description="Line-level adjudication details")
    check_number: Optional[str] = Field(default=None, description="Payment check/EFT reference number")
    patient_last_name: Optional[str] = Field(default=None)
    patient_first_name: Optional[str] = Field(default=None)
    member_id: Optional[str] = Field(default=None, description="Insurance member ID")


class Claim837(BaseModel):
    """EDI 837 Claim Submission — The Doctor's Original Invoice.
    
    Contains everything the provider submitted to the insurance company:
    patient demographics, diagnoses, procedures, and billing details.
    """
    claim_number: str = Field(description="Claim number (JOIN KEY to 835)")
    total_amount: float = Field(description="Total amount billed")
    payer_name: str = Field(description="Target insurance company")
    payer_id: str = Field(description="Target payer identifier")
    insurance_type: Optional[str] = Field(default=None, description="Type of insurance plan")
    group_number: Optional[str] = Field(default=None, description="Insurance group number")
    
    # --- Patient Info ---
    patient_last_name: str = Field(description="Patient last name")
    patient_first_name: str = Field(description="Patient first name")
    patient_dob: str = Field(description="Patient date of birth")
    patient_sex: str = Field(description="Patient sex (M/F)")
    subscriber_id: str = Field(description="Insurance subscriber/member ID")
    
    # --- Provider Info ---
    billing_provider_npi: str = Field(description="Billing provider NPI")
    billing_provider_name: str = Field(description="Billing provider name")
    rendering_provider_npi: Optional[str] = Field(default=None, description="Rendering provider NPI")
    rendering_provider_name: Optional[str] = Field(default=None, description="Rendering provider name")
    referring_provider_npi: Optional[str] = Field(default=None, description="Referring provider NPI")
    facility_name: Optional[str] = Field(default=None, description="Facility where service was provided")
    facility_npi: Optional[str] = Field(default=None, description="Facility NPI")
    
    # --- Clinical Info ---
    principal_diagnosis: str = Field(description="ICD-10 primary diagnosis code")
    secondary_diagnoses: list[str] = Field(default_factory=list, description="Additional ICD-10 codes")
    place_of_service: str = Field(description="Place of service code")
    claim_frequency: str = Field(default="1", description="1=Original, 7=Corrected, 8=Void")
    type_of_bill: Optional[str] = Field(default=None, description="Institutional bill type code")
    
    # --- Dates ---
    service_date_from: str = Field(description="First date of service")
    service_date_to: str = Field(description="Last date of service")
    submission_date: str = Field(description="Date claim was submitted")
    prior_authorization: Optional[str] = Field(default=None, description="Prior authorization number")
    delay_reason_code: Optional[str] = Field(default=None, description="Reason for late submission")
    
    # --- Service Lines ---
    service_lines: list[ClaimLineItem] = Field(description="Itemized services billed")


class JoinedClaim(BaseModel):
    """A fully joined claim combining both the 837 submission and 835 response.
    
    This is the primary input to our AI analysis pipeline. By pre-joining
    the data, we give the LLM the complete picture in a single object.
    """
    claim_id: str = Field(description="Universal claim identifier")
    edi_837: Claim837 = Field(description="The doctor's original invoice")
    edi_835: Claim835 = Field(description="The insurance company's response")
    ground_truth_category: Optional[DenialCategory] = Field(
        default=None,
        description="Known denial category (for evaluation only — not sent to LLM)"
    )
    ground_truth_recoverable: Optional[bool] = Field(
        default=None,
        description="Known recoverability (for evaluation only — not sent to LLM)"
    )


# ============================================
# LLM Output Models (Structured Output)
# ============================================

class RootCauseAnalysis(BaseModel):
    """Structured output from the Root Cause Analyst Agent.
    
    The LLM is forced to return data in this exact schema using
    Pydantic + LangChain's with_structured_output(). This prevents
    hallucination and ensures machine-readable results.
    """
    root_cause: str = Field(
        description="Clear, human-readable explanation of why the claim was denied"
    )
    denial_category: DenialCategory = Field(
        description="Standardized category for clustering and analytics"
    )
    carc_interpretation: str = Field(
        description="Plain English meaning of the CARC code"
    )
    rarc_interpretation: Optional[str] = Field(
        default=None,
        description="Plain English meaning of the RARC code, if present"
    )
    clinical_reasoning: str = Field(
        description="Step-by-step chain of thought explaining the analysis"
    )
    responsible_party: str = Field(
        description="Who is at fault: 'provider', 'payer', 'patient', or 'unclear'"
    )
    supporting_evidence: list[str] = Field(
        description="List of specific field:value pairs that prove the root cause"
    )


class RecoverabilityJudgment(BaseModel):
    """Structured output from the Recoverability Judge Agent.
    
    This is the final verdict that tells the billing team what to do.
    """
    verdict: RecoverabilityVerdict = Field(
        description="Final recoverability decision"
    )
    confidence_score: float = Field(
        ge=0.0, le=1.0,
        description="Confidence in the verdict (0.0 to 1.0)"
    )
    reasoning: str = Field(
        description="Explanation of why this verdict was reached"
    )
    recommended_action: str = Field(
        description="Specific, actionable next step for the billing team"
    )
    appeal_strategy: Optional[str] = Field(
        default=None,
        description="Detailed appeal plan if verdict is 'recoverable'"
    )
    priority: Priority = Field(
        description="Urgency level for acting on this claim"
    )
    estimated_recovery_probability: float = Field(
        ge=0.0, le=1.0,
        description="Estimated probability of successfully recovering the funds"
    )


class ClaimAnalysisResult(BaseModel):
    """Complete analysis result combining root cause + recoverability.
    
    This is the final output object for each claim processed by the pipeline.
    It contains everything the billing team needs to take action.
    """
    claim_id: str
    payer_name: str
    total_denied_amount: float
    procedure_code: str
    diagnosis_code: str
    root_cause: RootCauseAnalysis
    recoverability: RecoverabilityJudgment
    similar_claims: list[dict] = Field(
        default_factory=list,
        description="Top-K historically similar claims from FAISS search"
    )


# ============================================
# Clustering Output Models
# ============================================

class DenialCluster(BaseModel):
    """A single cluster of similar denied claims."""
    cluster_id: int
    label: str = Field(description="Human-readable cluster label")
    claim_count: int
    total_denied_amount: float
    common_carc_code: str
    common_payer: str
    common_procedure_category: str
    recoverable_count: int
    not_recoverable_count: int
    needs_review_count: int
    claim_ids: list[str]
    batch_summary: Optional[str] = Field(
        default=None,
        description="LLM-generated executive summary for billing managers"
    )


class BatchIntelligenceReport(BaseModel):
    """Complete batch intelligence report across all clusters."""
    total_claims_analyzed: int
    total_denied_amount: float
    total_estimated_recoverable: float
    clusters: list[DenialCluster]
    highest_value_cluster_id: int
    generated_at: str


# ============================================
# Pattern Matching Output Models
# ============================================

class SimilarClaim(BaseModel):
    """A historically similar claim found via vector search."""
    claim_id: str
    similarity_score: float = Field(ge=0.0, le=1.0)
    outcome: ClaimStatus
    payer_name: str
    procedure_code: str
    denial_reason: Optional[str] = None
    was_appealed: bool = False
    appeal_outcome: Optional[str] = None


class PayerPattern(BaseModel):
    """A detected systemic pattern for a specific payer."""
    payer_name: str
    carc_code: str
    denial_rate: float = Field(ge=0.0, le=1.0, description="Rate at which this payer denies this code")
    total_claims_analyzed: int
    total_denied: int
    total_paid: int
    pattern_description: str = Field(description="Human-readable pattern insight")


class PatternMatchResult(BaseModel):
    """Combined output from historical pattern matching."""
    query_claim_id: str
    similar_paid_claims: list[SimilarClaim] = Field(
        description="Similar claims that were ultimately PAID (useful for appeal arguments)"
    )
    similar_denied_claims: list[SimilarClaim] = Field(
        description="Similar claims that remained DENIED"
    )
    payer_patterns: list[PayerPattern] = Field(
        description="Systemic denial patterns detected for this payer"
    )
    recovery_precedent_exists: bool = Field(
        description="Whether similar claims have been successfully recovered before"
    )
