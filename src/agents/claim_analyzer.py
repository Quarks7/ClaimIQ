"""
ClaimIQ — The AI Brain (Root Cause & Recoverability)

This is where the actual AI work happens. We have two main "brains" here:
1. Root Cause Analyst: The detective that figures out WHY a claim was denied.
2. Recoverability Judge: The decision-maker that tells us IF we can get the money back.

We use a neat trick called `with_structured_output`. Instead of getting back 
a messy paragraph of text from the AI, it forces the AI to fill out a form (JSON).
This way, the rest of our code can easily read and use the results.

To keep things fast, we only load the prompts and start the AI connection once.
"""

from __future__ import annotations

import yaml
from functools import lru_cache
from pathlib import Path
from typing import Optional

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from models.schemas import RootCauseAnalysis, RecoverabilityJudgment
from config.settings import config


# ============================================
# Caching (to save time and memory)
# ============================================

_prompts_cache: Optional[dict] = None
_llm_cache: Optional[ChatGoogleGenerativeAI] = None
_structured_rca_cache = None
_structured_judge_cache = None


def _load_prompts() -> dict:
    """Reads our instructions (prompts) from the YAML file. 
    We cache this so we don't have to keep opening the file.
    """
    global _prompts_cache
    if _prompts_cache is None:
        prompts_path = Path(__file__).parent.parent.parent / "config" / "prompts.yaml"
        with open(prompts_path, "r") as f:
            _prompts_cache = yaml.safe_load(f)
    return _prompts_cache


def _get_llm() -> ChatGoogleGenerativeAI:
    """Sets up the connection to Google Gemini.
    We reuse the same connection for all claims to keep it efficient.
    """
    global _llm_cache
    if _llm_cache is None:
        _llm_cache = ChatGoogleGenerativeAI(
            model=config.llm.model_name,
            google_api_key=config.llm.api_key,
            temperature=config.llm.temperature,
            max_retries=config.llm.max_retries,
        )
    return _llm_cache


def _get_structured_rca():
    """Tells the AI to always use our 'Root Cause Analysis' form."""
    global _structured_rca_cache
    if _structured_rca_cache is None:
        _structured_rca_cache = _get_llm().with_structured_output(RootCauseAnalysis)
    return _structured_rca_cache


def _get_structured_judge():
    """Tells the AI to always use our 'Recoverability Judgment' form."""
    global _structured_judge_cache
    if _structured_judge_cache is None:
        _structured_judge_cache = _get_llm().with_structured_output(RecoverabilityJudgment)
    return _structured_judge_cache


# ============================================
# The AI Agents
# ============================================

def analyze_root_cause(claim_context_text: str) -> RootCauseAnalysis:
    """The Detective: Finds the real reason for the denial.
    
    We give it the claim data and it uses its knowledge of medical billing
    to pinpoint exactly what went wrong.
    """
    prompts = _load_prompts()
    structured_llm = _get_structured_rca()
    
    # We build the conversation for the AI
    messages = [
        SystemMessage(content=prompts["root_cause_analysis"]["system"]),
        HumanMessage(content=prompts["root_cause_analysis"]["user"].format(
            claim_data=claim_context_text
        )),
    ]
    
    # Ask the AI and return its findings
    result: RootCauseAnalysis = structured_llm.invoke(messages)
    return result


def judge_recoverability(
    root_cause: RootCauseAnalysis,
    claim_id: str,
    denied_amount: float,
    payer_name: str,
    procedure_code: str,
    carc_code: str,
) -> RecoverabilityJudgment:
    """The Judge: Decides if it's worth fighting.
    
    It looks at the 'Root Cause' we found earlier and decides 
    if an appeal will actually work or if it's a lost cause.
    """
    prompts = _load_prompts()
    structured_llm = _get_structured_judge()
    
    # We turn the root cause data into a clean text summary for the judge to read
    rca_text = (
        f"Root Cause: {root_cause.root_cause}\n"
        f"Denial Category: {root_cause.denial_category.value}\n"
        f"CARC Interpretation: {root_cause.carc_interpretation}\n"
        f"RARC Interpretation: {root_cause.rarc_interpretation}\n"
        f"Clinical Reasoning: {root_cause.clinical_reasoning}\n"
        f"Responsible Party: {root_cause.responsible_party}\n"
        f"Evidence: {', '.join(root_cause.supporting_evidence)}"
    )
    
    # Build the prompt for the judge
    messages = [
        SystemMessage(content=prompts["recoverability_judgment"]["system"]),
        HumanMessage(content=prompts["recoverability_judgment"]["user"].format(
            root_cause_analysis=rca_text,
            claim_id=claim_id,
            denied_amount=denied_amount,
            payer_name=payer_name,
            procedure_code=procedure_code,
            carc_code=carc_code,
        )),
    ]
    
    # Get the final verdict
    result: RecoverabilityJudgment = structured_llm.invoke(messages)
    return result
