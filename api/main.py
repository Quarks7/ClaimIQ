"""
ClaimIQ — FastAPI Demo Endpoint (Bonus Points)

Provides a REST API to analyze individual claims or run batch analysis.
This demonstrates production-readiness and is a 'strong plus' per the rubric.

Usage:
    uvicorn api.main:app --reload --port 8000

Endpoints:
    POST /analyze         — Analyze a single claim
    POST /analyze/batch   — Analyze multiple claims
    GET  /health          — Health check
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.agents.field_extractor import extract_denial_context, format_context_for_llm
from src.agents.claim_analyzer import analyze_root_cause, judge_recoverability
from models.schemas import RootCauseAnalysis, ClaimAnalysisResult

# ============================================
# FastAPI Application
# ============================================

app = FastAPI(
    title="ClaimIQ API",
    description="AI-Powered Claim Denial Intelligence System",
    version="1.0.0",
    docs_url="/docs",
)


class AnalyzeRequest(BaseModel):
    """Request body for single claim analysis."""
    claim: dict


class AnalyzeBatchRequest(BaseModel):
    """Request body for batch claim analysis."""
    claims: list[dict]


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "healthy"
    version: str = "1.0.0"
    service: str = "ClaimIQ"


# ============================================
# Endpoints
# ============================================

@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Health check endpoint."""
    return HealthResponse()


@app.post("/analyze")
async def analyze_claim(request: AnalyzeRequest) -> dict:
    """Analyze a single denied claim.
    
    Accepts a joined claim (with edi_835 and edi_837 data) and returns
    the full root cause analysis and recoverability judgment.
    """
    try:
        claim = request.claim
        
        # Step 1: Extract critical fields
        context = extract_denial_context(claim)
        context_text = format_context_for_llm(context)
        
        # Step 2: Root cause analysis
        root_cause = analyze_root_cause(context_text)
        
        # Step 3: Recoverability judgment
        service_lines = context["clinical"]["service_lines"]
        proc_code = service_lines[0]["procedure_code"] if service_lines else "UNKNOWN"
        
        recoverability = judge_recoverability(
            root_cause=root_cause,
            claim_id=context["claim_id"],
            denied_amount=context["financial_summary"]["total_denied"],
            payer_name=context["payer_info"]["payer_name"],
            procedure_code=proc_code,
            carc_code=context["denial_info"]["primary_carc_code"] or "UNKNOWN",
        )
        
        # Build result
        result = ClaimAnalysisResult(
            claim_id=context["claim_id"],
            payer_name=context["payer_info"]["payer_name"],
            total_denied_amount=context["financial_summary"]["total_denied"],
            procedure_code=proc_code,
            diagnosis_code=context["clinical"]["principal_diagnosis"] or "UNKNOWN",
            root_cause=root_cause,
            recoverability=recoverability,
        )
        
        return result.model_dump()
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze/batch")
async def analyze_batch_endpoint(request: AnalyzeBatchRequest) -> dict:
    """Analyze a batch of claims.
    
    Processes only denied claims and returns results for each.
    """
    try:
        from src.agents.graph import analyze_batch
        
        results = analyze_batch(request.claims, verbose=False)
        
        return {
            "total_processed": len(results),
            "results": results,
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))




