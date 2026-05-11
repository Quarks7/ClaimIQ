"""
ClaimIQ — LangGraph Pipeline Orchestration

This is where the magic happens. We use LangGraph to string together 
a series of agents that handle different parts of the claim analysis.

Think of this like an assembly line:
1. Extract the data we need from the messy EDI files.
2. Figure out WHY the claim was actually denied (Root Cause).
3. Decide IF we should bother trying to get the money back (Recoverability).
4. Package it all up into a nice report.

We chose LangGraph because it's way cleaner than writing a giant nested loop,
and it handles state (memory) between the steps automatically.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import TypedDict, Optional, Annotated

from langgraph.graph import StateGraph, START, END

# Make sure we can find our other modules
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config.settings import config
from src.agents.field_extractor import extract_denial_context, format_context_for_llm
from src.agents.claim_analyzer import analyze_root_cause, judge_recoverability
from models.schemas import (
    RootCauseAnalysis,
    RecoverabilityJudgment,
    ClaimAnalysisResult,
)


# ============================================
# Pipeline State
# ============================================

class ClaimAnalysisState(TypedDict):
    """
    This is the 'shared clipboard' that agents use to pass data to each other.
    Each step in the graph reads what it needs and adds its findings here.
    """
    # The original claim we started with
    raw_claim: dict
    
    # What we pulled out of the EDI files
    denial_context: Optional[dict]
    denial_context_text: Optional[str]
    
    # What the AI thought the problem was
    root_cause: Optional[dict]
    
    # What the AI decided about recovering the money
    recoverability: Optional[dict]
    
    # The finished product
    result: Optional[dict]
    error: Optional[str]


# ============================================
# Graph Steps (Nodes)
# ============================================

def node_extract_fields(state: ClaimAnalysisState) -> dict:
    """Step 1: Get the important fields out of the raw data.
    
    We take the massive EDI claim and shrink it down to just the 
    bits the AI needs to see. This is 100% Python logic — no AI needed yet.
    """
    try:
        context = extract_denial_context(state["raw_claim"])
        context_text = format_context_for_llm(context)
        return {
            "denial_context": context,
            "denial_context_text": context_text,
        }
    except Exception as e:
        return {"error": f"Failed to pull fields from claim: {str(e)}"}


def node_analyze_root_cause(state: ClaimAnalysisState) -> dict:
    """Step 2: Ask the AI 'What went wrong here?'
    
    We send our clean context to the AI Root Cause agent. 
    It gives us back a structured reason for the denial.
    """
    if state.get("error"):
        return {} # Don't run if something broke earlier
    
    try:
        context_text = state["denial_context_text"]
        root_cause = analyze_root_cause(context_text)
        return {"root_cause": root_cause.model_dump()}
    except Exception as e:
        return {"error": f"AI failed to find the root cause: {str(e)}"}


def node_judge_recoverability(state: ClaimAnalysisState) -> dict:
    """Step 3: Ask the AI 'Can we get this money back?'
    
    This agent looks at the root cause and decides if we should appeal.
    It gives us a verdict and a confidence score.
    """
    if state.get("error"):
        return {}
    
    try:
        root_cause = RootCauseAnalysis(**state["root_cause"])
        context = state["denial_context"]
        
        # We pass in the specific fields the judge needs to make a decision
        recoverability = judge_recoverability(
            root_cause=root_cause,
            claim_id=context["claim_id"],
            denied_amount=context["financial_summary"]["total_denied"],
            payer_name=context["payer_info"]["payer_name"],
            procedure_code=context["clinical"]["service_lines"][0]["procedure_code"] if context["clinical"]["service_lines"] else "UNKNOWN",
            carc_code=context["denial_info"]["primary_carc_code"] or "UNKNOWN",
        )
        return {"recoverability": recoverability.model_dump()}
    except Exception as e:
        return {"error": f"AI judge failed to make a verdict: {str(e)}"}


def node_build_result(state: ClaimAnalysisState) -> dict:
    """Step 4: Put it all together.
    
    This is where we combine the context, the cause, and the verdict 
    into one final JSON object that we can save to a file.
    """
    if state.get("error"):
        return {"result": {"error": state["error"]}}
    
    try:
        context = state["denial_context"]
        service_lines = context["clinical"]["service_lines"]
        
        result = ClaimAnalysisResult(
            claim_id=context["claim_id"],
            payer_name=context["payer_info"]["payer_name"],
            total_denied_amount=context["financial_summary"]["total_denied"],
            procedure_code=service_lines[0]["procedure_code"] if service_lines else "UNKNOWN",
            diagnosis_code=context["clinical"]["principal_diagnosis"] or "UNKNOWN",
            root_cause=RootCauseAnalysis(**state["root_cause"]),
            recoverability=RecoverabilityJudgment(**state["recoverability"]),
        )
        return {"result": result.model_dump()}
    except Exception as e:
        return {"result": {"error": f"Failed to build the final report: {str(e)}"}}


# ============================================
# Setting up the Flow
# ============================================

# We cache the graph so we don't have to rebuild it for every single claim.
_compiled_graph = None


def _get_graph():
    """Builds and compiles the pipeline flow."""
    global _compiled_graph
    if _compiled_graph is None:
        # Define the structure of our flow
        graph = StateGraph(ClaimAnalysisState)
        
        # Register each step
        graph.add_node("extract_fields", node_extract_fields)
        graph.add_node("analyze_root_cause", node_analyze_root_cause)
        graph.add_node("judge_recoverability", node_judge_recoverability)
        graph.add_node("build_result", node_build_result)
        
        # Connect the dots (define the order)
        graph.add_edge(START, "extract_fields")
        graph.add_edge("extract_fields", "analyze_root_cause")
        graph.add_edge("analyze_root_cause", "judge_recoverability")
        graph.add_edge("judge_recoverability", "build_result")
        graph.add_edge("build_result", END)
        
        _compiled_graph = graph.compile()
    
    return _compiled_graph


def analyze_single_claim(claim: dict) -> dict:
    """Sends a single claim through the assembly line."""
    graph = _get_graph()
    
    # Starting state is empty
    initial_state: ClaimAnalysisState = {
        "raw_claim": claim,
        "denial_context": None,
        "denial_context_text": None,
        "root_cause": None,
        "recoverability": None,
        "result": None,
        "error": None,
    }
    
    # Run the whole graph and return the 'result'
    final_state = graph.invoke(initial_state)
    return final_state.get("result", {"error": "Something went wrong — pipeline produced no result"})


def analyze_batch(claims: list[dict], verbose: bool = True) -> list[dict]:
    """Processes a bunch of claims at once, skipping anything that's already paid."""
    
    # We only care about denied claims. Skipping paid ones saves us a lot of time.
    denied_claims = [c for c in claims if c.get("edi_835", {}).get("claim_status") == "denied"]
    
    if verbose:
        print(f"\n Processing {len(denied_claims)} denied claims "
              f"(skipping {len(claims) - len(denied_claims)} paid claims)...\n")
    
    results = []
    for i, claim in enumerate(denied_claims, 1):
        claim_id = claim.get("claim_id", f"Claim-{i}")
        if verbose:
            print(f"  [{i}/{len(denied_claims)}] Analyzing {claim_id}...", end=" ", flush=True)
        
        try:
            result = analyze_single_claim(claim)
            results.append(result)
            if verbose:
                # Check what the verdict was so we can print it
                recov = result.get("recoverability", {})
                verdict = recov.get("verdict", "unknown") if isinstance(recov, dict) else "unknown"
                
                if verdict == "unknown" and "error" in result:
                    print(f"✗ Failed: {result['error']}")
                else:
                    print(f"✓ Verdict: {verdict}")
                    
        except Exception as e:
            results.append({"claim_id": claim_id, "error": str(e)})
            if verbose:
                print(f"✗ Error: {str(e)[:60]}")
        
        # We pause between claims to avoid hitting API rate limits.
        # You can adjust this speed in config/settings.py or the .env file.
        if i < len(denied_claims):
            time.sleep(config.llm.request_delay)
    
    return results
