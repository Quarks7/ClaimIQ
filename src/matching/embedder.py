"""
ClaimIQ — Claim Embedding Engine

Converts structured claim data into dense vector embeddings for
semantic similarity search using Sentence Transformers.

Design Decision:
    Instead of simple string matching (which fails on sparse, messy data),
    we serialize each claim into a natural language summary and embed it
    into a 384-dimensional vector space. This allows us to find claims
    that are "semantically similar" even when exact codes differ slightly.

    Model: all-MiniLM-L6-v2 (80MB, runs locally, zero API cost)
"""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer
from typing import Optional

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.settings import config


# Module-level singleton to avoid reloading the model
_model: Optional[SentenceTransformer] = None


def _get_model() -> SentenceTransformer:
    """Lazy-load the embedding model (singleton pattern)."""
    global _model
    if _model is None:
        _model = SentenceTransformer(config.embedding.model_name)
    return _model


def claim_to_text(claim: dict) -> str:
    """Serialize a claim into a natural language summary for embedding.
    
    This is the KEY design choice for pattern matching. By converting
    structured data into natural language, we leverage the Sentence
    Transformer's semantic understanding.
    
    Args:
        claim: A joined claim dict with 'edi_835' and 'edi_837' keys.
    
    Returns:
        A natural language summary of the claim (~50-100 words).
    
    Example:
        >>> claim_to_text(sample_claim)
        'A denied claim for $2,800.00 billed to Aetna for CPT 70553
         (MRI Brain) with diagnosis M54.5 (Low back pain). Denied with
         CARC 50 (medical necessity) adjustment group CO.'
    """
    edi_837 = claim.get("edi_837", {})
    edi_835 = claim.get("edi_835", {})
    
    # Extract key facts
    status = edi_835.get("claim_status", "unknown")
    amount = edi_837.get("total_amount", 0)
    payer = edi_837.get("payer_name", "Unknown Payer")
    paid = edi_835.get("total_paid", 0)
    
    # Get procedure info
    proc_code = "Unknown"
    proc_desc = ""
    service_lines = edi_837.get("service_lines", [])
    if service_lines:
        proc_code = service_lines[0].get("procedure_code", "Unknown")
        proc_desc = service_lines[0].get("procedure_description", "")
    
    # Get diagnosis
    diagnosis = edi_837.get("principal_diagnosis", "Unknown")
    
    # Get denial info
    carc = ""
    adj_group = ""
    for line in edi_835.get("service_lines", []):
        for adj in line.get("adjustments", []):
            carc = adj.get("adjustment_reason_code", "")
            adj_group = adj.get("adjustment_group", "")
            break
    
    # Build natural language summary
    parts = [
        f"A {status} claim for ${amount:,.2f}",
        f"billed to {payer}",
        f"for CPT {proc_code}",
    ]
    if proc_desc:
        parts.append(f"({proc_desc})")
    parts.append(f"with diagnosis {diagnosis}.")
    
    if status == "denied" and carc:
        parts.append(f"Denied with CARC {carc} adjustment group {adj_group}.")
    elif status == "paid":
        parts.append(f"Paid ${paid:,.2f}.")
    
    return " ".join(parts)


def embed_claims(claims: list[dict]) -> np.ndarray:
    """Generate embeddings for a batch of claims.
    
    Args:
        claims: List of joined claim dicts.
    
    Returns:
        NumPy array of shape (n_claims, 384) with L2-normalized vectors.
    """
    model = _get_model()
    texts = [claim_to_text(c) for c in claims]
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.array(embeddings, dtype=np.float32)


def embed_single(claim: dict) -> np.ndarray:
    """Generate embedding for a single claim.
    
    Args:
        claim: A single joined claim dict.
    
    Returns:
        NumPy array of shape (1, 384).
    """
    model = _get_model()
    text = claim_to_text(claim)
    embedding = model.encode([text], normalize_embeddings=True)
    return np.array(embedding, dtype=np.float32)
