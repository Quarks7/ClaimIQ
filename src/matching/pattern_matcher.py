"""
ClaimIQ — Historical Pattern Matcher (FAISS Vector Search)

Finds historically similar claims and detects systemic payer denial patterns.

Design Decision:
    We use FAISS (Facebook AI Similarity Search) with cosine similarity
    to find the top-K most similar historical claims. This approach is
    superior to rule-based matching because:
    1. It handles sparse data gracefully (most claims have many empty fields)
    2. It captures semantic similarity (not just exact string matches)
    3. It scales to millions of claims in production (FAISS is O(log n))
"""

from __future__ import annotations

import json
import numpy as np
import faiss
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.matching.embedder import embed_claims, embed_single
from config.settings import config


class HistoricalPatternMatcher:
    """FAISS-powered similarity search engine for healthcare claims.
    
    This class builds a vector index from historical claims and supports
    querying for similar claims, as well as detecting payer-level denial patterns.
    
    Usage:
        >>> matcher = HistoricalPatternMatcher()
        >>> matcher.build_index(historical_claims)
        >>> results = matcher.find_similar(new_denied_claim, top_k=5)
    """
    
    def __init__(self) -> None:
        self.index: Optional[faiss.IndexFlatIP] = None
        self.claims: list[dict] = []
        self.embeddings: Optional[np.ndarray] = None
        # Pre-computed lookup: payer_name -> list of claim indices (O(1) access)
        self._payer_index: dict[str, list[int]] = defaultdict(list)
        # Pre-computed payer pattern cache (computed once, reused for all queries)
        self._payer_pattern_cache: dict[str, list[dict]] = {}
    
    def build_index(self, claims: list[dict]) -> None:
        """Build the FAISS index and pre-compute payer lookups.
        
        Performance Optimization:
            - Pre-builds a payer_name → claim_indices lookup dict
            - Pre-computes payer denial patterns ONCE during indexing
            - This turns _detect_payer_patterns from O(n) to O(1) per query
        
        Args:
            claims: List of joined claim dicts (both paid and denied).
        """
        self.claims = claims
        self.embeddings = embed_claims(claims)
        
        # Build FAISS index using cosine similarity (via inner product on normalized vectors)
        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(self.embeddings)
        
        # Pre-build payer lookup index
        self._payer_index.clear()
        for i, claim in enumerate(claims):
            payer = claim.get("edi_837", {}).get("payer_name", "")
            if payer:
                self._payer_index[payer].append(i)
        
        # Pre-compute all payer patterns (done once, used many times)
        self._payer_pattern_cache.clear()
        for payer_name in self._payer_index:
            self._payer_pattern_cache[payer_name] = self._compute_payer_patterns(payer_name)
    
    def find_similar(
        self,
        query_claim: dict,
        top_k: int = 5,
    ) -> dict:
        """Find the top-K most similar historical claims to a query claim.
        
        Args:
            query_claim: The denied claim to find matches for.
            top_k: Number of similar claims to return.
        
        Returns:
            A PatternMatchResult-style dict with similar paid claims,
            similar denied claims, and payer patterns.
        """
        if self.index is None:
            raise ValueError("Index not built. Call build_index() first.")
        
        # Embed the query claim
        query_embedding = embed_single(query_claim)
        
        # Search FAISS
        k = min(top_k + 1, len(self.claims))  # +1 to exclude self-match
        scores, indices = self.index.search(query_embedding, k)
        
        query_id = query_claim.get("claim_id", "")
        
        similar_paid = []
        similar_denied = []
        
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.claims):
                continue
            
            matched_claim = self.claims[idx]
            matched_id = matched_claim.get("claim_id", "")
            
            # Skip self-match
            if matched_id == query_id:
                continue
            
            edi_835 = matched_claim.get("edi_835", {})
            edi_837 = matched_claim.get("edi_837", {})
            
            match_info = {
                "claim_id": matched_id,
                "similarity_score": round(float(score), 4),
                "outcome": edi_835.get("claim_status", "unknown"),
                "payer_name": edi_837.get("payer_name", "Unknown"),
                "procedure_code": (
                    edi_837.get("service_lines", [{}])[0].get("procedure_code", "Unknown")
                    if edi_837.get("service_lines") else "Unknown"
                ),
                "denial_reason": None,
            }
            
            # Extract denial reason if denied
            if edi_835.get("claim_status") == "denied":
                for line in edi_835.get("service_lines", []):
                    for adj in line.get("adjustments", []):
                        match_info["denial_reason"] = adj.get("adjustment_reason_code")
                        break
            
            if edi_835.get("claim_status") == "paid":
                similar_paid.append(match_info)
            else:
                similar_denied.append(match_info)
        
        # Detect payer patterns
        payer_patterns = self._detect_payer_patterns(query_claim)
        
        # Determine if recovery precedent exists
        recovery_precedent = len(similar_paid) > 0
        
        return {
            "query_claim_id": query_id,
            "similar_paid_claims": similar_paid[:top_k],
            "similar_denied_claims": similar_denied[:top_k],
            "payer_patterns": payer_patterns,
            "recovery_precedent_exists": recovery_precedent,
        }
    
    def _detect_payer_patterns(self, query_claim: dict) -> list[dict]:
        """Look up pre-computed payer patterns (O(1) cache hit).
        
        Performance: Patterns are computed once during build_index(),
        not re-computed for every query. For 25 queries against 6 payers,
        this eliminates 24 redundant full-dataset scans.
        """
        query_payer = query_claim.get("edi_837", {}).get("payer_name", "")
        return self._payer_pattern_cache.get(query_payer, [])
    
    def _compute_payer_patterns(self, payer_name: str) -> list[dict]:
        """Compute denial patterns for a specific payer (called once at index time).
        
        Analyzes all historical claims for this payer and identifies
        systemic patterns like: 'Aetna denies CARC 50 at a 42% rate.'
        """
        claim_indices = self._payer_index.get(payer_name, [])
        if not claim_indices:
            return []
        
        # Count denials by CARC code using pre-built index
        carc_counts: dict[str, dict] = defaultdict(lambda: {"denied": 0, "paid": 0, "total": 0})
        
        for idx in claim_indices:
            claim = self.claims[idx]
            edi_835 = claim.get("edi_835", {})
            status = edi_835.get("claim_status", "unknown")
            
            carc = "N/A"
            for line in edi_835.get("service_lines", []):
                for adj in line.get("adjustments", []):
                    carc = adj.get("adjustment_reason_code", "N/A")
                    break
            
            carc_counts[carc]["total"] += 1
            if status == "denied":
                carc_counts[carc]["denied"] += 1
            else:
                carc_counts[carc]["paid"] += 1
        
        patterns = []
        for carc, counts in carc_counts.items():
            if counts["total"] >= 2 and counts["denied"] > 0:
                denial_rate = counts["denied"] / counts["total"]
                patterns.append({
                    "payer_name": payer_name,
                    "carc_code": carc,
                    "denial_rate": round(denial_rate, 2),
                    "total_claims_analyzed": counts["total"],
                    "total_denied": counts["denied"],
                    "total_paid": counts["paid"],
                    "pattern_description": (
                        f"{payer_name} denies claims with CARC {carc} "
                        f"at a {denial_rate:.0%} rate "
                        f"({counts['denied']} out of {counts['total']} claims)"
                    ),
                })
        
        return sorted(patterns, key=lambda p: p["denial_rate"], reverse=True)
