"""
ClaimIQ — Denial Clustering & Batch Intelligence Engine

Groups denied claims into actionable clusters so billing teams can
process them in bulk instead of one-by-one.

Design Decision:
    We use a hybrid approach combining rule-based feature engineering
    with KMeans clustering. This gives us interpretable clusters
    (grouped by CARC code, payer, and procedure) rather than opaque
    mathematical groupings that a billing team cannot understand.
"""

from __future__ import annotations

import numpy as np
from collections import Counter, defaultdict
from datetime import datetime
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import silhouette_score
from typing import Optional

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.settings import config


class DenialClusterEngine:
    """Groups denied claims into actionable clusters for batch processing.
    
    This engine answers the question: 'What are the biggest buckets of
    denied money, and what single action can fix each bucket?'
    
    Usage:
        >>> engine = DenialClusterEngine()
        >>> report = engine.cluster_and_report(denied_claims, analysis_results)
    """
    
    def __init__(self) -> None:
        self.scaler = StandardScaler()
        self.label_encoders: dict[str, LabelEncoder] = {}
    
    def _extract_features(self, claims: list[dict]) -> np.ndarray:
        """Convert claims into a numerical feature matrix for clustering.
        
        Features used:
        1. CARC code (label encoded)
        2. Payer ID (label encoded)
        3. Procedure code category (label encoded)
        4. Denied amount (normalized)
        5. Days since service (normalized)
        """
        features = []
        
        all_carcs = []
        all_payers = []
        all_procs = []
        
        # First pass: collect all unique values
        for claim in claims:
            edi_835 = claim.get("edi_835", {})
            edi_837 = claim.get("edi_837", {})
            
            carc = "UNKNOWN"
            for line in edi_835.get("service_lines", []):
                for adj in line.get("adjustments", []):
                    carc = adj.get("adjustment_reason_code", "UNKNOWN")
                    break
            
            payer = edi_837.get("payer_id", "UNKNOWN")
            proc = "UNKNOWN"
            if edi_837.get("service_lines"):
                proc = edi_837["service_lines"][0].get("procedure_code", "UNKNOWN")
            
            all_carcs.append(carc)
            all_payers.append(payer)
            all_procs.append(proc)
        
        # Fit label encoders
        self.label_encoders["carc"] = LabelEncoder().fit(all_carcs)
        self.label_encoders["payer"] = LabelEncoder().fit(all_payers)
        self.label_encoders["proc"] = LabelEncoder().fit(all_procs)
        
        # Second pass: build feature vectors
        for i, claim in enumerate(claims):
            edi_835 = claim.get("edi_835", {})
            edi_837 = claim.get("edi_837", {})
            
            carc_encoded = self.label_encoders["carc"].transform([all_carcs[i]])[0]
            payer_encoded = self.label_encoders["payer"].transform([all_payers[i]])[0]
            proc_encoded = self.label_encoders["proc"].transform([all_procs[i]])[0]
            
            denied_amount = edi_837.get("total_amount", 0)
            
            # Calculate days since service
            try:
                service_date = datetime.strptime(
                    edi_837.get("service_date_from", "2025-01-01"), "%Y-%m-%d"
                )
                days_since = (datetime.now() - service_date).days
            except (ValueError, TypeError):
                days_since = 180
            
            features.append([
                carc_encoded,
                payer_encoded,
                proc_encoded,
                denied_amount,
                days_since,
            ])
        
        feature_matrix = np.array(features, dtype=np.float64)
        return self.scaler.fit_transform(feature_matrix)
    
    def _find_optimal_k(self, features: np.ndarray) -> int:
        """Find the optimal number of clusters using silhouette score.
        
        We test K from 2 to max_clusters and pick the K with the
        highest silhouette score (measures how well-separated clusters are).
        """
        max_k = min(config.clustering.max_clusters, len(features) - 1)
        min_k = config.clustering.min_clusters
        
        if max_k < min_k:
            return min_k
        
        best_k = min_k
        best_score = -1
        
        for k in range(min_k, max_k + 1):
            kmeans = KMeans(n_clusters=k, random_state=config.clustering.random_state, n_init=10)
            labels = kmeans.fit_predict(features)
            
            if len(set(labels)) < 2:
                continue
            
            score = silhouette_score(features, labels)
            if score > best_score:
                best_score = score
                best_k = k
        
        return best_k
    
    def cluster_and_report(
        self,
        denied_claims: list[dict],
        analysis_results: Optional[list[dict]] = None,
    ) -> dict:
        """Cluster denied claims and generate a batch intelligence report.
        
        Args:
            denied_claims: List of denied claim dicts.
            analysis_results: Optional list of ClaimAnalysisResult dicts
                             (from the LangGraph pipeline) to enrich clusters
                             with recoverability verdicts.
        
        Returns:
            A BatchIntelligenceReport-style dict with clusters and summaries.
        """
        if len(denied_claims) < 2:
            return self._single_claim_report(denied_claims)
        
        # Build feature matrix
        features = self._extract_features(denied_claims)
        
        # Find optimal K
        optimal_k = self._find_optimal_k(features)
        
        # Run KMeans
        kmeans = KMeans(
            n_clusters=optimal_k,
            random_state=config.clustering.random_state,
            n_init=10,
        )
        cluster_labels = kmeans.fit_predict(features)
        
        # Build result-lookup by claim_id
        result_lookup: dict[str, dict] = {}
        if analysis_results:
            for r in analysis_results:
                cid = r.get("claim_id", "")
                if cid:
                    result_lookup[cid] = r
        
        # Assemble cluster reports
        clusters = []
        for cluster_id in range(optimal_k):
            cluster_indices = np.where(cluster_labels == cluster_id)[0]
            cluster_claims = [denied_claims[i] for i in cluster_indices]
            
            cluster_info = self._build_cluster_info(
                cluster_id=cluster_id,
                claims=cluster_claims,
                result_lookup=result_lookup,
            )
            clusters.append(cluster_info)
        
        # Sort clusters by total denied amount (highest value first)
        clusters.sort(key=lambda c: c["total_denied_amount"], reverse=True)
        
        total_denied = sum(c["total_denied_amount"] for c in clusters)
        total_recoverable = sum(
            c["total_denied_amount"] * (c["recoverable_count"] / max(c["claim_count"], 1))
            for c in clusters
        )
        
        return {
            "total_claims_analyzed": len(denied_claims),
            "total_denied_amount": round(total_denied, 2),
            "total_estimated_recoverable": round(total_recoverable, 2),
            "num_clusters": optimal_k,
            "clusters": clusters,
            "highest_value_cluster_id": clusters[0]["cluster_id"] if clusters else 0,
            "generated_at": datetime.now().isoformat(),
        }
    
    def _build_cluster_info(
        self,
        cluster_id: int,
        claims: list[dict],
        result_lookup: dict[str, dict],
    ) -> dict:
        """Build detailed info for a single cluster."""
        claim_ids = [c.get("claim_id", "") for c in claims]
        
        # Find most common CARC code in this cluster
        carcs = []
        payers = []
        procs = []
        total_denied = 0.0
        
        for claim in claims:
            edi_835 = claim.get("edi_835", {})
            edi_837 = claim.get("edi_837", {})
            
            total_denied += edi_837.get("total_amount", 0)
            payers.append(edi_837.get("payer_name", "Unknown"))
            
            if edi_837.get("service_lines"):
                procs.append(edi_837["service_lines"][0].get("procedure_code", "Unknown"))
            
            for line in edi_835.get("service_lines", []):
                for adj in line.get("adjustments", []):
                    carcs.append(adj.get("adjustment_reason_code", "Unknown"))
                    break
        
        common_carc = Counter(carcs).most_common(1)[0][0] if carcs else "Unknown"
        common_payer = Counter(payers).most_common(1)[0][0] if payers else "Unknown"
        common_proc = Counter(procs).most_common(1)[0][0] if procs else "Unknown"
        
        # Count recoverability verdicts from analysis results
        recoverable = 0
        not_recoverable = 0
        needs_review = 0
        
        for cid in claim_ids:
            result = result_lookup.get(cid, {})
            verdict = result.get("recoverability", {}).get("verdict", "needs_review")
            if verdict == "recoverable":
                recoverable += 1
            elif verdict == "not_recoverable":
                not_recoverable += 1
            else:
                needs_review += 1
        
        # Generate cluster label
        carc_labels = {
            "29": "Timely Filing",
            "16": "Missing Information",
            "18": "Duplicate Claim",
            "50": "Medical Necessity",
            "197": "Prior Authorization",
            "27": "Eligibility",
            "4": "Coding Error",
        }
        carc_label = carc_labels.get(common_carc, f"CARC {common_carc}")
        label = f"{carc_label} - {common_payer}"
        
        return {
            "cluster_id": cluster_id,
            "label": label,
            "claim_count": len(claims),
            "total_denied_amount": round(total_denied, 2),
            "common_carc_code": common_carc,
            "common_payer": common_payer,
            "common_procedure_category": common_proc,
            "recoverable_count": recoverable,
            "not_recoverable_count": not_recoverable,
            "needs_review_count": needs_review,
            "claim_ids": claim_ids,
            "batch_summary": None,  # Filled by LLM in main pipeline
        }
    
    def _single_claim_report(self, claims: list[dict]) -> dict:
        """Handle edge case of 0-1 claims."""
        total = sum(c.get("edi_837", {}).get("total_amount", 0) for c in claims)
        return {
            "total_claims_analyzed": len(claims),
            "total_denied_amount": round(total, 2),
            "total_estimated_recoverable": 0.0,
            "num_clusters": 0,
            "clusters": [],
            "highest_value_cluster_id": 0,
            "generated_at": datetime.now().isoformat(),
        }
