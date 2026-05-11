"""
ClaimIQ — The Master Script

This is the main entry point for the entire project. When you run this, 
it handles everything from start to finish:
1. Creates fake insurance claims (so we have something to test).
2. Sends the denied claims to our AI agents for analysis.
3. Finds similar claims from history (using Vector Search / FAISS).
4. Groups similar denials together (Clustering) to find patterns.
5. Checks the AI's homework (Evaluation) to see if it got the verdicts right.

To run it:
    python main.py
"""

import json
import sys
import argparse
import time
from pathlib import Path
from datetime import datetime

# Make sure the project folders are visible to Python
sys.path.insert(0, str(Path(__file__).parent))

from config.settings import config
from data.generate_claims import generate_dataset
from src.agents.field_extractor import extract_denial_context, format_context_for_llm
from src.agents.graph import analyze_batch
from src.matching.pattern_matcher import HistoricalPatternMatcher
from src.clustering.batch_engine import DenialClusterEngine
from evaluation.evaluator import evaluate_results, print_report, save_report


# Where we save all our reports
OUTPUT_DIR = Path(__file__).parent / "data" / "synthetic"
CLAIMS_FILE = OUTPUT_DIR / "claims_dataset.json"
RESULTS_FILE = OUTPUT_DIR / "analysis_results.json"
PATTERNS_FILE = OUTPUT_DIR / "pattern_match_results.json"
CLUSTERS_FILE = OUTPUT_DIR / "cluster_report.json"
EVAL_FILE = OUTPUT_DIR / "evaluation_report.json"


def print_banner() -> None:
    """Just a cool ASCII banner to show the app is starting."""
    print("""
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║     ██████╗██╗      █████╗ ██╗███╗   ███╗██╗ ██████╗        ║
║    ██╔════╝██║     ██╔══██╗██║████╗ ████║██║██╔═══██╗       ║
║    ██║     ██║     ███████║██║██╔████╔██║██║██║   ██║       ║
║    ██║     ██║     ██╔══██║██║██║╚██╔╝██║██║██║▄▄ ██║       ║
║    ╚██████╗███████╗██║  ██║██║██║ ╚═╝ ██║██║╚██████╔╝       ║
║     ╚═════╝╚══════╝╚═╝  ╚═╝╚═╝╚═╝   ╚═╝╚═╝ ╚══▀▀═╝       ║
║                                                              ║
║        AI-Powered Claim Denial Intelligence System           ║
║                    Gabeo AI Assignment                       ║
╚══════════════════════════════════════════════════════════════╝
    """)


def step_generate_data() -> list[dict]:
    """Creates a fresh batch of synthetic claims for us to work with."""
    print("\n" + "=" * 60)
    print("  STEP 1: Creating Synthetic Claims")
    print("=" * 60)
    
    claims = generate_dataset(str(CLAIMS_FILE))
    return claims


def step_analyze_claims(claims: list[dict]) -> list[dict]:
    """Runs the LangGraph AI pipeline to analyze the denied claims."""
    print("\n" + "=" * 60)
    print("  STEP 2: Running AI Analysis (Root Cause & Recoverability)")
    print("=" * 60)
    
    start = time.time()
    results = analyze_batch(claims, verbose=True)
    elapsed = time.time() - start
    
    print(f"\n  Finished in {elapsed:.1f}s")
    
    # Save the AI's findings
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"  Results saved to: {RESULTS_FILE}")
    
    return results


def step_pattern_matching(claims: list[dict], results: list[dict]) -> list[dict]:
    """Finds historical claims that look similar to the current ones."""
    print("\n" + "=" * 60)
    print("  STEP 3: Finding Historical Patterns (Vector Search)")
    print("=" * 60)
    
    matcher = HistoricalPatternMatcher()
    matcher.build_index(claims)
    
    denied_claims = [c for c in claims if c.get("edi_835", {}).get("claim_status") == "denied"]
    
    pattern_results = []
    for i, claim in enumerate(denied_claims, 1):
        claim_id = claim.get("claim_id", f"Claim-{i}")
        print(f"  [{i}/{len(denied_claims)}] Matching {claim_id}...", end=" ")
        
        # We look for claims that were successfully paid in the past
        match_result = matcher.find_similar(claim, top_k=config.top_k_similar)
        pattern_results.append(match_result)
        
        paid_count = len(match_result["similar_paid_claims"])
        print(f"✓ Found {paid_count} similar paid claims")
    
    # Save the matches
    with open(PATTERNS_FILE, "w") as f:
        json.dump(pattern_results, f, indent=2)
    
    # We add these matches into our analysis results for a complete report
    pattern_lookup = {p["query_claim_id"]: p for p in pattern_results}
    for result in results:
        cid = result.get("claim_id", "")
        if cid in pattern_lookup:
            result["similar_claims"] = pattern_lookup[cid].get("similar_paid_claims", [])
    
    return pattern_results


def step_clustering(claims: list[dict], results: list[dict]) -> dict:
    """Groups denials into clusters to see the 'Big Picture'."""
    print("\n" + "=" * 60)
    print("  STEP 4: Grouping Similar Denials (Clustering)")
    print("=" * 60)
    
    denied_claims = [c for c in claims if c.get("edi_835", {}).get("claim_status") == "denied"]
    
    engine = DenialClusterEngine()
    report = engine.cluster_and_report(denied_claims, results)
    
    print(f"\n  Found {report['num_clusters']} main denial groups.")
    print(f"  Total Money Denied: ${report['total_denied_amount']:,.2f}")
    
    # Print a quick summary of each group
    for cluster in report["clusters"]:
        print(f"\n  Group {cluster['cluster_id']}: {cluster['label']}")
        print(f"    Claims: {cluster['claim_count']} | Value: ${cluster['total_denied_amount']:,.2f}")
    
    # Save the cluster report
    with open(CLUSTERS_FILE, "w") as f:
        json.dump(report, f, indent=2)
    
    return report


def step_evaluate(claims: list[dict], results: list[dict]) -> dict:
    """Compares the AI's verdicts against the known correct answers."""
    print("\n" + "=" * 60)
    print("  STEP 5: Checking the AI's Accuracy")
    print("=" * 60)
    
    report = evaluate_results(claims, results)
    print_report(report)
    save_report(report, str(EVAL_FILE))
    
    return report


def main() -> None:
    """Runs the whole show."""
    parser = argparse.ArgumentParser(description="ClaimIQ — Denial Intelligence")
    parser.add_argument("--generate-only", action="store_true", help="Just generate data, don't run AI")
    parser.add_argument("--skip-llm", action="store_true", help="Skip the AI part to save quota")
    args = parser.parse_args()
    
    print_banner()
    
    # Make sure we have an API key before starting the AI part
    if not args.generate_only and not args.skip_llm:
        if not config.llm.api_key:
            print("\n  ⚠️  No API key found! Please set GOOGLE_API_KEY in your terminal.\n")
            sys.exit(1)
    
    # Step 1: Get the data ready
    if CLAIMS_FILE.exists() and not args.generate_only:
        print(f"\n  Using existing data from {CLAIMS_FILE.name}")
        with open(CLAIMS_FILE) as f:
            claims = json.load(f)
    else:
        claims = step_generate_data()
    
    if args.generate_only:
        print("\n  ✅ Data is ready. Exiting.")
        return
    
    # Step 2: The AI Analysis
    if args.skip_llm:
        print("\n  ⏭️  Skipping AI analysis.")
        results = []
    else:
        results = step_analyze_claims(claims)
    
    # Step 3 & 4: Intelligent Patterns & Grouping
    step_pattern_matching(claims, results)
    step_clustering(claims, results)
    
    # Step 5: How well did we do?
    if results:
        step_evaluate(claims, results)
    
    print("\n" + "=" * 60)
    print("  🎉 All Done! Check the /data folder for your reports.")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
