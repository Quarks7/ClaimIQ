"""
ClaimIQ — Project Settings

This file handles all our configuration, like API keys and model choices.
We use a .env file to store sensitive stuff so we don't accidentally leak
any keys in the code. 

If you want to change the AI model or adjust the 'temperature' (creativity),
this is the place to do it.
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from dotenv import load_dotenv

# Find our .env file in the main project folder
_project_root = Path(__file__).parent.parent
load_dotenv(_project_root / ".env")

# ============================================
# Folder Paths (helping the app find its files)
# ============================================
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SCHEMAS_DIR = DATA_DIR / "schemas"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
CONFIG_DIR = PROJECT_ROOT / "config"
PROMPTS_FILE = CONFIG_DIR / "prompts.yaml"


@dataclass
class LLMConfig:
    """Settings for the AI (Large Language Model).
    
    We default to Google Gemini Flash because it's fast, accurate, 
    and has a generous free tier for developers.
    """
    provider: str = os.getenv("LLM_PROVIDER", "google")
    model_name: str = os.getenv("LLM_MODEL", "gemini-flash-latest")
    
    # We pull the API key from the environment variable GOOGLE_API_KEY
    api_key: str = os.getenv("GOOGLE_API_KEY", "AIzaSyCAUC3jak4nHg3Qg6xDlSgJKIYUazaefBg")
    
    # Low temperature (0.1) means the AI will be more consistent and 'strictly professional'
    temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    max_retries: int = int(os.getenv("LLM_MAX_RETRIES", "3"))
    request_delay: float = float(os.getenv("LLM_REQUEST_DELAY", "6.0"))


@dataclass
class EmbeddingConfig:
    """Settings for our 'Search Brain' (FAISS).
    
    We use MiniLM because it's tiny (only 80MB) and runs entirely on your 
    computer without needing an internet connection or an expensive API.
    """
    model_name: str = "all-MiniLM-L6-v2"
    embedding_dim: int = 384


@dataclass
class ClusteringConfig:
    """Settings for how we group claims together."""
    min_clusters: int = 2
    max_clusters: int = 8
    random_state: int = 42


@dataclass
class AppConfig:
    """The main configuration object used by the rest of the app."""
    llm: LLMConfig = field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    clustering: ClusteringConfig = field(default_factory=ClusteringConfig)
    
    # How many claims should we generate for the demo?
    synthetic_claim_count: int = 35
    
    # How many 'similar' past claims should we look for?
    top_k_similar: int = 5
    
    verbose: bool = os.getenv("VERBOSE", "true").lower() == "true"


# We create one instance of this config and share it everywhere.
config = AppConfig()
