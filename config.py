"""
APTS Configuration Manager
Centralized configuration with environment variable fallbacks
"""
import os
from dataclasses import dataclass
from typing import Dict, Any, Optional
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

@dataclass
class ExchangeConfig:
    """Exchange API configuration with validation"""
    name: str = "binance"
    api_key: Optional[str] = None
    api_secret: Optional[str] = None
    testnet: bool = True
    rate_limit: int = 1200  # requests per minute
    timeout: int = 30000  # milliseconds
    
    def __post_init__(self):
        self.api_key = os.getenv(f"{self.name.upper()}_API_KEY", self.api_key)
        self.api_secret = os.getenv(f"{self.name.upper()}_API_SECRET", self.api_secret)
        
        if not self.api_key and not self.testnet:
            logger.warning(f"No API key found for {self.name}, using testnet mode")
            self.testnet = True

@dataclass
class ModelConfig:
    """ML model configuration"""
    base_models: Dict[str, Any] = None
    retrain_interval: int = 86400  # seconds
    ensemble_size: int = 5
    prediction_horizon: int = 60  # minutes
    confidence_threshold: float = 0.65
    
    def __post_init__(self):
        if self.base_models is None:
            self.base_models = {
                "lgbm": {"n_estimators": 100, "learning_rate": 0.1},
                "xgb": {"max_depth": 6, "n_estimators": 100},
                "rnn": {"units": 64, "dropout": 0.2}
            }

@dataclass  
class RiskConfig:
    """Risk management configuration"""
    max_position_size: float = 0.1  # 10% of portfolio
    max_daily_loss: float = 0.02  # 2%
    stop_loss_pct: float = 0.015  # 1.5%
    take_profit_pct: float = 0.03  # 3%
    max_leverage: int = 3
    cooldown_after_loss: int = 300  # seconds

class APTSConfig:
    """Main configuration manager"""
    
    def __init__(self, config_path: Optional[str] = None):
        self.config_path = config_path or "config/apts_config.json"
        self.exchange = ExchangeConfig()
        self.model = ModelConfig()
        self.risk = RiskConfig()
        self.firebase_config = self._load_firebase_config()
        self._validate_config()
        
    def _load_firebase_config(self) -> Dict[str, str]:
        """Load Firebase configuration from environment"""
        return {
            "credential_path": os.getenv("FIREBASE_CREDENTIAL_PATH", "config/firebase_credentials.json"),
            "project_id": os.getenv("FIREBASE_PROJECT_ID"),
            "database_url": os.getenv("FIREBASE_DATABASE_URL")
        }
    
    def _validate_config(self) -> None:
        """Validate all configuration parameters"""
        if not self.firebase_config["project_id"]:
            logger.error("FIREBASE_PROJECT_ID not set in environment")
            raise ValueError("Firebase project ID required")
        
        if self.model.confidence_threshold < 0 or self.model.confidence_threshold > 1:
            raise ValueError("confidence_threshold must be between 0 and 1")
            
        if self.risk.max_position_size <= 0 or self.risk.max_position_size > 1:
            raise ValueError("max_position_size must be between 0 and 1")
    
    def save(self, path: Optional[str] = None) -> None:
        """Save configuration to JSON file"""
        save_path = path or self.config_path
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        
        config_dict = {
            "exchange": self.exchange.__dict__,
            "model": self.model.__dict__,
            "risk": self.risk.__dict__,
            "firebase": self.firebase_config
        }
        
        with open(save_path, 'w') as f:
            json.dump(config_dict, f, indent=2)
        logger.info(f"Configuration saved to {save_path}")
    
    @classmethod
    def load(cls, path: str) -> 'APTSConfig':
        """Load configuration from JSON file"""
        if not Path(path).exists():
            logger.warning(f"Config file {path} not found, using defaults")
            return cls()
            
        with open(path, 'r') as f:
            data = json.load(f)
        
        config = cls(path)
        config.exchange = ExchangeConfig(**data.get("exchange", {}))
        config.model = ModelConfig(**data.get("model", {}))
        config.risk = RiskConfig(**data.get("risk", {}))
        config.firebase_config = data.get("firebase", {})
        
        return config