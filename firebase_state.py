"""
Firebase State Manager
Real-time state persistence for APTS ecosystem
"""
import logging
from typing import Dict, Any, Optional, List
from datetime import datetime, timedelta
import json

try:
    import firebase_admin
    from firebase_admin import credentials, firestore
    from google.cloud.firestore_v1 import SERVER_TIMESTAMP
except ImportError:
    logging.error("firebase_admin not installed. Install with: pip install firebase-admin")
    raise

logger = logging.getLogger(__name__)

class FirebaseStateManager:
    """Firebase Firestore state manager for APTS"""
    
    def __init__(self, credential_path: str, project_id: str):
        """Initialize Firebase connection"""
        self.credential_path = credential_path
        self.project_id = project_id
        self.db = None
        self._initialize_firebase()
        
    def _initialize_firebase(self) -> None:
        """Initialize Firebase app and database connection"""
        try:
            if not firebase_admin