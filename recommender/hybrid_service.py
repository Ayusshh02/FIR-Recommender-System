import os
import logging
from typing import Dict, List
import threading
from django.conf import settings
from .hybrid_model import HybridFIRClassifier

logger = logging.getLogger(__name__)

class HybridFIRService:
    """Django service wrapper for the Hybrid FIR Classification model"""
    
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        """Singleton pattern to ensure only one model instance"""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        """Initialize the service"""
        if hasattr(self, 'initialized'):
            return
            
        self.model = None
        self.initialized = False
        
        # Load the model
        self.load_model()
    
    def load_model(self):
        """Load the trained hybrid model"""
        try:
            model_path = os.path.join(settings.BASE_DIR, 'hybrid_fir_model.pkl')
            
            if not os.path.exists(model_path):
                logger.error(f"Hybrid model not found at {model_path}. Please train the model first.")
                return False
            
            logger.info("Loading Hybrid FIR Classification model...")
            self.model = HybridFIRClassifier()
            
            if self.model.load_model(model_path):
                self.initialized = True
                logger.info("Hybrid FIR model loaded successfully")
                return True
            else:
                logger.error("Failed to load hybrid model")
                return False
                
        except Exception as e:
            logger.error(f"Error loading hybrid model: {str(e)}")
            return False
    
    def predict_single(self, text: str) -> Dict:
        """
        Predict IPC code for a single text input
        
        Args:
            text (str): Input text describing the FIR case
            
        Returns:
            Dict containing prediction results
        """
        
        if not self.initialized or not self.model:
            return {
                'error': 'Model not initialized. Please train the model first.',
                'predicted_code': None,
                'confidence': 0.0,
                'description': None
            }
        
        try:
            # Get prediction from hybrid model
            result = self.model.predict(text)
            
            if result.get('error'):
                return result
            
            return {
                'predicted_code': result['predicted_code'],
                'confidence': result['confidence'],
                'description': result['description'],
                'error': None
            }
            
        except Exception as e:
            logger.error(f"Error during prediction: {str(e)}")
            return {
                'error': f'Prediction failed: {str(e)}',
                'predicted_code': None,
                'confidence': 0.0,
                'description': None
            }
    
    def predict_top_k(self, text: str, k: int = 5) -> List[Dict]:
        """
        Get top-k predictions for a given text
        
        Args:
            text (str): Input text
            k (int): Number of top predictions to return
            
        Returns:
            List of dictionaries with top predictions
        """
        
        if not self.initialized or not self.model:
            return []
        
        try:
            result = self.model.predict(text, top_k=k)
            
            if result.get('error') or 'top_predictions' not in result:
                return []
            
            return result['top_predictions']
            
        except Exception as e:
            logger.error(f"Error during top-k prediction: {str(e)}")
            return []
    
    def get_model_info(self) -> Dict:
        """Get information about the loaded model"""
        
        if not self.initialized or not self.model:
            return {
                'status': 'Not initialized',
                'model_type': 'Hybrid (TF-IDF+SVM+SentenceBERT)',
                'num_labels': 0,
                'features': []
            }
        
        return {
            'status': 'Initialized',
            'model_type': 'Hybrid (TF-IDF+SVM+SentenceBERT)',
            'num_labels': len(self.model.ipc_data) if self.model.ipc_data is not None else 0,
            'features': [
                'TF-IDF Vectorization',
                'Support Vector Machine',
                'Random Forest',
                'Sentence-BERT Similarity',
                'Legal Keyword Matching'
            ]
        }
    
    def warm_up(self):
        """Warm up the model with sample predictions"""
        
        if not self.initialized or not self.model:
            return
        
        sample_texts = [
            "theft of mobile phone",
            "assault and battery",
            "fraud in business"
        ]
        
        logger.info("Warming up Hybrid FIR model...")
        for text in sample_texts:
            try:
                self.predict_single(text)
            except Exception as e:
                logger.warning(f"Error during warm-up: {str(e)}")
        
        logger.info("Hybrid model warm-up completed")


# Global instance
hybrid_service = HybridFIRService()

def get_hybrid_service() -> HybridFIRService:
    """Get the global hybrid service instance"""
    return hybrid_service

def predict_fir_case(text: str) -> Dict:
    """
    Convenience function for predicting FIR case classification
    
    Args:
        text (str): FIR case description
        
    Returns:
        Dict with prediction results
    """
    service = get_hybrid_service()
    return service.predict_single(text)

def predict_fir_case_top_k(text: str, k: int = 5) -> List[Dict]:
    """
    Convenience function for getting top-k predictions
    
    Args:
        text (str): FIR case description
        k (int): Number of top predictions
        
    Returns:
        List of top predictions
    """
    service = get_hybrid_service()
    return service.predict_top_k(text, k)
