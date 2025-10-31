import pandas as pd
import numpy as np
import pickle
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sentence_transformers import SentenceTransformer
from scipy.spatial.distance import cosine
import re
import os
from collections import Counter

class HybridFIRClassifier:
    """
    Hybrid FIR Classification model combining:
    1. TF-IDF + SVM for keyword-based matching
    2. Sentence-BERT for semantic similarity
    3. Legal keyword matching for domain-specific terms
    """
    
    def __init__(self):
        self.tfidf_vectorizer = None
        self.svm_model = None
        self.rf_model = None
        self.sentence_model = None
        self.label_encoder = None
        self.ipc_data = None
        self.sentence_embeddings = None
        self.legal_keywords = {}
        self.is_trained = False
        
    def load_and_preprocess_data(self, csv_path='final ipc section - Sheet1.csv'):
        """Load and preprocess the FIR dataset"""
        
        print("📊 Loading and preprocessing data...")
        
        # Load CSV
        df = pd.read_csv(csv_path)
        print(f"Original dataset size: {len(df)}")
        
        # Clean data
        df['IPC Code'] = df['IPC Code'].str.strip()
        df['Crime Description'] = df['Crime Description'].apply(self._clean_text)
        
        # Remove duplicates
        df = df.drop_duplicates()
        print(f"After removing duplicates: {len(df)}")
        
        # Store all data for similarity search
        self.ipc_data = df.copy()
        
        # Create label encoder
        self.label_encoder = LabelEncoder()
        df['label'] = self.label_encoder.fit_transform(df['IPC Code'])
        
        # Build legal keyword dictionary
        self._build_legal_keywords(df)
        
        print(f"✅ Data preprocessing complete!")
        print(f"📋 Total IPC codes: {len(df['IPC Code'].unique())}")
        
        return df
    
    def _clean_text(self, text):
        """Clean and normalize text"""
        if pd.isna(text):
            return ""
        
        text = str(text).lower()
        # Keep legal terms and important punctuation
        text = re.sub(r'[^\w\s\.\-]', ' ', text)
        text = ' '.join(text.split())
        return text
    
    def _build_legal_keywords(self, df):
        """Build legal keyword mapping"""
        
        print("🔍 Building legal keyword dictionary...")
        
        # Common legal terms and their IPC associations
        for _, row in df.iterrows():
            code = row['IPC Code']
            description = row['Crime Description'].lower()
            
            # Extract important keywords from each description
            keywords = self._extract_keywords(description)
            
            for keyword in keywords:
                if keyword not in self.legal_keywords:
                    self.legal_keywords[keyword] = {}
                if code not in self.legal_keywords[keyword]:
                    self.legal_keywords[keyword][code] = 0
                self.legal_keywords[keyword][code] += 1
        
        print(f"📚 Built keyword dictionary with {len(self.legal_keywords)} terms")
    
    def _extract_keywords(self, text):
        """Extract important legal keywords"""
        
        # Legal terms that are important for classification
        legal_terms = [
            'theft', 'murder', 'assault', 'robbery', 'cheating', 'fraud',
            'bribery', 'kidnapping', 'rape', 'hurt', 'grievous', 'weapon',
            'death', 'injury', 'property', 'public', 'servant', 'government',
            'money', 'criminal', 'violence', 'threatening', 'extortion',
            'forgery', 'defamation', 'nuisance', 'conspiracy', 'sedition'
        ]
        
        words = text.split()
        keywords = []
        
        # Add exact legal terms
        for term in legal_terms:
            if term in text:
                keywords.append(term)
        
        # Add important nouns (longer words)
        for word in words:
            if len(word) > 4 and word.isalpha():
                keywords.append(word)
        
        return list(set(keywords))
    
    def train_models(self, df):
        """Train the hybrid model"""
        
        print("🤖 Training hybrid models...")
        
        texts = df['Crime Description'].tolist()
        labels = df['label'].tolist()
        codes = df['IPC Code'].tolist()
        
        # 1. Train TF-IDF + SVM
        print("📝 Training TF-IDF + SVM...")
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 3),  # Use 1-3 grams for better context
            stop_words='english',
            min_df=1,  # Keep rare terms for legal text
            max_df=0.95
        )
        
        X_tfidf = self.tfidf_vectorizer.fit_transform(texts)
        
        # Use SVM for better performance with high-dimensional data
        self.svm_model = SVC(
            kernel='rbf',
            probability=True,  # Enable probability estimation
            C=10,
            gamma='scale',
            random_state=42
        )
        
        # Also train Random Forest as backup
        self.rf_model = RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            random_state=42,
            n_jobs=-1
        )
        
        # Train models
        self.svm_model.fit(X_tfidf, labels)
        self.rf_model.fit(X_tfidf, labels)
        
        # 2. Load Sentence-BERT for semantic similarity
        print("🧠 Loading Sentence-BERT model...")
        try:
            self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
            
            # Pre-compute embeddings for all IPC descriptions
            print("💾 Pre-computing sentence embeddings...")
            self.sentence_embeddings = self.sentence_model.encode(texts)
            
        except Exception as e:
            print(f"⚠️ Could not load Sentence-BERT: {e}")
            print("📝 Will use TF-IDF + SVM only")
            self.sentence_model = None
        
        # 3. Evaluate models
        self._evaluate_models(X_tfidf, labels, texts)
        
        self.is_trained = True
        print("✅ Training completed!")
    
    def _evaluate_models(self, X_tfidf, labels, texts):
        """Evaluate model performance"""
        
        print("📊 Evaluating models...")
        
        # Split for evaluation
        X_train, X_test, y_train, y_test = train_test_split(
            X_tfidf, labels, test_size=0.2, random_state=42
        )
        
        # Train on subset and evaluate
        svm_temp = SVC(kernel='rbf', probability=True, C=10, gamma='scale')
        svm_temp.fit(X_train, y_train)
        
        rf_temp = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_temp.fit(X_train, y_train)
        
        # Predict
        svm_pred = svm_temp.predict(X_test)
        rf_pred = rf_temp.predict(X_test)
        
        svm_acc = accuracy_score(y_test, svm_pred)
        rf_acc = accuracy_score(y_test, rf_pred)
        
        print(f"📈 SVM Accuracy: {svm_acc:.3f}")
        print(f"📈 Random Forest Accuracy: {rf_acc:.3f}")
    
    def predict(self, query_text, top_k=5):
        """Make prediction using hybrid approach"""
        
        if not self.is_trained:
            return {
                'error': 'Model not trained yet',
                'predicted_code': None,
                'confidence': 0.0
            }
        
        query_clean = self._clean_text(query_text)
        results = []
        
        # 1. TF-IDF + SVM prediction
        tfidf_result = self._predict_tfidf_svm(query_clean)
        results.append(('tfidf_svm', tfidf_result, 0.4))  # 40% weight
        
        # 2. Random Forest prediction
        rf_result = self._predict_random_forest(query_clean)
        results.append(('random_forest', rf_result, 0.2))  # 20% weight
        
        # 3. Sentence similarity (if available)
        if self.sentence_model:
            sim_result = self._predict_sentence_similarity(query_clean, top_k=3)
            results.append(('sentence_sim', sim_result, 0.3))  # 30% weight
        
        # 4. Legal keyword matching
        keyword_result = self._predict_legal_keywords(query_clean, top_k=3)
        results.append(('keywords', keyword_result, 0.1))  # 10% weight
        
        # Combine results
        final_result = self._combine_predictions(results, top_k)
        
        return final_result
    
    def _predict_tfidf_svm(self, query):
        """Predict using TF-IDF + SVM"""
        
        query_tfidf = self.tfidf_vectorizer.transform([query])
        
        # Get probabilities
        probs = self.svm_model.predict_proba(query_tfidf)[0]
        pred_label = self.svm_model.predict(query_tfidf)[0]
        
        # Get top predictions
        top_indices = np.argsort(probs)[::-1]
        
        predictions = []
        for i, idx in enumerate(top_indices[:5]):
            code = self.label_encoder.inverse_transform([idx])[0]
            confidence = probs[idx]
            description = self.ipc_data[self.ipc_data['IPC Code'] == code]['Crime Description'].iloc[0]
            
            predictions.append({
                'predicted_code': code,
                'confidence': float(confidence),
                'description': description,
                'rank': i + 1
            })
        
        return predictions
    
    def _predict_random_forest(self, query):
        """Predict using Random Forest"""
        
        query_tfidf = self.tfidf_vectorizer.transform([query])
        
        # Get probabilities
        probs = self.rf_model.predict_proba(query_tfidf)[0]
        
        # Get top predictions
        top_indices = np.argsort(probs)[::-1]
        
        predictions = []
        for i, idx in enumerate(top_indices[:5]):
            code = self.label_encoder.inverse_transform([idx])[0]
            confidence = probs[idx]
            description = self.ipc_data[self.ipc_data['IPC Code'] == code]['Crime Description'].iloc[0]
            
            predictions.append({
                'predicted_code': code,
                'confidence': float(confidence),
                'description': description,
                'rank': i + 1
            })
        
        return predictions
    
    def _predict_sentence_similarity(self, query, top_k=5):
        """Predict using sentence similarity"""
        
        if not self.sentence_model:
            return []
        
        # Get query embedding
        query_embedding = self.sentence_model.encode([query])
        
        # Calculate similarities
        similarities = []
        for i, desc_embedding in enumerate(self.sentence_embeddings):
            similarity = 1 - cosine(query_embedding[0], desc_embedding)
            similarities.append((i, similarity))
        
        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        predictions = []
        for rank, (idx, similarity) in enumerate(similarities[:top_k]):
            code = self.ipc_data.iloc[idx]['IPC Code']
            description = self.ipc_data.iloc[idx]['Crime Description']
            
            predictions.append({
                'predicted_code': code,
                'confidence': float(similarity),
                'description': description,
                'rank': rank + 1
            })
        
        return predictions
    
    def _predict_legal_keywords(self, query, top_k=5):
        """Predict using legal keyword matching"""
        
        query_keywords = self._extract_keywords(query)
        code_scores = {}
        
        for keyword in query_keywords:
            if keyword in self.legal_keywords:
                for code, count in self.legal_keywords[keyword].items():
                    if code not in code_scores:
                        code_scores[code] = 0
                    code_scores[code] += count
        
        # Sort by score
        sorted_codes = sorted(code_scores.items(), key=lambda x: x[1], reverse=True)
        
        predictions = []
        total_score = sum(code_scores.values()) if code_scores else 1
        
        for rank, (code, score) in enumerate(sorted_codes[:top_k]):
            description = self.ipc_data[self.ipc_data['IPC Code'] == code]['Crime Description'].iloc[0]
            confidence = score / total_score
            
            predictions.append({
                'predicted_code': code,
                'confidence': float(confidence),
                'description': description,
                'rank': rank + 1
            })
        
        return predictions
    
    def _combine_predictions(self, results, top_k):
        """Combine predictions from different models"""
        
        combined_scores = {}
        
        for model_name, predictions, weight in results:
            for pred in predictions:
                code = pred['predicted_code']
                confidence = pred['confidence'] * weight
                
                if code not in combined_scores:
                    combined_scores[code] = {
                        'score': 0,
                        'description': pred['description'],
                        'count': 0
                    }
                
                combined_scores[code]['score'] += confidence
                combined_scores[code]['count'] += 1
        
        # Sort by combined score
        sorted_results = sorted(
            combined_scores.items(), 
            key=lambda x: x[1]['score'], 
            reverse=True
        )
        
        # Format final results
        final_predictions = []
        for rank, (code, data) in enumerate(sorted_results[:top_k]):
            final_predictions.append({
                'predicted_code': code,
                'confidence': float(data['score']),
                'description': data['description'],
                'rank': rank + 1,
                'model_consensus': data['count']  # How many models agreed
            })
        
        if final_predictions:
            return {
                'predicted_code': final_predictions[0]['predicted_code'],
                'confidence': final_predictions[0]['confidence'],
                'description': final_predictions[0]['description'],
                'top_predictions': final_predictions,
                'error': None
            }
        else:
            return {
                'error': 'No predictions available',
                'predicted_code': 'Unknown',
                'confidence': 0.0
            }
    
    def save_model(self, path='hybrid_fir_model.pkl'):
        """Save the trained model"""
        
        model_data = {
            'tfidf_vectorizer': self.tfidf_vectorizer,
            'svm_model': self.svm_model,
            'rf_model': self.rf_model,
            'label_encoder': self.label_encoder,
            'ipc_data': self.ipc_data,
            'sentence_embeddings': self.sentence_embeddings,
            'legal_keywords': self.legal_keywords,
            'is_trained': self.is_trained
        }
        
        with open(path, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"💾 Model saved to {path}")
    
    def load_model(self, path='hybrid_fir_model.pkl'):
        """Load a trained model"""
        
        if not os.path.exists(path):
            return False
        
        try:
            with open(path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.tfidf_vectorizer = model_data['tfidf_vectorizer']
            self.svm_model = model_data['svm_model']
            self.rf_model = model_data['rf_model']
            self.label_encoder = model_data['label_encoder']
            self.ipc_data = model_data['ipc_data']
            self.sentence_embeddings = model_data['sentence_embeddings']
            self.legal_keywords = model_data['legal_keywords']
            self.is_trained = model_data['is_trained']
            
            # Try to reload sentence transformer
            try:
                self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
            except:
                self.sentence_model = None
            
            print(f"✅ Model loaded from {path}")
            return True
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return False

def train_hybrid_model():
    """Train the hybrid model"""
    
    print("🚀 Training Hybrid FIR Classification Model")
    print("=" * 60)
    
    # Initialize model
    model = HybridFIRClassifier()
    
    # Load and preprocess data
    df = model.load_and_preprocess_data()
    
    # Train models
    model.train_models(df)
    
    # Save model
    model.save_model()
    
    # Test predictions
    test_cases = [
        "theft of mobile phone from house",
        "assault and battery causing hurt to person",
        "cheating in business transaction with fake documents", 
        "murder with sharp weapon",
        "bribery of government official for license",
        "kidnapping of child for ransom"
    ]
    
    print("\n🧪 Testing predictions:")
    print("=" * 80)
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n🔍 Test Case {i}: {test_case}")
        result = model.predict(test_case)
        
        if result.get('error'):
            print(f"❌ Error: {result['error']}")
        else:
            print(f"🎯 Predicted: {result['predicted_code']}")
            print(f"📊 Confidence: {result['confidence']:.3f}")
            print(f"📝 Description: {result['description'][:80]}...")
            
            if 'top_predictions' in result:
                print(f"🔄 Alternatives:")
                for alt in result['top_predictions'][1:3]:  # Show top 2 alternatives
                    print(f"   • {alt['predicted_code']} ({alt['confidence']:.3f})")
    
    print(f"\n🎉 Hybrid model training completed!")
    print(f"💾 Model saved as 'hybrid_fir_model.pkl'")
    
    return model

if __name__ == "__main__":
    train_hybrid_model()
