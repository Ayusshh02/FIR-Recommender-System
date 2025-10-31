# 🚀 Hybrid FIR Classification System

An advanced Django-based FIR (First Information Report) classification system that uses a sophisticated hybrid machine learning approach for intelligent IPC (Indian Penal Code) section prediction.

## 🌟 Features

- **🤖 Hybrid ML Architecture**: Combines 5 different ML approaches for superior accuracy
- **📊 Multi-Model Ensemble**: TF-IDF+SVM, Random Forest, Sentence-BERT, and Legal Keywords
- **🎯 Intelligent Predictions**: Weighted ensemble predictions with confidence scoring
- **📱 Modern UI**: Beautiful, responsive interface with detailed prediction analysis
- **📈 Advanced Analytics**: Comprehensive performance monitoring and user query tracking
- **🔌 API Support**: RESTful API endpoints for seamless integration
- **⚡ Optimized Performance**: Fast inference with pre-computed embeddings and caching

## 🧠 Hybrid Model Architecture

### 🔧 Model Components:
1. **TF-IDF + SVM** (40% weight): Traditional text classification with Support Vector Machine
2. **Random Forest** (20% weight): Ensemble learning for robust predictions
3. **Sentence-BERT** (30% weight): Semantic similarity using transformer embeddings
4. **Legal Keywords** (10% weight): Domain-specific legal term matching
5. **Ensemble Combiner**: Weighted voting system for final predictions

### ✅ Advantages Over Single Models:
- ✅ **Higher Accuracy**: Multiple approaches capture different aspects of legal text
- ✅ **Robust Predictions**: Reduces overfitting and improves generalization
- ✅ **Confidence Scoring**: Multiple model consensus provides reliable confidence
- ✅ **Semantic Understanding**: Captures both keyword matching and contextual meaning
- ✅ **Legal Domain Focus**: Specialized keyword matching for legal terminology
- ✅ **Fault Tolerance**: If one model fails, others provide backup predictions

## 📋 Requirements

- Python 3.8+
- Django 5.2.4
- PyTorch 2.0+
- Transformers 4.30+
- 4GB+ RAM (recommended for model training)
- CUDA support (optional, for faster training)

## 🛠️ Quick Setup

### Method 1: Quick Start (Recommended)

1. **Navigate to your project directory**:
   ```bash
   cd "C:\Users\ayush\Python project"
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up Database**:
   ```bash
   python manage.py makemigrations
   python manage.py migrate
   ```

4. **Start the Server** (Model already trained!):
   ```bash
   python manage.py runserver
   ```
   
   ✅ Your hybrid model (`hybrid_fir_model.pkl`) is already trained and ready!

### Method 2: Advanced Training

1. **Enhanced Hybrid Training** (optional - for retraining):
   ```bash
   python train_hybrid_enhanced.py
   ```
   ⏱️ *This may take 20-45 minutes depending on your hardware*

2. **Performance Monitoring**:
   ```bash
   python hybrid_model_monitor.py
   ```

3. **Create Superuser** (optional):
   ```bash
   python manage.py createsuperuser
   ```

## 🎯 Usage

### Web Interface

1. **Home Page**: `http://127.0.0.1:8000/`
2. **Prediction Page**: `http://127.0.0.1:8000/predict/`
3. **Admin Panel**: `http://127.0.0.1:8000/admin/`

### API Endpoints

#### Predict API
```bash
curl -X POST http://127.0.0.1:8000/api/predict/ \
  -H "Content-Type: application/json" \
  -d '{"text": "theft of mobile phone from house"}'
```

#### Model Status
```bash
curl http://127.0.0.1:8000/api/model-status/
```

### Example Predictions

Try these test cases:

1. **Theft**: "Someone stole my mobile phone from my house"
2. **Assault**: "A person hit me with a stick causing injury"
3. **Fraud**: "I was cheated in a business transaction with fake documents"
4. **Bribery**: "Government official asked for money to approve my license"

## 📊 Understanding Results

### Prediction Interface

The new interface shows:

- **🎯 Primary Prediction**: Most likely IPC code with confidence
- **📊 Confidence Score**: Visual indicator (High/Medium/Low)
- **🔄 Alternative Predictions**: Top 5 possible matches
- **ℹ️ Model Information**: Technical details about the model

### Confidence Levels

- **🟢 High (80%+)**: Very confident prediction
- **🟡 Medium (60-80%)**: Moderately confident
- **🔴 Low (<60%)**: Less confident, consider alternatives

## 📁 Project Structure

```
C:\Users\ayush\Python project\
├── 📄 manage.py                      # Django management
├── 📄 requirements.txt               # Dependencies
├── 📄 train_hybrid_enhanced.py      # Enhanced hybrid training
├── 📄 hybrid_model_monitor.py       # Performance monitoring
├── 📄 data_preprocessing.py          # Data preparation
├── 📄 final ipc section - Sheet1.csv    # Dataset
├── 📄 hybrid_fir_model.pkl           # Trained hybrid model
├── 📁 fir_site/                      # Django project
│   ├── settings.py
│   ├── urls.py
│   └── ...
├── 📁 recommender/                   # Main app
│   ├── models.py                     # Database models
│   ├── views.py                      # Web views
│   ├── hybrid_model.py               # Hybrid model implementation
│   ├── hybrid_service.py             # Model service wrapper
│   ├── templates/                    # HTML templates
│   └── ...
└── 📁 venv/                          # Virtual environment
```

## 🔧 Configuration

### Hybrid Model Settings

Edit `recommender/hybrid_model.py` to adjust:
- **Ensemble Weights**: TF-IDF (40%), RF (20%), Sentence-BERT (30%), Keywords (10%)
- **SVM Parameters**: C=10, kernel='rbf', gamma='scale'
- **Random Forest**: n_estimators=200, max_depth=None
- **TF-IDF**: max_features=5000, ngram_range=(1,3)

### Training Settings

Edit `train_hybrid_enhanced.py` to change:
- **Cross-validation Folds**: Default 5-fold CV
- **Class Balance**: min_samples_per_class=2, max_samples_per_class=50
- **Test Split**: train/test ratio (default: 80/20)

## 🧪 Testing

### Test Hybrid Model
```bash
# Test current model performance
python hybrid_model_monitor.py

# Train with enhanced features
python train_hybrid_enhanced.py

# Test individual predictions
python -c "from recommender.hybrid_service import predict_fir_case; print(predict_fir_case('theft of mobile phone'))"
```

### Test Django Functionality
```bash
# Run Django tests
python manage.py test

# Check model status
curl http://127.0.0.1:8000/api/model-status/
```

## 📈 Performance Monitoring

The system tracks:
- **User Queries**: All prediction requests
- **Model Performance**: Accuracy, precision, recall
- **Confidence Distributions**: Prediction reliability stats

Access analytics via Django admin at `/admin/`

## 😨 Troubleshooting

### Common Issues

1. **"Hybrid model not found" Error**:
   ```bash
   python train_hybrid_enhanced.py  # Retrain the hybrid model
   ```

2. **Memory Issues During Training**:
   - Reduce `max_samples_per_class` in training script
   - Use fewer cross-validation folds
   - Close other applications to free RAM

3. **Slow Predictions**:
   - Model is cached after first load
   - Sentence-BERT embeddings are pre-computed
   - Consider reducing ensemble components if needed

4. **Import Errors**:
   ```bash
   pip install -r requirements.txt  # Reinstall dependencies
   ```

5. **Low Confidence Scores**:
   - Check if your query is similar to training data
   - Try rephrasing with legal terminology
   - Consider retraining with more diverse data

### Get Help

- **Check Logs**: Django logs show detailed error information
- **Model Status**: Visit `/api/model-status/` for diagnostics
- **Performance Report**: Run `python hybrid_model_monitor.py`
- **Admin Panel**: Check database entries for issues

## 📚 Technical Details

### Hybrid Model Architecture
- **TF-IDF Vectorizer**: 5000 features, 1-3 grams, English stopwords
- **SVM Classifier**: RBF kernel, C=10, probability enabled
- **Random Forest**: 200 estimators, unlimited depth
- **Sentence-BERT**: 'all-MiniLM-L6-v2' for semantic embeddings
- **Legal Keywords**: Domain-specific term extraction and matching
- **Ensemble Combiner**: Weighted voting with confidence aggregation

### Performance Benefits
- **Accuracy**: Combines strengths of multiple approaches
- **Robustness**: Reduces single-model limitations
- **Confidence**: Multi-model consensus for reliability
- **Speed**: Pre-computed embeddings and optimized inference
- **Scalability**: Handles 400+ IPC codes efficiently

### Model Training Process
1. **Data Preprocessing**: Text cleaning and normalization
2. **Feature Engineering**: TF-IDF vectors and legal keywords
3. **Embedding Generation**: Sentence-BERT semantic vectors
4. **Model Training**: SVM and Random Forest fitting
5. **Ensemble Optimization**: Weight tuning and validation
6. **Performance Evaluation**: Cross-validation and metrics

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Add comprehensive tests for new functionality
4. Update documentation as needed
5. Submit pull request with detailed description

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🎉 Congratulations!

You now have a state-of-the-art FIR classification system powered by a sophisticated hybrid ML approach! 

**🎆 Key Achievements:**
- 🤖 **5-Model Hybrid System**: TF-IDF+SVM, Random Forest, Sentence-BERT, Legal Keywords
- 🎯 **Superior Accuracy**: Multi-approach ensemble for robust predictions
- 📊 **Confidence Scoring**: Reliable prediction confidence from model consensus
- 🔄 **Top-K Predictions**: Alternative suggestions for comprehensive analysis
- 📱 **Modern Interface**: Beautiful web UI with detailed prediction insights
- 📈 **Advanced Analytics**: Performance monitoring and user query tracking
- ⚡ **Optimized Performance**: Fast inference with pre-computed embeddings

**🚀 Next Steps:**
1. **Monitor Performance**: Use `python hybrid_model_monitor.py` regularly
2. **Fine-tune Weights**: Adjust ensemble weights based on your data
3. **Add More Data**: Expand training set for better coverage
4. **Deploy to Production**: Set up on your production server
5. **Collect Feedback**: Use real user queries to improve the model

**📊 Current Model Stats:**
- 🏷️ **440 IPC Codes** supported
- ⚙️ **5 ML Components** working together
- 📈 **Weighted Ensemble** for optimal predictions
- 🚀 **Production Ready** with Django integration

---

**Happy Classifying! 🚀** 
*Your hybrid FIR classification system is ready to serve justice with AI precision!*
