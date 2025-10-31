import logging
from django.shortcuts import render, redirect
from django.views.decorators.csrf import csrf_exempt
from django.contrib import messages
from django.http import JsonResponse
from django.views.decorators.http import require_http_methods
from .hybrid_service import predict_fir_case, predict_fir_case_top_k, get_hybrid_service
from .models import UserQuery, IPCCode
from django.utils import timezone

logger = logging.getLogger(__name__)

def home(request):
    """Home page view"""
    return render(request, 'recommender/home.html')

def about(request):
    """About page view"""
    return render(request, 'recommender/about.html')

def contact(request):
    """Contact page view"""
    return render(request, 'recommender/contact.html')

def get_client_ip(request):
    """Get client IP address"""
    x_forwarded_for = request.META.get('HTTP_X_FORWARDED_FOR')
    if x_forwarded_for:
        ip = x_forwarded_for.split(',')[0]
    else:
        ip = request.META.get('REMOTE_ADDR')
    return ip

@csrf_exempt
@require_http_methods(["GET", "POST"])
def predict(request):
    """Main prediction view using Hybrid ML model"""
    
    if request.method == 'POST':
        user_input = request.POST.get('user_input', '').strip()
        
        if not user_input:
            messages.error(request, 'Please enter a valid FIR case description.')
            return render(request, 'recommender/predict.html', {'error': 'Please enter a valid description.'})
        
        try:
            # Get prediction from Hybrid ML model
            prediction_result = predict_fir_case(user_input)
            
            if prediction_result.get('error'):
                messages.error(request, f"Prediction failed: {prediction_result['error']}")
                return render(request, 'recommender/predict.html', {
                    'error': prediction_result['error'],
                    'user_input': user_input
                })
            
            # Get top-k predictions for additional recommendations
            top_predictions = predict_fir_case_top_k(user_input, k=5)
            
            # Add confidence percentage to each alternative prediction
            for pred in top_predictions:
                pred['confidence_percentage'] = round(pred['confidence'] * 100, 1)
            
            # Save the query to database for analytics
            try:
                # Try to get or create IPC code object
                ipc_code_obj = None
                if prediction_result['predicted_code'] != 'Unknown':
                    ipc_code_obj, created = IPCCode.objects.get_or_create(
                        code=prediction_result['predicted_code'],
                        defaults={'description': prediction_result['description']}
                    )
                
                # Save user query
                user_query = UserQuery.objects.create(
                    query_text=user_input,
                    predicted_ipc_code=ipc_code_obj,
                    confidence_score=prediction_result['confidence'],
                    user=request.user if request.user.is_authenticated else None,
                    session_key=request.session.session_key,
                    ip_address=get_client_ip(request),
                    user_agent=request.META.get('HTTP_USER_AGENT', '')
                )
                
                logger.info(f"Saved user query {user_query.id} with prediction {prediction_result['predicted_code']}")
                
            except Exception as e:
                logger.error(f"Error saving user query: {str(e)}")
                # Continue anyway, don't fail the prediction
            
            # Store prediction in session
            request.session['last_prediction'] = {
                'user_input': user_input,
                'prediction': prediction_result,
                'top_predictions': top_predictions,
                'timestamp': timezone.now().isoformat()
            }
            
            # Redirect to prevent form resubmission
            return redirect('predict')
            
        except Exception as e:
            logger.error(f"Error during prediction: {str(e)}")
            messages.error(request, 'An error occurred during prediction. Please try again.')
            return render(request, 'recommender/predict.html', {
                'error': 'An error occurred during prediction. Please try again.',
                'user_input': user_input
            })
    
    # GET request - show results if available
    prediction_data = request.session.pop('last_prediction', None)
    
    context = {}
    if prediction_data:
        context.update(prediction_data)
        
        # Add some additional context for better display
        if 'prediction' in prediction_data:
            pred = prediction_data['prediction']
            context['confidence_percentage'] = round(pred.get('confidence', 0) * 100, 2)
            context['confidence_class'] = get_confidence_class(pred.get('confidence', 0))
    
    # Get model info for display
    try:
        service = get_hybrid_service()
        model_info = service.get_model_info()
        context['model_info'] = model_info
    except Exception as e:
        logger.error(f"Error getting model info: {str(e)}")
        context['model_info'] = {'status': 'Error'}
    
    return render(request, 'recommender/predict.html', context)

@csrf_exempt
@require_http_methods(["POST"])
def predict_api(request):
    """API endpoint for predictions (JSON response)"""
    
    try:
        import json
        
        # Get input from POST data or JSON body
        if request.content_type == 'application/json':
            data = json.loads(request.body)
            user_input = data.get('text', '').strip()
        else:
            user_input = request.POST.get('text', '').strip()
        
        if not user_input:
            return JsonResponse({
                'error': 'No input text provided',
                'success': False
            }, status=400)
        
        # Get prediction
        prediction_result = predict_fir_case(user_input)
        
        if prediction_result.get('error'):
            return JsonResponse({
                'error': prediction_result['error'],
                'success': False
            }, status=500)
        
        # Get top predictions
        k = int(request.POST.get('k', 3))  # Default to top 3
        top_predictions = predict_fir_case_top_k(user_input, k=k)
        
        response_data = {
            'success': True,
            'input_text': user_input,
            'prediction': prediction_result,
            'top_predictions': top_predictions,
            'confidence_percentage': round(prediction_result.get('confidence', 0) * 100, 2)
        }
        
        return JsonResponse(response_data)
        
    except Exception as e:
        logger.error(f"Error in predict_api: {str(e)}")
        return JsonResponse({
            'error': 'An error occurred during prediction',
            'success': False
        }, status=500)

def get_confidence_class(confidence):
    """Get CSS class based on confidence level"""
    if confidence >= 0.8:
        return 'high-confidence'
    elif confidence >= 0.6:
        return 'medium-confidence'
    else:
        return 'low-confidence'

def model_status(request):
    """View to check model status"""
    try:
        service = get_hybrid_service()
        model_info = service.get_model_info()
        
        return JsonResponse({
            'success': True,
            'model_info': model_info
        })
        
    except Exception as e:
        return JsonResponse({
            'success': False,
            'error': str(e)
        })
