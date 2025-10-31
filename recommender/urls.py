from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('predict/', views.predict, name='predict'),
    path('api/predict/', views.predict_api, name='predict_api'),
    path('api/model-status/', views.model_status, name='model_status'),
    path('about/', views.about, name='about'),
    path('contact/', views.contact, name='contact'),
]
