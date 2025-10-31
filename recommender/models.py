from django.db import models
from django.contrib.auth.models import User
from django.utils import timezone

class IPCCode(models.Model):
    """Model to store IPC codes and their descriptions"""
    code = models.CharField(max_length=20, unique=True, verbose_name="IPC Code")
    description = models.TextField(verbose_name="Crime Description")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    
    class Meta:
        db_table = 'ipc_codes'
        verbose_name = 'IPC Code'
        verbose_name_plural = 'IPC Codes'
        ordering = ['code']
    
    def __str__(self):
        return f"{self.code}: {self.description[:50]}..."

class UserQuery(models.Model):
    """Model to store user queries and predictions for analytics"""
    query_text = models.TextField(verbose_name="User Query")
    predicted_ipc_code = models.ForeignKey(
        IPCCode, 
        on_delete=models.CASCADE, 
        null=True, 
        blank=True,
        verbose_name="Predicted IPC Code"
    )
    confidence_score = models.FloatField(
        null=True, 
        blank=True,
        verbose_name="Prediction Confidence"
    )
    user = models.ForeignKey(
        User, 
        on_delete=models.SET_NULL, 
        null=True, 
        blank=True,
        verbose_name="User"
    )
    session_key = models.CharField(
        max_length=40, 
        null=True, 
        blank=True,
        verbose_name="Session Key"
    )
    ip_address = models.GenericIPAddressField(
        null=True, 
        blank=True,
        verbose_name="IP Address"
    )
    user_agent = models.TextField(
        null=True, 
        blank=True,
        verbose_name="User Agent"
    )
    created_at = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        db_table = 'user_queries'
        verbose_name = 'User Query'
        verbose_name_plural = 'User Queries'
        ordering = ['-created_at']
    
    def __str__(self):
        return f"Query: {self.query_text[:50]}... -> {self.predicted_ipc_code}"

class ModelPerformance(models.Model):
    """Model to track model performance metrics"""
    model_version = models.CharField(max_length=50, verbose_name="Model Version")
    accuracy = models.FloatField(null=True, blank=True)
    precision = models.FloatField(null=True, blank=True)
    recall = models.FloatField(null=True, blank=True)
    f1_score = models.FloatField(null=True, blank=True)
    training_date = models.DateTimeField(verbose_name="Training Date")
    is_active = models.BooleanField(default=False, verbose_name="Is Active Model")
    notes = models.TextField(null=True, blank=True, verbose_name="Notes")
    created_at = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        db_table = 'model_performance'
        verbose_name = 'Model Performance'
        verbose_name_plural = 'Model Performance Records'
        ordering = ['-training_date']
    
    def __str__(self):
        return f"{self.model_version} - F1: {self.f1_score:.4f if self.f1_score else 'N/A'}"
