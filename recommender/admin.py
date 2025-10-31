from django.contrib import admin
from .models import IPCCode, UserQuery, ModelPerformance

@admin.register(IPCCode)
class IPCCodeAdmin(admin.ModelAdmin):
    list_display = ('code', 'description_short', 'created_at', 'updated_at')
    list_filter = ('created_at', 'updated_at')
    search_fields = ('code', 'description')
    ordering = ('code',)
    
    def description_short(self, obj):
        return obj.description[:100] + "..." if len(obj.description) > 100 else obj.description
    description_short.short_description = 'Description'

@admin.register(UserQuery)
class UserQueryAdmin(admin.ModelAdmin):
    list_display = ('query_short', 'predicted_ipc_code', 'confidence_score', 'created_at')
    list_filter = ('created_at', 'predicted_ipc_code', 'user')
    search_fields = ('query_text', 'predicted_ipc_code__code')
    ordering = ('-created_at',)
    readonly_fields = ('created_at',)
    
    def query_short(self, obj):
        return obj.query_text[:50] + "..." if len(obj.query_text) > 50 else obj.query_text
    query_short.short_description = 'Query'

@admin.register(ModelPerformance)
class ModelPerformanceAdmin(admin.ModelAdmin):
    list_display = ('model_version', 'f1_score', 'accuracy', 'precision', 'recall', 'is_active', 'training_date')
    list_filter = ('is_active', 'training_date')
    search_fields = ('model_version', 'notes')
    ordering = ('-training_date',)
    readonly_fields = ('created_at',)
