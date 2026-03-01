from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('check/', views.check_face, name='check_face'),
    path('check-frame/', views.check_frame, name='check_frame'),
    path('dataset/', views.dataset_info, name='dataset_info'),
    path('reload-dataset/', views.reload_dataset, name='reload_dataset'),
]