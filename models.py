# models.py
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ResNet50_Weights, DenseNet121_Weights

class MedicalImageClassifier(nn.Module):
    def __init__(self, model_name='resnet50', num_classes=3, pretrained=True):
        super(MedicalImageClassifier, self).__init__()
        
        self.model_name = model_name
        
        if model_name == 'resnet50':
            self.backbone = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
            
        elif model_name == 'densenet121':
            self.backbone = models.densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
            num_features = self.backbone.classifier.in_features
            self.backbone.classifier = nn.Identity()
            
        elif model_name == 'efficientnet':
            self.backbone = models.efficientnet_b0(pretrained=pretrained)
            num_features = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Identity()
        
        # Custom classifier head
        self.classifier = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, x):
        features = self.backbone(x)
        output = self.classifier(features)
        return output
    
    def get_features(self, x):
        """Extract features for XAI analysis"""
        return self.backbone(x)

# Advanced: Attention-based Model
class AttentionMedicalClassifier(nn.Module):
    def __init__(self, num_classes=3):
        super(AttentionMedicalClassifier, self).__init__()
        
        self.backbone = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        
        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Linear(num_features, 256),
            nn.Tanh(),
            nn.Linear(256, 1)
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )
        
    def forward(self, x):
        features = self.backbone(x)
        
        # Apply attention
        attention_weights = torch.softmax(self.attention(features), dim=1)
        attended_features = features * attention_weights
        
        output = self.classifier(attended_features)
        return output, attention_weights

# Usage
model = MedicalImageClassifier(model_name='resnet50', num_classes=4)
print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")