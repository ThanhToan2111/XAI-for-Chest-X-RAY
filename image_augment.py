# image_augmentation.py
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision.models import vgg19, VGG19_Weights
import numpy as np

class MedicalImageAugmenter:
    """Generate augmented medical images"""
    
    def __init__(self):
        # Load VGG for style transfer
        self.vgg = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features.eval()
        
    def augment_with_variations(self, image, num_variations=5):
        """Generate variations of input image"""
        
        augmented_images = []
        
        for i in range(num_variations):
            # Apply different augmentation techniques
            aug_img = self._apply_random_augmentation(image, intensity=i/num_variations)
            augmented_images.append(aug_img)
        
        return augmented_images
    
    def _apply_random_augmentation(self, image, intensity=0.5):
        """Apply random augmentation"""
        
        # Convert to tensor if needed
        if isinstance(image, np.ndarray):
            image = torch.from_numpy(image).float()
        
        # Random transformations
        transforms_list = [
            transforms.RandomAffine(degrees=15 * intensity, translate=(0.1, 0.1)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2 * intensity, contrast=0.2 * intensity),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))
        ]
        
        # Apply random transform
        aug_transform = transforms.RandomChoice(transforms_list)
        augmented = aug_transform(image)
        
        return augmented
    
    def generate_counterfactual(self, image, source_class, target_class):
        """
        Simple counterfactual: Apply style that resembles target class
        (This is a simplified version - full implementation would use GAN/Diffusion)
        """
        
        # Define style adjustments for each class
        style_adjustments = {
            'COVID-19': {'brightness': 0.9, 'contrast': 1.2, 'blur': 0.5},
            'Pneumonia': {'brightness': 0.85, 'contrast': 1.3, 'blur': 0.7},
            'Normal': {'brightness': 1.0, 'contrast': 1.0, 'blur': 0.0},
            'Lung Opacity': {'brightness': 0.8, 'contrast': 1.1, 'blur': 0.6}
        }
        
        target_style = style_adjustments.get(target_class, {})
        
        # Apply style
        img_tensor = torch.from_numpy(image).float() if isinstance(image, np.ndarray) else image
        
        # Brightness
        img_tensor = img_tensor * target_style.get('brightness', 1.0)
        
        # Contrast
        mean = img_tensor.mean()
        img_tensor = (img_tensor - mean) * target_style.get('contrast', 1.0) + mean
        
        # Blur
        if target_style.get('blur', 0) > 0:
            blur_transform = transforms.GaussianBlur(
                kernel_size=5,
                sigma=target_style['blur']
            )
            img_tensor = blur_transform(img_tensor)
        
        # Clip values
        img_tensor = torch.clamp(img_tensor, 0, 1)
        
        return img_tensor.numpy()