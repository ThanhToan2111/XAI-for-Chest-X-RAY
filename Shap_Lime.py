# Shap_Lime.py
import os
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import shap
from lime import lime_image
from skimage.segmentation import mark_boundaries

# ⚡ Tắt WandB hoàn toàn
os.environ["WANDB_MODE"] = "disabled"

# Import model và dataloader của bạn
from models import MedicalImageClassifier
from train import train_loader, val_loader  # chắc chắn train_loader, val_loader đã được định nghĩa

# ===============================
# SHAP Explainer (CPU-safe)
# ===============================
class MedicalSHAP:
    def __init__(self, model, background_data):
        self.model = model
        self.model.eval()
        # GradientExplainer hoạt động được trên CPU
        self.explainer = shap.GradientExplainer(self.model, background_data)

    def explain_image(self, input_tensor, original_image):
        """Generate SHAP values for an image"""
        # input_tensor cần requires_grad
        input_tensor.requires_grad_()

        shap_values = self.explainer.shap_values(input_tensor)
        shap_values_np = [np.array(sv) for sv in shap_values]

        # Visualize
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        class_names = ['COVID', 'Normal', 'Pneumonia', 'Lung_Opacity']

        for idx, ax in enumerate(axes):
            shap_img = np.transpose(shap_values_np[idx][0], (1, 2, 0))
            shap_img = np.mean(np.abs(shap_img), axis=2)
            im = ax.imshow(shap_img, cmap='hot')
            ax.set_title(f'SHAP: {class_names[idx]}')
            ax.axis('off')
            plt.colorbar(im, ax=ax)

        plt.tight_layout()
        os.makedirs('results/xai_outputs', exist_ok=True)
        plt.savefig('results/xai_outputs/shap_explanation.png', dpi=300)
        plt.show()
        return shap_values

# ===============================
# LIME Explainer
# ===============================
class MedicalLIME:
    def __init__(self, model, class_names):
        self.model = model
        self.model.eval()
        self.class_names = class_names
        self.explainer = lime_image.LimeImageExplainer()

    def predict_fn(self, images):
        # Convert images to tensor
        images_tensor = torch.FloatTensor(images).permute(0, 3, 1, 2)
        images_tensor = images_tensor  # CPU
        with torch.no_grad():
            outputs = self.model(images_tensor)
            probs = F.softmax(outputs, dim=1)
        return probs.numpy()

    def explain_image(self, image, top_labels=3, num_samples=1000):
        explanation = self.explainer.explain_instance(
            image,
            self.predict_fn,
            top_labels=top_labels,
            hide_color=0,
            num_samples=num_samples
        )

        # Visualize
        fig, axes = plt.subplots(1, top_labels + 1, figsize=(20, 5))
        axes[0].imshow(image)
        axes[0].set_title('Original Image')
        axes[0].axis('off')

        for idx, label in enumerate(explanation.top_labels[:top_labels]):
            temp, mask = explanation.get_image_and_mask(
                label,
                positive_only=True,
                num_features=10,
                hide_rest=False
            )
            axes[idx + 1].imshow(mark_boundaries(temp, mask))
            axes[idx + 1].set_title(f'{self.class_names[label]}')
            axes[idx + 1].axis('off')

        plt.tight_layout()
        os.makedirs('results/xai_outputs', exist_ok=True)
        plt.savefig('results/xai_outputs/lime_explanation.png', dpi=300)
        plt.show()
        return explanation

# ===============================
# Main
# ===============================
if __name__ == "__main__":
    device = torch.device('cpu')
    print("Using device:", device)

    # Load model
    model = MedicalImageClassifier(model_name='resnet50', num_classes=4)
    checkpoint = torch.load('models/best_model.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    # Lấy background data cho SHAP (50 samples)
    background_samples = next(iter(train_loader))['image'][:50]
    background_samples.requires_grad_()

    # Initialize explainers
    shap_explainer = MedicalSHAP(model, background_samples)
    lime_explainer = MedicalLIME(model, ['COVID', 'Normal', 'Pneumonia', 'Lung_Opacity'])

    # Lấy 1 sample từ val_loader
    sample = next(iter(val_loader))
    input_tensor = sample['image'][0:1]
    input_tensor.requires_grad_()
    original_img = sample['image'][0].permute(1, 2, 0).numpy()

    # Denormalize image
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    original_img = std * original_img + mean
    original_img = np.clip(original_img, 0, 1)

    # SHAP explanation
    shap_explainer.explain_image(input_tensor, original_img)

    # LIME explanation
    lime_explainer.explain_image(original_img)
