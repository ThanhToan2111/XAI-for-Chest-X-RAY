# grad_cam.py
import os
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, ScoreCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from models import MedicalImageClassifier  
os.environ["WANDB_SILENT"] = "true"
os.environ["WANDB_MODE"] = "disabled"

class MedicalGradCAM:
    def __init__(self, model, target_layers, device='cpu'):
        self.device = device
        self.model = model.to(self.device)
        self.model.eval()
        self.target_layers = target_layers

        # Khởi tạo các phương pháp CAM
        self.gradcam = GradCAM(model=self.model, target_layers=self.target_layers)
        self.gradcam_pp = GradCAMPlusPlus(model=self.model, target_layers=self.target_layers)
        self.scorecam = ScoreCAM(model=self.model, target_layers=self.target_layers)

    def generate_cam(self, input_tensor, target_category=None, method='gradcam'):
        """Generate CAM heatmap"""
        # Chọn phương pháp
        if method == 'gradcam':
            cam_method = self.gradcam
        elif method == 'gradcam++':
            cam_method = self.gradcam_pp
        elif method == 'scorecam':
            cam_method = self.scorecam
        else:
            raise ValueError(f"Unknown CAM method: {method}")

        # Grad-CAM yêu cầu input.requires_grad = True
        input_tensor = input_tensor.to(self.device)
        input_tensor.requires_grad_()

        targets = [ClassifierOutputTarget(target_category)] if target_category is not None else None
        grayscale_cam = cam_method(input_tensor=input_tensor, targets=targets)
        return grayscale_cam[0]

    def visualize_cam(self, original_image, cam_mask, save_path=None):
        """Overlay CAM trên ảnh gốc"""
        # Chuẩn hóa ảnh
        if original_image.max() > 1:
            original_image = original_image / 255.0

        # Overlay heatmap
        visualization = show_cam_on_image(original_image, cam_mask, use_rgb=True)

        # Hiển thị
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        axes[0].imshow(original_image)
        axes[0].set_title('Original Image')
        axes[0].axis('off')

        axes[1].imshow(cam_mask, cmap='jet')
        axes[1].set_title('Activation Heatmap')
        axes[1].axis('off')

        axes[2].imshow(visualization)
        axes[2].set_title('Grad-CAM Overlay')
        axes[2].axis('off')

        # Mask vùng quan trọng
        threshold = np.percentile(cam_mask, 70)
        binary_mask = (cam_mask > threshold).astype(np.uint8)
        masked_image = original_image.copy()
        masked_image[binary_mask == 0] = masked_image[binary_mask == 0] * 0.3
        axes[3].imshow(masked_image)
        axes[3].set_title('Important Regions (Top 30%)')
        axes[3].axis('off')

        plt.tight_layout()
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

        return visualization

    def batch_analysis(self, dataloader, num_samples=10, save_dir='results/xai_outputs', method='gradcam'):
        """Analyze nhiều ảnh"""
        self.model.eval()
        samples_processed = 0

        for batch in dataloader:
            if samples_processed >= num_samples:
                break

            images = batch['image']
            labels = batch['label']
            image_ids = batch.get('image_id', [f'sample{i}' for i in range(images.size(0))])

            for i in range(images.size(0)):
                if samples_processed >= num_samples:
                    break

                # Chọn device và bật requires_grad
                input_tensor = images[i:i+1].to(self.device)
                input_tensor.requires_grad_()

                # Denormalize ảnh
                original_img = images[i].permute(1, 2, 0).cpu().numpy()
                mean = np.array([0.485, 0.456, 0.406])
                std = np.array([0.229, 0.224, 0.225])
                original_img = std * original_img + mean
                original_img = np.clip(original_img, 0, 1)

                # Dự đoán
                output = self.model(input_tensor)
                pred_class = output.argmax(dim=1).item()
                confidence = F.softmax(output, dim=1)[0, pred_class].item()

                # Tạo CAM
                cam_mask = self.generate_cam(input_tensor, pred_class, method=method)

                # Visualize và lưu
                save_path = f"{save_dir}/cam_{image_ids[i]}_pred{pred_class}_conf{confidence:.2f}.png"
                self.visualize_cam(original_img, cam_mask, save_path)

                samples_processed += 1
                print(f'Processed {samples_processed}/{num_samples}')


# ===============================
# ⚡ Main usage
# ===============================
from dataloader import MedicalImageDataset, get_val_transforms
from train import val_loader
if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = MedicalImageClassifier(model_name='resnet50', num_classes=4)
    checkpoint = torch.load('models/best_model.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    # Lớp cuối cùng của backbone để Grad-CAM
    target_layers = [model.backbone.layer4[-1]]

    gradcam = MedicalGradCAM(model, target_layers, device=device)


    gradcam.batch_analysis(val_loader, num_samples=10, save_dir='results/xai_outputs', method='gradcam')
