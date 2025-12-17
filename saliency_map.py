# captum_cpu_xai.py
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from captum.attr import (
    IntegratedGradients,
    Saliency,
    DeepLift,
    GuidedBackprop,
    Occlusion
)
from train import val_loader, model  # đảm bảo model và val_loader load được

class MedicalCaptumXAI:
    def __init__(self, model):
        self.model = model
        self.model.eval()
        
        # Fix ReLU inplace để DeepLift hoạt động
        for m in self.model.modules():
            if isinstance(m, nn.ReLU) and m.inplace:
                m.inplace = False
        
        # Khởi tạo các method attribution
        self.integrated_gradients = IntegratedGradients(self.model)
        self.saliency = Saliency(self.model)
        self.deeplift = DeepLift(self.model)
        self.guided_backprop = GuidedBackprop(self.model)
        
    def compute_attributions(self, input_tensor, target_class):
        """Compute attributions using multiple methods on CPU"""
        attributions = {}

        # Integrated Gradients
        attributions['integrated_gradients'] = self.integrated_gradients.attribute(
            input_tensor, target=target_class, n_steps=50
        )

        # Saliency
        attributions['saliency'] = self.saliency.attribute(
            input_tensor, target=target_class
        )

        # DeepLift
        attributions['deeplift'] = self.deeplift.attribute(
            input_tensor, target=target_class
        )

        # Guided Backprop
        attributions['guided_backprop'] = self.guided_backprop.attribute(
            input_tensor, target=target_class
        )

        return attributions

    def visualize_attributions(self, original_image, attributions, pred_class, confidence, save_path=None):
        methods = ['integrated_gradients', 'saliency', 'deeplift', 'guided_backprop']
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        # Original image
        axes[0].imshow(original_image)
        axes[0].set_title(f'Original\nPred: {pred_class}\nConf: {confidence:.3f}')
        axes[0].axis('off')

        # Attribution methods
        for idx, method in enumerate(methods):
            attr = attributions[method].squeeze().detach().numpy()
            attr = np.transpose(attr, (1,2,0))
            attr = np.mean(np.abs(attr), axis=2)
            attr = (attr - attr.min()) / (attr.max() - attr.min() + 1e-8)
            im = axes[idx+1].imshow(attr, cmap='hot')
            axes[idx+1].set_title(method.replace('_',' ').title())
            axes[idx+1].axis('off')
            plt.colorbar(im, ax=axes[idx+1], fraction=0.046)

        # Consensus heatmap
        consensus = np.zeros_like(attr)
        for method in methods:
            attr_temp = attributions[method].squeeze().detach().numpy()
            attr_temp = np.transpose(attr_temp, (1,2,0))
            attr_temp = np.mean(np.abs(attr_temp), axis=2)
            attr_temp = (attr_temp - attr_temp.min()) / (attr_temp.max() - attr_temp.min() + 1e-8)
            consensus += attr_temp
        consensus /= len(methods)
        
        im = axes[5].imshow(consensus, cmap='hot')
        axes[5].set_title('Consensus Heatmap')
        axes[5].axis('off')
        plt.colorbar(im, ax=axes[5], fraction=0.046)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        return consensus

    def occlusion_analysis(self, input_tensor, target_class, original_image, save_path=None):
        occlusion = Occlusion(self.model)
        attr_occ = occlusion.attribute(
            input_tensor, target=target_class,
            strides=(3,8,8), sliding_window_shapes=(3,15,15), baselines=0
        )
        attr = attr_occ.squeeze().detach().numpy()
        attr = np.transpose(attr, (1,2,0))
        attr = np.mean(attr, axis=2)

        fig, axes = plt.subplots(1,3,figsize=(15,5))
        axes[0].imshow(original_image)
        axes[0].set_title('Original Image'); axes[0].axis('off')

        im = axes[1].imshow(attr, cmap='RdBu_r')
        axes[1].set_title('Occlusion Sensitivity'); axes[1].axis('off')
        plt.colorbar(im, ax=axes[1])

        # Overlay
        attr_norm = (attr - attr.min())/(attr.max()-attr.min()+1e-8)
        overlay = original_image.copy()
        overlay = overlay*0.5 + plt.cm.hot(attr_norm)[:,:,:3]*0.5
        axes[2].imshow(overlay)
        axes[2].set_title('Overlay'); axes[2].axis('off')

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()


# ===============================
# ⚡ Main usage
# ===============================
if __name__ == "__main__":
    device = torch.device('cpu')
    model.eval()  # ensure model in eval mode

    captum_xai = MedicalCaptumXAI(model)

    # Lấy một sample từ val_loader
    sample = next(iter(val_loader))
    input_tensor = sample['image'][0:1]  # trên CPU
    input_tensor.requires_grad = True

    original_img = sample['image'][0].permute(1,2,0).numpy()
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])
    original_img = std*original_img + mean
    original_img = np.clip(original_img, 0,1)

    # Dự đoán
    with torch.no_grad():
        output = model(input_tensor)
        pred_class = output.argmax(dim=1).item()
        confidence = torch.softmax(output, dim=1)[0, pred_class].item()

    # Compute and visualize attributions
    attributions = captum_xai.compute_attributions(input_tensor, pred_class)
    consensus = captum_xai.visualize_attributions(
        original_img,
        attributions,
        pred_class,
        confidence,
        save_path='results/xai_outputs/captum_cpu_analysis.png'
    )

    # Occlusion
    captum_xai.occlusion_analysis(
        input_tensor,
        pred_class,
        original_img,
        save_path='results/xai_outputs/occlusion_cpu.png'
    )
