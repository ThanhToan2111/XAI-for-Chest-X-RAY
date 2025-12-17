# xai_evaluation.py
import numpy as np
import torch
import cv2
from sklearn.metrics import auc
import matplotlib.pyplot as plt
from models import MedicalImageClassifier
from train import val_loader

class XAIEvaluator:
    def __init__(self, model, dataloader):
        self.model = model
        self.model.eval()
        self.dataloader = dataloader
        
    def compute_insertion_deletion(self, input_tensor, saliency_map, steps=50):
        """
        Insertion/Deletion metrics to evaluate explanation quality
        Reference: RISE paper (Petsiuk et al., 2018)
        """
        
        # Get original prediction
        with torch.no_grad():
            original_output = self.model(input_tensor)
            original_prob = torch.softmax(original_output, dim=1)
            target_class = original_output.argmax(dim=1).item()
            original_score = original_prob[0, target_class].item()
        
        # Sort pixels by saliency
        flat_saliency = saliency_map.flatten()
        sorted_indices = np.argsort(flat_saliency)[::-1]  # Descending order
        
        h, w = saliency_map.shape
        total_pixels = h * w
        step_size = total_pixels // steps
        
        insertion_scores = []
        deletion_scores = []
        
        # Create base images
        black_image = torch.zeros_like(input_tensor)
        
        for step in range(steps + 1):
            num_pixels = step * step_size
            
            # INSERTION: Start with black, add important pixels
            insertion_mask = np.zeros(total_pixels, dtype=bool)
            insertion_mask[sorted_indices[:num_pixels]] = True
            insertion_mask = insertion_mask.reshape(h, w)
            
            masked_input_ins = input_tensor.clone()
            for c in range(3):
                channel = masked_input_ins[0, c].cpu().numpy()
                channel[~insertion_mask] = 0
                masked_input_ins[0, c] = torch.from_numpy(channel)
            
            with torch.no_grad():
                output_ins = self.model(masked_input_ins)
                prob_ins = torch.softmax(output_ins, dim=1)
                score_ins = prob_ins[0, target_class].item()
            insertion_scores.append(score_ins)
            
            # DELETION: Start with original, remove important pixels
            masked_input_del = input_tensor.clone()
            for c in range(3):
                channel = masked_input_del[0, c].cpu().numpy()
                channel[insertion_mask] = 0
                masked_input_del[0, c] = torch.from_numpy(channel)
            
            with torch.no_grad():
                output_del = self.model(masked_input_del)
                prob_del = torch.softmax(output_del, dim=1)
                score_del = prob_del[0, target_class].item()
            deletion_scores.append(score_del)
        
        # Calculate AUC
        insertion_auc = auc(np.linspace(0, 1, len(insertion_scores)), insertion_scores)
        deletion_auc = auc(np.linspace(0, 1, len(deletion_scores)), deletion_scores)
        
        return {
            'insertion_scores': insertion_scores,
            'deletion_scores': deletion_scores,
            'insertion_auc': insertion_auc,
            'deletion_auc': deletion_auc
        }
    
    def compute_pointing_game(self, saliency_map, ground_truth_mask):
        """
        Pointing Game metric
        Check if max saliency point is within ground truth region
        """
        
        # Find max saliency location
        max_idx = np.unravel_index(np.argmax(saliency_map), saliency_map.shape)
        
        # Check if within ground truth
        hit = ground_truth_mask[max_idx] > 0
        
        return int(hit)
    
    def compute_faithfulness(self, input_tensor, saliency_map, num_perturbations=100):
        """
        Faithfulness metric: correlation between saliency and prediction change
        """
        
        with torch.no_grad():
            original_output = self.model(input_tensor)
            target_class = original_output.argmax(dim=1).item()
            original_prob = torch.softmax(original_output, dim=1)[0, target_class].item()
        
        saliency_scores = []
        prob_drops = []
        
        h, w = saliency_map.shape
        
        for _ in range(num_perturbations):
            # Random perturbation location
            y = np.random.randint(0, h)
            x = np.random.randint(0, w)
            
            # Get saliency at this location
            saliency_score = saliency_map[y, x]
            saliency_scores.append(saliency_score)
            
            # Perturb image (set region to zero)
            perturbed_input = input_tensor.clone()
            patch_size = 16
            y_start = max(0, y - patch_size // 2)
            y_end = min(h, y + patch_size // 2)
            x_start = max(0, x - patch_size // 2)
            x_end = min(w, x + patch_size // 2)
            
            perturbed_input[:, :, y_start:y_end, x_start:x_end] = 0
            
            # Get new prediction
            with torch.no_grad():
                perturbed_output = self.model(perturbed_input)
                perturbed_prob = torch.softmax(perturbed_output, dim=1)[0, target_class].item()
            
            prob_drop = original_prob - perturbed_prob
            prob_drops.append(prob_drop)
        
        # Compute correlation
        correlation = np.corrcoef(saliency_scores, prob_drops)[0, 1]
        
        return correlation
    
    def evaluate_all_methods(self, sample_size=50):
        """Evaluate multiple XAI methods on dataset"""
        
        results = {
            'gradcam': {'insertion_auc': [], 'deletion_auc': [], 'faithfulness': []},
            'integrated_gradients': {'insertion_auc': [], 'deletion_auc': [], 'faithfulness': []},
            'saliency': {'insertion_auc': [], 'deletion_auc': [], 'faithfulness': []}
        }
        
        count = 0
        for batch in self.dataloader:
            if count >= sample_size:
                break
            
            images = batch['image'].cuda()
            
            for i in range(images.size(0)):
                if count >= sample_size:
                    break
                
                input_tensor = images[i:i+1]
                
                # Get prediction
                with torch.no_grad():
                    output = self.model(input_tensor)
                    pred_class = output.argmax(dim=1).item()
                
                # Generate saliency maps for different methods
                # GradCAM
                target_layers = [self.model.backbone.layer4[-1]]
                gradcam = GradCAM(model=self.model, target_layers=target_layers)
                cam_mask = gradcam(input_tensor=input_tensor, targets=[ClassifierOutputTarget(pred_class)])
                cam_mask = cam_mask[0]
                
                # Integrated Gradients
                ig = IntegratedGradients(self.model)
                attr_ig = ig.attribute(input_tensor, target=pred_class, n_steps=50)
                attr_ig_np = attr_ig.squeeze().cpu().detach().numpy()
                attr_ig_np = np.transpose(attr_ig_np, (1, 2, 0))
                attr_ig_np = np.mean(np.abs(attr_ig_np), axis=2)
                
                # Saliency
                saliency = Saliency(self.model)
                input_tensor.requires_grad = True
                attr_sal = saliency.attribute(input_tensor, target=pred_class)
                attr_sal_np = attr_sal.squeeze().cpu().detach().numpy()
                attr_sal_np = np.transpose(attr_sal_np, (1, 2, 0))
                attr_sal_np = np.mean(np.abs(attr_sal_np), axis=2)
                
                # Evaluate each method
                methods_maps = {
                    'gradcam': cam_mask,
                    'integrated_gradients': attr_ig_np,
                    'saliency': attr_sal_np
                }
                
                for method_name, saliency_map in methods_maps.items():
                    # Normalize saliency map
                    saliency_map = (saliency_map - saliency_map.min()) / (saliency_map.max() - saliency_map.min() + 1e-8)
                    
                    # Resize to match input
                    saliency_map_resized = cv2.resize(saliency_map, (224, 224))
                    
                    # Compute metrics
                    ins_del = self.compute_insertion_deletion(input_tensor, saliency_map_resized, steps=50)
                    faithfulness = self.compute_faithfulness(input_tensor, saliency_map_resized, num_perturbations=50)
                    
                    results[method_name]['insertion_auc'].append(ins_del['insertion_auc'])
                    results[method_name]['deletion_auc'].append(ins_del['deletion_auc'])
                    results[method_name]['faithfulness'].append(faithfulness)
                
                count += 1
                print(f'Evaluated {count}/{sample_size}')
        
        # Calculate averages
        summary = {}
        for method in results:
            summary[method] = {
                'avg_insertion_auc': np.mean(results[method]['insertion_auc']),
                'avg_deletion_auc': np.mean(results[method]['deletion_auc']),
                'avg_faithfulness': np.mean(results[method]['faithfulness']),
                'std_insertion_auc': np.std(results[method]['insertion_auc']),
                'std_deletion_auc': np.std(results[method]['deletion_auc']),
                'std_faithfulness': np.std(results[method]['faithfulness'])
            }
        
        return summary, results
    
    def visualize_evaluation_results(self, summary):
        """Visualize evaluation metrics"""
        
        methods = list(summary.keys())
        metrics = ['avg_insertion_auc', 'avg_deletion_auc', 'avg_faithfulness']
        metric_names = ['Insertion AUC', 'Deletion AUC', 'Faithfulness']
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        for idx, (metric, name) in enumerate(zip(metrics, metric_names)):
            values = [summary[m][metric] for m in methods]
            stds = [summary[m][f'std_{metric.replace("avg_", "")}'] for m in methods]
            
            axes[idx].bar(methods, values, yerr=stds, capsize=5)
            axes[idx].set_title(name, fontsize=14)
            axes[idx].set_ylabel('Score', fontsize=12)
            axes[idx].set_xlabel('Method', fontsize=12)
            axes[idx].grid(axis='y', alpha=0.3)
            
            # Rotate x labels
            axes[idx].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('results/xai_evaluation_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()

model = MedicalImageClassifier(model_name='resnet50', num_classes=4)

# Usage
evaluator = XAIEvaluator(model, val_loader)
summary, detailed_results = evaluator.evaluate_all_methods(sample_size=50)

# Print results
print("\n=== XAI Evaluation Results ===")
for method, scores in summary.items():
    print(f"\n{method.upper()}:")
    print(f"  Insertion AUC: {scores['avg_insertion_auc']:.4f} ± {scores['std_insertion_auc']:.4f}")
    print(f"  Deletion AUC: {scores['avg_deletion_auc']:.4f} ± {scores['std_deletion_auc']:.4f}")
    print(f"  Faithfulness: {scores['avg_faithfulness']:.4f} ± {scores['std_faithfulness']:.4f}")

evaluator.visualize_evaluation_results(summary)