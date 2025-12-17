# clinical_report_generator.py
import cv2
import torch
import numpy as np
import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY

class ClinicalReportGenerator:
    def __init__(self, model, xai_methods):
        self.model = model
        self.model.eval()
        self.xai_methods = xai_methods
        self.class_names = ['COVID-19', 'Normal', 'Pneumonia','Lung Opacity']
        
    def analyze_patient_image(self, image_path, patient_info):
        """Complete analysis of a patient's X-ray"""
        
        # Load and preprocess image
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        # Preprocess for model
        transform = get_val_transforms()
        input_tensor = transform(image=image_rgb)['image'].unsqueeze(0).cuda()
        
        # Get prediction
        with torch.no_grad():
            output = self.model(input_tensor)
            probabilities = torch.softmax(output, dim=1)[0].cpu().numpy()
            pred_class = output.argmax(dim=1).item()
            confidence = probabilities[pred_class]
        
        # Generate XAI visualizations
        xai_results = self.generate_xai_visualizations(input_tensor, pred_class, image_rgb)
        
        # Extract clinical features
        clinical_features = self.extract_clinical_features(xai_results, image)
        
        return {
            'prediction': self.class_names[pred_class],
            'confidence': confidence,
            'probabilities': {self.class_names[i]: probabilities[i] for i in range(len(self.class_names))},
            'xai_visualizations': xai_results,
            'clinical_features': clinical_features,
            'patient_info': patient_info
        }
    
    def generate_xai_visualizations(self, input_tensor, pred_class, original_image):
        """Generate all XAI visualizations"""
        
        visualizations = {}
        
        # GradCAM
        target_layers = [self.model.backbone.layer4[-1]]
        gradcam = GradCAM(model=self.model, target_layers=target_layers)
        cam_mask = gradcam(input_tensor=input_tensor, targets=[ClassifierOutputTarget(pred_class)])
        visualizations['gradcam'] = cam_mask[0]
        
        # Integrated Gradients
        ig = IntegratedGradients(self.model)
        input_tensor.requires_grad = True
        attr_ig = ig.attribute(input_tensor, target=pred_class, n_steps=50)
        attr_ig_np = attr_ig.squeeze().cpu().detach().numpy()
        attr_ig_np = np.transpose(attr_ig_np, (1, 2, 0))
        attr_ig_np = np.mean(np.abs(attr_ig_np), axis=2)
        visualizations['integrated_gradients'] = attr_ig_np
        
        # Save visualization images
        self.save_xai_images(original_image, visualizations, 'temp_xai')
        
        return visualizations
    
    def save_xai_images(self, original_image, visualizations, prefix):
        """Save XAI visualization images"""
        
        for method_name, vis in visualizations.items():
            fig, axes = plt.subplots(1, 2, figsize=(10, 5))
            
            # Original
            axes[0].imshow(original_image)
            axes[0].set_title('Original X-ray')
            axes[0].axis('off')
            
            # Heatmap overlay
            vis_norm = (vis - vis.min()) / (vis.max() - vis.min() + 1e-8)
            overlay = show_cam_on_image(original_image / 255.0, vis_norm, use_rgb=True)
            axes[1].imshow(overlay)
            axes[1].set_title(f'{method_name.replace("_", " ").title()}')
            axes[1].axis('off')
            
            plt.tight_layout()
            plt.savefig(f'results/{prefix}_{method_name}.png', dpi=150, bbox_inches='tight')
            plt.close()
    
    def extract_clinical_features(self, xai_results, original_image):
        """Extract clinically relevant features from XAI"""
        
        features = {}
        
        # Analyze GradCAM heatmap
        gradcam = xai_results['gradcam']
        
        # Find regions of interest (top 20% activation)
        threshold = np.percentile(gradcam, 80)
        roi_mask = (gradcam > threshold).astype(np.uint8)
        
        # Contour analysis
        contours, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(largest_contour)
            
            # Determine anatomical location
            img_h, img_w = gradcam.shape
            center_y = y + h // 2
            center_x = x + w // 2
            
            # Lung field localization
            if center_x < img_w // 2:
                location = "Left lung field"
            else:
                location = "Right lung field"
            
            if center_y < img_h // 3:
                location += ", upper zone"
            elif center_y < 2 * img_h // 3:
                location += ", middle zone"
            else:
                location += ", lower zone"
            
            features['primary_location'] = location
            features['roi_area'] = cv2.contourArea(largest_contour)
            features['roi_extent'] = f"{w}x{h} pixels"
        
        # Activation intensity analysis
        features['mean_activation'] = np.mean(gradcam)
        features['max_activation'] = np.max(gradcam)
        features['activation_concentration'] = np.sum(gradcam > threshold) / gradcam.size
        
        return features
    
    def generate_pdf_report(self, analysis_result, output_path='clinical_report.pdf'):
        """Generate professional PDF report"""
        
        doc = SimpleDocTemplate(output_path, pagesize=A4)
        story = []
        styles = getSampleStyleSheet()
        
        # Custom styles
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#1f4788'),
            spaceAfter=30,
            alignment=TA_CENTER
        )
        
        heading_style = ParagraphStyle(
            'CustomHeading',
            parent=styles['Heading2'],
            fontSize=14,
            textColor=colors.HexColor('#1f4788'),
            spaceAfter=12,
            spaceBefore=12
        )
        
        # Header
        story.append(Paragraph("CHEST X-RAY AI ANALYSIS REPORT", title_style))
        story.append(Spacer(1, 0.2*inch))
        
        # Patient Information
        story.append(Paragraph("Patient Information", heading_style))
        patient_data = [
            ['Patient ID:', analysis_result['patient_info'].get('id', 'N/A')],
            ['Name:', analysis_result['patient_info'].get('name', 'N/A')],
            ['Age:', analysis_result['patient_info'].get('age', 'N/A')],
            ['Gender:', analysis_result['patient_info'].get('gender', 'N/A')],
            ['Date:', datetime.now().strftime('%Y-%m-%d %H:%M:%S')]
        ]
        
        patient_table = Table(patient_data, colWidths=[2*inch, 4*inch])
        patient_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#e8f4f8')),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey)
        ]))
        story.append(patient_table)
        story.append(Spacer(1, 0.3*inch))
        
        # AI Analysis Results
        story.append(Paragraph("AI Analysis Results", heading_style))
        
        prediction = analysis_result['prediction']
        confidence = analysis_result['confidence']
        
        # Prediction with confidence
        pred_text = f"<b>Primary Diagnosis:</b> {prediction}<br/>"
        pred_text += f"<b>Confidence:</b> {confidence*100:.1f}%<br/><br/>"
        
        # Confidence interpretation
        if confidence > 0.9:
            interpretation = "High confidence - Strong indicators present"
            color = "green"
        elif confidence > 0.7:
            interpretation = "Moderate confidence - Consider clinical correlation"
            color = "orange"
        else:
            interpretation = "Low confidence - Further examination recommended"
            color = "red"
        
        pred_text += f'<font color="{color}"><b>Interpretation:</b> {interpretation}</font>'
        
        story.append(Paragraph(pred_text, styles['BodyText']))
        story.append(Spacer(1, 0.2*inch))
        
        # Probability distribution
        story.append(Paragraph("Diagnostic Probabilities", heading_style))
        prob_data = [['Diagnosis', 'Probability']]
        for diagnosis, prob in analysis_result['probabilities'].items():
            prob_data.append([diagnosis, f'{prob*100:.2f}%'])
        
        prob_table = Table(prob_data, colWidths=[3*inch, 2*inch])
        prob_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1f4788')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f0f0f0')])
        ]))
        story.append(prob_table)
        story.append(Spacer(1, 0.3*inch))
        
        # Clinical Features
        story.append(Paragraph("Clinical Feature Analysis", heading_style))
        features = analysis_result['clinical_features']
        
        feature_text = f"<b>Primary Location:</b> {features.get('primary_location', 'N/A')}<br/>"
        feature_text += f"<b>Region of Interest:</b> {features.get('roi_extent', 'N/A')}<br/>"
        feature_text += f"<b>Activation Concentration:</b> {features.get('activation_concentration', 0)*100:.1f}%<br/>"
        
        story.append(Paragraph(feature_text, styles['BodyText']))
        story.append(Spacer(1, 0.3*inch))
        
        # XAI Visualizations
        story.append(PageBreak())
        story.append(Paragraph("Explainable AI Visualizations", heading_style))
        story.append(Paragraph(
            "The following visualizations highlight the regions that influenced the AI's decision:",
            styles['BodyText']
        ))
        story.append(Spacer(1, 0.2*inch))
        
        # Add XAI images
        xai_methods = ['gradcam', 'integrated_gradients']
        for method in xai_methods:
            img_path = f'results/temp_xai_{method}.png'
            try:
                img = Image(img_path, width=5*inch, height=2.5*inch)
                story.append(img)
                story.append(Spacer(1, 0.1*inch))
                
                method_name = method.replace('_', ' ').title()
                caption = Paragraph(
                    f"<i>Figure: {method_name} visualization showing areas of diagnostic importance</i>",
                    styles['BodyText']
                )
                story.append(caption)
                story.append(Spacer(1, 0.3*inch))
            except:
                pass
        
        # Disclaimer
        story.append(PageBreak())
        story.append(Paragraph("Important Disclaimer", heading_style))
        disclaimer_text = """
        <b>IMPORTANT:</b> This report is generated by an artificial intelligence system and is intended 
        to assist healthcare professionals in their diagnostic process. It should NOT be used as the 
        sole basis for clinical decision-making.<br/><br/>
        
        <b>Limitations:</b><br/>
        • AI predictions may not account for all clinical factors<br/>
        • System performance may vary with image quality<br/>
        • Results should be interpreted by qualified radiologists<br/>
        • Clinical correlation is always required<br/><br/>
        
        <b>Recommendations:</b><br/>
        • Always correlate with patient's clinical presentation<br/>
        • Consider additional imaging if diagnosis is uncertain<br/>
        • Consult with specialists when appropriate<br/>
        • Follow established clinical protocols and guidelines<br/><br/>
        
        This system is a decision support tool and does not replace professional medical judgment.
        """
        story.append(Paragraph(disclaimer_text, styles['BodyText']))
        
        # Footer
        story.append(Spacer(1, 0.3*inch))
        footer_text = f"<i>Report generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | " \
                     f"AI Model Version 1.0 | Powered by Medical XAI System</i>"
        story.append(Paragraph(footer_text, styles['BodyText']))
        
        # Build PDF
        doc.build(story)
        print(f"Report saved to: {output_path}")
        
        return output_path
    
    def batch_report_generation(self, image_list, patient_info_list):
        """Generate reports for multiple patients"""
        
        results = []
        
        for idx, (img_path, patient_info) in enumerate(zip(image_list, patient_info_list)):
            print(f"\nProcessing patient {idx+1}/{len(image_list)}...")
            
            # Analyze
            analysis = self.analyze_patient_image(img_path, patient_info)
            
            # Generate report
            output_path = f"results/reports/patient_{patient_info['id']}_report.pdf"
            self.generate_pdf_report(analysis, output_path)
            
            results.append({
                'patient_id': patient_info['id'],
                'prediction': analysis['prediction'],
                'confidence': analysis['confidence'],
                'report_path': output_path
            })
        
        # Generate summary CSV
        summary_df = pd.DataFrame(results)
        summary_df.to_csv('results/reports/batch_summary.csv', index=False)
        
        return results

# Usage Example
report_generator = ClinicalReportGenerator(model, xai_methods={})

# Single patient analysis
patient_info = {
    'id': 'P001',
    'name': 'John Doe',
    'age': '45',
    'gender': 'Male'
}

analysis = report_generator.analyze_patient_image('path/to/xray.png', patient_info)
report_generator.generate_pdf_report(analysis, 'patient_P001_report.pdf')

# Batch processing
image_list = ['xray1.png', 'xray2.png', 'xray3.png']
patient_list = [
    {'id': 'P001', 'name': 'Patient 1', 'age': '45', 'gender': 'M'},
    {'id': 'P002', 'name': 'Patient 2', 'age': '32', 'gender': 'F'},
    {'id': 'P003', 'name': 'Patient 3', 'age': '58', 'gender': 'M'}
]

batch_results = report_generator.batch_report_generation(image_list, patient_list)