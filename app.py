# app.py
import streamlit as st
import torch
import cv2
import numpy as np
from PIL import Image
import plotly.graph_objects as go
import plotly.express as px
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from train import MedicalImageClassifier
import pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
import os
from llm_generator import MedicalReportLLM
from medical_chatbot import MedicalChatbot
from image_augment import MedicalImageAugmenter

os.environ["WANDB_MODE"] = "offline"
os.environ["WANDB_DISABLED"] = "true"

# Page configuration
st.set_page_config(
    page_title="Medical XAI System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f4788;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .warning-box {
        background-color: #fff3cd;
        border-left: 5px solid #ffc107;
        padding: 15px;
        margin: 20px 0;
    }
</style>
""", unsafe_allow_html=True)


class MedicalXAIApp:
    def __init__(self):
        self.model = self.load_model()
        self.class_names = ['COVID-19', 'Normal', 'Pneumonia', 'Lung Opacity']
        self.colors = ['#ff6b6b', '#51cf66', '#ffd43b', '#3498db']
        self.llm = self.load_llm()

    @st.cache_resource
    def load_llm(_self):
        return MedicalReportLLM()

    @st.cache_resource
    def load_model(_self):
        model = MedicalImageClassifier(model_name='resnet50', num_classes=4)
        checkpoint = torch.load('models/best_model.pth', map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        return model

    def preprocess_image(self, image):
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

        image_resized = cv2.resize(image, (224, 224))

        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image_normalized = (image_resized / 255.0 - mean) / std

        image_tensor = torch.FloatTensor(image_normalized).permute(2, 0, 1).unsqueeze(0)

        return image_tensor, image_resized / 255.0

    def predict(self, image_tensor):
        with torch.no_grad():
            output = self.model(image_tensor)
            probabilities = torch.softmax(output, dim=1)[0].numpy()
            pred_class = output.argmax(dim=1).item()
        return pred_class, probabilities

    def generate_gradcam(self, image_tensor, target_class):
        target_layers = [self.model.backbone.layer4[-1]]
        cam = GradCAM(model=self.model, target_layers=target_layers)

        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
        targets = [ClassifierOutputTarget(target_class)]

        grayscale_cam = cam(input_tensor=image_tensor, targets=targets)
        return grayscale_cam[0]

    def plot_probabilities(self, probabilities):
        fig = go.Figure(data=[
            go.Bar(
                x=self.class_names,
                y=probabilities * 100,
                marker_color=self.colors,
                text=[f'{p * 100:.1f}%' for p in probabilities],
                textposition='auto',
            )
        ])

        fig.update_layout(
            title="Diagnostic Probabilities",
            xaxis_title="Diagnosis",
            yaxis_title="Probability (%)",
            height=400,
            showlegend=False,
            yaxis_range=[0, 100]
        )
        return fig

    def plot_confidence_gauge(self, confidence):
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=confidence * 100,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Confidence Level"},
            delta={'reference': 80},
            gauge={
                'axis': {'range': [None, 100]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [0, 50], 'color': "lightgray"},
                    {'range': [50, 80], 'color': "gray"},
                    {'range': [80, 100], 'color': "lightgreen"}
                ]
            }
        ))
        fig.update_layout(height=300)
        return fig

    def run(self):
        st.markdown('<h1 class="main-header">🏥 Medical Image XAI System</h1>', unsafe_allow_html=True)
        st.markdown("---")

        # Sidebar
        with st.sidebar:
            st.image("https://img.icons8.com/color/96/000000/artificial-intelligence.png", width=100)
            st.title("Controls")

            uploaded_file = st.file_uploader(
                "Upload Chest X-ray",
                type=['png', 'jpg', 'jpeg'],
                help="Upload a chest X-ray image for analysis"
            )

            st.markdown("---")

            st.subheader("XAI Methods")
            show_heatmap = st.checkbox("Activation Heatmap", value=True)
            show_overlay = st.checkbox("Overlay Visualization", value=True)

            st.markdown("---")

            confidence_threshold = st.slider(
                "Confidence Threshold",
                min_value=0.0,
                max_value=1.0,
                value=0.7,
                step=0.05
            )

            st.markdown("---")
            st.info("""How to use:
1. Upload a chest X-ray image
2. View AI prediction and confidence
3. Explore XAI visualizations
4. Download clinical report
""")

        # Main content
        if uploaded_file is None:
            st.info("👈 Please upload a chest X-ray image to begin analysis")
            return

        # Load image
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        st.image(image_rgb, caption="Uploaded X-ray Image", use_container_width=True)
        st.markdown("---")

        if st.button("🔍 Analyze Image", type="primary", use_container_width=True):
            with st.spinner("Analyzing image..."):
                image_tensor, image_normalized = self.preprocess_image(image_rgb)
                pred_class, probabilities = self.predict(image_tensor)
                confidence = probabilities[pred_class]

                st.success("Analysis Complete!")

                # ---------------------
                # METRIC SUMMARY
                # ---------------------
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Diagnosis", self.class_names[pred_class], delta="Primary finding")
                with col2:
                    st.metric("Confidence", f"{confidence*100:.1f}%",
                              delta="High" if confidence > 0.8 else "Moderate" if confidence > 0.6 else "Low")
                with col3:
                    reliability = "✓ Reliable" if confidence > confidence_threshold else "⚠ Review Needed"
                    st.metric("Reliability", reliability, delta=f"Threshold {confidence_threshold*100:.0f}%")

                st.markdown("---")

                # ---------------------------------------------------
                # TABS
                # ---------------------------------------------------
                tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
                    "📊 Probabilities",
                    "🔥 Grad-CAM",
                    "🎯 Feature Analysis",
                    "📄 Report",
                    "💬 Ask AI",
                    "🖼️ Image Augmentation"
                ])

                # ---------------------------
                # TAB 1 — Probabilities
                # ---------------------------
                with tab1:
                    st.subheader("Diagnostic Probabilities")
                    st.plotly_chart(self.plot_probabilities(probabilities), use_container_width=True)

                    colA, colB = st.columns(2)
                    with colA:
                        st.plotly_chart(self.plot_confidence_gauge(confidence), use_container_width=True)
                    with colB:
                        st.subheader("Detailed Probabilities")
                        for name, p in zip(self.class_names, probabilities):
                            st.progress(float(p), text=f"{name}: {p*100:.2f}%")

                # ---------------------------
                # TAB 2 — Grad-CAM
                # ---------------------------
                with tab2:
                    st.subheader("Explainable AI Visualization")

                    cam_mask = self.generate_gradcam(image_tensor, pred_class)

                    colA, colB, colC = st.columns(3)
                    with colA:
                        st.image(image_normalized, caption="Original Image", use_container_width=True)

                    with colB:
                        if show_heatmap:
                            fig, ax = plt.subplots()
                            im = ax.imshow(cam_mask, cmap='jet')
                            ax.axis('off')
                            ax.set_title('Activation Heatmap')
                            plt.colorbar(im, ax=ax, fraction=0.046)
                            st.pyplot(fig)
                            plt.close()

                    with colC:
                        if show_overlay:
                            overlay = show_cam_on_image(image_normalized, cam_mask, use_rgb=True)
                            st.image(overlay, caption="Grad-CAM Overlay", use_container_width=True)

                    st.markdown("---")
                    st.subheader("Interpretation")

                    max_idx = np.unravel_index(np.argmax(cam_mask), cam_mask.shape)
                    location = "left" if max_idx[1] < cam_mask.shape[1] // 2 else "right"
                    zone = (
                        "upper" if max_idx[0] < cam_mask.shape[0] // 3 else
                        "middle" if max_idx[0] < 2 * cam_mask.shape[0] // 3
                        else "lower"
                    )

                    st.info(f"""
### Key Findings
- Primary activation area: **{location} lung field, {zone} zone**
- Max activation intensity: **{np.max(cam_mask):.3f}**
- Activation concentration: **{(np.sum(cam_mask > 0.5) / cam_mask.size) * 100:.1f}%**
""")

                # ---------------------------
                # TAB 3 — Feature Analysis
                # ---------------------------
                with tab3:
                    st.subheader("Clinical Feature Analysis")

                    threshold = np.percentile(cam_mask, 80)
                    roi_mask = (cam_mask > threshold).astype(np.uint8) * 255

                    colA, colB = st.columns(2)
                    with colA:
                        st.image(roi_mask, caption="Regions of Interest (Top 20%)", use_container_width=True)

                    with colB:
                        st.markdown("### Extracted Features")

                        features_df = pd.DataFrame({
                            'Feature': [
                                'Mean Activation', 'Std Deviation',
                                'Activation Range', 'ROI Coverage', 'Peak Intensity'
                            ],
                            'Value': [
                                f'{np.mean(cam_mask):.3f}',
                                f'{np.std(cam_mask):.3f}',
                                f'{(np.max(cam_mask) - np.min(cam_mask)):.3f}',
                                f'{(np.sum(cam_mask > threshold) / cam_mask.size) * 100:.1f}%',
                                f'{np.max(cam_mask):.3f}'
                            ]
                        })

                        st.dataframe(features_df, use_container_width=True, hide_index=True)

                    st.markdown("---")
                    st.subheader("Activation Distribution")

                    fig = px.histogram(
                        cam_mask.flatten(),
                        nbins=50,
                        title="Distribution of Activation Values"
                    )
                    st.plotly_chart(fig, use_container_width=True)

                # ---------------------------
                # TAB 4 — Report
                # ---------------------------
                with tab4:
                    st.subheader("AI-Generated Clinical Report")

                    cam_analysis = {
                        'location': location,
                        'zone': zone,
                        'max_intensity': float(np.max(cam_mask)),
                        'coverage': float((np.sum(cam_mask > threshold) / cam_mask.size) * 100)
                    }

                    with st.spinner("Generating detailed medical report..."):
                        ai_report = self.llm.generate_report_from_xai(
                            prediction=pred_class,
                            confidence=confidence,
                            probabilities=probabilities,
                            cam_analysis=cam_analysis,
                            class_names=self.class_names
                        )

                    st.markdown("### 📝 AI-Generated Report")
                    st.markdown(ai_report)

                    st.markdown("---")

                    st.markdown("### 👤 Patient-Friendly Explanation")
                    patient_explanation = self.llm.generate_patient_friendly_explanation(
                        pred_class, confidence, self.class_names
                    )
                    st.info(patient_explanation)

                    st.markdown("---")

                    st.markdown("### 🔑 Key Findings Summary")
                    summary = self.llm.summarize_findings(ai_report)
                    st.success(summary)

                    full_report = f"""
CHEST X-RAY AI ANALYSIS REPORT
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

=== AI FINDINGS ===
Primary Diagnosis: {self.class_names[pred_class]}
Confidence: {confidence * 100:.1f}%

=== DETAILED REPORT ===
{ai_report}

=== PATIENT EXPLANATION ===
{patient_explanation}

=== DISCLAIMER ===
This report is AI-generated and must be reviewed by qualified medical professionals.
"""

                    st.download_button(
                        label="📥 Download Full Report",
                        data=full_report,
                        file_name=f"ai_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                        mime="text/plain"
                    )
                # ---------------------------
                # TAB 5 — Chatbot
                # ---------------------------

                with tab5:  # Ask AI tab
                    st.subheader("💬 Interactive Medical Assistant")
                    
                    st.info("""
                    Ask questions about the diagnosis, treatment options, or anything related to the X-ray findings.
                    The AI assistant has access to the analysis results and medical knowledge.
                    """)
                    
                    # Initialize chatbot
                    if 'chatbot' not in st.session_state:
                        st.session_state.chatbot = MedicalChatbot()
                    
                    if 'chat_messages' not in st.session_state:
                        st.session_state.chat_messages = []
                    
                    # XAI context for chatbot
                    xai_context = {
                        'diagnosis': self.class_names[pred_class],
                        'confidence': f"{confidence*100:.1f}%",
                        'regions': f"{location} lung field, {zone} zone"
                    }
                    
                    # Suggested questions
                    st.markdown("### 💡 Suggested Questions")
                    suggestions = st.session_state.chatbot.get_suggested_questions(
                        self.class_names[pred_class]
                    )
                    
                    cols = st.columns(2)
                    for idx, suggestion in enumerate(suggestions[:4]):
                        col = cols[idx % 2]
                        if col.button(suggestion, key=f"suggest_{idx}"):
                            # Add to messages
                            st.session_state.chat_messages.append({
                                'role': 'user',
                                'content': suggestion
                            })
                            
                            # Get response
                            response = st.session_state.chatbot.chat(suggestion, xai_context)
                            st.session_state.chat_messages.append({
                                'role': 'assistant',
                                'content': response
                            })
                    
                    st.markdown("---")
                    
                    # Chat interface
                    st.markdown("### 💬 Conversation")
                    
                    # Display chat history
                    chat_container = st.container()
                    with chat_container:
                        for message in st.session_state.chat_messages:
                            if message['role'] == 'user':
                                st.markdown(f"**👤 You:** {message['content']}")
                            else:
                                st.markdown(f"**🤖 AI Doctor:** {message['content']}")
                            st.markdown("---")
                    
                    # Chat input
                    user_input = st.text_input(
                        "Type your question here...",
                        key="chat_input",
                        placeholder="e.g., What treatment options are available?"
                    )
                    
                    col1, col2 = st.columns([1, 5])
                    
                    with col1:
                        send_button = st.button("Send", type="primary", use_container_width=True)
                    
                    with col2:
                        if st.button("Clear Chat", use_container_width=True):
                            st.session_state.chat_messages = []
                            st.session_state.chatbot.clear_history()
                            st.rerun()
                    
                    if send_button and user_input:
                        # Add user message
                        st.session_state.chat_messages.append({
                            'role': 'user',
                            'content': user_input
                        })
                        
                        # Generate response
                        with st.spinner("AI is thinking..."):
                            response = st.session_state.chatbot.chat(user_input, xai_context)
                        
                        # Add assistant response
                        st.session_state.chat_messages.append({
                            'role': 'assistant',
                            'content': response
                        })
                        
                        st.rerun()
                # ---------------------------
                # TAB 6 — Image Augmentation
                # ---------------------------
                with tab6:  # New tab
                    st.subheader("🎨 Image Augmentation & Counterfactuals")
                    
                    st.markdown("""
                    Generate variations of the X-ray or see what it would look like 
                    if it showed a different condition (counterfactual explanations).
                    """)
                    
                    # Initialize augmenter
                    if 'augmenter' not in st.session_state:
                        st.session_state.augmenter = MedicalImageAugmenter()
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("### 🔄 Generate Variations")
                        if st.button("Generate 5 Augmented Versions"):
                            with st.spinner("Generating variations..."):
                                variations = st.session_state.augmenter.augment_with_variations(
                                    image_normalized,
                                    num_variations=5
                                )
                                
                                # Display in grid
                                cols = st.columns(3)
                                for idx, var in enumerate(variations):
                                    col = cols[idx % 3]
                                    col.image(var, caption=f"Variation {idx+1}", use_container_width=True)
                    
                    with col2:
                        st.markdown("### 🔮 Counterfactual Explanation")
                        st.info("See what the X-ray would look like if it showed a different condition")
                        
                        target_class = st.selectbox(
                            "Target Condition",
                            [c for c in self.class_names if c != self.class_names[pred_class]]
                        )
                        
                        if st.button("Generate Counterfactual"):
                            with st.spinner(f"Generating counterfactual for {target_class}..."):
                                counterfactual = st.session_state.augmenter.generate_counterfactual(
                                    image_normalized,
                                    source_class=self.class_names[pred_class],
                                    target_class=target_class
                                )
                                
                                # Display comparison
                                fig, axes = plt.subplots(1, 2, figsize=(12, 5))
                                
                                axes[0].imshow(image_normalized)
                                axes[0].set_title(f"Original: {self.class_names[pred_class]}")
                                axes[0].axis('off')
                                
                                axes[1].imshow(counterfactual)
                                axes[1].set_title(f"Counterfactual: {target_class}")
                                axes[1].axis('off')
                                
                                st.pyplot(fig)
                                plt.close()
                                
                                st.warning(f"""
                                **Interpretation:** If this X-ray showed {target_class} instead of 
                                {self.class_names[pred_class]}, it might look like the image on the right.
                                This helps understand what features differentiate these conditions.
                                """)



# Run
if __name__ == "__main__":
    app = MedicalXAIApp()
    app.run()
