# llm_report_generator.py
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import os
from dotenv import load_dotenv

load_dotenv()

class MedicalReportLLM:
    """Generate detailed medical reports using LLM"""
    
    def __init__(self, model_name="microsoft/biogpt"):
        print("Loading LLM for report generation...")
        
        # Option 1: Use BioGPT (medical-specific)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        
        # Option 2: Use OpenAI API (easier, better results)
        # self.use_openai = True
        # self.openai_api_key = os.getenv("OPENAI_API_KEY")
        
    def generate_report_from_xai(self, prediction, confidence, probabilities, 
                                  cam_analysis, class_names):
        """Generate comprehensive report from XAI results"""
        
        # Construct structured prompt
        prompt = self._construct_prompt(
            prediction, confidence, probabilities, 
            cam_analysis, class_names
        )
        
        # Generate using local model
        report = self._generate_with_local_model(prompt)
        
        # Or use OpenAI API
        # report = self._generate_with_openai(prompt)
        
        return report
    
    def _construct_prompt(self, prediction, confidence, probabilities, 
                         cam_analysis, class_names):
        """Construct medical prompt"""
        
        prompt = f"""Generate a detailed medical report for a chest X-ray analysis.

DIAGNOSTIC INFORMATION:
- Primary Diagnosis: {class_names[prediction]}
- Confidence Level: {confidence*100:.1f}%
- Diagnostic Probabilities:
"""
        for idx, (name, prob) in enumerate(zip(class_names, probabilities)):
            prompt += f"  * {name}: {prob*100:.2f}%\n"
        
        prompt += f"""
IMAGING FINDINGS:
- Primary Region: {cam_analysis['location']} lung field, {cam_analysis['zone']} zone
- Maximum Activation: {cam_analysis['max_intensity']:.3f}
- Region Coverage: {cam_analysis['coverage']:.1f}%

Please generate a professional medical report with the following sections:
1. CLINICAL IMPRESSION
2. FINDINGS
3. RECOMMENDATIONS
4. DIFFERENTIAL DIAGNOSIS (if applicable)

Report:"""
        
        return prompt
    
    def _generate_with_local_model(self, prompt, max_length=500):
        """Generate using local BioGPT"""
        
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_length,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                num_return_sequences=1,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        report = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Remove prompt from output
        report = report.replace(prompt, "").strip()
        
        return report
    
    def _generate_with_openai(self, prompt):
        """Generate using OpenAI API (alternative)"""
        import openai
        
        openai.api_key = self.openai_api_key
        
        response = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "You are an expert radiologist writing medical reports."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=500
        )
        
        return response.choices[0].message.content
    
    def summarize_findings(self, report):
        """Generate key points summary"""
        
        prompt = f"""Summarize the following medical report into 3-5 key bullet points:

{report}

Key Points:
-"""
        
        summary = self._generate_with_local_model(prompt, max_length=500)
        
        return summary
    
    def generate_patient_friendly_explanation(self, prediction, confidence, class_names):
        """Generate easy-to-understand explanation for patients"""
        
        diagnosis = class_names[prediction]
        
        prompt = f"""Explain the diagnosis of {diagnosis} to a patient in simple, non-technical language. 
Keep it reassuring but honest. The AI confidence is {confidence*100:.1f}%.

Explanation:"""
        
        explanation = self._generate_with_local_model(prompt, max_length=500)
        
        return explanation