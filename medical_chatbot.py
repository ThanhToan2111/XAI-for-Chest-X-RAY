# medical_chatbot.py
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import streamlit as st

class MedicalChatbot:
    """Interactive medical AI assistant"""
    
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained("microsoft/biogpt")
        self.model = AutoModelForCausalLM.from_pretrained("microsoft/biogpt")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        
        # Conversation history
        self.conversation_history = []
        
        # Medical knowledge base (predefined responses)
        self.knowledge_base = {
            'covid': {
                'symptoms': 'Common symptoms include fever, dry cough, fatigue, loss of taste or smell.',
                'treatment': 'Treatment focuses on managing symptoms. Severe cases may require hospitalization.',
                'prevention': 'Vaccination, mask-wearing, social distancing, and hand hygiene.'
            },
            'pneumonia': {
                'symptoms': 'Cough with phlegm, fever, chills, difficulty breathing, chest pain.',
                'treatment': 'Antibiotics for bacterial pneumonia, rest, fluids, and fever reducers.',
                'prevention': 'Vaccination (pneumococcal and flu vaccines), good hygiene.'
            },
            'normal': {
                'info': 'No abnormalities detected in the chest X-ray.',
                'advice': 'Continue regular health check-ups and maintain a healthy lifestyle.'
            }
        }
    
    def chat(self, user_message, xai_context=None):
        """Process user message and generate response"""
        
        # Add user message to history
        self.conversation_history.append({
            'role': 'user',
            'content': user_message
        })
        
        # Construct prompt with context
        prompt = self._construct_chat_prompt(user_message, xai_context)
        
        # Generate response
        response = self._generate_response(prompt)
        
        # Add to history
        self.conversation_history.append({
            'role': 'assistant',
            'content': response
        })
        
        return response
    
    def _construct_chat_prompt(self, user_message, xai_context):
        """Construct prompt with medical context"""
        
        prompt = "You are a medical AI assistant helping to explain chest X-ray results.\n\n"
        
        if xai_context:
            prompt += f"""Current X-ray Analysis:
- Diagnosis: {xai_context['diagnosis']}
- Confidence: {xai_context['confidence']}
- Key Regions: {xai_context['regions']}

"""
        
        # Add conversation history
        for msg in self.conversation_history[-6:]:  # Last 3 exchanges
            role = "Patient" if msg['role'] == 'user' else "Doctor"
            prompt += f"{role}: {msg['content']}\n"
        
        prompt += f"Patient: {user_message}\nDoctor:"
        
        return prompt
    
    def _generate_response(self, prompt, max_length=200):
        """Generate chatbot response"""
        
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024).to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract only the new response
        response = response.replace(prompt, "").strip()
        
        return response
    
    def get_suggested_questions(self, diagnosis):
        """Get suggested follow-up questions"""
        
        suggestions = {
            'COVID-19': [
                "What are the typical symptoms of COVID-19?",
                "How is COVID-19 treated?",
                "What precautions should I take?",
                "When should I seek emergency care?",
                "How long is the recovery period?"
            ],
            'Pneumonia': [
                "What causes pneumonia?",
                "Is pneumonia contagious?",
                "What are the treatment options?",
                "How can I prevent pneumonia?",
                "When will I feel better?"
            ],
            'Normal': [
                "What does a normal X-ray mean?",
                "Do I need any follow-up?",
                "What lifestyle changes should I make?",
                "When should I get my next X-ray?"
            ],
            'Lung Opacity': [
                "What does lung opacity mean?",
                "What could be causing this?",
                "What tests might I need next?",
                "Is this serious?"
            ]
        }
        
        return suggestions.get(diagnosis, [
            "Can you explain the findings?",
            "What should I do next?",
            "Are there any risks?"
        ])
    
    def clear_history(self):
        """Clear conversation history"""
        self.conversation_history = []