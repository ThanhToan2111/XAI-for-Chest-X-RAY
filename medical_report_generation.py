# medical_report_generation.py
import torch
import torch.nn as nn
from transformers import (
    VisionEncoderDecoderModel, 
    ViTImageProcessor, 
    AutoTokenizer,
    GPT2LMHeadModel,
    BertModel
)
from torchvision import models
import numpy as np
from tqdm import tqdm

class MedicalReportGenerator(nn.Module):
    """
    Generates detailed medical reports from chest X-rays
    Architecture: CNN Encoder + Transformer Decoder
    """
    
    def __init__(self, vocab_size=10000, max_length=512):
        super(MedicalReportGenerator, self).__init__()
        
        # Visual Encoder (ResNet + Feature extraction)
        self.visual_encoder = models.resnet50(pretrained=True)
        self.visual_encoder.fc = nn.Identity()
        visual_dim = 2048
        
        # Attention mechanism for visual features
        self.visual_attention = nn.MultiheadAttention(
            embed_dim=visual_dim,
            num_heads=8,
            dropout=0.1
        )
        
        # Project visual features to text embedding space
        self.visual_projection = nn.Linear(visual_dim, 768)
        
        # Text Decoder (GPT-2 based)
        self.tokenizer = AutoTokenizer.from_pretrained('gpt2')
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.text_decoder = GPT2LMHeadModel.from_pretrained('gpt2')
        
        # Cross-modal fusion layer
        self.cross_modal_attention = nn.MultiheadAttention(
            embed_dim=768,
            num_heads=12,
            dropout=0.1
        )
        
        # Medical vocabulary embeddings
        self.medical_vocab_embedding = nn.Embedding(vocab_size, 768)
        
    def encode_image(self, images):
        """Extract visual features from X-ray images"""
        # Get CNN features
        visual_features = self.visual_encoder(images)  # [B, 2048]
        
        # Reshape for attention
        visual_features = visual_features.unsqueeze(1)  # [B, 1, 2048]
        
        # Apply self-attention on visual features
        attended_features, _ = self.visual_attention(
            visual_features, visual_features, visual_features
        )
        
        # Project to text space
        projected_features = self.visual_projection(attended_features)  # [B, 1, 768]
        
        return projected_features
    
    def generate_report(self, images, max_length=200, temperature=0.7):
        """Generate medical report from image"""
        self.eval()
        
        with torch.no_grad():
            # Encode image
            visual_features = self.encode_image(images)
            
            # Start token
            input_ids = torch.tensor([[self.tokenizer.bos_token_id]]).to(images.device)
            
            generated_tokens = []
            
            for _ in range(max_length):
                # Get text embeddings
                text_embeds = self.text_decoder.transformer.wte(input_ids)
                
                # Cross-modal attention (text attends to image)
                fused_embeds, _ = self.cross_modal_attention(
                    text_embeds.transpose(0, 1),
                    visual_features.transpose(0, 1),
                    visual_features.transpose(0, 1)
                )
                fused_embeds = fused_embeds.transpose(0, 1)
                
                # Generate next token
                outputs = self.text_decoder(inputs_embeds=fused_embeds)
                next_token_logits = outputs.logits[:, -1, :] / temperature
                next_token = torch.argmax(next_token_logits, dim=-1)
                
                # Stop if EOS token
                if next_token.item() == self.tokenizer.eos_token_id:
                    break
                
                generated_tokens.append(next_token.item())
                input_ids = torch.cat([input_ids, next_token.unsqueeze(0)], dim=1)
            
            # Decode tokens to text
            report = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
            
        return report
    
    def forward(self, images, input_ids, attention_mask):
        """Training forward pass"""
        # Encode image
        visual_features = self.encode_image(images)
        
        # Get text embeddings
        text_embeds = self.text_decoder.transformer.wte(input_ids)
        
        # Cross-modal fusion
        fused_embeds, _ = self.cross_modal_attention(
            text_embeds.transpose(0, 1),
            visual_features.transpose(0, 1),
            visual_features.transpose(0, 1)
        )
        fused_embeds = fused_embeds.transpose(0, 1)
        
        # Generate output
        outputs = self.text_decoder(
            inputs_embeds=fused_embeds,
            attention_mask=attention_mask,
            labels=input_ids
        )
        
        return outputs

# Training Pipeline
class ReportGenerationTrainer:
    def __init__(self, model, train_loader, val_loader):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
    def train_epoch(self):
        self.model.train()
        total_loss = 0
        
        for batch in tqdm(self.train_loader, desc='Training'):
            images = batch['image'].to(self.device)
            reports = batch['report']
            
            # Tokenize reports
            encodings = self.model.tokenizer(
                reports,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors='pt'
            ).to(self.device)
            
            # Forward pass
            outputs = self.model(
                images,
                encodings.input_ids,
                encodings.attention_mask
            )
            
            loss = outputs.loss
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(self.train_loader)
    
    def evaluate(self):
        self.model.eval()
        
        from rouge import Rouge
        from nltk.translate.bleu_score import sentence_bleu
        
        rouge = Rouge()
        bleu_scores = []
        rouge_scores = []
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc='Evaluating'):
                images = batch['image'].to(self.device)
                ground_truth = batch['report']
                
                # Generate reports
                generated = self.model.generate_report(images)
                
                # Calculate metrics
                for gt, gen in zip(ground_truth, [generated]):
                    # BLEU score
                    bleu = sentence_bleu([gt.split()], gen.split())
                    bleu_scores.append(bleu)
                    
                    # ROUGE score
                    scores = rouge.get_scores(gen, gt)[0]
                    rouge_scores.append(scores)
        
        avg_bleu = np.mean(bleu_scores)
        avg_rouge = {
            'rouge-1': np.mean([s['rouge-1']['f'] for s in rouge_scores]),
            'rouge-2': np.mean([s['rouge-2']['f'] for s in rouge_scores]),
            'rouge-l': np.mean([s['rouge-l']['f'] for s in rouge_scores])
        }
        
        return {'bleu': avg_bleu, 'rouge': avg_rouge}

# Usage Example
model = MedicalReportGenerator()
trainer = ReportGenerationTrainer(model, train_loader, val_loader)

for epoch in range(20):
    train_loss = trainer.train_epoch()
    metrics = trainer.evaluate()
    print(f"Epoch {epoch}: Loss={train_loss:.4f}, BLEU={metrics['bleu']:.4f}")