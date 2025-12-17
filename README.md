# He thong XAI cho X-quang nguc

Ung dung Streamlit ket hop mo hinh phan loai anh y te va giai thich XAI cho tac vu phan loai X-quang nguc (COVID-19, Normal, Pneumonia, Lung Opacity). He thong bao gom huan luyen PyTorch, visualize Grad-CAM, sinh bao cao LLM va chatbot hoi dap y khoa.

## Chuc nang chinh
- Upload anh X-ray va nhan du doan cung ty le tin cay, bieu do cot va gauge.
- Hien thi Grad-CAM heatmap/overlay de giai thich khu vuc quan trong.
- Sinh bao cao y khoa va giai thich than thien nguoi benh bang BioGPT (tich hop trong `llm_generator.py`).
- Chatbot hoi dap y khoa (module `medical_chatbot.py`).
- Pipeline huan luyen/validate voi albumentations, AdamW, ReduceLROnPlateau va log W&B offline.

## Cau truc thu muc (rut gon)
```
XAI/
  app.py                 # UI Streamlit cho suy dien
  train.py               # Vong huan luyen/validate va luu best_model
  models.py              # Dinh nghia backbone va head phan loai
  dataloader.py          # Dataset va augmentations
  data/
    metadata.csv         # Thong tin mau va split
    raw/, processed/     # Du lieu goc/da xu ly (bo qua git)
  models/
    best_model.pth       # Trong so da huan luyen (khong track git)
  results/, logs/, wandb/ # Artefact, log, tracking (bo qua git)
  ...                    # Cac script XAI khac: shap/lime, grad_cam, saliency_map
```

## Yeu cau
- Python 3.9+ (khuyen nghi 3.10).
- GPU CUDA neu muon suy dien/huan luyen nhanh (mac dinh app chay CPU neu khong co GPU).
- Phu thuoc trong `requirements.txt` (PyTorch 2.0.1, torchvision 0.15.2, albumentations, shap, lime, wandb, streamlit, transformers, ...).

## Cai dat nhanh
```
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Chuan bi du lieu
- Tao file `data/metadata.csv` voi cac cot toi thieu: `image_id`, `file_path`, `label`, `split` (train/val/test).
- Dat anh vao `data/raw/` hoac `data/processed/` va dien duong dan tuyet doi/tuong doi vao `file_path` trong metadata.
- Ban co the giu `metadata.csv` trong git (da duoc allow) nhung bo qua du lieu anh lon.

## Huan luyen
```
python train.py
```
- Trinh huan luyen log sang W&B (che do offline da bat trong code), su dung AdamW va ReduceLROnPlateau.
- Trong so tot nhat duoc luu tai `models/best_model.pth`.

## Chay ung dung Streamlit
```
streamlit run app.py
```
- Upload anh X-ray (png/jpg/jpeg), bam "Analyze Image" de xem du doan, heatmap va overlay.
- Co the tai xuong bao cao LLM va xem bieu do XAI ngay trong giao dien.

## Ghi chu
- LLM dung BioGPT tai cho; can GPU de suy dien nhanh. Neu muon dung OpenAI API, tham khao cac dong bi comment trong `llm_generator.py` va dat bien moi truong `OPENAI_API_KEY`.
- Tien ich XAI bo sung (SHAP/LIME/Grad-CAM, saliency) nam trong cac script rieng (`Shap_Lime.py`, `grad_cam.py`, `saliency_map.py`).
- Dat bien moi truong `WANDB_MODE=offline` neu chay rieng script huan luyen ngoai Streamlit (app.py da set san).
