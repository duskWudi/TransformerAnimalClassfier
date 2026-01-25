# Animal Identifier

Upload a photo of a **cat or dog** and get the breed predicted by a **fine-tuned ResNet18** model trained on the Oxford-IIIT Pet dataset (37 breeds).

## Setup

1. **Create a virtual environment (recommended)**

   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

   On Windows, if PyTorch fails, install it from [pytorch.org](https://pytorch.org) first, then run `pip install -r requirements.txt` again.

## 1. Train the model (fine-tune)

This downloads the Oxford-IIIT Pet dataset and fine-tunes a ResNet18. It may take 15–45 minutes depending on your hardware.

```bash
python train.py
```

The best model is saved to `models/animal_classifier.pt`.

## 2. Run the app

```bash
uvicorn main:app --reload
```

Open **http://127.0.0.1:8000** in your browser. Upload an image of a cat or dog to see the predicted breed and confidence.

## API

- `GET /` — Web UI
- `POST /predict` — Form with `file` (image). Returns `{ "animal": "BreedName", "confidence": 0.95 }`
- `GET /health` — `{ "status": "ok", "model_loaded": true }`

## Notes

- The model is trained on **cats and dogs** only (37 breeds). Other animals will get the closest-looking breed and may have low confidence.
- For best results, use clear, centered photos of a single pet.
