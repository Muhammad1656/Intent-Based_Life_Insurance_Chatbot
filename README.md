# StateLife AI — Life Insurance Intent-Based NLP Chatbot
### A Lightweight, Self-Contained Feed-Forward Neural Network Chatbot

---

## Project Overview

This project implements a **fully custom NLP chatbot** for a Life Insurance
business using **PyTorch** and **NLTK** — with **zero dependency** on any
external LLM API (no OpenAI, Gemini, or Hugging Face models).

The system classifies user intent from raw text using a **Feed-Forward Neural
Network (FFNN)** trained on a custom dataset of insurance-domain queries in
both English and Urdu/Roman Urdu.

---

## Project Structure

```
life_insurance_chatbot/
├── intents.json      # Phase 1: Training dataset (tags, patterns, responses)
├── nltk_utils.py     # Phase 2: NLP pipeline (tokenize, stem, bag-of-words)
├── model.py          # Phase 3: Neural network architecture (PyTorch FFNN)
├── train.py          # Phase 4: Training loop → saves data.pth
├── chat.py           # Phase 5: Inference engine + interactive chatbot
├── requirements.txt  # Python dependencies
└── README.md         # This file
```

After training, one additional file is generated:
```
├── data.pth          # Saved model weights + vocabulary + metadata
```

---

## Architecture

```
User Input (raw text)
       │
       ▼
 ┌─────────────┐
 │  TOKENIZE   │  nltk.word_tokenize()
 └──────┬──────┘
        │
        ▼
 ┌─────────────┐
 │    STEM     │  PorterStemmer — normalize word forms
 └──────┬──────┘
        │
        ▼
 ┌─────────────┐
 │  BAG OF     │  Binary vector: is each vocab word present?
 │   WORDS     │  Shape: (vocab_size,)
 └──────┬──────┘
        │
        ▼
 ┌──────────────────────────────────────┐
 │         NEURAL NETWORK               │
 │                                      │
 │  Input Layer  (vocab_size)           │
 │       ↓                              │
 │  Hidden 1  Linear→BN→ReLU→Dropout   │
 │       ↓                              │
 │  Hidden 2  Linear→BN→ReLU→Dropout   │
 │       ↓                              │
 │  Hidden 3  Linear→BN→ReLU→Dropout   │
 │       ↓                              │
 │  Output Layer (num_tags) — logits    │
 └──────┬───────────────────────────────┘
        │
        ▼
   Softmax → Probabilities
        │
        ▼
   argmax → Predicted Tag
        │
    Confidence ≥ 75%? ──NO──→ Fallback Response
        │ YES
        ▼
   Lookup Response in intents.json
        │
        ▼
   Bot Response to User
```

---

## Intent Tags (Training Dataset)

| Tag                  | Description                              |
|----------------------|------------------------------------------|
| `greetings`          | Hello, Salam, Hi there                   |
| `goodbye`            | Bye, Khuda Hafiz, See you later          |
| `term_insurance`     | Queries about term life insurance        |
| `whole_life_insurance` | Whole/permanent life insurance queries |
| `premium_calculation` | How premiums are calculated             |
| `claim_process`      | Filing a death/disability claim          |
| `policy_renewal`     | Renewing or reviving a lapsed policy     |
| `beneficiary_nominee` | Adding/changing nominees                |
| `policy_types`       | Overview of all available plan types     |
| `thanks`             | Thank you, Shukriya, Jazak Allah         |

---

## Setup & Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Model
```bash
python train.py
```
This will:
- Parse `intents.json`
- Build vocabulary and encode training data
- Train the neural network for 1000 epochs
- Save `data.pth` (model weights + metadata)

Expected output:
```
[Training] Starting for 1000 epochs...
  Epoch [  100/1000] | Loss: 1.423456 | LR: 0.001000
  Epoch [  200/1000] | Loss: 0.876543 | LR: 0.001000
  ...
  Epoch [ 1000/1000] | Loss: 0.021345 | LR: 0.000250
[✓] Training complete. Final loss: 0.021345
[Saved] Model checkpoint saved to: 'data.pth'
```

### 3. Start the Chatbot
```bash
python chat.py
```

### 4. Example Conversation
```
You: What is term insurance?
StateLife AI: Term Life Insurance provides pure risk coverage for a fixed
               period (e.g., 10, 20, or 30 years)...

You: Premium kaise calculate hota hai?
StateLife AI: Premium ka hisaab age, health, coverage amount, aur policy
               ki muddat par hota hai...

You: debug How do I file a claim?
StateLife AI: To file a Death Claim: (1) Notify StateLife immediately...

  ── DEBUG INFO ──────────────────────────────────
  Predicted Tag  : claim_process
  Confidence     : 0.9821 (98.2%)
  Threshold      : 0.75 (75%)
  Status         : ✅ Above threshold
```

---

## Hyperparameter Tuning Guide

| Parameter        | Default | Increase When               | Decrease When              |
|------------------|---------|-----------------------------|-----------------------------|
| `num_epochs`     | 1000    | Loss still decreasing       | Overfitting detected        |
| `hidden_size`    | 128     | More intents / larger vocab | Model overfits small data   |
| `learning_rate`  | 0.001   | Training is too slow        | Loss is unstable/oscillating|
| `batch_size`     | 8       | Dataset grows large         | Small dataset (keep small)  |
| `dropout_prob`   | 0.3     | Overfitting                 | Underfitting                |
| `CONFIDENCE_THRESHOLD` | 0.75 | Want stricter matching | More lenient bot behavior  |

---

## Extending the Chatbot

### Add New Intents
Edit `intents.json` and add a new block:
```json
{
  "tag": "your_new_tag",
  "patterns": [
    "Sample query 1",
    "Sample query 2",
    "Urdu/Roman Urdu query",
    "Another variation"
  ],
  "responses": [
    "Response A",
    "Response B"
  ]
}
```
Then re-run `python train.py` to retrain.

### Add More Patterns
The more diverse patterns per tag, the better the model generalizes.
Aim for at least 6–8 varied patterns per intent.

---

## Technical Notes

- **No external LLM**: The entire model is a 3-layer FFNN (~50K parameters).
  Inference is near-instant even on CPU.
- **Language Support**: Works with English + Roman Urdu. Pure Urdu (Nastaliq
  script) requires a different tokenizer.
- **PorterStemmer**: Designed for English. Roman Urdu words are handled
  as-is (unstemmed) — still works because Urdu queries match patterns directly.
- **Deterministic Responses**: Responses are randomly sampled from the matched
  intent's response list — adds natural variety.
- **Checkpoint Format**: `data.pth` is a self-contained checkpoint. Copy it
  alongside `chat.py`, `model.py`, `nltk_utils.py`, and `intents.json` to
  deploy anywhere.
