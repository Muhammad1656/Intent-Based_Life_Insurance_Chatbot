# =============================================================================
# FILE: train.py
# PURPOSE: Parse intents.json, build dataset, train FFNN, save model weights
# PROJECT: Life Insurance Intent-Based NLP Chatbot
# AUTHOR:  Senior AI/ML Engineer
# =============================================================================
#
# TRAINING PIPELINE OVERVIEW
# ──────────────────────────
#  1. Load & Parse intents.json → extract (pattern, tag) pairs
#  2. Tokenize + Stem all patterns → build vocabulary
#  3. Encode: Convert each pattern → BoW vector (X), tag → class index (y)
#  4. Wrap in PyTorch Dataset & DataLoader
#  5. Instantiate NeuralNet model
#  6. Training Loop: Forward → Loss → Backward → Optimizer step
#  7. Save trained model weights + metadata → data.pth
#
# =============================================================================

import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# Import our custom modules
from nltk_utils import tokenize, stem, bag_of_words
from model import NeuralNet

# =============================================================================
# SECTION 1: HYPERPARAMETERS
# All training configuration lives here for easy tuning.
# =============================================================================
HYPERPARAMS = {
    "batch_size":   8,       # Number of samples per gradient update
                             # Small dataset → small batch size works well
    "hidden_size":  128,     # Neurons per hidden layer
                             # Increase for complex datasets, decrease if overfitting
    "learning_rate": 0.001,  # Adam optimizer step size
                             # 0.001 is Adam's default and works well for most tasks
    "num_epochs":   1000,    # Full passes over training data
                             # More epochs = better fit, but watch for overfitting
    "dropout_prob": 0.3,     # Dropout probability (regularization)
    "print_every":  100,     # Log loss every N epochs
}


# =============================================================================
# SECTION 2: DATA LOADING & PREPROCESSING
# =============================================================================

def load_and_preprocess(intents_path: str = "intents.json") -> tuple:
    """
    Load intents.json and convert it into numeric training arrays.

    Steps:
      a) Read all (pattern, tag) pairs from the JSON file.
      b) Tokenize + stem every pattern word.
      c) Build sorted vocabulary (unique stemmed words, no punctuation).
      d) Build class list (sorted unique tags).
      e) Encode: each pattern → BoW vector (X), each tag → integer index (y).

    Returns:
        tuple: (X_train, y_train, vocabulary, tags, intents_data)
    """

    print("[Step 1] Loading intents from:", intents_path)
    with open(intents_path, 'r', encoding='utf-8') as f:
        intents_data = json.load(f)

    # -------------------------------------------------------------------------
    # RAW DATA CONTAINERS
    # all_words  : flat list of every stemmed token found in ALL patterns
    # tags       : list of unique intent tag names (our target classes)
    # xy_pairs   : list of (tokenized_pattern, tag_string) tuples
    # -------------------------------------------------------------------------
    all_words = []
    tags      = []
    xy_pairs  = []

    # Punctuation tokens we want to EXCLUDE from vocabulary
    ignore_chars = set(['?', '!', '.', ',', "'", '"', ':', ';', '-', '(', ')'])

    print("[Step 2] Tokenizing and stemming all patterns...")
    for intent in intents_data['intents']:
        tag = intent['tag']

        # Collect all unique tags (these become our output classes)
        if tag not in tags:
            tags.append(tag)

        for pattern in intent['patterns']:
            # Tokenize: split sentence into word tokens
            word_tokens = tokenize(pattern)

            # Add to master word list (will be deduplicated later)
            all_words.extend(word_tokens)

            # Store the (tokenized_pattern, tag) pair for later encoding
            xy_pairs.append((word_tokens, tag))

    # -------------------------------------------------------------------------
    # BUILD VOCABULARY
    # 1. Stem each word (normalize morphological variants)
    # 2. Remove punctuation tokens
    # 3. Deduplicate with set()
    # 4. Sort alphabetically for deterministic ordering
    # -------------------------------------------------------------------------
    vocabulary = sorted(set(
        stem(w) for w in all_words if w not in ignore_chars
    ))
    tags = sorted(tags)  # Sort tags for deterministic class indexing

    print(f"    Vocabulary size : {len(vocabulary)} unique stemmed words")
    print(f"    Number of tags  : {len(tags)} intent classes → {tags}")
    print(f"    Training samples: {len(xy_pairs)} (pattern, tag) pairs")

    # -------------------------------------------------------------------------
    # ENCODE: Convert text to numbers
    # X_train[i] = BoW vector for pattern i   → shape: (vocab_size,)
    # y_train[i] = integer class index for tag → shape: scalar
    # -------------------------------------------------------------------------
    print("[Step 3] Encoding patterns into Bag-of-Words vectors...")
    X_train = []
    y_train = []

    for (pattern_tokens, tag_string) in xy_pairs:
        # Convert pattern to BoW vector
        bow_vector = bag_of_words(pattern_tokens, vocabulary)
        X_train.append(bow_vector)

        # Convert tag string to integer index
        class_index = tags.index(tag_string)
        y_train.append(class_index)

    # Convert Python lists → NumPy arrays
    X_train = np.array(X_train, dtype=np.float32)  # Shape: (N, vocab_size)
    y_train = np.array(y_train, dtype=np.int64)     # Shape: (N,) — LongTensor for CE loss

    print(f"    X_train shape: {X_train.shape}")
    print(f"    y_train shape: {y_train.shape}")

    return X_train, y_train, vocabulary, tags, intents_data


# =============================================================================
# SECTION 3: PYTORCH DATASET
# =============================================================================

class ChatDataset(Dataset):
    """
    Thin wrapper around our NumPy arrays to make them compatible with
    PyTorch's DataLoader (which handles batching, shuffling, etc.).

    Args:
        X (np.ndarray): Feature matrix — BoW vectors. Shape: (N, vocab_size).
        y (np.ndarray): Label vector  — class indices. Shape: (N,).
    """

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = X
        self.y = y

    def __len__(self) -> int:
        """Return total number of training samples."""
        return len(self.X)

    def __getitem__(self, idx: int) -> tuple:
        """
        Fetch a single (features, label) pair by index.
        DataLoader calls this repeatedly to build batches.
        """
        return self.X[idx], self.y[idx]


# =============================================================================
# SECTION 4: TRAINING FUNCTION
# =============================================================================

def train_model(intents_path: str = "intents.json", save_path: str = "data.pth"):
    """
    Full training pipeline: data loading → model init → training loop → save.

    Args:
        intents_path (str): Path to intents.json file.
        save_path    (str): Path to save trained model weights + metadata.
    """

    # ------------------------------------------------------------------
    # DEVICE CONFIGURATION
    # Use GPU (CUDA) if available, otherwise fall back to CPU.
    # Our lightweight model trains fast on CPU too.
    # ------------------------------------------------------------------
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*60}")
    print(f"  TRAINING — Life Insurance NLP Chatbot")
    print(f"{'='*60}")
    print(f"[Config] Device     : {device}")
    print(f"[Config] Hyperparams: {HYPERPARAMS}\n")

    # ------------------------------------------------------------------
    # STEP 1: DATA PREPROCESSING
    # ------------------------------------------------------------------
    X_train, y_train, vocabulary, tags, intents_data = load_and_preprocess(intents_path)

    # ------------------------------------------------------------------
    # STEP 2: DATALOADER
    # ------------------------------------------------------------------
    dataset    = ChatDataset(X_train, y_train)
    dataloader = DataLoader(
        dataset,
        batch_size = HYPERPARAMS['batch_size'],
        shuffle    = True,   # Shuffle each epoch to reduce order bias
        drop_last  = False   # Keep last batch even if smaller than batch_size
    )

    # ------------------------------------------------------------------
    # STEP 3: MODEL INSTANTIATION
    # ------------------------------------------------------------------
    input_size  = len(vocabulary)  # BoW vector size
    output_size = len(tags)        # Number of intent classes

    model = NeuralNet(
        input_size   = input_size,
        hidden_size  = HYPERPARAMS['hidden_size'],
        num_classes  = output_size,
        dropout_prob = HYPERPARAMS['dropout_prob']
    ).to(device)

    print(f"\n[Model] Architecture Summary:")
    print(f"        Input Size  : {input_size}")
    print(f"        Hidden Size : {HYPERPARAMS['hidden_size']}")
    print(f"        Output Size : {output_size}")
    print(f"        Parameters  : {model.count_parameters():,}\n")

    # ------------------------------------------------------------------
    # STEP 4: LOSS FUNCTION & OPTIMIZER
    # ------------------------------------------------------------------
    # CrossEntropyLoss = LogSoftmax + NLLLoss
    #   → Expects raw logits (no softmax in model output)
    #   → Expects class indices as targets (not one-hot vectors)
    criterion = nn.CrossEntropyLoss()

    # Adam optimizer: adaptive learning rates per parameter
    #   → Robust default for most deep learning tasks
    #   → weight_decay adds L2 regularization to prevent overfitting
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr           = HYPERPARAMS['learning_rate'],
        weight_decay = 1e-4   # L2 regularization coefficient
    )

    # Learning Rate Scheduler: reduce LR by 50% every 300 epochs
    # Helps fine-tune in later epochs when large steps cause oscillation
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size = 300,
        gamma     = 0.5
    )

    # ------------------------------------------------------------------
    # STEP 5: TRAINING LOOP
    # ------------------------------------------------------------------
    print(f"[Training] Starting for {HYPERPARAMS['num_epochs']} epochs...\n")

    for epoch in range(1, HYPERPARAMS['num_epochs'] + 1):
        epoch_loss  = 0.0
        num_batches = 0

        for batch_X, batch_y in dataloader:
            # Move tensors to the configured device (CPU/GPU)
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)

            # ── FORWARD PASS ──────────────────────────────────────────
            # Set model to training mode (enables Dropout + BatchNorm train behavior)
            model.train()
            outputs = model(batch_X)          # Shape: (batch_size, num_classes)

            # ── COMPUTE LOSS ──────────────────────────────────────────
            # CrossEntropyLoss: compares predicted logits with true class indices
            loss = criterion(outputs, batch_y)

            # ── BACKWARD PASS ─────────────────────────────────────────
            optimizer.zero_grad()   # Clear gradients from previous step
            loss.backward()         # Compute gradients via backpropagation

            # Gradient clipping: prevents exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()        # Update model weights

            epoch_loss  += loss.item()
            num_batches += 1

        # Update learning rate per scheduler
        scheduler.step()

        # ── LOG PROGRESS ──────────────────────────────────────────────
        if epoch % HYPERPARAMS['print_every'] == 0:
            avg_loss = epoch_loss / num_batches
            current_lr = scheduler.get_last_lr()[0]
            print(f"  Epoch [{epoch:>5}/{HYPERPARAMS['num_epochs']}] "
                  f"| Loss: {avg_loss:.6f} "
                  f"| LR: {current_lr:.6f}")

    print(f"\n[✓] Training complete. Final loss: {avg_loss:.6f}")

    # ------------------------------------------------------------------
    # STEP 6: SAVE MODEL + METADATA
    # We save both the model STATE_DICT (weights) and the metadata needed
    # for inference (vocabulary, tags, hyperparams) in a single .pth file.
    # This self-contained checkpoint is everything chat.py needs.
    # ------------------------------------------------------------------
    checkpoint = {
        # ── Model Weights ────────────────────────────────────────────
        "model_state_dict": model.state_dict(),

        # ── Architecture Config (needed to RE-INSTANTIATE the model) ─
        "input_size":    input_size,
        "hidden_size":   HYPERPARAMS['hidden_size'],
        "output_size":   output_size,
        "dropout_prob":  HYPERPARAMS['dropout_prob'],

        # ── NLP Metadata (needed for inference preprocessing) ────────
        "vocabulary": vocabulary,   # List of stemmed vocab words (BoW order)
        "tags":       tags,         # List of intent tag names (class order)

        # ── Training Metadata (for reproducibility/auditing) ─────────
        "hyperparams": HYPERPARAMS,
        "final_loss":  avg_loss,
    }

    torch.save(checkpoint, save_path)

    print(f"\n[Saved] Model checkpoint saved to: '{save_path}'")
    print(f"        Vocabulary : {len(vocabulary)} words")
    print(f"        Tags       : {tags}")
    print(f"{'='*60}\n")

    return model, vocabulary, tags


# =============================================================================
# ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    train_model(intents_path="intents.json", save_path="data.pth")
