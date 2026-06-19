# =============================================================================
# FILE: model.py
# PURPOSE: Feed-Forward Neural Network Architecture for Intent Classification
# PROJECT: Life Insurance Intent-Based NLP Chatbot
# AUTHOR:  Senior AI/ML Engineer
# =============================================================================
#
# ARCHITECTURE OVERVIEW
# ─────────────────────
# This is a fully-connected (Dense) Feed-Forward Neural Network (FFNN) with:
#
#   Input Layer  → Receives Bag-of-Words vector (size = vocabulary length)
#       ↓
#   Hidden Layer 1 → Linear + BatchNorm + ReLU + Dropout
#       ↓
#   Hidden Layer 2 → Linear + BatchNorm + ReLU + Dropout
#       ↓
#   Hidden Layer 3 → Linear + BatchNorm + ReLU + Dropout
#       ↓
#   Output Layer → Linear (raw logits, one per intent tag)
#
# WHY NO SOFTMAX IN FORWARD PASS?
#   PyTorch's nn.CrossEntropyLoss combines LogSoftmax + NLLLoss internally,
#   so we output raw logits from the final layer. During inference we apply
#   torch.softmax() manually to extract per-class probabilities.
#
# WHY BATCHNORM + DROPOUT?
#   BatchNorm  → Normalizes activations per batch → faster convergence,
#                reduces sensitivity to weight initialization.
#   Dropout    → Randomly zeros neurons during training → prevents overfitting
#                on small NLP datasets like ours.
# =============================================================================

import torch
import torch.nn as nn


class NeuralNet(nn.Module):
    """
    A 3-hidden-layer Feed-Forward Neural Network for multi-class text
    intent classification.

    The network maps a Bag-of-Words input vector to one of N intent classes.

    Args:
        input_size  (int): Number of features = vocabulary (BoW) size.
        hidden_size (int): Number of neurons in each hidden layer.
                           Recommended range: 64–256 for small NLP datasets.
        num_classes (int): Number of unique intent tags (output classes).
        dropout_prob(float): Dropout probability (default 0.3).
                             Higher = more regularization, but risk underfitting.
    """

    def __init__(
        self,
        input_size:   int,
        hidden_size:  int,
        num_classes:  int,
        dropout_prob: float = 0.3
    ):
        super(NeuralNet, self).__init__()

        # ------------------------------------------------------------------
        # LAYER BLOCKS
        # Each block follows: Linear → BatchNorm1d → ReLU → Dropout
        # ------------------------------------------------------------------

        # Block 1: Input Layer → First Hidden Layer
        # input_size  : size of the BoW vocabulary vector
        # hidden_size : number of neurons in the first hidden layer
        self.layer_1 = nn.Sequential(
            nn.Linear(input_size, hidden_size),   # Fully connected layer
            nn.BatchNorm1d(hidden_size),           # Normalize activations
            nn.ReLU(),                             # Non-linear activation
            nn.Dropout(p=dropout_prob)             # Regularization
        )

        # Block 2: First Hidden → Second Hidden Layer
        self.layer_2 = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(),
            nn.Dropout(p=dropout_prob)
        )

        # Block 3: Second Hidden → Third Hidden Layer
        # We reduce dimension slightly to create a bottleneck effect,
        # forcing the network to learn more compact representations.
        self.layer_3 = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.BatchNorm1d(hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(p=dropout_prob)
        )

        # Output Layer: Third Hidden → Output (raw logits per class)
        # NO activation here — CrossEntropyLoss applies softmax internally
        self.output_layer = nn.Linear(hidden_size // 2, num_classes)

        # ------------------------------------------------------------------
        # WEIGHT INITIALIZATION
        # Kaiming (He) initialization is optimal for ReLU activations.
        # It sets weights such that variance is preserved across layers,
        # avoiding vanishing/exploding gradients in deep networks.
        # ------------------------------------------------------------------
        self._initialize_weights()

    def _initialize_weights(self):
        """Apply Kaiming He initialization to all Linear layers."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, nonlinearity='relu')
                if module.bias is not None:
                    nn.init.zeros_(module.bias)  # Zero-initialize biases

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Define the forward pass of the network.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, input_size).
                              Each row is a BoW vector for one training sample.

        Returns:
            torch.Tensor: Raw logits of shape (batch_size, num_classes).
                          Use softmax on this output during inference to get
                          class probabilities.
        """
        # Pass input sequentially through the three hidden blocks
        out = self.layer_1(x)   # (batch, input_size) → (batch, hidden_size)
        out = self.layer_2(out) # (batch, hidden_size) → (batch, hidden_size)
        out = self.layer_3(out) # (batch, hidden_size) → (batch, hidden_size//2)

        # Final linear projection to class logits
        out = self.output_layer(out)  # (batch, hidden_size//2) → (batch, num_classes)

        return out  # Raw logits (no softmax here — handled by loss fn & inference)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Convenience method: run forward pass + softmax to get probabilities.

        Useful during inference when you need confidence scores.

        Args:
            x (torch.Tensor): Input BoW vector, shape (1, input_size).

        Returns:
            torch.Tensor: Probability distribution over all classes,
                          shape (1, num_classes). Values sum to 1.0.
        """
        logits = self.forward(x)
        return torch.softmax(logits, dim=1)

    def count_parameters(self) -> int:
        """Return total number of trainable parameters in the model."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# =============================================================================
# QUICK SELF-TEST
# Run this file directly to validate model instantiation and forward pass.
# Usage: python model.py
# =============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("  MODEL ARCHITECTURE — SELF-TEST")
    print("=" * 60)

    # Simulate realistic hyperparameters
    INPUT_SIZE  = 120   # Typical BoW vocabulary size for our dataset
    HIDDEN_SIZE = 128   # Hidden layer width
    NUM_CLASSES = 10    # Number of intent tags

    # Instantiate the model
    model = NeuralNet(
        input_size  = INPUT_SIZE,
        hidden_size = HIDDEN_SIZE,
        num_classes = NUM_CLASSES
    )

    print(f"\n[1] Model Architecture:")
    print(model)

    print(f"\n[2] Total Trainable Parameters: {model.count_parameters():,}")

    # Create a fake batch (batch_size=4, features=INPUT_SIZE)
    dummy_input = torch.rand(4, INPUT_SIZE)
    output = model(dummy_input)

    print(f"\n[3] Forward Pass Test:")
    print(f"    Input shape  : {dummy_input.shape}")
    print(f"    Output shape : {output.shape}")
    print(f"    Output (logits) :\n{output}")

    # Test probability output
    probs = model.predict_proba(dummy_input[:1])
    print(f"\n[4] predict_proba output (sums to 1.0):")
    print(f"    Probabilities : {probs}")
    print(f"    Sum           : {probs.sum().item():.6f}")

    print("\n[✓] Model self-test passed.")
    print("=" * 60)
