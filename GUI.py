# =============================================================================
# FILE: gui.py
# PURPOSE: PyQt5 GUI Interface for StateLife AI Insurance Chatbot
# PROJECT: Life Insurance Intent-Based NLP Chatbot
# AUTHOR:  Senior AI/ML Engineer
# =============================================================================
#
# REQUIREMENTS:
#   pip install PyQt5
#
# RUN:
#   python gui.py
#
# HOW IT WORKS:
#   - Loads the trained model (data.pth) exactly like chat.py
#   - User types in the input box → clicks Send or presses Enter
#   - Message appears as a RIGHT-aligned bubble (user)
#   - Bot response appears as LEFT-aligned bubble (bot)
#   - Multi-intent detection is also supported
# =============================================================================

import sys
import json
import random
import torch
import numpy as np

# ── ADDED: winsound for sound notification (built-in, no install needed) ──
import winsound

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout,
    QHBoxLayout, QTextEdit, QLineEdit, QPushButton,
    QScrollArea, QLabel, QFrame, QSizePolicy
)
from PyQt5.QtCore import (
    Qt, QThread, pyqtSignal, QPropertyAnimation,
    QEasingCurve, QSize, QTimer
)
from PyQt5.QtGui import (
    QFont, QColor, QPalette, QIcon,
    QTextCursor, QLinearGradient, QPainter
)

# ── ADDED: QApplication clipboard access ──────────────────────────────────
from PyQt5.QtWidgets import QApplication as QApp

# Import our custom NLP + model modules
from nltk_utils import tokenize, bag_of_words
from model import NeuralNet

# =============================================================================
# CONFIGURATION
# =============================================================================
MODEL_PATH             = "data.pth"
INTENTS_PATH           = "intents.json"
CONFIDENCE_THRESHOLD   = 0.60
MULTI_INTENT_THRESHOLD = 0.15
BOT_NAME               = "StateLife AI"

FALLBACK_RESPONSES = [
    "Sorry, I don't quite understand that. Could you rephrase?",
    "I'm not sure I understood your query. Try asking about term insurance, premiums, claims, or policy renewal.",
    "Mujhe samajh nahi aaya. Kya aap dobara pooch sakte hain?",
    "My knowledge is limited to life insurance topics. Could you clarify?",
]

# =============================================================================
# COLOR PALETTE — Light Modern Theme
# =============================================================================
COLORS = {
    "bg_main":        "#F5F7FA",
    "bg_chat":        "#FFFFFF",
    "bg_input":       "#FFFFFF",
    "bg_header":      "#1A73E8",
    "user_bubble":    "#1A73E8",
    "user_text":      "#FFFFFF",
    "bot_bubble":     "#F1F3F4",
    "bot_text":       "#202124",
    "send_btn":       "#1A73E8",
    "send_btn_hover": "#1557B0",
    "input_border":   "#DADCE0",
    "timestamp":      "#9AA0A6",
    "header_text":    "#FFFFFF",
    "online_dot":     "#34A853",
    "shadow":         "#E8EAED",
    "typing_dot":     "#9AA0A6",
}

# ── ADDED: Dark Mode Color Palette ────────────────────────────────────────
COLORS_DARK = {
    "bg_main":        "#1E1E2E",
    "bg_chat":        "#181825",
    "bg_input":       "#1E1E2E",
    "bg_header":      "#11111B",
    "user_bubble":    "#1A73E8",
    "user_text":      "#FFFFFF",
    "bot_bubble":     "#2A2A3E",
    "bot_text":       "#CDD6F4",
    "send_btn":       "#1A73E8",
    "send_btn_hover": "#1557B0",
    "input_border":   "#313244",
    "timestamp":      "#6C7086",
    "header_text":    "#CDD6F4",
    "online_dot":     "#A6E3A1",
    "shadow":         "#313244",
    "typing_dot":     "#6C7086",
}

# =============================================================================
# SECTION 1: MODEL LOADER
# =============================================================================
def load_model():
    """Load trained NeuralNet from data.pth checkpoint."""
    device     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(MODEL_PATH, map_location=device)

    model = NeuralNet(
        input_size   = checkpoint["input_size"],
        hidden_size  = checkpoint["hidden_size"],
        num_classes  = checkpoint["output_size"],
        dropout_prob = checkpoint.get("dropout_prob", 0.3)
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, checkpoint["vocabulary"], checkpoint["tags"], device


def predict_response(user_input, model, vocabulary, tags, device, intents_data):
    """
    Full inference pipeline — returns bot response string.
    Supports multi-intent detection for complex queries.
    """
    tokens       = tokenize(user_input)
    bow_vector   = bag_of_words(tokens, vocabulary)
    input_tensor = torch.from_numpy(bow_vector).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(input_tensor)

    all_probs = torch.softmax(logits, dim=1).cpu().numpy().flatten()

    detected = sorted(
        [(tags[i], float(p)) for i, p in enumerate(all_probs) if p >= MULTI_INTENT_THRESHOLD],
        key=lambda x: x[1], reverse=True
    )

    if len(detected) >= 2 and detected[1][1] >= MULTI_INTENT_THRESHOLD and detected[0][1] >= CONFIDENCE_THRESHOLD:
        parts = [f"Your question covers multiple topics — here's a complete answer:\n"]
        for tag, conf in detected[:3]:
            if conf >= MULTI_INTENT_THRESHOLD:
                for intent in intents_data['intents']:
                    if intent['tag'] == tag:
                        label    = tag.replace("_", " ").title()
                        response = random.choice(intent['responses'])
                        parts.append(f"📌 {label}:\n{response}")
                        break
        return "\n\n".join(parts)

    if not detected:
        return random.choice(FALLBACK_RESPONSES)
    top_tag, top_conf = detected[0][0], detected[0][1]
    if top_conf < CONFIDENCE_THRESHOLD:
        return random.choice(FALLBACK_RESPONSES)

    for intent in intents_data['intents']:
        if intent['tag'] == top_tag:
            return random.choice(intent['responses'])

    return random.choice(FALLBACK_RESPONSES)


# =============================================================================
# SECTION 2: WORKER THREAD
# =============================================================================
class BotWorker(QThread):
    """Background thread for model inference — keeps UI responsive."""
    response_ready = pyqtSignal(str)

    def __init__(self, user_input, model, vocabulary, tags, device, intents_data):
        super().__init__()
        self.user_input   = user_input
        self.model        = model
        self.vocabulary   = vocabulary
        self.tags         = tags
        self.device       = device
        self.intents_data = intents_data

    def run(self):
        self.msleep(600)
        response = predict_response(
            self.user_input, self.model, self.vocabulary,
            self.tags, self.device, self.intents_data
        )
        self.response_ready.emit(response)


# =============================================================================
# SECTION 3: MESSAGE BUBBLE WIDGET
# =============================================================================
class MessageBubble(QFrame):
    """
    A single chat message bubble.
    User messages: right-aligned, blue background.
    Bot messages:  left-aligned, light gray background.
    ADDED: Copy button on bot bubbles.
    """

    def __init__(self, text: str, is_user: bool, timestamp: str = "", colors: dict = None):
        super().__init__()
        self.is_user  = is_user
        self.msg_text = text
        # ── ADDED: accept colors dict for dark/light mode support ──
        self.C = colors if colors else COLORS
        self._build_ui(text, timestamp)

    def _build_ui(self, text: str, timestamp: str):
        outer = QHBoxLayout(self)
        outer.setContentsMargins(12, 4, 12, 4)
        outer.setSpacing(0)

        bubble = QFrame()
        bubble.setObjectName("userBubble" if self.is_user else "botBubble")

        bubble_layout = QVBoxLayout(bubble)
        bubble_layout.setContentsMargins(14, 10, 14, 10)
        bubble_layout.setSpacing(4)

        msg_label = QLabel(text)
        msg_label.setWordWrap(True)
        msg_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        msg_label.setMaximumWidth(480)
        msg_label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)

        font = QFont("Segoe UI", 10)
        msg_label.setFont(font)

        if self.is_user:
            msg_label.setStyleSheet(f"color: {self.C['user_text']}; background: transparent;")
        else:
            msg_label.setStyleSheet(f"color: {self.C['bot_text']}; background: transparent;")

        bubble_layout.addWidget(msg_label)

        if timestamp:
            ts_label = QLabel(timestamp)
            ts_font  = QFont("Segoe UI", 7)
            ts_label.setFont(ts_font)
            ts_label.setStyleSheet(f"color: {'rgba(255,255,255,0.7)' if self.is_user else self.C['timestamp']}; background: transparent;")
            ts_label.setAlignment(Qt.AlignRight if self.is_user else Qt.AlignLeft)
            bubble_layout.addWidget(ts_label)

        # ── ADDED: Copy button — only on bot bubbles ───────────────
        if not self.is_user:
            copy_btn = QPushButton("📋 Copy")
            copy_btn.setFont(QFont("Segoe UI", 7))
            copy_btn.setFixedHeight(22)
            copy_btn.setCursor(Qt.PointingHandCursor)
            copy_btn.setStyleSheet("""
                QPushButton {
                    background: transparent;
                    color: #9AA0A6;
                    border: 1px solid #DADCE0;
                    border-radius: 10px;
                    padding: 0px 8px;
                }
                QPushButton:hover {
                    background: #E8EAED;
                    color: #202124;
                }
            """)
            copy_btn.clicked.connect(self._copy_text)
            copy_layout = QHBoxLayout()
            copy_layout.addWidget(copy_btn)
            copy_layout.addStretch()
            bubble_layout.addLayout(copy_layout)
        # ── END ADDED ───────────────────────────────────────────────

        if self.is_user:
            bubble.setStyleSheet(f"""
                QFrame#userBubble {{
                    background-color: {self.C['user_bubble']};
                    border-radius: 18px;
                    border-bottom-right-radius: 4px;
                }}
            """)
            outer.addStretch()
            outer.addWidget(bubble)
        else:
            bubble.setStyleSheet(f"""
                QFrame#botBubble {{
                    background-color: {self.C['bot_bubble']};
                    border-radius: 18px;
                    border-bottom-left-radius: 4px;
                    border: 1px solid {self.C['shadow']};
                }}
            """)
            outer.addWidget(bubble)
            outer.addStretch()

    # ── ADDED: Copy to clipboard method ───────────────────────────
    def _copy_text(self):
        """Copy bot message text to system clipboard."""
        clipboard = QApp.clipboard()
        clipboard.setText(self.msg_text)


# =============================================================================
# SECTION 4: TYPING INDICATOR WIDGET
# =============================================================================
class TypingIndicator(QFrame):
    """Animated '...' typing indicator shown while bot is processing."""

    def __init__(self):
        super().__init__()
        self._build_ui()
        self._dot_state = 0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._animate)
        self._timer.start(400)

    def _build_ui(self):
        outer = QHBoxLayout(self)
        outer.setContentsMargins(12, 4, 12, 4)

        bubble = QFrame()
        bubble.setStyleSheet(f"""
            QFrame {{
                background-color: {COLORS['bot_bubble']};
                border-radius: 18px;
                border-bottom-left-radius: 4px;
                border: 1px solid {COLORS['shadow']};
            }}
        """)

        layout = QHBoxLayout(bubble)
        layout.setContentsMargins(16, 12, 16, 12)

        self.dot_label = QLabel("● ● ●")
        self.dot_label.setFont(QFont("Segoe UI", 9))
        self.dot_label.setStyleSheet(f"color: {COLORS['typing_dot']}; background: transparent;")
        layout.addWidget(self.dot_label)

        outer.addWidget(bubble)
        outer.addStretch()

    def _animate(self):
        states = ["●  ○  ○", "○  ●  ○", "○  ○  ●"]
        self.dot_label.setText(states[self._dot_state % 3])
        self._dot_state += 1

    def stop(self):
        self._timer.stop()


# =============================================================================
# ADDED: SPLASH SCREEN
# Shows loading screen with progress bar while model loads
# =============================================================================
class SplashScreen(QWidget):
    """Professional splash screen shown while model is loading."""

    def __init__(self):
        super().__init__()
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setFixedSize(420, 260)

        # Center on screen
        screen = QApplication.desktop().screenGeometry()
        x = (screen.width()  - self.width())  // 2
        y = (screen.height() - self.height()) // 2
        self.move(x, y)

        self._build_ui()
        self._progress = 0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._update_progress)
        self._timer.start(30)

    def _build_ui(self):
        self.setStyleSheet("""
            QWidget {
                background-color: #1A73E8;
                border-radius: 16px;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(40, 40, 40, 40)
        layout.setSpacing(12)

        # Shield emoji + name
        icon_label = QLabel("🛡️")
        icon_label.setFont(QFont("Segoe UI", 40))
        icon_label.setAlignment(Qt.AlignCenter)
        icon_label.setStyleSheet("background: transparent; color: white;")

        title_label = QLabel("StateLife AI")
        title_label.setFont(QFont("Segoe UI Semibold", 18, QFont.Bold))
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("background: transparent; color: white;")

        subtitle_label = QLabel("Life Insurance Assistant")
        subtitle_label.setFont(QFont("Segoe UI", 10))
        subtitle_label.setAlignment(Qt.AlignCenter)
        subtitle_label.setStyleSheet("background: transparent; color: rgba(255,255,255,0.8);")

        # Progress bar (custom styled)
        self.progress_bar = QFrame()
        self.progress_bar.setFixedHeight(6)
        self.progress_bar.setStyleSheet("""
            QFrame { background-color: rgba(255,255,255,0.3); border-radius: 3px; }
        """)

        self.progress_fill = QFrame(self.progress_bar)
        self.progress_fill.setFixedHeight(6)
        self.progress_fill.setStyleSheet("""
            QFrame { background-color: white; border-radius: 3px; }
        """)
        self.progress_fill.setFixedWidth(0)

        self.status_label = QLabel("Loading AI Model...")
        self.status_label.setFont(QFont("Segoe UI", 8))
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet("background: transparent; color: rgba(255,255,255,0.7);")

        layout.addWidget(icon_label)
        layout.addWidget(title_label)
        layout.addWidget(subtitle_label)
        layout.addSpacing(8)
        layout.addWidget(self.progress_bar)
        layout.addWidget(self.status_label)

    def _update_progress(self):
        """Animate the progress bar."""
        self._progress += 2
        total_width = self.progress_bar.width()
        filled = int((self._progress / 100) * total_width)
        self.progress_fill.setFixedWidth(max(0, filled))

        # Update status text at different stages
        if self._progress < 30:
            self.status_label.setText("Loading AI Model...")
        elif self._progress < 60:
            self.status_label.setText("Loading vocabulary & intents...")
        elif self._progress < 90:
            self.status_label.setText("Initializing neural network...")
        else:
            self.status_label.setText("Almost ready...")

        if self._progress >= 100:
            self._timer.stop()
# ── END ADDED: SPLASH SCREEN ──────────────────────────────────────────────


# =============================================================================
# SECTION 5: MAIN CHAT WINDOW
# =============================================================================
class ChatWindow(QMainWindow):
    """Main application window — header + chat area + input bar."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("StateLife AI — Insurance Assistant")
        self.setMinimumSize(520, 680)
        self.resize(600, 750)

        # ── ADDED: dark mode state tracker ────────────────────────
        self.is_dark_mode = False
        self.active_colors = COLORS
        # ── END ADDED ──────────────────────────────────────────────

        # Load model
        self.model, self.vocabulary, self.tags, self.device = load_model()
        with open(INTENTS_PATH, 'r', encoding='utf-8') as f:
            self.intents_data = json.load(f)

        self._build_ui()
        self._apply_styles()

        QTimer.singleShot(300, self._show_welcome)

    # ─────────────────────────────────────────────────────────────────
    # UI BUILDER
    # ─────────────────────────────────────────────────────────────────
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # ── HEADER BAR ────────────────────────────────────────────────
        header = QFrame()
        header.setFixedHeight(70)
        header.setObjectName("header")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(20, 0, 20, 0)

        avatar = QLabel("🛡")
        avatar.setFont(QFont("Segoe UI", 22))
        avatar.setFixedSize(44, 44)
        avatar.setAlignment(Qt.AlignCenter)
        avatar.setStyleSheet("""
            background: rgba(255,255,255,0.2);
            border-radius: 22px;
        """)

        name_layout = QVBoxLayout()
        name_layout.setSpacing(2)

        bot_name_label = QLabel(BOT_NAME)
        bot_name_label.setFont(QFont("Segoe UI Semibold", 13, QFont.Bold))
        bot_name_label.setStyleSheet(f"color: {COLORS['header_text']}; background: transparent;")

        status_layout = QHBoxLayout()
        status_layout.setSpacing(5)
        dot = QLabel("●")
        dot.setFont(QFont("Segoe UI", 7))
        dot.setStyleSheet(f"color: {COLORS['online_dot']}; background: transparent;")
        status_text = QLabel("Online — Life Insurance Expert")
        status_text.setFont(QFont("Segoe UI", 8))
        status_text.setStyleSheet("color: rgba(255,255,255,0.8); background: transparent;")
        status_layout.addWidget(dot)
        status_layout.addWidget(status_text)
        status_layout.addStretch()

        name_layout.addWidget(bot_name_label)
        name_layout.addLayout(status_layout)

        header_layout.addWidget(avatar)
        header_layout.addSpacing(12)
        header_layout.addLayout(name_layout)
        header_layout.addStretch()

        # ── ADDED: Dark Mode Toggle Button in header ───────────────
        self.dark_btn = QPushButton("🌙")
        self.dark_btn.setFixedSize(36, 36)
        self.dark_btn.setFont(QFont("Segoe UI", 14))
        self.dark_btn.setCursor(Qt.PointingHandCursor)
        self.dark_btn.setToolTip("Toggle Dark Mode")
        self.dark_btn.setStyleSheet("""
            QPushButton {
                background: rgba(255,255,255,0.2);
                border: none;
                border-radius: 18px;
            }
            QPushButton:hover {
                background: rgba(255,255,255,0.35);
            }
        """)
        self.dark_btn.clicked.connect(self._toggle_dark_mode)
        header_layout.addWidget(self.dark_btn)
        header_layout.addSpacing(8)
        # ── END ADDED ──────────────────────────────────────────────

        # ── ADDED: Clear Chat Button in header ────────────────────
        self.clear_btn = QPushButton("🗑 Clear")
        self.clear_btn.setFixedSize(72, 36)
        self.clear_btn.setFont(QFont("Segoe UI", 8))
        self.clear_btn.setCursor(Qt.PointingHandCursor)
        self.clear_btn.setToolTip("Clear all messages")
        self.clear_btn.setStyleSheet("""
            QPushButton {
                background: rgba(255,255,255,0.2);
                color: white;
                border: none;
                border-radius: 18px;
                font-size: 9pt;
            }
            QPushButton:hover {
                background: rgba(255,255,255,0.35);
            }
        """)
        self.clear_btn.clicked.connect(self._clear_chat)
        header_layout.addWidget(self.clear_btn)
        # ── END ADDED ──────────────────────────────────────────────

        main_layout.addWidget(header)

        # ── CHAT SCROLL AREA ──────────────────────────────────────────
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll_area.setObjectName("chatScroll")

        self.chat_container = QWidget()
        self.chat_container.setObjectName("chatContainer")
        self.messages_layout = QVBoxLayout(self.chat_container)
        self.messages_layout.setContentsMargins(0, 16, 0, 16)
        self.messages_layout.setSpacing(6)
        self.messages_layout.addStretch()

        self.scroll_area.setWidget(self.chat_container)
        main_layout.addWidget(self.scroll_area, stretch=1)

        # ── ADDED: Character Counter label above input bar ─────────
        self.char_counter = QLabel("0 / 500")
        self.char_counter.setFont(QFont("Segoe UI", 7))
        self.char_counter.setAlignment(Qt.AlignRight)
        self.char_counter.setStyleSheet(f"color: {COLORS['timestamp']}; padding-right: 20px; background: transparent;")
        self.char_counter.setFixedHeight(16)
        main_layout.addWidget(self.char_counter)
        # ── END ADDED ──────────────────────────────────────────────

        # ── INPUT BAR ─────────────────────────────────────────────────
        input_bar = QFrame()
        input_bar.setObjectName("inputBar")
        input_bar.setFixedHeight(72)
        input_layout = QHBoxLayout(input_bar)
        input_layout.setContentsMargins(16, 12, 16, 12)
        input_layout.setSpacing(10)

        self.input_field = QLineEdit()
        self.input_field.setPlaceholderText("Type your insurance question here...")
        self.input_field.setFont(QFont("Segoe UI", 10))
        self.input_field.setObjectName("inputField")
        self.input_field.returnPressed.connect(self._on_send)
        self.input_field.setFixedHeight(46)

        # ── ADDED: Connect input field to character counter ────────
        self.input_field.textChanged.connect(self._update_char_counter)
        # ── END ADDED ──────────────────────────────────────────────

        self.send_btn = QPushButton("Send ➤")
        self.send_btn.setFont(QFont("Segoe UI Semibold", 10, QFont.Bold))
        self.send_btn.setObjectName("sendBtn")
        self.send_btn.setFixedSize(90, 46)
        self.send_btn.setCursor(Qt.PointingHandCursor)
        self.send_btn.clicked.connect(self._on_send)

        input_layout.addWidget(self.input_field)
        input_layout.addWidget(self.send_btn)

        main_layout.addWidget(input_bar)

    # ─────────────────────────────────────────────────────────────────
    # STYLESHEET
    # ─────────────────────────────────────────────────────────────────
    def _apply_styles(self):
        C = self.active_colors
        self.setStyleSheet(f"""
            QMainWindow {{
                background-color: {C['bg_main']};
            }}
            QFrame#header {{
                background-color: {C['bg_header']};
            }}
            QScrollArea#chatScroll {{
                background-color: {C['bg_chat']};
                border: none;
            }}
            QWidget#chatContainer {{
                background-color: {C['bg_chat']};
            }}
            QFrame#inputBar {{
                background-color: {C['bg_input']};
                border-top: 1px solid {C['input_border']};
            }}
            QLineEdit#inputField {{
                background-color: {C['bg_main']};
                border: 1.5px solid {C['input_border']};
                border-radius: 23px;
                padding: 0px 18px;
                color: {C['bot_text']};
                font-size: 10pt;
            }}
            QLineEdit#inputField:focus {{
                border: 1.5px solid {C['bg_header']};
            }}
            QPushButton#sendBtn {{
                background-color: {C['send_btn']};
                color: white;
                border: none;
                border-radius: 23px;
                font-size: 10pt;
            }}
            QPushButton#sendBtn:hover {{
                background-color: {C['send_btn_hover']};
            }}
            QPushButton#sendBtn:pressed {{
                background-color: #0D47A1;
            }}
            QPushButton#sendBtn:disabled {{
                background-color: {C['input_border']};
                color: {C['timestamp']};
            }}
            QScrollBar:vertical {{
                border: none;
                background: {C['bg_chat']};
                width: 6px;
                border-radius: 3px;
            }}
            QScrollBar::handle:vertical {{
                background: {C['input_border']};
                border-radius: 3px;
                min-height: 30px;
            }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
                height: 0px;
            }}
        """)
        # ── ADDED: update char counter color on theme change ───────
        self.char_counter.setStyleSheet(
            f"color: {C['timestamp']}; padding-right: 20px; background: transparent;"
        )
        # ── END ADDED ──────────────────────────────────────────────

    # ─────────────────────────────────────────────────────────────────
    # WELCOME MESSAGE
    # ─────────────────────────────────────────────────────────────────
    def _show_welcome(self):
        welcome = (
            f"👋 Welcome to {BOT_NAME}!\n\n"
            "I'm your dedicated Life Insurance Assistant. I can help you with:\n\n"
            "🔹 Term & Whole Life Insurance\n"
            "🔹 Premium Calculation\n"
            "🔹 Claim Process & Documents\n"
            "🔹 Policy Renewal & Revival\n"
            "🔹 Nominee / Beneficiary Updates\n\n"
            "How can I assist you today?"
        )
        self._add_bot_bubble(welcome)

    # ─────────────────────────────────────────────────────────────────
    # SEND MESSAGE HANDLER
    # ─────────────────────────────────────────────────────────────────
    def _on_send(self):
        user_text = self.input_field.text().strip()
        if not user_text:
            return

        self.input_field.clear()
        self.input_field.setEnabled(False)
        self.send_btn.setEnabled(False)

        self._add_user_bubble(user_text)

        self.typing = TypingIndicator()
        self.messages_layout.insertWidget(
            self.messages_layout.count() - 1, self.typing
        )
        self._scroll_to_bottom()

        self.worker = BotWorker(
            user_text, self.model, self.vocabulary,
            self.tags, self.device, self.intents_data
        )
        self.worker.response_ready.connect(self._on_response_ready)
        self.worker.start()

    # ─────────────────────────────────────────────────────────────────
    # BOT RESPONSE HANDLER
    # ─────────────────────────────────────────────────────────────────
    def _on_response_ready(self, response: str):
        self.typing.stop()
        self.messages_layout.removeWidget(self.typing)
        self.typing.deleteLater()

        self._add_bot_bubble(response)

        # ── ADDED: Play ding sound when bot responds ───────────────
        try:
            winsound.Beep(1000, 120)  # frequency=1000Hz, duration=120ms
        except Exception:
            pass  # Silently ignore if sound fails (e.g., on non-Windows)
        # ── END ADDED ──────────────────────────────────────────────

        self.input_field.setEnabled(True)
        self.send_btn.setEnabled(True)
        self.input_field.setFocus()

    # ─────────────────────────────────────────────────────────────────
    # BUBBLE HELPERS
    # ─────────────────────────────────────────────────────────────────
    def _add_user_bubble(self, text: str):
        from datetime import datetime
        ts     = datetime.now().strftime("%I:%M %p")
        bubble = MessageBubble(text, is_user=True, timestamp=ts, colors=self.active_colors)
        self.messages_layout.insertWidget(
            self.messages_layout.count() - 1, bubble
        )
        self._scroll_to_bottom()

    def _add_bot_bubble(self, text: str):
        from datetime import datetime
        ts     = datetime.now().strftime("%I:%M %p")
        bubble = MessageBubble(text, is_user=False, timestamp=ts, colors=self.active_colors)
        self.messages_layout.insertWidget(
            self.messages_layout.count() - 1, bubble
        )
        self._scroll_to_bottom()

    def _scroll_to_bottom(self):
        QTimer.singleShot(50, lambda: self.scroll_area.verticalScrollBar().setValue(
            self.scroll_area.verticalScrollBar().maximum()
        ))

    # ── ADDED: Clear Chat ──────────────────────────────────────────
    def _clear_chat(self):
        """Remove all message bubbles and show fresh welcome message."""
        # Remove all widgets except the final stretch item
        while self.messages_layout.count() > 1:
            item = self.messages_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        # Show welcome message again
        QTimer.singleShot(100, self._show_welcome)
    # ── END ADDED ──────────────────────────────────────────────────

    # ── ADDED: Character Counter ───────────────────────────────────
    def _update_char_counter(self, text: str):
        """Update character count label as user types."""
        count = len(text)
        self.char_counter.setText(f"{count} / 500")
        # Turn red if approaching limit
        if count > 450:
            self.char_counter.setStyleSheet("color: #EA4335; padding-right: 20px; background: transparent;")
        elif count > 350:
            self.char_counter.setStyleSheet("color: #FBBC04; padding-right: 20px; background: transparent;")
        else:
            self.char_counter.setStyleSheet(
                f"color: {self.active_colors['timestamp']}; padding-right: 20px; background: transparent;"
            )
        # Block input at 500 chars
        if count >= 500:
            self.input_field.setText(text[:500])
    # ── END ADDED ──────────────────────────────────────────────────

    # ── ADDED: Dark Mode Toggle ────────────────────────────────────
    def _toggle_dark_mode(self):
        """Switch between light and dark color themes."""
        self.is_dark_mode = not self.is_dark_mode
        self.active_colors = COLORS_DARK if self.is_dark_mode else COLORS
        self.dark_btn.setText("☀️" if self.is_dark_mode else "🌙")
        self._apply_styles()
    # ── END ADDED ──────────────────────────────────────────────────


# =============================================================================
# ENTRY POINT — with Splash Screen
# =============================================================================
if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setApplicationName("StateLife AI")
    app.setFont(QFont("Segoe UI", 10))

    # BUG FIX: Rok dein taa ke Splash screen band hone par app kill na ho jaye
    app.setQuitOnLastWindowClosed(False)

    # ── ADDED: Show splash screen while model loads ────────────────
    splash = SplashScreen()
    splash.show()
    app.processEvents()

    # Model loads in background
    window = ChatWindow()

    # ── Function jo Splash band kar ke Main Window dikhayega ───────
    def start_app():
        splash.close()
        window.show()
        app.setQuitOnLastWindowClosed(True) # Wapas normal mode mein laayen

    # Simulate loading time aur safely transition karein
    QTimer.singleShot(3000, start_app)

    sys.exit(app.exec_())