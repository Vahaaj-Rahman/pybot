# 🐍 PyBot — Offline Python Coding Assistant

A fully offline Python coding assistant powered by **Ollama** and **Streamlit**.
It generates Python code for almost any task — scripts, REST APIs, automations,
data analysis — using any Python library, and runs entirely on your own machine
with no internet after the one-time model download.

Chat in **English**, **Hindi**, or **Telugu** (script or romanized).

---

## Quick Start

### 1. Install Ollama
Download from https://ollama.com and run the installer.

### 2. Pull the model (one time, needs internet)
```bash
ollama pull qwen2.5-coder:3b
```
~1.9 GB. A single model handles both code and chat.

### 3. Start the Ollama server
```bash
ollama serve
```

### 4. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 5. Run the app
```bash
streamlit run app.py
```
Opens in your browser at http://localhost:8501

---

## Files in this project

| File | What it does |
|------|-------------|
| `app.py` | Streamlit chat UI, code runner, and Ollama connection |
| `language_detector.py` | Instant language detection + system prompts |
| `requirements.txt` | Python packages needed |
| `README.md` | This file |

---

## One model, not two

PyBot uses a **single model** (`qwen2.5-coder:3b`) for both Python code and
casual chat. Language detection is instant (Unicode ranges + romanized word
lists) and needs no model at all.

This matters most on **CPU-only / low-RAM machines**: keeping two models loaded
forces Ollama to unload and reload on every topic switch, which is slow. One
small model avoids that entirely and stays resident between messages
(`keep_alive`), so replies after the first are noticeably faster.

### Choosing a model for your hardware

| Model | Size | Good for |
|-------|------|----------|
| `qwen2.5-coder:3b` | 1.9 GB | **Default** — CPU or low-RAM laptops (≤8 GB) |
| `qwen2.5-coder:7b` | 4.7 GB | Machines with a dedicated GPU (6 GB+ VRAM) or 16 GB+ RAM |

To change the model, edit `MODEL` at the top of `language_detector.py`
and pull it with `ollama pull <model>`.

---

## Moving to an offline PC (USB transfer)

1. Copy the entire `PyAssist/` folder to a USB drive.
2. Copy your Ollama models folder too:
   - **Windows:** `C:\Users\<you>\.ollama\models\`
   - **Linux/macOS:** `~/.ollama/models/`
3. Put the Ollama installer on the USB drive.
4. On the offline PC: install Ollama, then
```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## Troubleshooting

**Red status dot / "Ollama not running"**
```bash
ollama serve
```

**Very slow responses (CPU machines)**
- Close other heavy apps — the model shares your system RAM.
- The first reply after startup is slowest (model loads into RAM); later ones are faster.
- Keep chats short; long histories slow every reply.

**"Model not found"**
```bash
ollama list                    # check what's downloaded
ollama pull qwen2.5-coder:3b   # pull it if missing
```
