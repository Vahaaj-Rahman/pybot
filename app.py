"""
PyBot — Offline Python Coding Assistant
Powered by Ollama + Streamlit

Single model:
  qwen2.5-coder:3b  → Python code generation AND casual chat

Run: streamlit run app.py
"""

import streamlit as st
import requests
import json
import re
from language_detector import (
    detect_language, get_system_prompt,
    LANG_DISPLAY, MODEL,
)

# ── Configuration ──────────────────────────────────────────────
OLLAMA_URL = "http://127.0.0.1:11434"
MAX_TOKENS = 2048
KEEP_ALIVE = "30m"          # keep the model resident → no reload between messages

# Generation options tuned for correct code on CPU:
#   low temperature  → more deterministic, more correct code
#   num_ctx 4096     → enough context without slowing CPU inference too much
GEN_OPTIONS = {
    "num_predict":   MAX_TOKENS,
    "temperature":   0.3,
    "top_p":         0.9,
    "repeat_penalty": 1.1,
    "num_ctx":       4096,
}

st.set_page_config(
    page_title="PyBot",
    page_icon="🐍",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
#MainMenu, footer, header,
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"],
[data-testid="stSidebar"],
[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] { display: none !important; }

:root {
    --bg:        #1a1a1e;
    --panel:     #202024;
    --panel-2:   #26262b;
    --border:    #303036;
    --text:      #ececf1;
    --muted:     #9a9aa6;
    --accent:    #10a37f;
    --accent-2:  #14c08f;
    --code-bg:   #0e0e11;
}

html, body { margin: 0; padding: 0; background: var(--bg); color: var(--text); }
.block-container { padding: 0 !important; max-width: 100% !important; }
[data-testid="stAppViewContainer"] { background: var(--bg); }
[data-testid="stMainBlockContainer"] { padding: 0 !important; }

[data-testid="stChatMessage"] {
    max-width: 780px;
    margin: 0 auto 4px auto !important;
    background: transparent !important;
    border: none !important;
    padding: 8px 16px !important;
}
[data-testid="stChatMessage"] pre {
    background: var(--code-bg) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    padding: 14px !important;
    font-size: 13px !important;
}
[data-testid="stChatMessage"] code {
    background: #2a2a30 !important;
    color: #7dd3fc !important;
    padding: 2px 5px !important;
    border-radius: 4px !important;
}
[data-testid="chatAvatarIcon-user"]      { background: var(--accent) !important; border-radius: 6px !important; }
[data-testid="chatAvatarIcon-assistant"] { background: #1f5c48 !important; border-radius: 6px !important; }

[data-testid="stChatInput"] {
    background: var(--panel-2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 14px !important;
}
[data-testid="stChatInput"]:focus-within { border-color: var(--accent) !important; box-shadow: 0 0 0 3px rgba(16,163,127,.15) !important; }
[data-testid="stChatInput"] textarea {
    background: transparent !important;
    color: var(--text) !important;
    font-size: 15px !important;
    border: none !important;
}
[data-testid="stChatInput"] button { background: var(--accent) !important; border-radius: 10px !important; color: white !important; }
[data-testid="stChatInput"] button:disabled { background: #3a3a42 !important; }

[data-testid="stTabs"] {
    background: var(--bg);
    border-bottom: 1px solid var(--border);
    padding: 0 24px;
    position: sticky;
    top: 0;
    z-index: 90;
}
[data-testid="stTabs"] button {
    color: var(--muted) !important;
    font-size: 14px !important;
    font-weight: 500 !important;
    background: transparent !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    padding: 12px 20px !important;
    border-radius: 0 !important;
}
[data-testid="stTabs"] button[aria-selected="true"] {
    color: var(--text) !important;
    border-bottom: 2px solid var(--accent) !important;
}
[data-testid="stSidebar"] { display: none !important; }

div[data-testid="column"]:first-child .stButton button {
    background: transparent !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    border-radius: 8px !important;
    font-size: 12px !important;
    text-align: left !important;
    width: 100% !important;
    padding: 7px 10px !important;
    margin-bottom: 4px !important;
}
div[data-testid="column"]:first-child .stButton button:hover {
    background: var(--panel-2) !important;
    border-color: var(--accent) !important;
}

.stTextArea textarea {
    background: #151518 !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    font-size: 13px !important;
}
.stTextArea textarea:focus { border-color: var(--accent) !important; box-shadow: none !important; }

::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: #3a3a42; border-radius: 3px; }

.sb-title   { font-size: 17px; font-weight: 700; color: var(--text); margin-bottom: 2px; letter-spacing: -0.01em; }
.sb-sub     { font-size: 11px; color: var(--muted); margin-bottom: 10px; }
.sb-section { font-size: 11px; font-weight: 600; color: var(--muted);
              text-transform: uppercase; letter-spacing: 0.08em; margin: 10px 0 6px 0; }
.status-ok  { color: var(--accent-2); font-size: 12px; margin: 0; }
.status-err { color: #ef4444; font-size: 12px; margin: 0; }
.badge      { font-size: 11px; padding: 3px 9px; border-radius: 20px;
              display: inline-block; margin: 3px 3px 0 0; font-weight: 500; }
.badge-lang { background: #14332a; color: var(--accent-2); }
.badge-model{ background: #2a1f38; color: #c084fc; }

/* ── Welcome / hero ── */
.welcome    { text-align: center; padding-top: 64px; color: var(--muted); }
.welcome .logo { font-size: 46px; margin-bottom: 6px; }
.welcome h2 {
    color: var(--text); font-size: 30px; font-weight: 700; margin: 0 0 8px 0;
    letter-spacing: -0.02em;
    background: linear-gradient(90deg, #ececf1, #10a37f);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.welcome p  { font-size: 15px; line-height: 1.8; max-width: 520px; margin: 0 auto; }

/* ── User right-aligned bubble ── */
.user-msg-row {
    display: flex; justify-content: flex-end; align-items: flex-end;
    gap: 10px; max-width: 840px; margin: 6px auto 0 auto; padding: 0 16px;
}
.user-avatar {
    width: 32px; height: 32px; border-radius: 8px; background: var(--accent);
    display: flex; align-items: center; justify-content: center;
    font-size: 14px; color: white; font-weight: 600; flex-shrink: 0;
}
.user-bubble {
    background: var(--panel-2); border-radius: 16px 16px 4px 16px;
    padding: 10px 16px; max-width: 68%; color: var(--text);
    font-size: 14px; line-height: 1.6; white-space: pre-wrap; word-break: break-word;
    border: 1px solid var(--border);
}

/* ── Prompt cards on welcome screen ── */
div[data-testid="stHorizontalBlock"] .stButton button {
    background: var(--panel) !important; border: 1px solid var(--border) !important;
    border-radius: 14px !important; color: var(--text) !important; font-size: 13px !important;
    text-align: left !important; padding: 14px 16px !important; width: 100% !important;
    min-height: 58px !important; height: auto !important; line-height: 1.5 !important;
    white-space: normal !important; transition: background 0.15s, border-color 0.15s, transform 0.1s !important;
}
div[data-testid="stHorizontalBlock"] .stButton button:hover {
    background: var(--panel-2) !important; border-color: var(--accent) !important;
    transform: translateY(-1px) !important;
}

/* ── Edit mode ── */
.msg-full {
    color: var(--text); font-size: 14px; line-height: 1.6; white-space: pre-wrap;
    word-break: break-word; background: #151518; border: 1px solid var(--border);
    border-radius: 8px; padding: 10px 14px; margin: 4px 0;
}

/* ── Copy area ── */
.copy-area [data-testid="stCode"] {
    background: var(--code-bg) !important; border: 1px solid var(--accent) !important;
    border-radius: 8px !important; max-width: 840px; margin: 0 auto;
}

/* ── All small action buttons ── */
.action-btn button, .save-btn button, .cancel-btn button,
.copy-btn button, .retry-btn button {
    min-height: 0 !important; height: 28px !important;
    padding: 0 10px !important; font-size: 12px !important;
    border-radius: 6px !important; line-height: 28px !important;
}
.action-btn button { background: transparent !important; border: none !important; color: var(--muted) !important; }
.action-btn button:hover { background: var(--panel-2) !important; color: var(--text) !important; }
.save-btn button   { background: var(--accent) !important; color: white !important; border: none !important; }
.cancel-btn button { background: transparent !important; color: var(--muted) !important; border: 1px solid var(--border) !important; }
.copy-btn button   { background: transparent !important; color: var(--muted) !important; border: 1px solid var(--border) !important; }
.retry-btn button  { background: transparent !important; color: var(--muted) !important; border: 1px solid var(--border) !important; }
.copy-btn button:hover  { background: var(--panel-2) !important; color: var(--text) !important; }
.retry-btn button:hover { background: var(--panel-2) !important; color: var(--accent) !important; border-color: var(--accent) !important; }

/* ── Download .py button ── */
.dl-btn button {
    min-height: 0 !important; height: 28px !important;
    padding: 0 10px !important; font-size: 12px !important;
    border-radius: 6px !important; line-height: 28px !important;
    background: transparent !important; color: var(--muted) !important;
    border: 1px solid var(--border) !important;
}
.dl-btn button:hover { background: var(--panel-2) !important; color: var(--accent) !important; border-color: var(--accent) !important; }

/* ── Generation stats line ── */
.stats-line { color: var(--muted); font-size: 11px; margin-top: 6px; opacity: .8; }

/* ── Animated "thinking" indicator ── */
.thinking { color: var(--muted); font-size: 14px; padding: 4px 0; }
.thinking span { animation: pyblink 1.4s infinite both; }
.thinking .d2 { animation-delay: .2s; }
.thinking .d3 { animation-delay: .4s; }
@keyframes pyblink { 0%, 80%, 100% { opacity: .15; } 40% { opacity: 1; } }
</style>
""", unsafe_allow_html=True)

# ── Helpers ────────────────────────────────────────────────────

def check_model(model_name):
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        models = [m["name"] for m in r.json().get("models", [])]
        return any(model_name.split(":")[0] in m for m in models)
    except Exception:
        return False


def check_ollama():
    try:
        requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        return True, "Connected"
    except Exception:
        return False, "Ollama not running — run: ollama serve"


def stream_chat(ollama_msgs, placeholder):
    """Stream a reply from the single model into a Streamlit placeholder.

    Returns (reply_text, stats_text). stats_text summarises speed/size and is
    empty when the model doesn't report timing.
    """
    reply = ""
    stats = ""
    try:
        payload = {
            "model":      MODEL,
            "messages":   ollama_msgs,
            "stream":     True,
            "keep_alive": KEEP_ALIVE,
            "options":    GEN_OPTIONS,
        }
        with requests.post(f"{OLLAMA_URL}/api/chat", json=payload,
                           stream=True, timeout=180) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if line:
                    data   = json.loads(line)
                    reply += data.get("message", {}).get("content", "")
                    placeholder.markdown(reply + "▌")
                    if data.get("done"):
                        ec = data.get("eval_count", 0)
                        ed = data.get("eval_duration", 0) / 1e9
                        td = data.get("total_duration", 0) / 1e9
                        if ec and ed:
                            stats = f"⚡ {ec / ed:.1f} tok/s · {ec} tokens · {td:.0f}s"
                        break
        placeholder.markdown(reply)
    except Exception as e:
        reply = f"❌ Error: {e}"
        placeholder.markdown(reply)
    return reply, stats


def extract_code(text):
    """Pull all Python code out of ```python ... ``` blocks in a reply."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL)
    return "\n\n".join(b.rstrip() for b in blocks).strip()


# ── Session state ──────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
    # Each message: {"role": "user"|"assistant", "content": str,
    #                "expanded": bool, "editing": bool}
if "reply_lang" not in st.session_state:
    st.session_state.reply_lang = "english"

ok, status_msg = check_ollama()
has_model      = check_model(MODEL)

QUICK = [
    ("🌐 Web scraper",        "Write a Python script that scrapes all article titles and links from a news website using requests and BeautifulSoup"),
    ("📊 CSV → chart",        "Read a CSV file with pandas and plot a bar chart of totals per category with matplotlib"),
    ("🔌 REST API",           "Build a small Flask REST API with GET and POST endpoints for a todo list, stored in memory"),
    ("📁 Batch rename files", "Write a script to batch-rename all .jpg files in a folder to a sequential numbered format"),
    ("🤖 Automate email",     "Write Python code to send an email with an attachment using smtplib"),
    ("🧮 CLI calculator",     "Create a command-line calculator that supports +, -, *, /, and parentheses"),
]

# ── Layout ─────────────────────────────────────────────────────
sidebar_col, main_col = st.columns([1, 5], gap="small")

# ── Sidebar ────────────────────────────────────────────────────
with sidebar_col:
    st.markdown('<div class="sb-title">🐍 PyBot</div>', unsafe_allow_html=True)
    st.markdown('<div class="sb-sub">Offline Python Assistant</div>', unsafe_allow_html=True)

    if ok:
        st.markdown('<p class="status-ok">🟢 Ollama connected</p>', unsafe_allow_html=True)
    else:
        st.markdown(f'<p class="status-err">🔴 {status_msg}</p>', unsafe_allow_html=True)

    # Single model status
    st.markdown(
        f'<span class="badge badge-model">{"✅" if has_model else "❌"} {MODEL}</span>',
        unsafe_allow_html=True
    )

    # Live language badge
    lang_label = LANG_DISPLAY.get(st.session_state.reply_lang, "🌐 English")
    st.markdown(
        f'<div style="margin-top:8px">'
        f'<span class="badge badge-lang">{lang_label}</span>'
        f'</div>',
        unsafe_allow_html=True
    )

    st.markdown("---")
    if st.button("🗑️ New chat", use_container_width=True, key="clear"):
        st.session_state.messages   = []
        st.session_state.reply_lang = "english"
        st.rerun()

# ── Main area ──────────────────────────────────────────────────
with main_col:
    tab_chat, tab_help = st.tabs(["💬  Chat", "📖  Help"])

    # ── CHAT ─────────────────────────────────────────────────
    with tab_chat:

        # ── Message renderer ─────────────────────────────────────
        PREVIEW_CHARS = 200

        def render_messages():
            for i, msg in enumerate(st.session_state.messages):
                role    = msg["role"]
                content = msg["content"]

                # ── ASSISTANT: left-aligned via st.chat_message ──
                if role == "assistant":
                    with st.chat_message("assistant"):
                        st.markdown(content)
                        if msg.get("stats"):
                            st.markdown(
                                f'<div class="stats-line">{msg["stats"]}</div>',
                                unsafe_allow_html=True,
                            )
                    code = extract_code(content)
                    # Copy + Retry + optional Download bar below reply
                    _, c1, c2, c3, __ = st.columns([2, 1, 1, 1, 9])
                    with c1:
                        st.markdown('<div class="copy-btn">', unsafe_allow_html=True)
                        if st.button("📋", key=f"copy_{i}", help="Copy response"):
                            st.markdown('<div class="copy-area">', unsafe_allow_html=True)
                            st.code(content, language=None)
                            st.caption("☝️ Click the copy icon on the top-right of the box")
                            st.markdown('</div>', unsafe_allow_html=True)
                        st.markdown('</div>', unsafe_allow_html=True)
                    with c2:
                        st.markdown('<div class="retry-btn">', unsafe_allow_html=True)
                        if st.button("🔄", key=f"retry_{i}", help="Retry"):
                            user_idx = i - 1
                            if user_idx >= 0 and st.session_state.messages[user_idx]["role"] == "user":
                                # Drop this reply; the generate block below regenerates it
                                st.session_state.messages = st.session_state.messages[:i]
                                st.rerun()
                        st.markdown('</div>', unsafe_allow_html=True)
                    with c3:
                        if code:
                            st.markdown('<div class="dl-btn">', unsafe_allow_html=True)
                            st.download_button(
                                "⬇ .py", data=code, file_name="pybot_code.py",
                                mime="text/x-python", key=f"dl_{i}",
                                help="Download the code as a .py file",
                            )
                            st.markdown('</div>', unsafe_allow_html=True)
                    continue

                # ── USER: right-aligned HTML bubble ──────────────
                is_long  = len(content) > PREVIEW_CHARS
                expanded = msg.get("expanded", False)
                editing  = msg.get("editing",  False)

                # Edit mode — textarea replacing the bubble
                if editing:
                    edit_key = f"edit_area_{i}"
                    st.text_area(
                        f"edit_{i}", value=content, height=120,
                        label_visibility="collapsed", key=edit_key,
                    )
                    c1, c2, _ = st.columns([1, 1, 5])
                    with c1:
                        st.markdown('<div class="save-btn">', unsafe_allow_html=True)
                        if st.button("💾 Save", key=f"save_{i}"):
                            new_text = st.session_state.get(edit_key, content)
                            st.session_state.messages[i]["content"]  = new_text
                            st.session_state.messages[i]["editing"]  = False
                            st.session_state.messages[i]["expanded"] = False
                            # Truncate to the edited message; generate block re-replies
                            st.session_state.messages = st.session_state.messages[:i+1]
                            st.rerun()
                        st.markdown('</div>', unsafe_allow_html=True)
                    with c2:
                        st.markdown('<div class="cancel-btn">', unsafe_allow_html=True)
                        if st.button("✕ Cancel", key=f"cancel_{i}"):
                            st.session_state.messages[i]["editing"] = False
                            st.rerun()
                        st.markdown('</div>', unsafe_allow_html=True)
                    continue

                # Normal view — right-aligned bubble
                safe = (content.replace("&", "&amp;")
                               .replace("<", "&lt;")
                               .replace(">", "&gt;"))
                display = (safe[:PREVIEW_CHARS].rstrip() + "…") if (is_long and not expanded) else safe

                st.markdown(f"""
                <div class="user-msg-row">
                    <div class="user-avatar">V</div>
                    <div class="user-bubble">{display}</div>
                </div>
                """, unsafe_allow_html=True)

                # Action buttons (expand + edit), right-aligned
                _, ac1, ac2, ac3 = st.columns([6, 1, 1, 1])
                if is_long:
                    with ac1:
                        st.markdown('<div class="action-btn">', unsafe_allow_html=True)
                        if st.button("▲ Less" if expanded else "▼ More", key=f"expand_{i}"):
                            st.session_state.messages[i]["expanded"] = not expanded
                            st.rerun()
                        st.markdown('</div>', unsafe_allow_html=True)
                    with ac2:
                        st.markdown('<div class="action-btn">', unsafe_allow_html=True)
                        if st.button("✏ Edit", key=f"edit_{i}"):
                            st.session_state.messages[i]["editing"] = True
                            st.rerun()
                        st.markdown('</div>', unsafe_allow_html=True)
                else:
                    with ac3:
                        st.markdown('<div class="action-btn">', unsafe_allow_html=True)
                        if st.button("✏ Edit", key=f"edit_{i}"):
                            st.session_state.messages[i]["editing"] = True
                            st.rerun()
                        st.markdown('</div>', unsafe_allow_html=True)

        # ── Render history or welcome screen ─────────────────────
        # The welcome screen only shows while there are no messages, so it
        # disappears the instant the first message is added (we append + rerun
        # on submit, rather than streaming inline before the rerun).
        if not st.session_state.messages:
            st.markdown(f"""
            <div class="welcome">
                <div class="logo">🐍</div>
                <h2>PyBot</h2>
                <p>
                Your offline Python coding assistant — generate scripts, APIs,
                automations and more for any task, using any Python library.<br>
                Chat in <b>English</b>, <b>Hindi</b> or <b>Telugu</b> — script or romanized.
                </p>
            </div>
            """, unsafe_allow_html=True)
            row1 = st.columns(3)
            row2 = st.columns(3)
            for idx_q, (col, (label, full_prompt)) in enumerate(zip(row1 + row2, QUICK)):
                with col:
                    if st.button(label, key=f"wp_{idx_q}", use_container_width=True):
                        st.session_state.messages.append({
                            "role": "user", "content": full_prompt,
                            "expanded": False, "editing": False,
                        })
                        st.rerun()
        else:
            render_messages()

        # ── Generate a reply when the last message awaits one ────
        # Runs BEFORE the input is drawn, so the streamed reply appears
        # above the input box, never below it. Covers new messages, retry,
        # and edits alike — all of them leave a user message as the last one.
        if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
            if not ok:
                st.error(f"⚠️ {status_msg}")
            else:
                last_user = st.session_state.messages[-1]["content"]
                lang   = detect_language(last_user, last_lang=st.session_state.reply_lang)
                system = get_system_prompt(lang)
                st.session_state.reply_lang = lang

                ollama_msgs = [{"role": "system", "content": system}]
                for m in st.session_state.messages:
                    ollama_msgs.append({"role": m["role"], "content": m["content"]})

                with st.chat_message("assistant"):
                    placeholder = st.empty()
                    placeholder.markdown(
                        '<div class="thinking">⚙ PyBot is thinking'
                        '<span class="d1">.</span><span class="d2">.</span>'
                        '<span class="d3">.</span></div>',
                        unsafe_allow_html=True,
                    )
                    reply, stats = stream_chat(ollama_msgs, placeholder)

                st.session_state.messages.append({
                    "role": "assistant", "content": reply, "stats": stats,
                    "expanded": False, "editing": False,
                })
                st.rerun()

        # ── Input — always rendered LAST so it sits below the chat ──
        user_input = st.chat_input("Message PyBot…  (Enter to send, Shift+Enter for new line)")
        if user_input:
            st.session_state.messages.append({
                "role": "user", "content": user_input,
                "expanded": False, "editing": False,
            })
            st.rerun()

    # ── HELP ─────────────────────────────────────────────────
    with tab_help:
        st.markdown(f"""
### 🚀 Setup — First time only

**Step 1 — Install Ollama**
Download from https://ollama.com and install.

**Step 2 — Pull the model** (needs internet, do this once)
```
ollama pull {MODEL}
```

**Step 3 — Start Ollama server**
```
ollama serve
```

**Step 4 — Install Python dependencies**
```
pip install -r requirements.txt
```

**Step 5 — Run PyBot**
```
streamlit run app.py
```

---

### 🤖 One model does everything

PyBot uses a **single model** — `{MODEL}` — for both Python code and casual
chat. Language detection is instant (Unicode + word patterns) and needs no
model, so there's no model-swapping and no reload delay between messages.

The model stays resident for {KEEP_ALIVE} after each message (`keep_alive`),
so replies after the first are noticeably faster.

---

### 🌐 Supported languages

- English
- Hindi script (नमस्ते) + Romanized Hindi (kya haal hai)
- Telugu script (నమస్కారం) + Romanized Telugu (ela unnav)

---

### ⚡ Speed tips (CPU-only machines)

- Close other heavy apps — the model shares your system RAM.
- Keep chats short; long histories slow every reply on CPU.
- The **first** reply after starting is slowest (model loads into RAM);
  later replies are faster while the model stays warm.

---

### 💾 USB transfer to offline PC
1. Copy the entire `PyAssist/` folder to USB
2. Copy `C:\\Users\\<you>\\.ollama\\models\\` to USB
3. Put the Ollama installer on USB
4. On the offline PC:
```
pip install -r requirements.txt
streamlit run app.py
```

---

### 🛠 Ollama commands
```
ollama list           see downloaded models
ollama pull <model>   download a model
ollama ps             check what's loaded in memory
ollama serve          start the server
```
        """)
