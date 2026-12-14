import streamlit as st
import requests
from pathlib import Path

API_URL = "http://localhost:8000/api"

LOGO_PATH = Path(__file__).parent / "uploads" / "copilot_logo.webp"

st.set_page_config(page_title="DeskPilot AI",
                   page_icon=str(LOGO_PATH), layout="centered")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;800&display=swap');

html, body, [class*="css"], .stMarkdown, .stChatInput textarea {
    font-family: 'Manrope', sans-serif;
}

#MainMenu, footer, header {visibility: hidden;}
.stApp { background: #F5F7FB; }
.block-container { max-width: 820px; padding-top: 2rem; }

/* Hero */
.hero {
    background: linear-gradient(135deg, #0F2A4A 0%, #14506B 60%, #1B8A8F 100%);
    border-radius: 20px; padding: 28px 32px; color: #fff; margin-bottom: 22px;
    box-shadow: 0 10px 30px rgba(15, 42, 74, .25);
}
.hero h1 { font-size: 1.9rem; font-weight: 800; margin: 0 0 6px 0; color: #fff; }
.hero p  { margin: 0; opacity: .85; font-size: .98rem; }

/* Sidebar */
section[data-testid="stSidebar"] { background: #0F2A4A; }
section[data-testid="stSidebar"] * { color: #E6EEF8 !important; }
section[data-testid="stSidebar"] .stButton > button {
    background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.15);
    border-radius: 12px; text-align: left; width: 100%; font-size: .85rem;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(255,255,255,.16); border-color: #5EE0D0;
}

/* Chat bubbles */
[data-testid="stChatMessage"] {
    background: #FFFFFF !important;
    color: #1D2939 !important;
    border: 1px solid #D5DFEA;
    border-radius: 16px;
    padding: 14px 18px;
    box-shadow: 0 2px 8px rgba(15, 42, 74, .05);
}

/* Chat message text */
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] div,
[data-testid="stChatMessage"] span {
    color: #1D2939 !important;
}

/* Chat input text */
[data-testid="stChatInput"] textarea {
    color: #FFFFFF !important;
    font-family: 'Manrope', sans-serif !important;
    font-size: 15px !important;
    font-weight: 500 !important;
    caret-color: #1B8A8F !important;
}

/* Chat input placeholder */
[data-testid="stChatInput"] textarea::placeholder {
    color: #667085 !important;
}


/* Send button */
[data-testid="stChatInput"] button {
    background: #1B8A8F !important;
    color: #FFFFFF !important;
    border-radius: 10px !important;
    border: none !important;
}

/* Send button hover */
[data-testid="stChatInput"] button:hover {
    background: #146C72 !important;
}

/* Send icon */
[data-testid="stChatInput"] button svg {
    fill: #FFFFFF !important;
    color: #FFFFFF !important;
}

/* Badges & chips */
.badge {
    display: inline-block; padding: 3px 12px; border-radius: 999px;
    font-size: .75rem; font-weight: 600; margin-bottom: 8px;
}
.b-kb   { background: #DDF5EC; color: #0B6B4D; }
.b-web  { background: #FFF1D6; color: #8A5A00; }
.b-chat { background: #E2ECFF; color: #1F4FB2; }
.b-none { background: #FDE2E2; color: #A12222; }
.chip {
    display: inline-block; padding: 4px 12px; margin: 6px 6px 0 0;
    background: #F0F4FA; border: 1px solid #DCE4F0; border-radius: 10px;
    font-size: .8rem; color: #1D3557 !important; text-decoration: none;
}
a.chip:hover { border-color: #1B8A8F; background: #E6F6F6; }
</style>
""",
    unsafe_allow_html=True,
)

# ---------- Source label mapping ----------
SOURCES = {
    "private_kb": ("Company knowledge base", "b-kb"),
    "web_search": ("External web · verify with IT", "b-web"),
    "direct": ("Conversational reply", "b-chat"),
    "insufficient_evidence": ("Not enough evidence", "b-none"),
}

SAMPLES = [
    "How do I reset my password?",
    "How do I connect to the company VPN?",
    "How do I set up MFA on my phone?",
    "My laptop won't connect to Wi-Fi",
]

# ---------- Session state ----------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending" not in st.session_state:
    st.session_state.pending = None

# ---------- Sidebar ----------
with st.sidebar:
    st.image(str(LOGO_PATH), width=130)
    st.markdown("### DeskPilot AI")
    st.caption("Your AI-powered IT support assistant. "
               "Answers from your company knowledge base, "
               "with web search as a backup.")
    st.markdown("---")
    st.markdown("**Try asking**")
    for q in SAMPLES:
        if st.button(q, key=q):
            st.session_state.pending = q
    st.markdown("---")
    if st.button("🗑️ Clear conversation"):
        st.session_state.messages = []
        st.rerun()


# ---------- Rendering helpers ----------
def render_assistant(msg: dict):
    label, css = SOURCES.get(msg["source"], ("Answer", "b-chat"))
    st.markdown(
        f'<span class="badge {css}">{label}</span>', unsafe_allow_html=True)
    st.markdown(msg["content"])

    chips = ""
    for c in msg.get("citations", []):
        if c.get("url"):
            chips += f'<a class="chip" href="{c["url"]}" target="_blank">🌐 {c["title"][:50]}</a>'
        else:
            chips += f'<span class="chip">📄 {c["title"]}</span>'
    if chips:
        st.markdown(chips, unsafe_allow_html=True)

    if msg.get("trace"):
        with st.expander("How the agent got this answer"):
            for step in msg["trace"]:
                st.markdown(f"- {step}")


# ---------- Header ----------
st.markdown(
    """
<div class="hero">
  <h1>DeskPilot AI</h1>
  <p>Ask about VPN, passwords, MFA, devices, software access, and more.</p>
</div>
""",
    unsafe_allow_html=True,
)

if not st.session_state.messages:
    st.info("👋 Ask a question below, or pick one from the sidebar to get started.")

# ---------- Chat history ----------
for m in st.session_state.messages:
    avatar = "🧑‍💻" if m["role"] == "user" else str(LOGO_PATH)

    with st.chat_message(m["role"], avatar=avatar):
        if m["role"] == "user":
            st.markdown(m["content"])
        else:
            render_assistant(m)

# ---------- Input ----------
question = st.chat_input(
    "Describe your IT issue...") or st.session_state.pending
st.session_state.pending = None


if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(question)

    with st.chat_message("assistant", avatar=str(LOGO_PATH)):
        try:
            with st.spinner("Searching the knowledge base..."):

                response = requests.post(
                    f"{API_URL}/chat",
                    json={"question": question},
                    timeout=120
                )

                response.raise_for_status()
                result = response.json()

            reply = {
                "role": "assistant",
                "content": result["answer"],
                "source": result["source_used"],
                "citations": result.get("citations", []),
                "trace": result.get("trace", [])
            }

        except requests.exceptions.Timeout:
            reply = {
                "role": "assistant",
                "content": "The server took too long to respond. Please try again.",
                "source": "insufficient_evidence",
                "citations": [],
                "trace": []
            }

        except requests.exceptions.RequestException:
            reply = {
                "role": "assistant",
                "content": "Unable to connect to the backend. Please check whether FastAPI is running.",
                "source": "insufficient_evidence",
                "citations": [],
                "trace": []
            }

        except Exception:
            reply = {
                "role": "assistant",
                "content": "Something went wrong while processing your question.",
                "source": "insufficient_evidence",
                "citations": [],
                "trace": []
            }

        render_assistant(reply)

    st.session_state.messages.append(reply)
