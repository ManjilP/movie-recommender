"""
app.py  ─  CineMatch: Movie Recommendation App  (with Gemini AI)
-----------------------------------------------------------------
Run with:  streamlit run app.py
Get a FREE Gemini API key at:  https://aistudio.google.com/app/apikey
"""

import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import html as html_lib
import time
import json
import os

# ════════════════════════════════════════════════════════════════
# PERSISTENT KEY STORAGE
# ════════════════════════════════════════════════════════════════
KEYS_FILE = "api_keys.json"

def load_saved_keys() -> dict:
    """Load saved API keys from the local JSON file."""
    if os.path.exists(KEYS_FILE):
        with open(KEYS_FILE, "r") as f:
            return json.load(f)
    return {}

def save_key(provider: str, key: str):
    """Save an API key for a given provider to the local JSON file."""
    keys = load_saved_keys()
    keys[provider] = key
    with open(KEYS_FILE, "w") as f:
        json.dump(keys, f)

def get_default_key(provider: str) -> str:
    """
    Get the default key for a provider.
    Priority: 1) Local api_keys.json  2) Streamlit Cloud secrets
    This means the app works both locally AND when deployed.
    """
    # Check local file first (works on your PC)
    local = load_saved_keys().get(provider, "")
    if local:
        return local
    # Fall back to Streamlit Cloud secrets (works when deployed)
    try:
        return st.secrets.get(provider, "")
    except Exception:
        return ""


# ════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="CineMatch – AI Movie Recommender",
    page_icon="🎬",
    layout="wide",
)

# ════════════════════════════════════════════════════════════════
# CUSTOM CSS
# ════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: #08090f; }
#MainMenu, footer, header { visibility: hidden; }

.hero-wrap {
    background: linear-gradient(135deg, #1a1040 0%, #12103a 40%, #0d1a2e 100%);
    border: 1px solid rgba(130,100,255,0.25);
    border-radius: 24px; padding: 3rem 2.5rem 3.5rem;
    text-align: center; margin-bottom: 2.5rem;
    position: relative; overflow: hidden;
}
.hero-wrap::before {
    content: ''; position: absolute; inset: 0;
    background: radial-gradient(ellipse at 50% 0%, rgba(120,80,255,0.3) 0%, transparent 70%);
    pointer-events: none;
}
.hero-title {
    font-size: 3.4rem; font-weight: 800;
    background: linear-gradient(90deg, #a78bfa, #67e8f9, #a78bfa);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin: 0; letter-spacing: -1px;
}
.hero-sub { color: rgba(200,190,255,0.70); font-size: 1.15rem; margin-top: 0.6rem; }
.hero-badge {
    display: inline-block;
    background: rgba(130,100,255,0.18); border: 1px solid rgba(130,100,255,0.35);
    color: #c4b5fd; padding: 5px 18px; border-radius: 30px;
    font-size: 0.8rem; letter-spacing: 1px; text-transform: uppercase;
    margin-bottom: 1rem; font-weight: 600;
}
.selector-card {
    background: #0f1120; border: 1px solid rgba(130,100,255,0.2);
    border-radius: 18px; padding: 2rem 2.5rem; margin-bottom: 2rem;
}
.stSelectbox > div > div {
    background: #141624 !important; border: 1px solid rgba(130,100,255,0.35) !important;
    border-radius: 12px !important; color: #e0d9ff !important;
}
.stSelectbox label { color: #a78bfa !important; font-weight: 600 !important; font-size:1rem !important; }
div.stButton > button {
    background: linear-gradient(135deg, #7c3aed, #4f46e5) !important;
    color: white !important; border: none !important; border-radius: 14px !important;
    padding: 0.75rem 2rem !important; font-size: 1rem !important;
    font-weight: 700 !important; width: 100% !important;
    box-shadow: 0 4px 20px rgba(124,58,237,0.4) !important;
}
div.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 32px rgba(124,58,237,0.6) !important;
}
.section-title {
    color: #e0d9ff; font-size: 1.3rem; font-weight: 700;
    margin: 1.5rem 0 1rem; padding-bottom: 0.5rem;
    border-bottom: 1px solid rgba(130,100,255,0.2);
}
.movie-card {
    background: linear-gradient(145deg, #0f1120, #141830);
    border: 1px solid rgba(130,100,255,0.18); border-radius: 18px;
    padding: 1.4rem 1.6rem; margin-bottom: 1rem;
    position: relative; overflow: hidden;
    transition: border-color 0.25s, transform 0.25s, box-shadow 0.25s;
}
.movie-card:hover {
    border-color: rgba(167,139,250,0.5); transform: translateY(-3px);
    box-shadow: 0 10px 40px rgba(124,58,237,0.2);
}
.movie-rank {
    font-size: 2.5rem; font-weight: 800; color: rgba(167,139,250,0.15);
    position: absolute; top: 10px; right: 20px; line-height: 1;
}
.movie-title-text { font-size: 1.3rem; font-weight: 700; color: #f0eeff; margin: 0; }
.movie-meta { color: #6b7399; font-size: 0.88rem; margin: 4px 0 10px; }
.movie-overview { color: #9ca3c9; font-size: 0.9rem; line-height: 1.65; }
.badge {
    display: inline-block; background: rgba(124,58,237,0.2);
    border: 1px solid rgba(124,58,237,0.4); color: #c4b5fd;
    padding: 3px 11px; border-radius: 20px;
    font-size: 0.75rem; margin: 2px 2px 6px 0; font-weight: 500;
}
.match-circle { display: flex; flex-direction: column; align-items: center; justify-content: center; min-width: 76px; }
.match-pct {
    font-size: 1.7rem; font-weight: 800;
    background: linear-gradient(135deg, #a78bfa, #67e8f9);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; line-height: 1;
}
.match-label { color: #6b7399; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 1px; margin-top: 2px; }
.rating-row { display: flex; align-items: center; gap: 6px; margin-top: 8px; }
.rating-star { color: #fbbf24; font-size: 0.9rem; }
.rating-num { color: #9ca3c9; font-size: 0.85rem; }

/* AI explanation box */
.ai-box {
    background: linear-gradient(135deg, rgba(16,10,40,0.9), rgba(10,20,50,0.9));
    border: 1px solid rgba(103,232,249,0.25); border-radius: 12px;
    padding: 1rem 1.2rem; margin-top: 1rem;
}
.ai-box-header { color: #67e8f9; font-size: 0.8rem; font-weight: 700; letter-spacing: 1px; text-transform: uppercase; margin-bottom: 6px; }
.ai-box-text { color: #b8e8f5; font-size: 0.88rem; line-height: 1.7; }

/* Sidebar */
.sidebar-tip {
    background: rgba(103,232,249,0.08); border: 1px solid rgba(103,232,249,0.2);
    border-radius: 10px; padding: 0.9rem; font-size: 0.82rem; color: #9ca3c9; line-height: 1.6;
}

/* Chat */
.chat-user { background: rgba(124,58,237,0.15); border: 1px solid rgba(124,58,237,0.3); border-radius: 14px 14px 4px 14px; padding: 0.8rem 1.2rem; color: #e0d9ff; margin-bottom: 0.6rem; }
.chat-ai   { background: rgba(16,10,40,0.8); border: 1px solid rgba(103,232,249,0.2); border-radius: 14px 14px 14px 4px; padding: 0.8rem 1.2rem; color: #b8e8f5; margin-bottom: 0.6rem; }
.chat-label { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 4px; font-weight: 700; }

.how-box {
    background: #0f1120; border: 1px solid rgba(130,100,255,0.15);
    border-radius: 14px; padding: 1.2rem 1.4rem; text-align: center;
}
.how-icon { font-size: 2rem; }
.how-title { color: #c4b5fd; font-weight: 600; font-size: 0.95rem; margin: 6px 0 4px; }
.how-text { color: #6b7399; font-size: 0.82rem; line-height: 1.5; }
</style>
""", unsafe_allow_html=True)



# ════════════════════════════════════════════════════════════════
# MODEL DEFINITIONS
# ════════════════════════════════════════════════════════════════
MODELS = {
    "🟠 Groq – Llama 3.3 70B  (Free, Fastest)": {
        "provider": "groq", "model_id": "llama-3.3-70b-versatile",
        "key_label": "Groq API Key",
        "key_link": "https://console.groq.com/keys",
        "key_hint": "console.groq.com (free)",
    },
    "🟠 Groq – Llama 3.1 8B  (Free, Ultra Fast)": {
        "provider": "groq", "model_id": "llama-3.1-8b-instant",
        "key_label": "Groq API Key",
        "key_link": "https://console.groq.com/keys",
        "key_hint": "console.groq.com (free)",
    },
    "🟢 GPT-4o Mini  (OpenAI – Paid)": {
        "provider": "openai", "model_id": "gpt-4o-mini",
        "key_label": "OpenAI API Key",
        "key_link": "https://platform.openai.com/api-keys",
        "key_hint": "platform.openai.com",
    },
    "🟢 GPT-4o  (OpenAI – Paid, Best)": {
        "provider": "openai", "model_id": "gpt-4o",
        "key_label": "OpenAI API Key",
        "key_link": "https://platform.openai.com/api-keys",
        "key_hint": "platform.openai.com",
    },
    "🔵 Claude 3.5 Haiku  (Anthropic – Paid)": {
        "provider": "anthropic", "model_id": "claude-3-5-haiku-20241022",
        "key_label": "Anthropic API Key",
        "key_link": "https://console.anthropic.com/settings/keys",
        "key_hint": "console.anthropic.com",
    },
}

# ════════════════════════════════════════════════════════════════
# SIDEBAR — MODEL SELECTOR
# ════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🤖 AI Model")
    chosen_model_name = st.selectbox(
        "Choose your LLM:",
        list(MODELS.keys()),
        index=0,
        label_visibility="collapsed",
    )
    chosen_model = MODELS[chosen_model_name]

    provider_key = chosen_model["provider"]
    default_key  = get_default_key(provider_key)

    api_key = st.text_input(
        chosen_model["key_label"],
        type="password",
        value=default_key,
        placeholder="Paste your API key here",
    )

    # Auto-save whenever the key changes (local only — not on cloud)
    if api_key and api_key != default_key:
        try:
            save_key(provider_key, api_key)
        except Exception:
            pass  # read-only filesystem on Streamlit Cloud — that's fine
    st.markdown(f"""
    <div class="sidebar-tip">
      🔑 <strong>Get a key:</strong><br>
      <a href="{chosen_model['key_link']}" target="_blank" style="color:#67e8f9;">
        {chosen_model['key_hint']}
      </a><br><br>
      Without a key you still get cosine-similarity recommendations — just no AI explanations.
    </div>
    """, unsafe_allow_html=True)

    ai_available = bool(api_key and api_key.strip())
    if ai_available:
        st.success(f"✅ {chosen_model_name.split('(')[0].strip()} connected!")
    else:
        st.info("💡 Paste an API key above to enable AI")

    st.markdown("---")
    st.markdown("### 🎬 About")
    st.markdown("<p style='color:#6b7399;font-size:0.85rem;'>65 curated popular movies · Cosine Similarity · Multi-LLM</p>", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════
# DATA
# ════════════════════════════════════════════════════════════════
@st.cache_data
def load_data():
    df = pd.read_csv("movies.csv")
    return df.fillna("")

def preprocess(df):
    df = df.copy()
    df["tags"] = (
        df["genres"].str.replace("|", " ", regex=False) + " " +
        df["keywords"].str.replace("|", " ", regex=False) + " " +
        df["cast"].str.replace("|", " ", regex=False) + " " +
        df["director"] + " " + df["overview"]
    ).str.lower()
    return df

@st.cache_data
def build_similarity(tags: pd.Series):
    cv = CountVectorizer(max_features=5000, stop_words="english")
    matrix = cv.fit_transform(tags).toarray()
    return cosine_similarity(matrix)

def recommend(movie_title, df, similarity):
    idx = df[df["title"] == movie_title].index[0]
    scores = sorted(list(enumerate(similarity[idx])), key=lambda x: x[1], reverse=True)
    results = []
    for rank, (i, score) in enumerate(scores[1:6], start=1):
        row = df.iloc[i]
        results.append({
            "rank": rank, "title": row["title"],
            "genres": row["genres"],  "overview": row["overview"],
            "year": row["year"],      "rating": row["rating"],
            "director": row["director"], "poster": row.get("poster_path", ""),
            "match": round(score * 100, 1),
        })
    return results


# ════════════════════════════════════════════════════════════════
# UNIFIED LLM ROUTER
# ════════════════════════════════════════════════════════════════
def generate_text(prompt: str) -> str:
    """
    Route to the correct LLM provider based on the sidebar selection.
    Uses lazy imports so only the needed library is loaded.
    """
    provider   = chosen_model["provider"]
    model_id   = chosen_model["model_id"]
    key        = api_key.strip()

    for attempt in range(2):
        try:
            if provider == "groq":
                from groq import Groq
                client   = Groq(api_key=key)
                response = client.chat.completions.create(
                    model=model_id,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=300,
                )
                text = response.choices[0].message.content

            elif provider == "openai":
                from openai import OpenAI
                client   = OpenAI(api_key=key)
                response = client.chat.completions.create(
                    model=model_id,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=300,
                )
                text = response.choices[0].message.content

            elif provider == "anthropic":
                import anthropic
                client  = anthropic.Anthropic(api_key=key)
                message = client.messages.create(
                    model=model_id,
                    max_tokens=300,
                    messages=[{"role": "user", "content": prompt}],
                )
                text = message.content[0].text

            else:
                return "_(Unknown provider)_"

            return text.strip() if text else "_(Empty response)_"

        except Exception as e:
            err = str(e)
            if ("429" in err or "quota" in err.lower() or "rate" in err.lower()) and attempt == 0:
                time.sleep(12)   # wait then retry once
                continue
            return f"_(AI error: {err[:150]})_"

    return "_(Could not get a response)_"


# ════════════════════════════════════════════════════════════════
# AI HELPER FUNCTIONS
# ════════════════════════════════════════════════════════════════
def get_ai_explanation(selected: str, movie: dict) -> str:
    prompt = f"""You are a knowledgeable film critic.
A user loves the movie "{selected}".
Explain in exactly 2–3 sentences why they would enjoy "{movie['title']} ({int(movie['year'])})" — directed by {movie['director']}.
Focus on specific shared themes, tone, style, or storytelling techniques. Be insightful and specific."""
    return generate_text(prompt)


def chat_with_ai(question: str, context_movie: str) -> str:
    prompt = f"""You are CineMatch, a friendly AI movie expert.
The user selected: "{context_movie}".
Answer this question helpfully in 3–5 sentences:
{question}"""
    return generate_text(prompt)



# ════════════════════════════════════════════════════════════════
# MAIN APP
# ════════════════════════════════════════════════════════════════
def main():
    df_raw   = load_data()
    df       = preprocess(df_raw)
    sim      = build_similarity(df["tags"])

    # Session state for chat
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # ── Hero ────────────────────────────────────────────────────
    st.markdown("""
    <div class="hero-wrap">
      <div class="hero-badge">✦ Powered by Gemini AI</div>
      <h1 class="hero-title">🎬 CineMatch</h1>
      <p class="hero-sub">Pick a movie you love → get AI-powered recommendations with explanations</p>
    </div>
    """, unsafe_allow_html=True)

    # ── How it works ────────────────────────────────────────────
    h1, h2, h3, h4 = st.columns(4)
    for col, icon, title, text in [
        (h1, "🎥", "Pick a Movie",   "Choose any film from our 65 movie library."),
        (h2, "🧮", "Similarity",     "Cosine similarity finds the 5 closest matches."),
        (h3, "🤖", "AI Explains",   "AI tells you exactly WHY each movie matches."),
        (h4, "💬", "Chat with AI",   "Ask anything about movies below."),
    ]:
        with col:
            st.markdown(f"""<div class="how-box">
              <div class="how-icon">{icon}</div>
              <div class="how-title">{title}</div>
              <div class="how-text">{text}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Movie Selector ──────────────────────────────────────────
    movies_sorted = sorted(df["title"].tolist())
    left, mid, right = st.columns([1, 3, 1])
    with mid:
        selected = st.selectbox("🎥  Choose a movie you love:", movies_sorted,
                                index=movies_sorted.index("Inception"))
        clicked = st.button("✨  Find Similar Movies" + (" + AI Insights" if ai_available else ""))

    # ── Selected movie info ─────────────────────────────────────
    chosen_row = df_raw[df_raw["title"] == selected].iloc[0]
    c_info, c_img = st.columns([3, 1])
    with c_info:
        genres = [g for g in chosen_row["genres"].split("|") if g]
        badges = "".join(f'<span class="badge">{g}</span>' for g in genres)
        stars  = "⭐" * round(float(chosen_row["rating"]) / 2) if chosen_row["rating"] else ""
        st.markdown(f"""
        <div class="selector-card">
          <p style="color:#6b7399;font-size:0.8rem;text-transform:uppercase;letter-spacing:1px;margin-bottom:6px;">Now viewing</p>
          <h2 class="movie-title-text" style="font-size:1.6rem;">{chosen_row['title']}</h2>
          <p class="movie-meta">{int(chosen_row['year'])} · Directed by {chosen_row['director']}</p>
          <div style="margin-bottom:10px;">{badges}</div>
          <p class="movie-overview">{chosen_row['overview']}</p>
          <div class="rating-row">
            <span class="rating-star">{stars}</span>
            <span class="rating-num">&nbsp;{chosen_row['rating']} / 10 &nbsp;IMDb</span>
          </div>
        </div>""", unsafe_allow_html=True)
    with c_img:
        st.image(f"https://image.tmdb.org/t/p/w342{chosen_row['poster_path']}", use_container_width=True)

    # ── Recommendations ─────────────────────────────────────────
    if clicked:
        recs = recommend(selected, df, sim)
        st.markdown(f'<p class="section-title">🍿 Because you liked <strong style="color:#a78bfa">{selected}</strong></p>',
                    unsafe_allow_html=True)

        # Optionally fetch all AI explanations upfront
        ai_explanations = {}
        if ai_available:
            provider = chosen_model["provider"]
            delay = 2 if provider == "gemini" else 0  # Groq/OpenAI/Anthropic have generous limits
            with st.spinner(f"🤖 {chosen_model_name.split('(')[0].strip()} is analysing recommendations..."):
                for idx_r, movie in enumerate(recs):
                    ai_explanations[movie["title"]] = get_ai_explanation(selected, movie)
                    if idx_r < len(recs) - 1 and delay:
                        time.sleep(delay)

        for movie in recs:
            genres = [g for g in movie["genres"].split("|") if g]
            badges = "".join(f'<span class="badge">{g}</span>' for g in genres)
            stars  = "⭐" * round(float(movie["rating"]) / 2) if movie["rating"] else ""
            overview_short = movie["overview"][:220] + ("…" if len(movie["overview"]) > 220 else "")

            card_col, img_col = st.columns([4, 1])

            with card_col:
                # ── Movie card (AI box kept OUT to avoid markdown parser conflicts) ──
                safe_overview = html_lib.escape(overview_short)
                safe_title    = html_lib.escape(movie['title'])
                safe_director = html_lib.escape(movie['director'])
                st.markdown(f"""
                <div class="movie-card">
                  <span class="movie-rank">#{movie['rank']}</span>
                  <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:1rem;">
                    <div style="flex:1;">
                      <h3 class="movie-title-text">{safe_title}</h3>
                      <p class="movie-meta">{int(movie['year'])} \u00b7 Directed by {safe_director}</p>
                      <div>{badges}</div>
                      <p class="movie-overview">{safe_overview}</p>
                      <div class="rating-row">
                        <span class="rating-star">{stars}</span>
                        <span class="rating-num">&nbsp;{movie['rating']} / 10</span>
                      </div>
                    </div>
                    <div class="match-circle">
                      <span class="match-pct">{movie['match']}%</span>
                      <span class="match-label">match</span>
                    </div>
                  </div>
                </div>""", unsafe_allow_html=True)

                # ── AI box as its own separate st.markdown call ──
                if movie["title"] in ai_explanations and ai_explanations[movie["title"]]:
                    label     = html_lib.escape(chosen_model_name.split('(')[0].strip().split(' ', 1)[1])
                    safe_text = html_lib.escape(ai_explanations[movie["title"]])
                    ai_header = "AI: " + label + " says"
                    st.markdown(
                        f'<div class="ai-box" style="margin-top:-6px;border-radius:0 0 14px 14px;border-top:none;">'
                        f'<div class="ai-box-header">{ai_header}</div>'
                        f'<div class="ai-box-text">{safe_text}</div>'
                        f'</div>',
                        unsafe_allow_html=True
                    )

            with img_col:
                poster_url = f"https://image.tmdb.org/t/p/w342{movie['poster']}"
                placeholder = "https://placehold.co/342x513/1a1040/a78bfa?text=No+Poster"
                st.markdown(
                    f'<img src="{poster_url}" '
                    f'onerror="this.onerror=null;this.src=\'{placeholder}\'" '
                    f'style="width:100%;border-radius:10px;display:block;">',
                    unsafe_allow_html=True
                )


    # ════════════════════════════════════════════════════════════
    # AI MOVIE CHAT
    # ════════════════════════════════════════════════════════════
    st.markdown("---")
    st.markdown('<p class="section-title">💬 Chat with CineMatch AI</p>', unsafe_allow_html=True)

    if not ai_available:
        st.markdown("""
        <div style="background:rgba(124,58,237,0.1);border:1px solid rgba(124,58,237,0.3);border-radius:14px;
                    padding:1.5rem;text-align:center;color:#9ca3c9;">
          🔑 Add your <strong style="color:#a78bfa">Gemini API Key</strong> in the sidebar to unlock AI chat.<br>
          Get a free key at <a href="https://aistudio.google.com/app/apikey" target="_blank"
          style="color:#67e8f9;">aistudio.google.com</a>
        </div>""", unsafe_allow_html=True)
    else:
        # Show chat history
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(f"""<div class="chat-user">
                  <div class="chat-label" style="color:#a78bfa;">You</div>
                  {msg['text']}
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""<div class="chat-ai">
                  <div class="chat-label" style="color:#67e8f9;">🤖 CineMatch AI</div>
                  {msg['text']}
                </div>""", unsafe_allow_html=True)

        # Chat input
        q_col, btn_col = st.columns([5, 1])
        with q_col:
            question = st.text_input(
                "Ask anything about movies…",
                placeholder=f'e.g. "Why is {selected} so popular?" or "What should I watch after Interstellar?"',
                label_visibility="collapsed",
                key="chat_input"
            )
        with btn_col:
            send = st.button("Send 📨", use_container_width=True)

        # Quick suggestion buttons
        st.markdown("<p style='color:#6b7399;font-size:0.8rem;margin:6px 0 4px;'>Quick questions:</p>", unsafe_allow_html=True)
        qb1, qb2, qb3 = st.columns(3)
        with qb1:
            if st.button(f'Why is "{selected}" so good?'):
                question = f'Why is "{selected}" considered a great movie?'
                send = True
        with qb2:
            if st.button("Hidden gem recommendations"):
                question = "What are 3 hidden gem movies most people haven't seen but should?"
                send = True
        with qb3:
            if st.button("What mood is this movie?"):
                question = f'What mood or emotion does "{selected}" leave you with?'
                send = True

        if send and question:
            st.session_state.chat_history.append({"role": "user", "text": question})
            with st.spinner("🤖 Thinking..."):
                answer = chat_with_ai(question, selected)
            st.session_state.chat_history.append({"role": "ai", "text": answer})
            st.rerun()

        if st.session_state.chat_history:
            if st.button("🗑️ Clear chat"):
                st.session_state.chat_history = []
                st.rerun()

    # ── Footer ──────────────────────────────────────────────────
    st.markdown("""
    <br><p style="text-align:center;color:#3d4468;font-size:0.8rem;">
      Powered by Cosine Similarity + Google Gemini · Poster images © TMDB
    </p>""", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
