"""Warm Kitchen visual theme for Cookable's Streamlit UI."""


def get_stylesheet() -> str:
    """Return the app's complete custom stylesheet for one-time injection."""
    return r"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Poppins:wght@500;600;700&display=swap');

    :root {
        --page: #FFF8EE;
        --card: #FFFFFF;
        --border: #EAD9C6;
        --text: #2D2A26;
        --muted: #57514A;
        --primary: #E8833A;
        --chip: #FCE7D6;
        --chip-border: #E8833A;
        --chip-text: #7C2D12;
    }
    html, body, [class*="css"], button, input, textarea {
        font-family: 'Inter', sans-serif;
        color: var(--text);
    }
    h1, h2, h3, h4, .cookable-wordmark, .hero-title,
    .recipe-card-heading h3, .getting-started-step-title {
        font-family: 'Poppins', sans-serif !important;
    }
    .stApp, [data-testid="stAppViewContainer"],
    [data-testid="stAppViewContainer"] .main {
        background: var(--page) !important;
        color: var(--text) !important;
    }
    [data-testid="stAppViewContainer"] .main .block-container {
        max-width: 1800px;
        padding-top: 0.35rem;
        padding-bottom: 2.5rem;
    }
    #MainMenu, footer, [data-testid="stDeployButton"] { display: none !important; }
    [data-testid="stToolbar"] { visibility: hidden !important; height: 0 !important; }

    div[class*="st-key-topbar"] {
        background: #fff;
        border-bottom: 1px solid #F0E4D6;
        border-radius: 0;
        margin: -0.35rem -2.2rem 1.55rem;
        padding: 0.95rem 2.2rem 0.85rem;
    }
    .cookable-brand { display: flex; align-items: center; gap: 0.75rem; min-height: 3.2rem; }
    .cookable-brand-logo { width: 3.25rem; height: 3.25rem; flex: 0 0 3.25rem; }
    .cookable-wordmark { font-size: 2.25rem; line-height: 1; font-weight: 700; letter-spacing: -0.06em; }
    .cook-word { color: var(--text); }
    .able-word { color: var(--primary); }
    div[class*="st-key-nav-cook-active"] button,
    div[class*="st-key-nav-chef-active"] button,
    div[class*="st-key-nav-cook-inactive"] button,
    div[class*="st-key-nav-chef-inactive"] button {
        border-radius: 999px !important;
        font-weight: 600 !important;
        min-height: 2.8rem !important;
        padding: 0.35rem 1.2rem !important;
        white-space: nowrap !important;
    }
    div[class*="st-key-nav-cook-active"] button,
    div[class*="st-key-nav-chef-active"] button {
        background: var(--primary) !important;
        border: 1px solid var(--primary) !important;
        color: #fff !important;
        -webkit-text-fill-color: #fff !important;
    }
    div[class*="st-key-nav-cook-active"] button *,
    div[class*="st-key-nav-chef-active"] button * {
        color: #fff !important;
        -webkit-text-fill-color: #fff !important;
    }
    div[class*="st-key-nav-cook-inactive"] button,
    div[class*="st-key-nav-chef-inactive"] button {
        background: #fff !important;
        border: 1px solid var(--border) !important;
        color: var(--text) !important;
    }
    div[class*="st-key-nav-cook-active"] button:hover,
    div[class*="st-key-nav-chef-active"] button:hover,
    div[class*="st-key-nav-cook-inactive"] button:hover,
    div[class*="st-key-nav-chef-inactive"] button:hover { transform: translateY(-1px); }

    .hero-banner {
        align-items: center;
        background-color: #382519;
        background-image: linear-gradient(rgba(30,20,12,.55), rgba(30,20,12,.55)), var(--hero-image);
        background-position: center 47%;
        background-size: cover;
        border-radius: 18px;
        box-sizing: border-box;
        color: #fff;
        display: flex;
        height: 260px;
        margin: 0 0 1.5rem;
        padding: 1.7rem 2.3rem;
        position: relative;
    }
    .hero-title { color: #fff; font-size: 2.5rem; font-weight: 700; letter-spacing: -0.04em; line-height: 1.18; margin: 0 0 .5rem; }
    .hero-subtitle { color: #FFFFFF !important; font-size: 1.12rem; margin: 0; }

    div[class*="st-key-input-card"],
    div[class*="st-key-getting-started-panel"],
    div[class*="st-key-chef-chat-panel"] {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 16px;
        box-shadow: 0 8px 24px rgba(83, 57, 34, .07);
        padding: 1.1rem 1.2rem;
    }
    div[class*="st-key-input-card"] { min-height: 100%; }
    .section-kicker { color: var(--text); font-family: 'Poppins', sans-serif; font-size: .95rem; font-weight: 600; margin: .65rem 0 .35rem; }
    .input-card-title { color: var(--text); font-family: 'Poppins', sans-serif; font-size: 1.05rem; font-weight: 600; margin: 0 0 .55rem; }
    .pantry-preview { align-items: center; display: flex; flex-wrap: wrap; gap: .35rem; margin: .45rem 0 .65rem; }
    .pantry-chip {
        background: #fff;
        border: 1px solid var(--border);
        border-radius: 999px;
        color: var(--muted);
        display: inline-block;
        font-size: .79rem;
        padding: .3rem .65rem;
    }
    .pantry-count { color: #9A3412; font-size: .8rem; font-weight: 600; margin-left: .15rem; }
    [data-testid="stTextArea"] textarea, [data-testid="stTextInput"] input,
    [data-testid="stSelectbox"] [data-baseweb="select"] > div,
    [data-testid="stNumberInput"] input {
        background: #FFFDFA !important;
        border: 1px solid var(--border) !important;
        border-radius: 10px !important;
        color: var(--text) !important;
    }
    [data-testid="stTextArea"] textarea:focus, [data-testid="stTextInput"] input:focus {
        border-color: #E8833A !important;
        box-shadow: 0 0 0 2px rgba(232,131,58,.12) !important;
    }
    [data-testid="stWidgetLabel"] p, label, [data-testid="stMarkdownContainer"] p { color: var(--text); }
    [data-testid="stPills"] button {
        background: #fff !important;
        border: 1px solid var(--border) !important;
        border-radius: 999px !important;
        color: #403A34 !important;
        font-family: 'Inter', sans-serif !important;
        min-height: 2.25rem !important;
    }
    [data-testid="stPills"] button[aria-pressed="true"] {
        background: var(--chip) !important;
        border-color: var(--chip-border) !important;
        color: var(--chip-text) !important;
        font-weight: 600 !important;
    }
    [data-testid="stExpander"] {
        background: #fff;
        border: 1px solid var(--border) !important;
        border-radius: 11px !important;
    }
    [data-testid="stExpander"] summary { color: var(--text) !important; }
    div[class*="st-key-suggest-recipes"] button {
        background: var(--primary) !important;
        border: 1px solid var(--primary) !important;
        border-radius: 11px !important;
        color: #fff !important;
        font-size: 1rem !important;
        font-weight: 700 !important;
        min-height: 3rem !important;
        margin-top: .8rem;
    }
    div[class*="st-key-suggest-recipes"] button *,
    div[class*="st-key-suggest-recipes"] button {
        color: #fff !important;
        -webkit-text-fill-color: #fff !important;
    }

    .results-heading { color: var(--text); font-size: 1.1rem; font-weight: 600; margin: .15rem 0 .75rem; }
    div[class*="st-key-getting-started-panel"] { padding: 1.4rem 1.5rem; }
    .getting-started-panel-title { color: var(--text); font-size: 1.4rem; font-weight: 600; margin: 0 0 .25rem; }
    .getting-started-copy, .getting-started-step-copy { color: var(--muted); }
    .getting-started-copy { margin: 0 0 1.1rem; }
    .getting-started-step { min-height: 6.8rem; }
    .getting-started-icon {
        align-items: center; background: #FCE7D6; border-radius: 50%; display: flex;
        font-size: 1.05rem; height: 2.45rem; justify-content: center; margin-bottom: .55rem; width: 2.45rem;
    }
    .getting-started-step-title { color: var(--text); font-size: .9rem; font-weight: 600; margin: 0 0 .25rem; }
    .getting-started-step-copy { font-size: .78rem; line-height: 1.45; margin: 0; }
    .sample-prompt-label { color: var(--muted); font-size: .84rem; margin: .5rem 0 .5rem; }
    div[class*="st-key-sample-ingredients-"] button {
        background: #FCE7D6 !important; border: 1px solid #F0D1B4 !important;
        border-radius: 999px !important; color: #7C2D12 !important; font-size: .78rem !important;
        height: auto !important; min-height: 2.45rem; padding: .35rem .55rem !important; white-space: normal !important;
    }

    div[class*="st-key-recipe-card-"]:not([class*="st-key-recipe-card-body-"]) {
        background: #fff;
        border: 1px solid var(--border);
        border-radius: 16px;
        box-shadow: 0 8px 24px rgba(83,57,34,.08);
        height: 100%;
        overflow: hidden;
        padding: 0 0 1rem;
        transition: transform .18s ease, box-shadow .18s ease;
    }
    div[class*="st-key-recipe-card-"]:not([class*="st-key-recipe-card-body-"]):hover { box-shadow: 0 13px 28px rgba(83,57,34,.13); transform: translateY(-3px); }
    .recipe-photo {
        aspect-ratio: 4 / 3;
        background: #F1D9C0;
        display: block;
        object-fit: cover;
        width: 100%;
    }
    .recipe-photo-wrap { position: relative; }
    .recipe-photo-wrap .recipe-score { position: absolute; right: .75rem; top: .7rem; }
    .recipe-generated-label { background: rgba(35,23,15,.68); border-radius: 999px; bottom: .7rem; color: #fff; font-size: .68rem; left: .7rem; padding: .3rem .55rem; position: absolute; }
    .recipe-photo-placeholder { align-items: center; background-color: #F1D9C0; background-position: center; background-size: cover; display: flex; justify-content: center; }
    .recipe-photo-placeholder span { background: rgba(35,23,15,.58); border-radius: 999px; color: #fff; font-size: .78rem; font-weight: 600; padding: .4rem .7rem; }
    div[class*="st-key-recipe-card-body-"] { padding: .9rem 1rem 0; }
    .recipe-card-body { padding: .9rem 1rem 0; }
    .recipe-card-heading { align-items: flex-start; display: flex; gap: .45rem; justify-content: space-between; }
    .recipe-card-heading h3 { color: var(--text); font-size: 1rem; font-weight: 600; line-height: 1.3; margin: .05rem 0 .55rem; }
    .recipe-score { border-radius: 999px; color: #fff; flex: 0 0 auto; font-size: .7rem; font-weight: 700; padding: .26rem .5rem; white-space: nowrap; }
    .recipe-score-green { background: #15803D; }
    .recipe-score-amber { background: #B45309; }
    .recipe-score-muted { background: #70665D; }
    .recipe-meta { display: flex; flex-wrap: wrap; gap: .35rem; margin: 0 0 .55rem; }
    .recipe-meta-pill { background: #fff; border: 1px solid var(--border); border-radius: 999px; color: var(--muted); font-size: .72rem; padding: .18rem .5rem; }
    .recipe-missing-note { background: #FEF3E2; border: 1px solid #F5D9B0; border-radius: 9px; color: #92400E; font-size: .82rem; margin: .55rem 0; padding: .55rem .65rem; }
    .recipe-missing-note ul { margin: .15rem 0 0; padding-left: 1.1rem; }
    .recipe-available-note { background: #EFF8F0; border-radius: 9px; color: #166534; font-size: .8rem; margin: .55rem 0; padding: .5rem .6rem; }
    .recipe-fit-note { color: var(--muted); font-size: .82rem; line-height: 1.45; margin: .55rem 0; }
    .recipe-source { font-size: .76rem; margin: .45rem 0; }
    .recipe-actions [data-testid="stLinkButton"] a { background: #fff !important; border: 1px solid #E8833A !important; border-radius: 9px !important; color: #9A3412 !important; font-size: .75rem !important; padding: .25rem .45rem !important; }
    .recipe-actions [data-testid="stExpander"] { background: #FCE7D6 !important; border-color: #FCE7D6 !important; border-radius: 9px !important; }
    .recipe-actions [data-testid="stExpander"] summary { color: #7C2D12 !important; font-size: .78rem; font-weight: 600; padding: .35rem .45rem !important; }

    .chat-intro { color: var(--muted); margin: .1rem 0 1rem; }
    .chat-suggestion-label { color: var(--muted); font-size: .82rem; margin: .3rem 0 .4rem; }
    div[class*="st-key-chat-suggest-"] button {
        background: #fff !important; border: 1px solid var(--border) !important;
        border-radius: 999px !important; color: #7C2D12 !important;
        font-size: .78rem !important; min-height: 2.3rem !important;
    }
    [data-testid="stChatMessage"] { background: #fff; border: 1px solid var(--border); border-radius: 15px; margin-bottom: .6rem; padding: .75rem .9rem; }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p { color: var(--text); }
    [data-testid="stChatInput"] textarea { background: #fff !important; border: 1px solid var(--border) !important; border-radius: 14px !important; }
    a { color: #9A3412; }
    @media (max-width: 900px) {
        div[class*="st-key-topbar"] { margin-left: -1rem; margin-right: -1rem; padding-left: 1rem; padding-right: 1rem; }
        .hero-banner { height: 220px; padding: 1.25rem; }
        .hero-title { font-size: 1.9rem; }
        .hero-subtitle { font-size: .95rem; }
        .cookable-wordmark { font-size: 1.7rem; }
    }
    </style>
    """
