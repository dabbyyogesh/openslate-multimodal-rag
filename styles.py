"""Custom dark-mode CSS matching the OpenSlate reference screenshots."""

OPENSLATE_CSS = """
<style>
    /* Global Dark Theme Overrides */
    .stApp {
        background-color: #0e0f12;
        color: #f3f4f6;
        font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    }

    /* Hide Streamlit chrome for cleaner SaaS look */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    header[data-testid="stHeader"] {
        background-color: rgba(14, 15, 18, 0.85);
        backdrop-filter: blur(8px);
        border-bottom: 1px solid #1f2229;
    }

    /* Main content padding */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2.5rem;
        max-width: 1400px;
    }

    /* Left Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #13151a;
        border-right: 1px solid #22252d;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.4rem;
    }

    .os-brand {
        font-size: 1.18rem;
        font-weight: 650;
        letter-spacing: -0.02em;
        color: #f9fafb;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    .os-page-title {
        font-size: 1.85rem;
        font-weight: 650;
        letter-spacing: -0.02em;
        color: #f9fafb;
        margin: 0;
        line-height: 1.2;
    }

    .os-subtitle {
        color: #8b92a0;
        font-size: 0.9rem;
        margin-top: 0.25rem;
        margin-bottom: 1.25rem;
    }

    .os-section-label {
        color: #d1d5db;
        font-size: 0.95rem;
        font-weight: 600;
        margin: 0.75rem 0 0.75rem 0;
    }

    .os-muted-label {
        color: #6b7280;
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-weight: 600;
        margin-top: 1rem;
        margin-bottom: 0.45rem;
    }

    /* Cards */
    .os-card {
        background-color: #16181f;
        border: 1px solid #252833;
        border-radius: 12px;
        padding: 1.15rem 1.25rem;
        transition: border-color 0.15s ease, background-color 0.15s ease;
    }
    .os-card:hover {
        border-color: #3b4152;
        background-color: #1a1d26;
    }

    .os-project-icon {
        width: 38px;
        height: 38px;
        border-radius: 9px;
        background-color: #20232d;
        border: 1px solid #2e3240;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.1rem;
        margin-bottom: 0.95rem;
    }

    .os-project-name {
        font-size: 1rem;
        font-weight: 600;
        color: #f3f4f6;
        margin-bottom: 0.2rem;
    }

    .os-project-meta {
        font-size: 0.78rem;
        color: #7c8393;
    }

    /* Empty States */
    .os-empty {
        background-color: #12141a;
        border: 1px dashed #282c38;
        border-radius: 14px;
        padding: 3.4rem 1.5rem;
        text-align: center;
        margin: 1rem 0;
    }
    .os-empty-icon {
        width: 48px;
        height: 48px;
        border-radius: 12px;
        background-color: #1d2029;
        border: 1px solid #2c3140;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 1.35rem;
        margin-bottom: 0.9rem;
    }
    .os-empty-title {
        font-size: 1.08rem;
        font-weight: 600;
        color: #f3f4f6;
        margin-bottom: 0.35rem;
    }
    .os-empty-text {
        font-size: 0.88rem;
        color: #8b92a0;
        max-width: 380px;
        margin: 0 auto;
        line-height: 1.5;
    }

    /* Knowledge Base Panel Header */
    .os-kb-header {
        font-size: 1.05rem;
        font-weight: 600;
        color: #f3f4f6;
        display: flex;
        align-items: center;
        gap: 0.45rem;
        padding-bottom: 0.65rem;
        border-bottom: 1px solid #232630;
        margin-bottom: 0.75rem;
    }

    /* Status & Pipeline Badges */
    .os-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        padding: 0.14rem 0.52rem;
        border-radius: 6px;
        font-size: 0.73rem;
        font-weight: 600;
        letter-spacing: 0.01em;
    }
    .os-badge-ready, .os-badge-text {
        background-color: rgba(34, 197, 94, 0.13);
        color: #4ade80;
        border: 1px solid rgba(34, 197, 94, 0.28);
    }
    .os-badge-processing, .os-badge-image {
        background-color: rgba(168, 85, 247, 0.14);
        color: #c084fc;
        border: 1px solid rgba(168, 85, 247, 0.3);
    }
    .os-badge-table {
        background-color: rgba(59, 130, 246, 0.14);
        color: #60a5fa;
        border: 1px solid rgba(59, 130, 246, 0.3);
    }
    .os-badge-queued {
        background-color: rgba(234, 179, 8, 0.13);
        color: #facc15;
        border: 1px solid rgba(234, 179, 8, 0.28);
    }
    .os-badge-failed {
        background-color: rgba(239, 68, 68, 0.13);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.28);
    }

    /* Pipeline Step Cards (mirrors Screenshots 2 & 4) */
    .os-step-success {
        background-color: rgba(22, 101, 52, 0.22);
        border: 1px solid rgba(34, 197, 94, 0.35);
        color: #4ade80;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        text-align: center;
        font-weight: 500;
        margin-top: 1rem;
    }

    .os-step-fail {
        background-color: rgba(127, 29, 29, 0.25);
        border: 1px solid rgba(239, 68, 68, 0.35);
        color: #fca5a5;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        margin-top: 1rem;
        font-size: 0.88rem;
    }

    .os-progress-card {
        background: linear-gradient(180deg, rgba(88, 28, 135, 0.18) 0%, rgba(24, 24, 34, 0.95) 100%);
        border: 1px solid rgba(168, 85, 247, 0.35);
        border-radius: 12px;
        padding: 1.35rem 1.25rem;
        text-align: center;
        margin: 0.85rem 0;
    }
    .os-progress-title {
        color: #c084fc;
        font-size: 0.92rem;
        font-weight: 600;
        margin-bottom: 0.7rem;
    }
    .os-progress-counter {
        background-color: #16181f;
        border: 1px solid #2b2f3c;
        border-radius: 9px;
        padding: 1.05rem;
        margin-bottom: 0.65rem;
    }
    .os-progress-num {
        font-size: 2rem;
        font-weight: 700;
        color: #c084fc;
        letter-spacing: -0.02em;
    }
    .os-progress-sub {
        color: #9ca3af;
        font-size: 0.82rem;
        margin-top: 0.15rem;
    }

    /* Chunk Cards (mirrors Screenshot 6) */
    .os-chunk-card {
        background-color: #16181f;
        border: 1px solid #272b36;
        border-radius: 10px;
        padding: 0.8rem 0.95rem;
        margin-bottom: 0.45rem;
    }
    .os-chunk-card-active {
        border-color: #a855f7 !important;
        background-color: #1b1726 !important;
    }
    .os-chunk-preview {
        color: #cbd5e1;
        font-size: 0.82rem;
        line-height: 1.45;
        margin-top: 0.4rem;
    }
    .os-inspector-box {
        background-color: #12141a;
        border: 1px solid #252833;
        border-radius: 10px;
        padding: 1rem;
        color: #e5e7eb;
        font-size: 0.86rem;
        line-height: 1.55;
        white-space: pre-wrap;
        max-height: 430px;
        overflow-y: auto;
    }

    /* Chat Header */
    .os-chat-header {
        background-color: #13151a;
        border: 1px solid #242732;
        border-radius: 12px;
        padding: 0.8rem 1.15rem;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }

    /* Styled Buttons */
    div.stButton > button[kind="primary"] {
        background-color: #f9fafb !important;
        color: #0e0f12 !important;
        border: 1px solid #f9fafb !important;
        font-weight: 600 !important;
        border-radius: 9px !important;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #e5e7eb !important;
        border-color: #e5e7eb !important;
    }
    div.stButton > button[kind="secondary"] {
        background-color: #181a22 !important;
        color: #e5e7eb !important;
        border: 1px solid #2a2e3a !important;
        border-radius: 9px !important;
    }
    div.stButton > button[kind="secondary"]:hover {
        background-color: #21242f !important;
        border-color: #3f4558 !important;
    }

    /* Inputs */
    div[data-testid="stTextInput"] input,
    div[data-testid="stTextArea"] textarea {
        background-color: #14161c !important;
        border: 1px solid #2a2e3a !important;
        color: #f3f4f6 !important;
        border-radius: 9px !important;
    }
    div[data-testid="stTextInput"] input:focus,
    div[data-testid="stTextArea"] textarea:focus {
        border-color: #3b82f6 !important;
        box-shadow: 0 0 0 1px #3b82f6 !important;
    }

    /* Dialog dark styling */
    div[role="dialog"] {
        background-color: #15171e !important;
        border: 1px solid #282c38 !important;
        border-radius: 14px !important;
    }

    /* HTML tables rendered inside inspector/sources */
    .os-table-wrap {
        overflow-x: auto;
        border: 1px solid #2a2e3a;
        border-radius: 8px;
        padding: 0.5rem;
        background-color: #111318;
        margin-bottom: 0.75rem;
    }
    .os-table-wrap table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.8rem;
        color: #e5e7eb;
    }
    .os-table-wrap th, .os-table-wrap td {
        border: 1px solid #2a2e3a;
        padding: 0.4rem 0.6rem;
        text-align: left;
    }
    .os-table-wrap th {
        background-color: #1d202a;
        font-weight: 600;
    }

    /* Subtle divider */
    .os-or-divider {
        display: flex;
        align-items: center;
        text-align: center;
        color: #6b7280;
        font-size: 0.75rem;
        font-weight: 600;
        margin: 0.85rem 0;
    }
    .os-or-divider::before,
    .os-or-divider::after {
        content: "";
        flex: 1;
        border-bottom: 1px solid #262a35;
    }
    .os-or-divider::before { margin-right: 0.6rem; }
    .os-or-divider::after { margin-left: 0.6rem; }

    /* Pill count badge */
    .os-count-pill {
        display: inline-block;
        background-color: #20232d;
        color: #d1d5db;
        border: 1px solid #2e3342;
        border-radius: 999px;
        padding: 0.08rem 0.55rem;
        font-size: 0.75rem;
        font-weight: 600;
        margin-left: 0.4rem;
    }

    /* Danger / Delete button styling */
    .os-danger-zone div.stButton > button,
    div[data-testid="stDialog"] button[data-testid="stBaseButton-primary"].os-danger-btn {
        background-color: rgba(239, 68, 68, 0.14) !important;
        color: #f87171 !important;
        border: 1px solid rgba(239, 68, 68, 0.38) !important;
    }
    .os-danger-zone div.stButton > button:hover {
        background-color: rgba(239, 68, 68, 0.25) !important;
        border-color: rgba(239, 68, 68, 0.65) !important;
        color: #fecaca !important;
    }

    /* Better wrapping for horizontal radios (pipeline tabs, chunk filters) */
    div[role="radiogroup"] {
        flex-wrap: wrap !important;
        gap: 0.35rem 0.5rem !important;
    }

    /* Prevent button icon/text awkward clipping */
    div.stButton > button {
        min-height: 2.35rem;
        padding: 0.35rem 0.75rem;
        transition: all 0.15s ease;
    }
    div.stButton > button p {
        margin: 0;
        line-height: 1.2;
    }

    /* Smooth scrollable tab lists without jarring occlusion */
    div[data-baseweb="tab-list"] {
        gap: 0.25rem;
        flex-wrap: wrap !important;
    }
    button[data-baseweb="tab"] {
        padding-left: 0.65rem !important;
        padding-right: 0.65rem !important;
        white-space: nowrap;
    }

    /* Fluid embedded images */
    div[data-testid="stImage"] img {
        max-width: 100%;
        height: auto;
        border-radius: 8px;
        border: 1px solid #252833;
    }

    /* Responsive Dialogs */
    div[role="dialog"] {
        max-width: min(960px, 95vw) !important;
        max-height: 92vh !important;
        overflow-y: auto !important;
    }

    /* Card spacing & equal visual rhythm */
    .os-card {
        overflow-wrap: break-word;
    }

    /* Laptop / Compact Desktop (<= 1280px) */
    @media (max-width: 1280px) {
        .block-container {
            padding-left: 1.5rem;
            padding-right: 1.5rem;
        }
        .os-page-title {
            font-size: 1.65rem;
        }
        div.stButton > button {
            font-size: 0.86rem;
            padding: 0.32rem 0.6rem;
        }
    }

    /* Tablet (<= 1024px) */
    @media (max-width: 1024px) {
        .block-container {
            padding-top: 1.4rem;
            padding-left: 1.15rem;
            padding-right: 1.15rem;
        }
        div[data-testid="stHorizontalBlock"] {
            flex-wrap: wrap !important;
            gap: 0.6rem !important;
        }
        div[data-testid="stColumn"] {
            min-width: 240px !important;
        }
        .os-empty {
            padding: 2.4rem 1.1rem;
        }
    }

    /* Mobile (<= 768px) */
    @media (max-width: 768px) {
        .block-container {
            padding-top: 1rem;
            padding-left: 0.8rem;
            padding-right: 0.8rem;
            padding-bottom: 1.5rem;
        }
        .os-page-title {
            font-size: 1.4rem;
        }
        .os-subtitle {
            font-size: 0.84rem;
            margin-bottom: 0.9rem;
        }
        .os-card {
            padding: 0.9rem 1rem;
        }
        .os-empty {
            padding: 1.8rem 0.9rem;
        }
        .os-progress-num {
            font-size: 1.55rem;
        }
        .os-inspector-box {
            max-height: 280px;
            font-size: 0.82rem;
        }
        div[data-testid="stHorizontalBlock"] {
            flex-direction: column !important;
        }
        div[data-testid="stColumn"] {
            width: 100% !important;
            min-width: 100% !important;
            flex: 1 1 100% !important;
        }
        div[role="dialog"] {
            width: 96vw !important;
            max-width: 96vw !important;
            padding: 0.75rem !important;
        }
    }
</style>
"""
