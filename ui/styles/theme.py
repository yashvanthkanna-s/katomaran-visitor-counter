"""NOIR / VISION Swiss-industrial dark theme and CSS tokens."""

TOKENS = {
    "bg_main": "#101311",
    "bg_secondary": "#151A17",
    "bg_elevated": "#1B211D",
    "border": "#242C26",
    "text_primary": "#F2F3EC",
    "text_secondary": "#A4AEA2",
    "text_muted": "#768176",
    "accent": "#C8F36A",
    "success": "#9BCB75",
    "warning": "#E9B65C",
    "error": "#E47B70",
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
  --nv-bg-main: #101311;
  --nv-bg-sec: #151A17;
  --nv-bg-elev: #1B211D;
  --nv-border: #242C26;
  --nv-text: #F2F3EC;
  --nv-text-sec: #A4AEA2;
  --nv-text-muted: #768176;
  --nv-accent: #C8F36A;
  --nv-success: #9BCB75;
  --nv-warning: #E9B65C;
  --nv-error: #E47B70;
}

/* Global canvas & typography */
html, body, [class*="css"], .stApp {
  background-color: var(--nv-bg-main) !important;
  color: var(--nv-text) !important;
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

/* Keep sidebar expand/collapse accessible while hiding Streamlit deploy/menu chrome */
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stStatusWidget"],
[data-testid="stToolbarActions"], [data-testid="stMainMenu"] {
  display: none !important;
}
header[data-testid="stHeader"] {
  background: transparent !important;
  border-bottom: none !important;
  height: 2.75rem !important;
}
[data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapseButton"] {
  visibility: visible !important;
  display: inline-flex !important;
  opacity: 1 !important;
}
[data-testid="stExpandSidebarButton"] button,
[data-testid="stSidebarCollapseButton"] button {
  background-color: var(--nv-bg-sec) !important;
  color: var(--nv-accent) !important;
  border: 1px solid var(--nv-border) !important;
  border-radius: 6px !important;
}
[data-testid="stExpandSidebarButton"] button:hover,
[data-testid="stSidebarCollapseButton"] button:hover {
  border-color: var(--nv-accent) !important;
}

/* Main container restraint */
.block-container {
  max-width: 1440px !important;
  padding: 0.75rem 2.25rem 3rem 2.25rem !important;
}

/* Narrow, structured sidebar */
section[data-testid="stSidebar"] {
  background-color: var(--nv-bg-sec) !important;
  border-right: 1px solid var(--nv-border) !important;
}
section[data-testid="stSidebar"][aria-expanded="true"] {
  min-width: 244px !important;
  max-width: 244px !important;
}
section[data-testid="stSidebar"] > div {
  padding-top: 1.25rem !important;
  padding-left: 1rem !important;
  padding-right: 1rem !important;
}

/* Top page switcher strip (remains accessible even if sidebar is collapsed) */
.st-key-nv_topnav {
  background-color: var(--nv-bg-sec);
  border: 1px solid var(--nv-border);
  border-radius: 8px;
  padding: 0.35rem 0.45rem;
  margin-bottom: 1.1rem;
}
.st-key-nv_topnav .stButton > button {
  border-radius: 6px !important;
  padding: 0.38rem 0.55rem !important;
  font-size: 0.80rem !important;
  white-space: nowrap !important;
}
.st-key-nv_topnav .stButton > button[kind="secondary"] {
  background-color: transparent !important;
  color: var(--nv-text-sec) !important;
  border-color: transparent !important;
}
.st-key-nv_topnav .stButton > button[kind="secondary"]:hover {
  background-color: var(--nv-bg-elev) !important;
  color: var(--nv-text) !important;
  border-color: var(--nv-border) !important;
}
.st-key-nv_topnav .stButton > button[kind="primary"] {
  background-color: var(--nv-bg-elev) !important;
  color: var(--nv-accent) !important;
  border: 1px solid var(--nv-border) !important;
  border-bottom: 2px solid var(--nv-accent) !important;
}

/* Sidebar nav buttons */
section[data-testid="stSidebar"] .stButton > button {
  width: 100%;
  justify-content: flex-start !important;
  text-align: left !important;
  background-color: transparent !important;
  color: var(--nv-text-sec) !important;
  border: 1px solid transparent !important;
  border-radius: 6px !important;
  padding: 0.52rem 0.75rem !important;
  font-size: 0.86rem !important;
  font-weight: 500 !important;
  transition: background-color 0.14s ease, color 0.14s ease, border-color 0.14s ease;
}
section[data-testid="stSidebar"] .stButton > button p {
  text-align: left !important;
  width: 100% !important;
}
section[data-testid="stSidebar"] .stButton > button:hover {
  background-color: var(--nv-bg-elev) !important;
  color: var(--nv-text) !important;
  border-color: var(--nv-border) !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
  background-color: var(--nv-bg-elev) !important;
  color: var(--nv-accent) !important;
  border: 1px solid var(--nv-border) !important;
  border-left: 2px solid var(--nv-accent) !important;
}

/* Main action buttons */
.stButton > button[kind="primary"] {
  background-color: var(--nv-accent) !important;
  color: #101311 !important;
  border: 1px solid var(--nv-accent) !important;
  border-radius: 6px !important;
  font-weight: 600 !important;
  font-size: 0.85rem !important;
}
.stButton > button[kind="secondary"] {
  background-color: var(--nv-bg-elev) !important;
  color: var(--nv-text) !important;
  border: 1px solid var(--nv-border) !important;
  border-radius: 6px !important;
  font-weight: 500 !important;
  font-size: 0.85rem !important;
}
.stButton > button[kind="secondary"]:hover {
  border-color: var(--nv-text-muted) !important;
}

/* Inputs & Selectors */
.stSelectbox > div > div,
.stTextInput > div > div > input,
.stNumberInput > div > div > input,
.stTextArea textarea {
  background-color: var(--nv-bg-sec) !important;
  color: var(--nv-text) !important;
  border: 1px solid var(--nv-border) !important;
  border-radius: 6px !important;
  font-size: 0.88rem !important;
}
.stSelectbox label, .stTextInput label, .stNumberInput label,
.stSlider label, .stCheckbox label, .stRadio label, .stFileUploader label {
  color: var(--nv-text-sec) !important;
  font-size: 0.78rem !important;
  text-transform: uppercase !important;
  letter-spacing: 0.08em !important;
  font-weight: 500 !important;
}

/* Dataframes & tables */
[data-testid="stDataFrame"] {
  border: 1px solid var(--nv-border) !important;
  border-radius: 8px !important;
  background-color: var(--nv-bg-sec) !important;
}

/* Custom typography & surfaces */
.nv-kicker {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.70rem;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--nv-text-muted);
  margin-bottom: 0.35rem;
}
.nv-h1 {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 2.15rem;
  font-weight: 600;
  letter-spacing: -0.025em;
  color: var(--nv-text);
  line-height: 1.12;
  margin: 0;
}
.nv-subtitle {
  font-size: 0.94rem;
  color: var(--nv-text-sec);
  margin-top: 0.35rem;
  margin-bottom: 0;
}
.nv-divider {
  border: none;
  border-top: 1px solid var(--nv-border);
  margin: 1.25rem 0;
}
.nv-panel {
  background-color: var(--nv-bg-sec);
  border: 1px solid var(--nv-border);
  border-radius: 8px;
  padding: 1.15rem 1.25rem;
}
.nv-panel-elev {
  background-color: var(--nv-bg-elev);
  border: 1px solid var(--nv-border);
  border-radius: 8px;
  padding: 1.15rem 1.25rem;
}
.nv-kpi-hero {
  background-color: var(--nv-bg-sec);
  border: 1px solid var(--nv-border);
  border-top: 2px solid var(--nv-accent);
  border-radius: 8px;
  padding: 1.25rem 1.35rem;
}
.nv-kpi-strip {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  border: 1px solid var(--nv-border);
  border-radius: 8px;
  background-color: var(--nv-bg-sec);
  overflow: hidden;
}
.nv-kpi-cell {
  padding: 1.2rem 1.3rem;
  border-right: 1px solid var(--nv-border);
}
.nv-kpi-cell:last-child {
  border-right: none;
}
.nv-num-hero {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 3.1rem;
  font-weight: 700;
  line-height: 1.0;
  letter-spacing: -0.03em;
  font-variant-numeric: tabular-nums;
  color: var(--nv-text);
  margin: 0.3rem 0;
}
.nv-num {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 2.05rem;
  font-weight: 600;
  line-height: 1.05;
  letter-spacing: -0.02em;
  font-variant-numeric: tabular-nums;
  color: var(--nv-text);
  margin: 0.3rem 0;
}
.nv-mono {
  font-family: 'JetBrains Mono', monospace;
  font-variant-numeric: tabular-nums;
}
.nv-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  padding: 0.24rem 0.6rem;
  border-radius: 6px;
  border: 1px solid var(--nv-border);
  background-color: var(--nv-bg-elev);
  color: var(--nv-text-sec);
}
.nv-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  display: inline-block;
}
.nv-kv-row {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  padding: 0.48rem 0;
  border-bottom: 1px solid var(--nv-border);
  font-size: 0.86rem;
}
.nv-kv-row:last-child {
  border-bottom: none;
}
.nv-bar-wrap {
  margin-bottom: 0.95rem;
}
.nv-bar-track {
  height: 7px;
  background-color: var(--nv-bg-elev);
  border: 1px solid var(--nv-border);
  border-radius: 4px;
  overflow: hidden;
  margin-top: 0.3rem;
}
.nv-bar-fill-orig {
  height: 100%;
  background-color: #768176;
}
.nv-bar-fill-opt {
  height: 100%;
  background-color: var(--nv-accent);
}
.nv-log-box {
  background-color: #0C0F0D;
  border: 1px solid var(--nv-border);
  border-radius: 8px;
  padding: 0.9rem 1rem;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.78rem;
  line-height: 1.55;
  max-height: 460px;
  overflow-y: auto;
  color: var(--nv-text-sec);
  white-space: pre-wrap;
}
</style>
"""

