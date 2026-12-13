"""Tema visual Botanical Tropis Cerah dan komponen HTML terukur untuk Streamlit."""

from __future__ import annotations

import html
from typing import Mapping

import streamlit as st

from src.benchmark_data import BIO_ORDER, PHASE_META

# Ilustrasi vektor sisir pisang botani dengan dimensi eksplisit dan aria-hidden untuk dekorasi header.
BANANA_EMBLEM_SVG = """
<svg width="72" height="72" viewBox="0 0 72 72" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true" class="banana-emblem">
  <rect x="2" y="2" width="68" height="68" rx="16" fill="#F6EED5" stroke="#8A6200" stroke-width="2"/>
  <path d="M18 47C26 55 44 54 53 39C57 32 58 24 55 18C52 21 50 28 45 34C38 43 27 45 18 47Z" fill="#F2C12E" stroke="#1B4332" stroke-width="2.2" stroke-linejoin="round"/>
  <path d="M14 39C22 46 39 45 48 31C52 25 53 19 52 15C48 18 45 24 40 29C33 36 22 38 14 39Z" fill="#B9E24A" stroke="#1B4332" stroke-width="2" stroke-linejoin="round"/>
  <path d="M51 15C53 12 56 11 59 12" stroke="#4A3219" stroke-width="3" stroke-linecap="round"/>
  <path d="M27 48C36 47 44 42 49 34" stroke="#8A6200" stroke-width="1.6" stroke-linecap="round"/>
</svg>
""".strip()

THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=JetBrains+Mono:wght@400;500&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {
  --bg-canvas: #FFFDF4;
  --bg-surface: #F6EED5;
  --bg-card: #FFFBF0;
  --ink-primary: #1B4332;
  --ink-secondary: #4A3219;
  --accent-banana: #F2C12E;
  --accent-banana-hover: #E2B01E;
  --accent-ink: #1F180A;
  --border-gold: #8A6200;
  --border-soft: #D6C79C;
  --radius-btn: 10px;
  --radius-card: 12px;
  --radius-frame: 16px;
}

html, body, [data-testid="stAppViewContainer"] {
  background-color: var(--bg-canvas);
  color: var(--ink-primary);
  font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  overflow-x: hidden;
}

[data-testid="stHeader"] {
  background-color: var(--bg-canvas);
  border-bottom: 1px solid var(--border-soft);
}

[data-testid="stSidebar"] {
  background-color: var(--bg-surface);
  border-right: 1.5px solid var(--border-soft);
}

[data-testid="stSidebar"] * {
  color: var(--ink-primary);
}

.block-container {
  max-width: 1180px;
  padding-top: clamp(1.2rem, 2.5vw, 2.2rem);
  padding-bottom: 3rem;
  padding-left: clamp(1rem, 3vw, 2.4rem);
  padding-right: clamp(1rem, 3vw, 2.4rem);
}

h1, h2, h3, .banana-hero-title {
  font-family: 'Fraunces', Georgia, serif;
  color: var(--ink-primary);
  letter-spacing: -0.015em;
}

code, pre, .mono-code {
  font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace;
  font-size: 0.85rem;
}

/* Base interaction affordances: cursor pointer on active controls, high-contrast focus ring. */
button,
[role="tab"],
[role="button"],
summary,
select,
label[for],
[data-testid="stFileUploader"] label,
[data-testid="stRadio"] label,
[data-testid="stCheckbox"] label {
  cursor: pointer;
}

button:disabled,
button[aria-disabled="true"] {
  cursor: not-allowed !important;
  opacity: 0.62;
}

button:focus-visible,
a:focus-visible,
input:focus-visible,
select:focus-visible,
textarea:focus-visible,
[role="tab"]:focus-visible {
  outline: 3px solid var(--ink-primary) !important;
  outline-offset: 2px !important;
}

/* Primary action button: ripe banana yellow accent with dark ink and high-contrast border. */
.stButton > button[kind="primary"],
.stDownloadButton > button {
  background-color: var(--accent-banana);
  color: var(--accent-ink);
  border: 1.5px solid var(--border-gold);
  border-radius: var(--radius-btn);
  min-height: 46px;
  padding: 0.6rem 1.25rem;
  font-weight: 700;
  font-size: 0.96rem;
  transition: background-color 150ms ease, border-color 150ms ease, transform 120ms ease;
}

.stButton > button[kind="primary"]:hover,
.stDownloadButton > button:hover {
  background-color: var(--accent-banana-hover);
  color: var(--accent-ink);
  border-color: var(--ink-secondary);
}

.stButton > button[kind="primary"]:active,
.stDownloadButton > button:active {
  transform: translateY(1px);
  border-color: var(--ink-primary);
}

/* Secondary buttons: warm cream surface with leaf green text. */
.stButton > button[kind="secondary"],
.stButton > button:not([kind="primary"]) {
  background-color: var(--bg-card);
  color: var(--ink-primary);
  border: 1.5px solid var(--border-gold);
  border-radius: var(--radius-btn);
  min-height: 44px;
  padding: 0.55rem 1.05rem;
  font-weight: 600;
  transition: background-color 150ms ease, border-color 150ms ease;
}

.stButton > button[kind="secondary"]:hover,
.stButton > button:not([kind="primary"]):hover {
  background-color: var(--bg-surface);
  border-color: var(--ink-primary);
}

/* Tab bar styling: clear active state via fill, bold weight, and bottom border (not color alone). */
.stTabs [data-baseweb="tab-list"] {
  gap: 0.5rem;
  background-color: var(--bg-surface);
  padding: 0.4rem;
  border-radius: var(--radius-card);
  border: 1.5px solid var(--border-soft);
  flex-wrap: wrap;
}

.stTabs [data-baseweb="tab"] {
  min-height: 44px;
  padding: 0.55rem 1.1rem;
  border-radius: 8px;
  color: var(--ink-secondary);
  font-weight: 600;
  background-color: transparent;
  border: 1.5px solid transparent;
  transition: background-color 150ms ease, color 150ms ease;
}

.stTabs [data-baseweb="tab"]:hover {
  background-color: var(--bg-card);
  color: var(--ink-primary);
}

.stTabs [aria-selected="true"] {
  background-color: var(--accent-banana) !important;
  color: var(--accent-ink) !important;
  border: 1.5px solid var(--border-gold) !important;
  font-weight: 700 !important;
}

.stTabs [data-baseweb="tab-highlight"] {
  display: none;
}

/* Inputs, uploaders, and image frames. */
[data-testid="stFileUploader"] section {
  background-color: var(--bg-card);
  border: 1.5px dashed var(--border-gold);
  border-radius: var(--radius-card);
  padding: 1rem;
}

[data-testid="stImage"] img,
video {
  border-radius: var(--radius-frame);
  border: 1.5px solid var(--border-soft);
  max-width: 100%;
  height: auto;
}

iframe[title*="streamlit_webrtc"] {
  max-width: 100%;
  border-radius: var(--radius-frame);
}

[data-testid="stDataFrame"] {
  border: 1.5px solid var(--border-soft);
  border-radius: var(--radius-card);
  overflow: hidden;
}

/* Hero header block. */
.banana-hero {
  display: flex;
  align-items: center;
  gap: 1.25rem;
  background-color: var(--bg-surface);
  border: 1.5px solid var(--border-gold);
  border-radius: var(--radius-frame);
  padding: clamp(1rem, 2.2vw, 1.6rem) clamp(1.1rem, 2.5vw, 1.8rem);
  margin-bottom: 1.15rem;
}

.banana-emblem {
  flex: 0 0 72px;
}

.banana-hero-title {
  margin: 0 0 0.35rem 0;
  font-size: clamp(1.5rem, 2.7vw, 2.2rem);
  line-height: 1.18;
  color: var(--ink-primary);
}

.banana-hero-sub {
  margin: 0;
  font-size: clamp(0.92rem, 1.25vw, 1rem);
  line-height: 1.5;
  color: var(--ink-secondary);
}

/* 4-stage biological ripeness spectrum strip (identity motif + functional legend). */
.ripeness-strip {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.7rem;
  margin-bottom: 1.4rem;
}

.ripeness-step {
  background-color: var(--bg-card);
  border: 1.5px solid var(--border-soft);
  border-radius: var(--radius-card);
  padding: 0.72rem 0.85rem;
  min-width: 0;
}

.ripeness-step-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  margin-bottom: 0.3rem;
}

.ripeness-chip {
  display: inline-block;
  padding: 0.2rem 0.58rem;
  border-radius: 6px;
  font-size: 0.78rem;
  font-weight: 700;
  line-height: 1.3;
  border: 1px solid rgba(27, 67, 50, 0.25);
}

.ripeness-order {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.75rem;
  font-weight: 600;
  color: var(--ink-secondary);
}

.ripeness-step-desc {
  margin: 0;
  font-size: 0.82rem;
  line-height: 1.4;
  color: var(--ink-secondary);
}

/* Metric and status cards. */
.banana-metric-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.85rem;
  margin: 0.85rem 0 1.2rem 0;
}

.banana-metric-card {
  background-color: var(--bg-card);
  border: 1.5px solid var(--border-soft);
  border-radius: var(--radius-card);
  padding: 0.9rem 1rem;
  min-width: 0;
}

.banana-metric-card.is-focal {
  background-color: var(--bg-surface);
  border-color: var(--border-gold);
}

.banana-metric-label {
  font-size: 0.8rem;
  font-weight: 600;
  color: var(--ink-secondary);
  margin-bottom: 0.25rem;
}

.banana-metric-value {
  font-family: 'Fraunces', Georgia, serif;
  font-size: clamp(1.3rem, 2.2vw, 1.7rem);
  font-weight: 700;
  color: var(--ink-primary);
  line-height: 1.15;
}

.banana-metric-note {
  font-size: 0.78rem;
  color: var(--ink-secondary);
  margin-top: 0.25rem;
  line-height: 1.35;
}

/* Weight readiness pills in sidebar (real state, text + contrast border). */
.weight-status-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  background-color: var(--bg-card);
  border: 1.5px solid var(--border-soft);
  border-radius: 8px;
  padding: 0.55rem 0.7rem;
  margin-bottom: 0.45rem;
}

.weight-status-name {
  font-size: 0.83rem;
  font-weight: 700;
  color: var(--ink-primary);
}

.weight-status-sub {
  font-size: 0.74rem;
  color: var(--ink-secondary);
}

.weight-badge {
  font-size: 0.74rem;
  font-weight: 700;
  padding: 0.18rem 0.5rem;
  border-radius: 6px;
  white-space: nowrap;
}

.weight-badge.ready {
  background-color: #15803D;
  color: #FFFDF4;
}

.weight-badge.missing {
  background-color: #FEF3C7;
  color: #7C2D12;
  border: 1px solid #8A6200;
}

/* Empty, guidance, and notice callout boxes. */
.banana-panel {
  background-color: var(--bg-card);
  border: 1.5px solid var(--border-gold);
  border-radius: var(--radius-card);
  padding: 1.1rem 1.25rem;
  margin: 0.8rem 0 1.1rem 0;
}

.banana-panel.is-error {
  background-color: #FEF2F2;
  border-color: #991B1B;
  color: #991B1B;
}

.banana-panel.is-warn {
  background-color: #FEF3C7;
  border-color: #8A6200;
  color: #7C2D12;
}

.banana-panel h3,
.banana-panel h4 {
  margin: 0 0 0.45rem 0;
  font-size: 1.05rem;
  color: inherit;
}

.banana-panel p,
.banana-panel li {
  font-size: 0.9rem;
  line-height: 1.5;
  color: inherit;
}

.banana-limitation-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.9rem;
  margin-top: 0.65rem;
}

.banana-limitation-card {
  background-color: var(--bg-card);
  border: 1.5px solid var(--border-soft);
  border-radius: var(--radius-card);
  padding: 0.95rem 1.05rem;
}

.banana-limitation-card h4 {
  font-family: 'Plus Jakarta Sans', sans-serif;
  font-size: 0.92rem;
  font-weight: 700;
  color: var(--ink-primary);
  margin: 0 0 0.35rem 0;
}

.banana-limitation-card p {
  font-size: 0.85rem;
  line-height: 1.48;
  color: var(--ink-secondary);
  margin: 0;
}

/* Tablet breakpoint (640px - 1024px): 2-column intermediate state. */
@media (max-width: 1024px) {
  .ripeness-strip,
  .banana-metric-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .banana-limitation-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}

/* Phone breakpoint (< 640px): stacked layout, smaller spacing, zero horizontal overflow. */
@media (max-width: 640px) {
  .banana-hero {
    flex-direction: column;
    align-items: flex-start;
    gap: 0.75rem;
  }
  .banana-emblem {
    width: 56px;
    height: 56px;
    flex-basis: 56px;
  }
  .ripeness-strip,
  .banana-metric-grid,
  .banana-limitation-grid {
    grid-template-columns: 1fr;
  }
  .stTabs [data-baseweb="tab"] {
    flex: 1 1 100%;
    justify-content: flex-start;
  }
}

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    transition-duration: 0.01ms !important;
    animation-duration: 0.01ms !important;
  }
}
</style>
""".strip()


def compact_html(markup: str) -> str:
    """Hapus indentasi dan baris kosong agar CommonMark Streamlit tidak merender HTML sebagai blok kode."""
    return "\n".join(line.strip() for line in markup.splitlines() if line.strip())


def _render_html(markup: str) -> None:
    st.markdown(compact_html(markup), unsafe_allow_html=True)


def inject_banana_theme() -> None:
    st.markdown(THEME_CSS, unsafe_allow_html=True)


def render_hero_header() -> None:
    _render_html(
        f"""
        <header class="banana-hero" role="banner">
          {BANANA_EMBLEM_SVG}
          <div>
            <h1 class="banana-hero-title">Deteksi Tingkat Kematangan Pisang</h1>
            <p class="banana-hero-sub">
              Perbandingan <strong>YOLO26s-seg</strong> dan <strong>TF-EfficientNetB0</strong>
              dengan Symmetric Open-Set Gate serta audit Grad-CAM.
              Proyek LAB IS794 Deep Learning (Kelompok Fengsui Shi, IS794 - AL, UMN).
            </p>
          </div>
        </header>
        """
    )


def render_ripeness_legend() -> None:
    cards: list[str] = []
    for idx, phase in enumerate(BIO_ORDER, start=1):
        meta = PHASE_META[phase]
        cards.append(
            f"""
            <div class="ripeness-step">
              <div class="ripeness-step-head">
                <span class="ripeness-chip" style="background:{meta['bg']};color:{meta['fg']};">{html.escape(phase)}</span>
                <span class="ripeness-order">Fase {idx} ({html.escape(meta['label_id'])})</span>
              </div>
              <p class="ripeness-step-desc">{html.escape(meta['summary'])}</p>
            </div>
            """
        )
    _render_html(
        f'<section class="ripeness-strip" aria-label="Skala empat fase kematangan pisang">{"".join(cards)}</section>'
    )


def render_weight_status_row(label: str, ready: bool, source_text: str) -> None:
    badge_cls = "ready" if ready else "missing"
    badge_txt = "Siap" if ready else "Belum Ada"
    _render_html(
        f"""
        <div class="weight-status-row">
          <div>
            <div class="weight-status-name">{html.escape(label)}</div>
            <div class="weight-status-sub">{html.escape(source_text)}</div>
          </div>
          <span class="weight-badge {badge_cls}">{badge_txt}</span>
        </div>
        """
    )


def render_metric_cards(items: list[dict[str, str]]) -> None:
    parts: list[str] = []
    for item in items:
        focal_cls = " is-focal" if item.get("focal") == "true" else ""
        parts.append(
            f"""
            <div class="banana-metric-card{focal_cls}">
              <div class="banana-metric-label">{html.escape(item['label'])}</div>
              <div class="banana-metric-value">{html.escape(item['value'])}</div>
              <div class="banana-metric-note">{html.escape(item.get('note', ''))}</div>
            </div>
            """
        )
    _render_html(f'<div class="banana-metric-grid">{"".join(parts)}</div>')


def render_callout(title: str, body_html: str, variant: str = "default") -> None:
    cls = "banana-panel"
    if variant == "error":
        cls += " is-error"
    elif variant == "warn":
        cls += " is-warn"
    _render_html(
        f"""
        <div class="{cls}" role="status">
          <h4>{html.escape(title)}</h4>
          {body_html}
        </div>
        """
    )


def render_phase_counts_strip(counts: Mapping[str, int]) -> None:
    items = []
    for phase in BIO_ORDER:
        meta = PHASE_META[phase]
        items.append(
            {
                "label": f"{phase} ({meta['label_id']})",
                "value": str(counts.get(phase, 0)),
                "note": "Buah terdeteksi lolos saringan",
                "focal": "true" if counts.get(phase, 0) > 0 else "false",
            }
        )
    render_metric_cards(items)


def render_limitations_cards(limitations: list[dict[str, str]]) -> None:
    cards = "".join(
        f"""
        <article class="banana-limitation-card">
          <h4>{html.escape(item['title'])}</h4>
          <p>{html.escape(item['detail'])}</p>
        </article>
        """
        for item in limitations
    )
    _render_html(f'<div class="banana-limitation-grid">{cards}</div>')
