"""Phanova look for the VisionOps demo: same theme as phanova.in and Nova (light and dark)."""

from __future__ import annotations

import inspect

import gradio as gr

HEAD = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@1&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
<meta name="theme-color" content="#0D0818">
<style>
  /* page background on <html> so it covers the full page height, not just the first screen */
  html { min-height: 100%; background-color: #f6f2fd;
    background-image: radial-gradient(900px 520px at 85% 0%, #ffbee28c, transparent 60%),
                      radial-gradient(900px 700px at 0% 100%, #b98cff59, transparent 65%); }
  html:has(body.dark) { background-color: #0d0818;
    background-image: radial-gradient(900px 520px at 85% 0%, #f7a8d81f, transparent 60%),
                      radial-gradient(900px 700px at 0% 100%, #7c4dff40, transparent 65%),
                      linear-gradient(160deg, #1d0f42 0%, #0d0818 55%); }
  body, gradio-app { background: transparent !important; }
</style>
"""

# Phanova is dark-first: open in dark mode unless the URL asks for ?__theme=light.
JS = """
() => {
  const p = new URLSearchParams(window.location.search);
  if (p.get('__theme') !== 'light') document.body.classList.add('dark');
}
"""

LOGO = """<svg width="30" height="30" viewBox="11 7 82 86" aria-hidden="true"><defs><radialGradient id="pl" gradientUnits="userSpaceOnUse"
cx="40" cy="22" r="72"><stop offset="0" style="stop-color:var(--logo-1)"/><stop offset="0.35" style="stop-color:var(--logo-2)"/>
<stop offset="0.72" style="stop-color:var(--logo-3)"/><stop offset="1" style="stop-color:var(--logo-4)"/></radialGradient></defs>
<path d="M30 92V65.24A32 32 0 1 1 47 73.6V58.35A11.5 11.5 0 1 0 47 51.65V48.1H39.5V92ZM72 14.5L73.1 20.9L76 22L73.1 23.1L72 29.5L70.9 23.1L68 22L70.9 20.9Z"
fill="url(#pl)" fill-rule="evenodd"/></svg>"""



def header() -> str:
    return f"""
<header class="px-nav">
  <a class="px-brand" href="https://www.phanova.in" target="_blank" rel="noopener">{LOGO}<span>Phanova</span></a>
  <nav><a href="https://www.phanova.in/lab" target="_blank" rel="noopener">The Lab</a>
  <a href="https://github.com/Arpan-pujara/visionops" target="_blank" rel="noopener">Source</a>
  <a href="https://www.phanova.in" target="_blank" rel="noopener" class="px-cta">Visit Phanova</a></nav>
</header>
<section class="px-hero">
  <span class="px-badge px-badge-lab"><i></i>PHANOVA LAB · EXPERIMENT</span>
  <h1>VisionOps: <em>video analytics you can try.</em></h1>
  <p>Detects people, tracks them across frames, and raises alerts when someone enters a restricted zone or lingers too long.
  <span class="px-by">A Phanova Lab prototype by Arpan Pujara</span></p>
</section>
"""


PRIVACY_NOTE = """<div class="px-privacy"><strong>🔒 Your video stays private</strong>
<p>Uploads are processed on this server only to make your result, then deleted. Results are removed within 10 minutes. Nothing is kept or used for training.</p>
<p>Please only upload footage you have the right to use.</p></div>"""

ABOUT = """<div class="px-about">
<h4>What runs here</h4>
<p>The same detector, tracker and rule code as the full project: YOLO11 (ONNX) → ByteTrack → a zone state machine with debounce, exit grace and cooldowns. It runs on a free CPU, so it analyses about 8 frames per second of video, and a 12-second clip takes about a minute.</p>
<h4>What doesn't run here</h4>
<p>The full system serves a TensorRT engine through NVIDIA Triton on AWS GPUs, streams events through Redis and has a retraining loop. That's all in the source code, but too costly to host for a free demo.</p>
<h4>Limits</h4>
<p>A prototype built in a few days with AI-assisted development. It detects people only, can miss small or hidden people, may swap IDs in dense crowds, and the zones are presets rather than drawn by you.</p>
</div>"""

FOOTER = '<p class="px-foot">VisionOps · <a href="https://www.phanova.in" target="_blank" rel="noopener">Phanova</a>, an AI studio by Arpan Pujara</p>'

CSS = """
:root, .light {
  --px-surface:#f6f2fd; --px-raised:#ffffff; --px-sunken:#ece5f9; --px-glass:#ffffffa8; --px-glass-line:#7c4dff29;
  --px-line:#e2d9f3; --px-ink:#1a1030; --px-ink-muted:#4a3f66; --px-ink-subtle:#5e5480;
  --px-action:#6d3fe0; --px-action-hover:#5a2fcb; --px-on-action:#ffffff; --px-accent:#5b2fd1; --px-accent-soft:#eee6ff;
  --px-rose:#b4336f; --px-aurora-1:#b98cff8c; --px-aurora-2:#ffbee28c; --px-glow:#6d3fe061;
  --logo-1:#b79bff; --logo-2:#8f66ff; --logo-3:#7c4dff; --logo-4:#b0408e;
}
.dark {
  --px-surface:#0d0818; --px-raised:#1a1230; --px-sunken:#241a3d; --px-glass:#ffffff0e; --px-glass-line:#ffffff1f;
  --px-line:#2c2145; --px-ink:#f4eeff; --px-ink-muted:#bdb2d6; --px-ink-subtle:#9a8fb5;
  --px-action:#b98cff; --px-action-hover:#cba8ff; --px-on-action:#0d0818; --px-accent:#c9a8ff; --px-accent-soft:#2a1b4d;
  --px-rose:#f7a8d8; --px-aurora-1:#7c4dff47; --px-aurora-2:#f7a8d81a; --px-glow:#9d6cff8c;
  --logo-1:#ffffff; --logo-2:#e6d6ff; --logo-3:#b98cff; --logo-4:#e78fcb;
}

.gradio-container, .gradio-container .main { background: transparent !important; }
.gradio-container .main, .gradio-container main.contain, .gradio-container main.contain > .column { width: 100% !important; }
.gradio-container { width: 100% !important; max-width: 1240px !important; margin: 0 auto !important; padding: 20px 28px 40px !important; }
.gradio-container, .gradio-container * { font-family: 'Plus Jakarta Sans', 'Helvetica Neue', Arial, sans-serif; }
.gradio-container code, .gradio-container pre, .gradio-container pre * { font-family: ui-monospace, 'SF Mono', Menlo, monospace !important; }
footer { display: none !important; }

/* top bar: glass pill like phanova.in */
.px-nav { display:flex; align-items:center; justify-content:space-between; padding:10px 14px 10px 18px; border-radius:999px;
  background:var(--px-glass); border:1px solid var(--px-glass-line); backdrop-filter:blur(18px); -webkit-backdrop-filter:blur(18px); }
.px-brand { display:flex; align-items:center; gap:10px; color:var(--px-ink) !important; text-decoration:none !important;
  font-weight:700; font-size:18px; letter-spacing:-.02em; }
.px-nav nav { display:flex; gap:6px; }
.px-nav nav a { color:var(--px-ink-muted) !important; text-decoration:none !important; font-size:14px; padding:8px 14px; border-radius:999px; }
.px-nav nav a:hover { color:var(--px-ink) !important; background:var(--px-glass); }
.px-nav nav a.px-cta { background:var(--px-action); color:var(--px-on-action) !important; font-weight:600; }

/* hero */
.px-hero { text-align:center; padding:44px 0 26px; }
.px-badge { display:inline-flex; align-items:center; gap:8px; font-size:11.5px; font-weight:600; letter-spacing:.08em;
  color:var(--px-ink-muted); padding:7px 14px; border-radius:999px; border:1px solid var(--px-line); background:var(--px-glass); }
.px-badge i { width:7px; height:7px; border-radius:50%; background:#7fe0b0; box-shadow:0 0 10px #7fe0b0; }
.px-hero h1 { margin:18px auto 12px !important; max-width:980px; font-size:clamp(34px, 4.6vw, 58px) !important; line-height:1.04 !important;
  font-weight:600 !important; letter-spacing:-.045em !important; color:var(--px-ink) !important; }
.px-hero em, .px-empty em { font-family:'Instrument Serif', Georgia, serif !important; font-style:italic; font-weight:400; letter-spacing:-.01em;
  background:linear-gradient(90deg, #b98cff, #f7a8d8); -webkit-background-clip:text; background-clip:text; color:transparent; padding-right:.06em; }
.px-hero p { max-width:640px; margin:0 auto !important; color:var(--px-ink-muted) !important; font-size:17px; line-height:1.6; }
.px-by { display:block; margin-top:6px; color:var(--px-accent); font-weight:600; }

/* panels as glass cards */
.px-card { background:var(--px-glass) !important; border:1px solid var(--px-glass-line) !important; border-radius:28px !important;
  padding:14px !important; backdrop-filter:blur(18px); -webkit-backdrop-filter:blur(18px); }
.px-card .block, .px-card .form { background:transparent !important; border:none !important; box-shadow:none !important; }
.px-side h4 { margin:2px 4px 4px !important; font-size:12px !important; letter-spacing:.08em; text-transform:uppercase; color:var(--px-ink-subtle) !important; }

/* equal-height columns: the chat card stretches to match the side panel */
.px-row { align-items: stretch !important; width: 100% !important; }
.px-row > .px-card { display:flex !important; flex-direction:column !important; }
.px-row > .px-card:first-child > .px-chat, .px-row > .px-card:first-child .px-chat { flex: 1 1 auto !important; height: auto !important; min-height: 560px; }
.px-side { justify-content: flex-start; }

/* chat */
.px-chat .bubble-wrap, .px-chat .wrapper, .px-chat { background:transparent !important; }
.px-chat .message, .px-chat .message .message { background:transparent !important; border:none !important; box-shadow:none !important; padding:0 !important; }
.px-chat [data-testid="user"], .px-chat [data-testid="bot"] { border-radius:20px !important; font-size:15px; line-height:1.6; padding:12px 18px !important; }
.px-chat [data-testid="user"] { background:var(--px-action) !important; color:var(--px-on-action) !important; border:none !important; border-bottom-right-radius:6px !important; }
.px-chat [data-testid="user"] * { color:var(--px-on-action) !important; }
.px-chat [data-testid="bot"] { background:var(--px-raised) !important; color:var(--px-ink) !important; border:1px solid var(--px-line) !important; border-bottom-left-radius:6px !important; }
.px-chat .icon-button-wrapper { background:transparent !important; border:none !important; }
.px-empty { text-align:center; padding:40px 20px; color:var(--px-ink-muted); }
.px-empty h3 { font-size:28px !important; font-weight:600; letter-spacing:-.03em; color:var(--px-ink) !important; margin:12px 0 6px !important; }
.px-orb { width:56px; height:56px; margin:0 auto; border-radius:50%; background:radial-gradient(circle at 35% 30%, #fff, #e6d6ff 25%, #b98cff 55%, #7c4dff 80%, #e78fcb); box-shadow:0 10px 40px var(--px-glow); }

/* composer */
.px-composer { gap:10px !important; align-items:center !important; flex-grow:0 !important; }
.px-composer button { height:50px !important; min-height:50px !important; max-height:50px !important; flex-grow:0 !important; }
.px-composer textarea { border-radius:999px !important; padding:14px 22px !important; font-size:15px !important;
  background:var(--px-raised) !important; border:1px solid var(--px-line) !important; color:var(--px-ink) !important; }
.px-composer textarea:focus { border-color:var(--px-action) !important; box-shadow:0 0 0 4px var(--px-accent-soft) !important; }

/* buttons: pills */
.gradio-container button.primary { border-radius:999px !important; background:var(--px-action) !important; color:var(--px-on-action) !important;
  font-weight:600 !important; border:1px solid transparent !important;
  box-shadow: inset 0 0 0 1px #ffffff2e, 0 10px 40px var(--px-glow) !important; transition:transform .2s cubic-bezier(.2,.8,.2,1); }
.gradio-container button.primary:hover { background:var(--px-action-hover) !important; transform:translateY(-1px); }
.gradio-container button.secondary { border-radius:999px !important; background:var(--px-glass) !important; color:var(--px-ink) !important;
  border:1px solid var(--px-line) !important; font-weight:600 !important; }

/* stats */
.px-stats { font-size:14px; color:var(--px-ink-muted); line-height:1.7; }
.px-stats strong { color:var(--px-ink); font-weight:600; }
.px-meter { height:6px; border-radius:999px; background:var(--px-sunken); overflow:hidden; margin:6px 0 10px; }
.px-meter span { display:block; height:100%; border-radius:999px; background:linear-gradient(90deg, #b98cff, #f7a8d8); }
.px-chip { display:inline-block; padding:2px 10px; border-radius:999px; font-size:12px; background:var(--px-accent-soft); color:var(--px-accent); }
.px-privacy { margin-top:6px; padding:14px 16px; border-radius:18px; background:var(--px-accent-soft); color:var(--px-ink-muted); font-size:13px; line-height:1.55; }
.px-privacy strong { color:var(--px-ink); font-size:13.5px; }
.px-privacy p { margin:6px 0 0 !important; }
.px-foot { text-align:center; color:var(--px-ink-subtle); font-size:13px; margin-top:22px; }
.px-foot a { color:var(--px-accent) !important; }
"""

LAB_CSS = """
.px-badge-lab { border-style: dashed !important; }
.px-about { font-size:13.5px; line-height:1.6; color:var(--px-ink-muted); }
.px-about h4 { margin:12px 0 4px !important; font-size:12px !important; letter-spacing:.08em; text-transform:uppercase; color:var(--px-ink-subtle) !important; }
.px-about p { margin:0 !important; }
.px-video video { border-radius:18px; }
.px-events table { font-size:13px; }
"""


def theme() -> gr.themes.Base:
    t = gr.themes.Base(
        primary_hue=gr.themes.colors.violet,
        neutral_hue=gr.themes.colors.slate,
        font=[gr.themes.GoogleFont("Plus Jakarta Sans"), "Helvetica Neue", "Arial", "sans-serif"],
        font_mono=["ui-monospace", "SF Mono", "Menlo", "monospace"],
        radius_size=gr.themes.sizes.radius_lg,
    )
    light = dict(
        body_background_fill="#f6f2fd", body_text_color="#1a1030", body_text_color_subdued="#5e5480",
        background_fill_primary="#ffffff", background_fill_secondary="#ece5f9",
        block_background_fill="#ffffffa8", block_border_color="#e2d9f3", border_color_primary="#e2d9f3",
        input_background_fill="#ffffff", input_border_color="#e2d9f3", color_accent="#6d3fe0", color_accent_soft="#eee6ff",
        block_label_text_color="#5e5480", block_title_text_color="#4a3f66",
        button_primary_background_fill="#6d3fe0", button_primary_text_color="#ffffff",
        button_secondary_background_fill="#ffffffa8", button_secondary_text_color="#1a1030",
    )
    dark = dict(
        body_background_fill="#0d0818", body_text_color="#f4eeff", body_text_color_subdued="#9a8fb5",
        background_fill_primary="#1a1230", background_fill_secondary="#241a3d",
        block_background_fill="#ffffff0e", block_border_color="#2c2145", border_color_primary="#2c2145",
        input_background_fill="#1a1230", input_border_color="#2c2145", color_accent="#b98cff", color_accent_soft="#2a1b4d",
        block_label_text_color="#9a8fb5", block_title_text_color="#bdb2d6",
        button_primary_background_fill="#b98cff", button_primary_text_color="#0d0818",
        button_secondary_background_fill="#ffffff0e", button_secondary_text_color="#f4eeff",
    )
    allowed = set(inspect.signature(t.set).parameters)  # some variables (e.g. color_accent) have no _dark twin
    dark_vars = {f"{k}_dark": v for k, v in dark.items() if f"{k}_dark" in allowed}
    return t.set(**light, **dark_vars, block_radius="18px", block_shadow="none", block_shadow_dark="none")
