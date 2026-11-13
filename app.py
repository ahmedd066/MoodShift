from __future__ import annotations

import io
import time
from typing import Optional

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

try:
    from style_engine import run_mood_transfer
    ENGINE_AVAILABLE = True
    ENGINE_IMPORT_ERROR = None
except Exception as exc:
    run_mood_transfer = None
    ENGINE_AVAILABLE = False
    ENGINE_IMPORT_ERROR = str(exc)


def main() -> None:
    st.set_page_config(
        page_title="Mood Transfer",
        page_icon="◈",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

        :root {
          --bg: #0a0a0b;
          --panel: #131315;
          --panel-hover: #1a1a1d;
          --line: #262629;
          --ink: #f5f5f4;
          --muted: #a1a1aa;
          --accent: #8b5cf6;
          --accent-hover: #7c3aed;
          --success: #22c55e;
          --danger: #ef4444;
        }

        html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
        .stApp { background: var(--bg); color: var(--ink); }
        [data-testid="stHeader"] { background: rgba(10,10,11,0.92); border-bottom: 1px solid var(--line); }
        [data-testid="stSidebar"] {
          background: var(--panel);
          border-right: 1px solid var(--line);
        }
        [data-testid="stSidebar"] > div { padding-top: 1.5rem; }
        .block-container { max-width: 1200px; padding-top: 2rem; padding-bottom: 3rem; }

        h1, h2, h3 { letter-spacing: -0.02em; font-weight: 700; }
        h1 { font-size: clamp(2rem, 5vw, 3rem); line-height: 1.1; }
        p, label, .stMarkdown { color: var(--ink); }

        .eyebrow {
          color: var(--accent);
          font-family: 'JetBrains Mono', monospace;
          font-size: 0.65rem;
          letter-spacing: 0.14em;
          text-transform: uppercase;
          margin-bottom: 0.5rem;
          display: block;
        }
        .subhead { color: var(--muted); font-size: 0.95rem; max-width: 720px; line-height: 1.6; }

        .panel {
          background: var(--panel);
          border: 1px solid var(--line);
          border-radius: 14px;
          padding: 1.25rem;
        }
        .panel:hover { border-color: #333339; }

        .image-wrap {
          border: 1px solid var(--line);
          border-radius: 12px;
          overflow: hidden;
          background: #080809;
        }

        .stButton > button, .stDownloadButton > button {
          border-radius: 10px;
          border: 1px solid var(--accent);
          background: var(--accent);
          color: #ffffff;
          font-weight: 600;
          min-height: 3rem;
          transition: all 0.2s ease;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
          background: var(--accent-hover);
          border-color: var(--accent-hover);
          transform: translateY(-1px);
        }

        div[data-testid="stFileUploader"] {
          background: rgba(255,255,255,0.03);
          border: 1px dashed var(--line);
          border-radius: 10px;
          padding: 0.5rem;
        }

        [data-testid="stMetric"] {
          background: var(--panel);
          border: 1px solid var(--line);
          padding: 0.9rem;
          border-radius: 10px;
        }
        [data-testid="stExpander"] {
          border: 1px solid var(--line);
          border-radius: 12px;
        }

        .small-note { color: var(--muted); font-size: 0.78rem; line-height: 1.5; }

        .mode-chip {
          display: inline-block;
          color: var(--accent);
          border: 1px solid rgba(139, 92, 246, 0.3);
          border-radius: 999px;
          padding: 0.25rem 0.75rem;
          font: 0.65rem 'JetBrains Mono', monospace;
          letter-spacing: 0.05em;
          text-transform: uppercase;
        }

        .stat-grid {
          display: grid;
          grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
          gap: 0.75rem;
          margin: 1rem 0;
        }
        .stat-card {
          background: var(--panel);
          border: 1px solid var(--line);
          border-radius: 10px;
          padding: 0.85rem;
          text-align: center;
        }
        .stat-label { color: var(--muted); font-size: 0.68rem; font-family: 'JetBrains Mono', monospace; text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 0.25rem; display: block; }
        .stat-value { color: var(--ink); font-size: 1.25rem; font-weight: 700; }

        @media (max-width: 768px) {
          .block-container { padding-left: 1rem; padding-right: 1rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # ---- helpers ----
    MAX_UPLOAD_MB = 15
    ALLOWED_TYPES = ["png", "jpg", "jpeg", "webp"]

    def load_uploaded_image(uploaded_file) -> Optional[Image.Image]:
        if uploaded_file is None:
            return None
        if uploaded_file.size > MAX_UPLOAD_MB * 1024 * 1024:
            raise ValueError(f"File exceeds {MAX_UPLOAD_MB} MB.")
        image = Image.open(uploaded_file)
        image = ImageOps.exif_transpose(image).convert("RGB")
        return image

    def apply_color_mode(original_img: Image.Image, stylized_img: Image.Image, mode: str) -> Image.Image:
        """YCbCr channel blending after neural transfer."""
        original_img = original_img.convert("RGB").resize(stylized_img.size, Image.Resampling.LANCZOS)
        stylized_img = stylized_img.convert("RGB")

        if mode == "Full Mood":
            return stylized_img

        oy, ocb, ocr = original_img.convert("YCbCr").split()
        sy, scb, scr = stylized_img.convert("YCbCr").split()

        if mode == "Color-Only Mood":
            return Image.merge("YCbCr", (oy, scb, scr)).convert("RGB")
        if mode == "Lighting-Only Mood":
            return Image.merge("YCbCr", (sy, ocb, ocr)).convert("RGB")
        return stylized_img

    def demo_transfer(content: Image.Image, mood: Image.Image, intensity: float, iterations: int):
        """UI preview blend (not neural transfer)."""
        mood = ImageOps.fit(mood.convert("RGB"), content.size, method=Image.Resampling.LANCZOS)
        blend = float(np.clip(intensity, 0.0, 1.0))
        result = Image.blend(content.convert("RGB"), mood, blend)
        losses = [float(1.0 / (1.0 + i * 0.12)) for i in range(iterations)]
        return result, losses

    def image_bytes(image: Image.Image) -> bytes:
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue()

    def reset_results():
        for k in ("output_image", "loss_history", "elapsed", "run_mode", "run_size"):
            st.session_state.pop(k, None)

    # ---- sidebar ----
    with st.sidebar:
        st.markdown('<span class="eyebrow">Mood Transfer</span>', unsafe_allow_html=True)
        st.markdown("## Controls")
        st.caption("Tune the transfer before generating.")

        style_weight = st.slider(
            "Mood intensity",
            min_value=1000.0,
            max_value=1000000.0,
            value=100000.0,
            step=1000.0,
            format="%.0f",
            help="Style weight passed to the engine.",
        )
        iterations = st.slider(
            "Optimization steps",
            min_value=50,
            max_value=500,
            value=300,
            step=25,
            help="More steps can improve convergence but take longer.",
        )
        image_size = st.select_slider(
            "Resolution",
            options=[256, 320, 384, 448, 512],
            value=384,
            help="Higher resolution uses more memory and time.",
        )
        mode = st.radio(
            "Transfer mode",
            ["Full Mood", "Color-Only Mood", "Lighting-Only Mood"],
            index=0,
            help="Color-Only keeps source brightness. Lighting-Only keeps source chrominance.",
        )

        content_weight = 1.0
        tv_weight = 1e-4

        with st.expander("Advanced weights", expanded=False):
            content_weight = st.number_input(
                "Content weight (α)", min_value=0.0, value=content_weight, step=0.1, format="%.4f",
                help="Higher preserves more original structure.",
            )
            tv_weight = st.number_input(
                "TV weight (γ)", min_value=0.0, value=tv_weight, step=1e-5, format="%.6f",
                help="Higher reduces grainy noise.",
            )

        st.markdown("---")
        st.markdown("**Engine**")
        if ENGINE_AVAILABLE:
            st.markdown('<span class="mode-chip">neural engine connected</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="mode-chip">preview mode</span>', unsafe_allow_html=True)
            demo_mode = st.toggle("Enable UI preview without engine", value=True)
            if ENGINE_IMPORT_ERROR:
                with st.expander("Diagnostic"):
                    st.code(ENGINE_IMPORT_ERROR)

        st.markdown("---")
        st.markdown('<div class="small-note">Local run · processing on this machine<br>PNG, JPG, JPEG, WEBP · max 15 MB each</div>', unsafe_allow_html=True)

    # ---- header ----
    st.markdown('<span class="eyebrow">Neural Style Transfer</span>', unsafe_allow_html=True)
    st.title("Transfer the mood of one image onto another.")
    st.markdown('<div class="subhead">Pick a photograph, choose a mood reference, and blend their atmosphere.</div>', unsafe_allow_html=True)
    st.markdown('<div style="height:1px;background:var(--line);margin:1.5rem 0;"></div>', unsafe_allow_html=True)

    # ---- uploads ----
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("**Content image**")
        st.caption("The photograph whose structure stays.")
        content_file = st.file_uploader("Upload content image", type=ALLOWED_TYPES, key="content_upload", label_visibility="collapsed")
    with c2:
        st.markdown("**Mood reference**")
        st.caption("The image that supplies the atmosphere.")
        mood_file = st.file_uploader("Upload mood image", type=ALLOWED_TYPES, key="mood_upload", label_visibility="collapsed")

    content_img = None
    mood_img = None
    upload_errors = []
    try:
        content_img = load_uploaded_image(content_file)
    except Exception as exc:
        upload_errors.append(f"Content: {exc}")
    try:
        mood_img = load_uploaded_image(mood_file)
    except Exception as exc:
        upload_errors.append(f"Mood: {exc}")

    for err in upload_errors:
        st.error(err)

    if content_img and mood_img:
        st.markdown('<div style="height:1px;background:var(--line);margin:1.5rem 0;"></div>', unsafe_allow_html=True)
        st.markdown("**Inputs**")
        p1, p2 = st.columns(2, gap="large")
        with p1:
            st.markdown('<div class="image-wrap">', unsafe_allow_html=True)
            st.image(content_img, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            st.caption(f"{content_img.width} × {content_img.height}")
        with p2:
            st.markdown('<div class="image-wrap">', unsafe_allow_html=True)
            st.image(mood_img, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            st.caption(f"{mood_img.width} × {mood_img.height}")
    else:
        st.markdown(
            '<div class="panel" style="display:flex;align-items:center;justify-content:center;text-align:center;padding:3rem;">'
            'Add two images to prepare your transfer.'
            '</div>',
            unsafe_allow_html=True,
        )

    # ---- generate ----
    st.markdown('<div style="height:1px;background:var(--line);margin:1.5rem 0;"></div>', unsafe_allow_html=True)
    b1, b2, b3 = st.columns([1.2, 0.8, 3])
    with b1:
        generate_clicked = st.button("Generate mood transfer", use_container_width=True, disabled=not (content_img and mood_img) or bool(upload_errors))
    with b2:
        if st.button("Reset", use_container_width=True):
            reset_results()
            st.rerun()

    if generate_clicked:
        if not ENGINE_AVAILABLE and not demo_mode:
            st.error("Neural engine not connected. Add style_engine.py or enable preview mode.")
        else:
            progress = st.progress(0, text="Preparing…")
            status = st.empty()
            start = time.perf_counter()

            try:
                if ENGINE_AVAILABLE:
                    def cb(step, total, loss):
                        frac = min(max(step / max(total, 1), 0.0), 1.0)
                        if step == 1 or step % 5 == 0 or step == total:
                            progress.progress(frac, text=f"Optimizing · {step}/{total}")
                            status.caption(f"Loss: {loss:.6g}")

                    with st.spinner("Optimizing image…"):
                        raw_output, loss_history = run_mood_transfer(
                            content_img=content_img,
                            mood_img=mood_img,
                            style_weight=float(style_weight),
                            content_weight=float(content_weight),
                            tv_weight=float(tv_weight),
                            iterations=int(iterations),
                            image_size=int(image_size),
                            progress_callback=cb,
                        )
                    raw_output = raw_output.convert("RGB")
                    final_output = apply_color_mode(content_img, raw_output, mode)
                    run_label = "Neural style transfer"
                else:
                    strength = min(style_weight / 250000.0, 0.75)
                    raw_output, loss_history = demo_transfer(content_img, mood_img, strength, iterations)
                    final_output = apply_color_mode(content_img, raw_output, mode)
                    run_label = "Preview blend — not neural style transfer"
                    progress.progress(1.0, text="Preview ready")
                    status.caption("Connect style_engine.py for real neural transfer.")

                elapsed = time.perf_counter() - start
                st.session_state.output_image = final_output
                st.session_state.loss_history = loss_history
                st.session_state.elapsed = elapsed
                st.session_state.run_mode = run_label
                st.session_state.run_size = image_size
                progress.progress(1.0, text="Complete")
            except Exception as exc:
                st.error(f"Generation failed: {exc}")

    # ---- output ----
    if st.session_state.get("output_image") is not None:
        st.markdown('<div style="height:1px;background:var(--line);margin:1.5rem 0;"></div>', unsafe_allow_html=True)
        st.markdown('<span class="eyebrow">Result</span>', unsafe_allow_html=True)
        if st.session_state.get("run_mode", "").startswith("Preview"):
            st.warning("Preview only — blends images to test the interface. Not a neural transfer result.")

        oc, od = st.columns([1.7, 1], gap="large")
        with oc:
            st.markdown('<div class="image-wrap">', unsafe_allow_html=True)
            st.image(st.session_state.output_image, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            st.download_button(
                "Download PNG",
                data=image_bytes(st.session_state.output_image),
                file_name="mood_transfer.png",
                mime="image/png",
                use_container_width=True,
            )

        with od:
            st.markdown("**Run details**")
            st.markdown(
                f"""
                <div class="stat-grid">
                  <div class="stat-card"><span class="stat-label">Time</span><span class="stat-value">{st.session_state.get('elapsed', 0):.2f}s</span></div>
                  <div class="stat-card"><span class="stat-label">Steps</span><span class="stat-value">{len(st.session_state.get('loss_history', [])):,}</span></div>
                  <div class="stat-card"><span class="stat-label">Resolution</span><span class="stat-value">{st.session_state.get('run_size', image_size)}px</span></div>
                  <div class="stat-card"><span class="stat-label">Mode</span><span class="stat-value">{mode}</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption(st.session_state.get("run_mode", ""))

        with st.expander("Loss convergence", expanded=True):
            history = st.session_state.get("loss_history", [])
            if history:
                chart_data = {"Iteration": np.arange(1, len(history) + 1), "Total loss": history}
                st.line_chart(chart_data, x="Iteration", y="Total loss", height=240)
                f_loss = float(history[0])
                l_loss = float(history[-1])
                change = ((l_loss - f_loss) / abs(f_loss) * 100.0) if f_loss else 0.0
                mc1, mc2, mc3 = st.columns(3)
                mc1.metric("Initial loss", f"{f_loss:.5g}")
                mc2.metric("Final loss", f"{l_loss:.5g}")
                mc3.metric("Change", f"{change:.2f}%")
            else:
                st.info("No loss history returned.")

    st.markdown('<div style="height:1px;background:var(--line);margin:2rem 0;"></div>', unsafe_allow_html=True)
    st.markdown('<div class="small-note">Mood Transfer · Neural Style Transfer · Local prototype</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
