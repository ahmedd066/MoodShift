from __future__ import annotations

import io
import time
from typing import Optional

import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from utils.device_utils import get_default_device

# The engine is developed by Member 2. The app remains usable before integration.
try:
    from style_engine import run_mood_transfer
    ENGINE_AVAILABLE = True
    ENGINE_IMPORT_ERROR = None
except Exception as exc:
    run_mood_transfer = None
    ENGINE_AVAILABLE = False
    ENGINE_IMPORT_ERROR = str(exc)


# ----------------------------- Page setup ---------------------------------
def main() -> None:
    """Member 3 Contract: Streamlit frontend entry point."""
    st.set_page_config(
        page_title="MOOD / Neural Mood Transfer",
        page_icon="◈",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');

        :root {
          --ink: #ecece8;
          --muted: #92958f;
          --line: rgba(236,236,232,.12);
          --panel: #171a19;
          --panel2: #1d2220;
          --accent: #c7f36b;
        }
        html, body, [class*="css"] { font-family: 'Manrope', sans-serif; }
        .stApp { background: #101312; color: var(--ink); }
        [data-testid="stHeader"] { background: rgba(16,19,18,.92); }
        [data-testid="stSidebar"] {
          background: #151918;
          border-right: 1px solid var(--line);
        }
        [data-testid="stSidebar"] > div { padding-top: 1.5rem; }
        .block-container { max-width: 1500px; padding-top: 2.1rem; padding-bottom: 4rem; }
        h1, h2, h3 { letter-spacing: -0.045em; }
        h1 { font-size: clamp(2.2rem, 4vw, 3.6rem) !important; font-weight: 800 !important; line-height: 1.02 !important; }
        h2 { font-weight: 700 !important; }
        p, label { color: var(--ink); }
        .eyebrow {
          color: var(--accent); font-family: 'DM Mono', monospace;
          font-size: .72rem; letter-spacing: .16em; text-transform: uppercase;
          margin-bottom: .7rem;
        }
        .subhead { color: #aeb3ad; font-size: 1rem; max-width: 700px; line-height: 1.65; }
        .topline { border-top: 1px solid var(--line); margin: 1.4rem 0 1.6rem; }
        .panel {
          background: linear-gradient(145deg, #1b211f, #151918);
          border: 1px solid var(--line); border-radius: 16px;
          padding: 1rem 1.1rem; min-height: 100%;
        }
        .panel-label {
          color: #aeb3ad; font-family: 'DM Mono', monospace;
          font-size: .68rem; letter-spacing: .12em; text-transform: uppercase;
          margin-bottom: .65rem;
        }
        .empty-state {
          min-height: 250px; display: flex; align-items: center; justify-content: center;
          border: 1px dashed rgba(236,236,232,.2); border-radius: 12px;
          color: #777f78; text-align: center; padding: 1.5rem;
          background: rgba(255,255,255,.015); font-size: .9rem;
        }
        .status-line {
          color: #aeb3ad; font-family: 'DM Mono', monospace; font-size: .72rem;
          letter-spacing: .04em; margin-top: .45rem;
        }
        .metric-card {
          background: #1a201e; border: 1px solid var(--line);
          border-radius: 12px; padding: .9rem 1rem;
        }
        .metric-k { color: #929a93; font:  .68rem 'DM Mono', monospace; text-transform: uppercase; letter-spacing: .1em; }
        .metric-v { color: #f1f2ec; font-size: 1.35rem; font-weight: 700; margin-top: .25rem; }
        div.stButton > button, div.stDownloadButton > button {
          border-radius: 9px; border: 1px solid var(--accent);
          background: var(--accent); color: #141812; font-weight: 800;
          min-height: 2.8rem; transition: all .15s ease;
        }
        div.stButton > button:hover, div.stDownloadButton > button:hover {
          background: #d8ff88; border-color: #d8ff88; color: #141812;
        }
        div[data-testid="stFileUploader"] {
          background: rgba(255,255,255,.025); border: 1px dashed var(--line);
          border-radius: 10px; padding: .35rem;
        }
        [data-testid="stMetric"] { background: #1a201e; border: 1px solid var(--line); padding: .8rem; border-radius: 10px; }
        [data-testid="stExpander"] { border: 1px solid var(--line); border-radius: 12px; }
        .small-note { color: #8e968f; font-size: .78rem; line-height: 1.55; }
        .mode-chip {
          display: inline-block; color: #c7f36b; border: 1px solid rgba(199,243,107,.3);
          border-radius: 99px; padding: .28rem .65rem; font: .68rem 'DM Mono', monospace;
          letter-spacing: .06em; text-transform: uppercase;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


    # ----------------------------- Helpers ------------------------------------
    MAX_UPLOAD_MB = 15
    ALLOWED_TYPES = ["png", "jpg", "jpeg", "webp"]


    def load_uploaded_image(uploaded_file) -> Optional[Image.Image]:
        if uploaded_file is None:
            return None
        if uploaded_file.size > MAX_UPLOAD_MB * 1024 * 1024:
            raise ValueError(f"File is larger than {MAX_UPLOAD_MB} MB.")
        image = Image.open(uploaded_file)
        image = ImageOps.exif_transpose(image).convert("RGB")
        return image


    def apply_color_mode(
        original_img: Image.Image,
        stylized_img: Image.Image,
        mode: str,
    ) -> Image.Image:
        """Apply the selected YCbCr channel combination after neural transfer."""
        original_img = original_img.convert("RGB").resize(stylized_img.size, Image.Resampling.LANCZOS)
        stylized_img = stylized_img.convert("RGB")

        if mode == "Full Mood":
            return stylized_img

        original_y, original_cb, original_cr = original_img.convert("YCbCr").split()
        style_y, style_cb, style_cr = stylized_img.convert("YCbCr").split()

        if mode == "Color-Only Mood":
            return Image.merge("YCbCr", (original_y, style_cb, style_cr)).convert("RGB")
        if mode == "Lighting-Only Mood":
            return Image.merge("YCbCr", (style_y, original_cb, original_cr)).convert("RGB")
        return stylized_img


    def demo_transfer(content: Image.Image, mood: Image.Image, intensity: float, iterations: int):
        """Clearly labelled UI preview only; this is not neural style transfer."""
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
        for key in ("output_image", "loss_history", "elapsed", "run_mode", "run_size"):
            st.session_state.pop(key, None)


    # ----------------------------- Sidebar -----------------------------------
    with st.sidebar:
        st.markdown('<div class="eyebrow">MOOD TRANSFER / CONTROL ROOM</div>', unsafe_allow_html=True)
        st.markdown("### Generation settings")
        st.caption("Tune the transfer before you run it.")

        style_weight = st.slider(
            "Mood intensity · style weight",
            min_value=1000.0,
            max_value=1000000.0,
            value=100000.0,
            step=1000.0,
            format="%.0f",
            help="Passed to Member 2 as style_weight. The useful range depends on the loss scaling in the engine.",
        )
        iterations = st.slider(
            "Optimization steps",
            min_value=50,
            max_value=500,
            value=300,
            step=25,
            help="More steps can improve convergence but increase processing time.",
        )
        image_size = st.select_slider(
            "Processing resolution",
            options=[256, 320, 384, 448, 512],
            value=384,
            help="Higher resolution needs more memory and takes longer. The contract resizes to a square.",
        )
        mode = st.radio(
            "Transfer mode",
            ["Full Mood", "Color-Only Mood", "Lighting-Only Mood"],
            index=0,
            help="Color-Only keeps the source brightness. Lighting-Only keeps the source chrominance.",
        )

        content_weight = 1.0
        tv_weight = 1e-4

        with st.expander("Advanced loss weights", expanded=False):
            content_weight = st.number_input(
                "Content weight (α)",
                min_value=0.0,
                value=content_weight,
                step=0.1,
                format="%.4f",
                help="Preserves original image structure. Higher = more content, less mood.",
            )
            tv_weight = st.number_input(
                "TV weight (γ)",
                min_value=0.0,
                value=tv_weight,
                step=1e-5,
                format="%.6f",
                help="Smoothness regularizer. Higher = less grainy noise.",
            )

        st.markdown("---")
        st.markdown("**Engine status**")
        if ENGINE_AVAILABLE:
            st.markdown('<span class="mode-chip">Neural engine connected</span>', unsafe_allow_html=True)
            st.caption("style_engine.py imported successfully.")
            if get_default_device().type == "privateuseone":
                st.warning(
                    "DirectML is detected, but optimization is running on CPU to avoid "
                    "non-finite gradients during multi-step transfers."
                )
        else:
            st.markdown('<span class="mode-chip">UI preview mode</span>', unsafe_allow_html=True)
            st.caption("style_engine.py is not available yet. You can test the interface with a clearly labelled blend preview.")
            demo_mode = st.toggle("Allow UI preview without engine", value=True)
            if ENGINE_IMPORT_ERROR:
                with st.expander("Import diagnostic"):
                    st.code(ENGINE_IMPORT_ERROR)

        st.markdown("---")
        st.markdown('<div class="small-note">LOCAL RUN · PROCESSING HAPPENS ON THIS MACHINE<br>Accepted files: PNG, JPG, JPEG, WEBP · Max 15 MB each</div>', unsafe_allow_html=True)


    # ----------------------------- Header ------------------------------------
    st.markdown('<div class="eyebrow">COMPUTER VISION / NEURAL STYLE TRANSFER</div>', unsafe_allow_html=True)
    st.title("Give an image a different feeling.")
    st.markdown(
        '<div class="subhead">MOOD transfers the visual atmosphere of a reference image onto your photograph. '
        'Choose a subject, choose a mood, then tune how strongly the two should meet.</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="topline"></div>', unsafe_allow_html=True)


    # ----------------------------- Uploads -----------------------------------
    left_upload, right_upload = st.columns(2, gap="large")
    with left_upload:
        st.markdown("**01 / CONTENT IMAGE**")
        st.caption("The photograph whose structure should remain.")
        content_file = st.file_uploader("Upload content image", type=ALLOWED_TYPES, key="content_upload", label_visibility="collapsed")
    with right_upload:
        st.markdown("**02 / MOOD REFERENCE**")
        st.caption("The image that supplies the atmosphere, palette and texture.")
        mood_file = st.file_uploader("Upload mood image", type=ALLOWED_TYPES, key="mood_upload", label_visibility="collapsed")

    content_img = None
    mood_img = None
    upload_errors = []
    try:
        content_img = load_uploaded_image(content_file)
    except Exception as exc:
        upload_errors.append(f"Content image: {exc}")
    try:
        mood_img = load_uploaded_image(mood_file)
    except Exception as exc:
        upload_errors.append(f"Mood image: {exc}")

    for error in upload_errors:
        st.error(error)

    if content_img and mood_img:
        st.markdown('<div class="topline"></div>', unsafe_allow_html=True)
        st.markdown("**YOUR INPUTS**")
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.image(content_img, caption=f"Content · {content_img.width} × {content_img.height}", use_container_width=True)
        with c2:
            st.image(mood_img, caption=f"Mood reference · {mood_img.width} × {mood_img.height}", use_container_width=True)
    else:
        st.markdown(
            '<div class="empty-state">Add two images to prepare your transfer.<br><br>'
            'Left: the photograph to keep. Right: the mood to borrow.</div>',
            unsafe_allow_html=True,
        )


    # ----------------------------- Generate ----------------------------------
    st.markdown('<div class="topline"></div>', unsafe_allow_html=True)
    run_col, reset_col, note_col = st.columns([1.15, 0.75, 3.1], vertical_alignment="center")
    with run_col:
        generate_clicked = st.button("Generate mood transfer  ↗", use_container_width=True, disabled=not (content_img and mood_img) or bool(upload_errors))
    with reset_col:
        if st.button("Reset output", use_container_width=True):
            reset_results()
            st.rerun()
    with note_col:
        st.markdown('<div class="small-note">Your original uploads stay unchanged. Generation starts only when you press the button.</div>', unsafe_allow_html=True)

    if generate_clicked:
        if not ENGINE_AVAILABLE and not demo_mode:
            st.error("The neural engine is not connected. Add style_engine.py to this folder or enable the UI preview in the sidebar.")
        else:
            progress = st.progress(0, text="Preparing images…")
            status = st.empty()
            start_time = time.perf_counter()

            try:
                if ENGINE_AVAILABLE:
                    def progress_callback(current_step: int, total_steps: int, current_loss: float):
                        fraction = min(max(current_step / max(total_steps, 1), 0.0), 1.0)
                        if current_step == 1 or current_step % 5 == 0 or current_step == total_steps:
                            progress.progress(fraction, text=f"Optimizing · {current_step}/{total_steps} steps")
                            status.caption(f"Current total loss: {current_loss:.6g}")

                    with st.spinner("The neural engine is optimizing the image…"):
                        raw_output, loss_history = run_mood_transfer(
                            content_img=content_img,
                            mood_img=mood_img,
                            style_weight=float(style_weight),
                            content_weight=float(content_weight),
                            tv_weight=float(tv_weight),
                            iterations=int(iterations),
                            image_size=int(image_size),
                            progress_callback=progress_callback,
                        )
                    raw_output = raw_output.convert("RGB")
                    final_output = apply_color_mode(content_img, raw_output, mode)
                    run_mode_label = "Neural style transfer"
                else:
                    preview_strength = min(style_weight / 250000.0, 0.75)
                    raw_output, loss_history = demo_transfer(content_img, mood_img, preview_strength, iterations)
                    final_output = apply_color_mode(content_img, raw_output, mode)
                    run_mode_label = "UI blend preview — not neural style transfer"
                    progress.progress(1.0, text="Preview generated")
                    status.caption("Preview complete. Connect style_engine.py for actual neural optimization.")

                elapsed = time.perf_counter() - start_time
                st.session_state.output_image = final_output
                st.session_state.loss_history = loss_history
                st.session_state.elapsed = elapsed
                st.session_state.run_mode = run_mode_label
                st.session_state.run_size = image_size
                progress.progress(1.0, text="Complete")
            except Exception as exc:
                st.error(f"Generation failed: {exc}")
                st.info("Check that Member 1 and Member 2's files use the agreed function contracts.")
                st.exception(exc)


    # ----------------------------- Output ------------------------------------
    if st.session_state.get("output_image") is not None:
        st.markdown('<div class="topline"></div>', unsafe_allow_html=True)
        st.markdown('<div class="eyebrow">03 / GENERATED RESULT</div>', unsafe_allow_html=True)
        if st.session_state.get("run_mode", "").startswith("UI blend"):
            st.warning("This is a UI preview only. It blends the two images to test the interface; it is not a neural style-transfer result.")
        output_col, details_col = st.columns([1.65, 1], gap="large")
        with output_col:
            st.image(st.session_state.output_image, caption=f"Output · {mode}", use_container_width=True)
            st.download_button(
                "Download result as PNG  ↓",
                data=image_bytes(st.session_state.output_image),
                file_name="mood_transfer_result.png",
                mime="image/png",
                use_container_width=True,
            )
        with details_col:
            st.markdown("**RUN DETAILS**")
            st.markdown(
                f"""
                <div class="metric-card">
                  <div class="metric-k">Execution time</div>
                  <div class="metric-v">{st.session_state.get('elapsed', 0):.2f} sec</div>
                </div><br>
                <div class="metric-card">
                  <div class="metric-k">Optimization steps</div>
                  <div class="metric-v">{len(st.session_state.get('loss_history', [])):,}</div>
                </div><br>
                <div class="metric-card">
                  <div class="metric-k">Processing size setting</div>
                  <div class="metric-v">{st.session_state.get('run_size', image_size)} px</div>
                </div><br>
                <div class="metric-card">
                  <div class="metric-k">Transfer mode</div>
                  <div class="metric-v" style="font-size:1.05rem">{mode}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption(st.session_state.get("run_mode", ""))

        with st.expander("Technical metrics · loss convergence", expanded=True):
            history = st.session_state.get("loss_history", [])
            if history:
                chart_data = {"Iteration": np.arange(1, len(history) + 1), "Total loss": history}
                st.line_chart(chart_data, x="Iteration", y="Total loss", height=260)
                first_loss = float(history[0])
                last_loss = float(history[-1])
                change = ((last_loss - first_loss) / abs(first_loss) * 100.0) if first_loss else 0.0
                m1, m2, m3 = st.columns(3)
                m1.metric("Initial loss", f"{first_loss:.5g}")
                m2.metric("Final loss", f"{last_loss:.5g}")
                m3.metric("Loss change", f"{change:.2f}%")
                st.caption("Loss values are supplied by the engine. A falling curve indicates optimization progress, not a complete measure of visual quality.")
            else:
                st.info("No loss history was returned by the engine.")


    # ----------------------------- Benchmark placeholder --------------------
    with st.expander("Benchmark evaluation · 5 image pairs", expanded=False):
        st.write("Use this section during final testing to record the same five content/reference pairs for each experiment.")
        st.markdown(
            """
            | Test | Suggested pair | What to inspect |
            |---|---|---|
            | 01 | Sunny scene → gloomy atmosphere | Color temperature and shadows |
            | 02 | Daytime city → cyberpunk neon | Palette and lighting |
            | 03 | Portrait → warm sunset | Skin tones and facial structure |
            | 04 | Green landscape → autumn mood | Foliage palette and texture |
            | 05 | Interior → candlelit atmosphere | Warmth and luminance |
            """
        )
        st.caption("For your report, record transfer mode, style weight, iterations, processing resolution, execution time and final loss for every pair. Keep the original inputs so the comparisons are reproducible.")


    st.markdown('<div class="topline"></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="small-note">MOOD TRANSFER · Neural Style Transfer · Local prototype<br>'
        'Member 3 interface and post-processing module</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
