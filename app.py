import datetime as dt
import io
import sys
from pathlib import Path

import soundfile as sf
import streamlit as st
import streamlit.components.v1 as components
import torch
from momovoice.models.components.sampling import RW_ROUTE_STRATEGIES
from momovoice.vocos import DEFAULT_VOCOS_CHECKPOINT, DEFAULT_VOCOS_CONFIG, decode, load_vocos

APP_TITLE = "MoMoVoice-MoMo Suite"
BASE_DIR = Path(__file__).resolve().parents[1]
MOMOVOICE_ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = BASE_DIR / "checkpoint_epoch=1099.ckpt"
VOCOS_CONFIG = DEFAULT_VOCOS_CONFIG
VOCOS_CHECKPOINT = DEFAULT_VOCOS_CHECKPOINT

if str(MOMOVOICE_ROOT) not in sys.path:
    sys.path.insert(0, str(MOMOVOICE_ROOT))


st.set_page_config(
    page_title=APP_TITLE,
    layout="wide",
    initial_sidebar_state="expanded",
)


def render_hero(title: str, subtitle: str, badge: str | None = None, hint: str | None = None):
    """Top header using Streamlit containers instead of custom CSS."""
    with st.container():
        left, right = st.columns([1.6, 1], gap="large")
        with left:
            if badge:
                st.caption(badge)
            st.header(title)
            st.write(subtitle)
        with right:
            if hint:
                st.info(hint, icon="✨")
    st.divider()


def section_header(title: str, subtitle: str | None = None):
    st.subheader(title)
    if subtitle:
        st.caption(subtitle)


def resolve_device(device_arg: str) -> str:
    if device_arg != "auto":
        return device_arg
    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def clear_device_cache(device: str):
    """Free GPU memory after synthesis if requested."""
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    if device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


def _require_momovoice():
    try:
        from momovoice.models.momovoice import MoMoVoice
        from momovoice.text import sequence_to_text, text_to_sequence
        from momovoice.utils.utils import intersperse
        return {
            "MoMoVoice": MoMoVoice,
            "sequence_to_text": sequence_to_text,
            "text_to_sequence": text_to_sequence,
            "intersperse": intersperse,
        }
    except ModuleNotFoundError as exc:
        st.error(
            "Missing MoMoVoice-MoMo dependencies. "
            "Install MoMoVoice requirements (e.g., `pip install -r MoMoVoice-MoMo/requirements.txt`). "
            f"({exc})"
        )
        st.stop()


@st.cache_resource(show_spinner=False)
def load_momovoice_model(checkpoint_path: str, device: str, vocoder: str, sample_rate: int):
    momovoice = _require_momovoice()
    ckpt = Path(checkpoint_path)
    if not ckpt.is_file():
        raise FileNotFoundError(f"MoMoVoice checkpoint not found: {ckpt}")
    model = momovoice["MoMoVoice"].load_from_checkpoint(
        ckpt,
        map_location=device,
        weights_only=False,
        sample_rate=sample_rate,
    )
    model.eval()
    return model


@st.cache_resource(show_spinner=False)
def load_vocos_model(checkpoint_path: str, config_path: str, device: str):
    return load_vocos(checkpoint_path, config_path, device)


@st.cache_resource(show_spinner=False)
def load_text_normalizer(text_norm_root: str):
    if text_norm_root not in sys.path:
        sys.path.insert(0, text_norm_root)
    from cores.normalizer import TextNormalizer

    return TextNormalizer(str(Path(text_norm_root) / "exps" / "vncorenlp"))


@torch.inference_mode()
def process_text(text: str, device: str):
    momovoice = _require_momovoice()
    sequence, _ = momovoice["text_to_sequence"](
        text, lang="vi", cleaner_names=["vietnamese_sgn_cleaners"]
    )
    x = torch.tensor(momovoice["intersperse"](sequence, 0), dtype=torch.long, device=device)[None]
    x_lengths = torch.tensor([x.shape[-1]], dtype=torch.long, device=device)
    x_phones = momovoice["sequence_to_text"](x.squeeze(0).tolist())
    return {"x": x, "x_lengths": x_lengths, "x_phones": x_phones}


@torch.inference_mode()
def synthesise(
    text: str,
    model,
    device: str,
    n_timesteps: int,
    temperature: float,
    length_scale: float,
    spk_vectors=None,
    style_vectors=None,
    generation_mode=None,
    rw_route_sampling=None,
):
    text_processed = process_text(text, device=device)
    start_t = dt.datetime.now()
    output = model.synthesise(
        text_processed["x"],
        text_processed["x_lengths"],
        n_timesteps=n_timesteps,
        temperature=temperature,
        spk_vectors=spk_vectors,
        style_vectors=style_vectors,
        length_scale=length_scale,
        generation_mode=generation_mode,
        rw_route_sampling=rw_route_sampling,
    )
    output.update({"start_t": start_t, **text_processed})
    return output


@torch.inference_mode()
def to_waveform(mel: torch.Tensor, vocoder):
    return decode(mel, vocoder).squeeze().cpu().numpy()


def preload_models(
    checkpoint_path: str,
    device_choice: str,
    vocos_checkpoint: str,
    vocos_config: str,
):
    """Load MoMoVoice + vocoder upfront so users don't wait on first synthesis."""
    device = resolve_device(device_choice)
    sample_rate = 24000
    model = load_momovoice_model(
        checkpoint_path,
        device=device,
        vocoder="vocos",
        sample_rate=sample_rate,
    )
    vocoder = load_vocos_model(vocos_checkpoint, vocos_config, device=device)
    return {
        "model": model,
        "vocoder": vocoder,
        "device": device,
        "sample_rate": sample_rate,
    }


def normalize_text(text: str, text_norm_root: Path) -> str:
    normalizer = load_text_normalizer(str(text_norm_root))
    normalized = normalizer(text)
    if isinstance(normalized, list):
        normalized = " ".join([chunk for chunk in normalized if chunk])
    return str(normalized).strip()


def render_login():
    render_hero(
        "Welcome back",
        "Sign in to reach the Playground and MOS evaluation workspace.",
        badge="MoMoVoice-MoMo Suite",
        hint="Use a short handle to keep runs organized. Nothing is stored remotely.",
    )
    with st.form("login_form", clear_on_submit=False):
        username = st.text_input("User name", value=st.session_state.get("username", ""))
        submitted = st.form_submit_button("Enter", type="primary", use_container_width=True)
        if submitted:
            if username.strip():
                st.session_state.username = username.strip()
                st.session_state.logged_in = True
                st.session_state.current_task = "Playground"
                st.rerun()
            else:
                st.warning("Please enter a user name to continue.")
    st.caption("You can change users later from the sidebar.")


def render_playground():
    render_hero(
        "MoMoVoice-MoMo Text-to-Speech",
        "Generate expressive Vietnamese speech, then download the waveform for evaluation.",
        badge="Playground",
        hint="Pick a prompt, tune inference, and export a WAV for MOS.",
    )

    sample_texts = [
        "ngày mười ba tháng tám , phó chủ tịch nước đặng thị ngọc thịnh đã có buổi làm việc với lãnh đạo tỉnh thanh hóa về tình hình phát triển kinh tế xã hội sáu tháng đầu năm và công tác khắc phục thiệt hại do bão số ba gây ra . ",
        "phó chủ tịch quốc hội nguyễn đức kiên nhấn mạnh tuy được hình thành từ uỷ ban kinh tế và ngân sách của quốc hội khoá mười một , nhưng tách ra thành hai uỷ ban không có nghĩa là công việc ít đi mà đòi hỏi phải hoạt động rộng hơn , sâu sát hơn , hiệu quả hơn theo đúng quy định của hiến pháp và pháp luật . ",
        "bạn đã thanh toán , một trăm mười một ngàn đồng . ",
        "bạn đã thanh toán , 2 triệu 5 trăm 7 mươi 8 ngàn đồng . ",
        "hôm nay, tôi vẫn chưa được huy ngô kể những câu chuyện ngụ ngôn về  8 keo, con cô Loan .",
    ]

    if "tts_text" not in st.session_state:
        st.session_state.tts_text = sample_texts[0]

    col_left, col_right = st.columns([1.1, 0.9], gap="large")

    with col_left:
        section_header("Prompt", "Choose a preset or write your own prompt.")
        preset = st.selectbox("Prompt presets", ["Custom"] + sample_texts)
        if preset != "Custom":
            st.session_state.tts_text = preset
        text_value = st.text_area("Input text", key="tts_text", height=140)
        normalize = st.checkbox("Normalize Vietnamese text", value=True)
        st.info("Shorter phrases preview faster.", icon="💡")
        st.divider()

        section_header("Tuning", "Control speed, temperature, and generator schedule steps.")
        n_timesteps = st.slider("Generator schedule steps", min_value=1, max_value=64, value=32, step=1)
        generation_mode = st.selectbox(
            "Generation mode",
            options=["parallel", "streaming"],
            help=(
                "Streaming defaults to 640 ms chunks with surrounding context, using the selected steps per chunk. "
                "It requires a checkpoint trained for streaming. Playback starts after synthesis finishes."
            ),
        )
        length_scale = st.slider(
            "Pace (length scale)", min_value=0.6, max_value=1.3, value=0.9, step=0.05
        )
        temperature = st.slider("Temperature", min_value=0.3, max_value=1.2, value=0.67, step=0.05)
        routing_strategy = st.selectbox(
            "Reward head sampling",
            ["Checkpoint default", *RW_ROUTE_STRATEGIES],
            help="Select how an RW-Route checkpoint combines intelligibility and naturalness velocities.",
        )
        rw_route_sampling = None
        if routing_strategy != "Checkpoint default":
            rw_route_sampling = {"strategy": routing_strategy}
            if routing_strategy == "non-blending":
                rw_route_sampling["head"] = st.selectbox("Head", ["intel", "nat"])
            elif routing_strategy == "constant-blending":
                rw_route_sampling["gamma"] = st.slider("Intelligibility ratio (gamma)", 0.0, 1.0, 0.5, 0.01)
            elif routing_strategy == "residual":
                st.caption("Requires a residual checkpoint. Set both scales to zero for the base alone.")
                for head in ("intel", "nat"):
                    rw_route_sampling[f"{head}_scale"] = st.number_input(
                        f"{head.title()} correction scale", min_value=0.0, value=0.0, step=0.1
                    )
            else:
                lower, upper = (0.01, 0.99) if routing_strategy == "linear-blend" else (0.0, 1.0)
                rw_route_sampling["tau"] = st.slider("Crossover time (tau)", lower, upper, 0.5, 0.01)
                if routing_strategy == "exp-blend":
                    rw_route_sampling["kappa"] = st.number_input("Blend sharpness (kappa)", min_value=0.0, value=4.0)
        st.caption("Vocoder: Vocos (24 kHz)")

    with col_right:
        section_header("Model setup", "Select checkpoints and device before synthesizing.")
        checkpoint_path = st.text_input("MoMoVoice checkpoint", value=str(DEFAULT_CHECKPOINT))
        speaker_vector_path = st.text_input("Speaker vector (.npy)")
        style_vector_path = st.text_input("Style vector (.npy)")
        device_choice = st.selectbox("Device", ["auto", "cpu", "cuda:0", "mps"])
        vocos_checkpoint = st.text_input("Vocos checkpoint", value=str(VOCOS_CHECKPOINT))
        vocos_config = st.text_input("Vocos config", value=str(VOCOS_CONFIG))
        clear_cache_after = st.checkbox(
            "Clear GPU cache after each run",
            value=st.session_state.get("clear_cache_after", True),
            help="Useful on limited VRAM; keeps weights cached via Streamlit but frees unused buffers.",
        )
        st.session_state.clear_cache_after = clear_cache_after
        preload_on_start = st.checkbox(
            "Preload models on app load",
            value=st.session_state.get("preload_on_start", True),
            help="Load MoMoVoice and vocoder weights immediately so the first run is faster.",
        )
        st.session_state.preload_on_start = preload_on_start
        preload_now = st.button("Preload now", use_container_width=True)
        should_preload = preload_now or (
            preload_on_start and not st.session_state.get("preload_done")
        )
        if should_preload:
            ckpt_exists = Path(checkpoint_path).is_file()
            if not ckpt_exists:
                st.warning("MoMoVoice checkpoint not found. Update the path before preloading.")
            elif not Path(vocos_checkpoint).is_file():
                st.warning("Vocos checkpoint not found. Update the path before preloading.")
            elif not Path(vocos_config).is_file():
                st.warning("Vocos config not found. Update the path before preloading.")
            else:
                with st.spinner("Preloading MoMoVoice and vocoder weights..."):
                    try:
                        preload_models(
                            checkpoint_path,
                            device_choice,
                            vocos_checkpoint,
                            vocos_config,
                        )
                        st.session_state.preload_done = True
                        st.session_state.preload_summary = (
                            f"Loaded on {resolve_device(device_choice)} (Vocos)"
                        )
                    except Exception as exc:
                        st.session_state.preload_done = False
                        st.session_state.preload_summary = f"Preload failed: {exc}"
        preload_status = st.session_state.get("preload_summary")
        if preload_status:
            if st.session_state.get("preload_done"):
                st.success(preload_status)
            else:
                st.error(preload_status)
        st.divider()

        section_header("Output", "Generate speech and download the waveform.")
        generate = st.button("Generate speech", type="primary", use_container_width=True)

        output_placeholder = st.empty()
        info_placeholder = st.empty()

    if generate:
        device = resolve_device(device_choice)
        sample_rate = 24000

        if not text_value.strip():
            st.error("Provide some input text before synthesizing.")
        else:
            text_norm_root = MOMOVOICE_ROOT / "text_normalization"
            final_text = text_value.strip()
            if normalize:
                try:
                    final_text = normalize_text(final_text, text_norm_root)
                except Exception as exc:
                    st.warning(f"Text normalization failed, using raw input. ({exc})")

            with st.spinner("Loading models and synthesizing audio..."):
                try:
                    model = load_momovoice_model(
                        checkpoint_path,
                        device=device,
                        vocoder="vocos",
                        sample_rate=sample_rate,
                    )
                    vocoder = load_vocos_model(vocos_checkpoint, vocos_config, device=device)
                    from momovoice.cli import load_speaker_vector, load_style_vector

                    speaker_vector = load_speaker_vector(
                        speaker_vector_path or None,
                        device,
                        model.spk_emb_dim,
                    )
                    style_vector = load_style_vector(
                        style_vector_path or None,
                        device,
                        model.style_emb_dim,
                    )

                    output = synthesise(
                        final_text,
                        model,
                        device=device,
                        n_timesteps=n_timesteps,
                        temperature=temperature,
                        length_scale=length_scale,
                        spk_vectors=speaker_vector,
                        style_vectors=style_vector,
                        generation_mode=generation_mode,
                        rw_route_sampling=rw_route_sampling,
                    )
                    waveform = to_waveform(output["mel"], vocoder)

                    audio_buffer = io.BytesIO()
                    sf.write(audio_buffer, waveform, sample_rate, format="WAV")
                    audio_buffer.seek(0)

                    output_placeholder.audio(audio_buffer, format="audio/wav")

                    duration = waveform.shape[-1] / sample_rate
                    rtf = output.get("rtf")
                    rtf_value = f"{rtf:.2f}x" if isinstance(rtf, (int, float)) else "n/a"
                    with info_placeholder.container():
                        section_header("Synthesis summary")
                        summary_cols = st.columns(3)
                        summary_cols[0].metric("Audio length", f"{duration:.2f}s")
                        summary_cols[1].metric("RTF", rtf_value)
                        summary_cols[2].metric("Vocoder", "Vocos")
                        audio_buffer.seek(0)
                        st.download_button(
                            "Download WAV",
                            data=audio_buffer,
                            file_name="momovoice_demo.wav",
                            mime="audio/wav",
                            use_container_width=True,
                        )
                except Exception as exc:
                    st.error(f"Synthesis failed: {exc}")
                finally:
                    if st.session_state.get("clear_cache_after") and device in {"cuda:0", "mps"}:
                        clear_device_cache(device)


def render_mos():
    render_hero(
        "MOS Evaluation",
        "Open the MOS framework for pairwise rating and subjective evaluation.",
        badge="Evaluation",
        hint="Launch the MOS app separately, then link it here.",
    )
    section_header("MOS Framework", "Launch the TTS-SubEval-Framework app and link it here.")
    mos_url = st.text_input(
        "MOS app URL", value=st.session_state.get("mos_url", "http://localhost:8502")
    )
    st.session_state.mos_url = mos_url
    st.link_button("Open MOS Framework", mos_url, type="primary")
    st.caption("If the iframe is blank, start the MOS app in another terminal.")

    if mos_url.strip():
        components.iframe(mos_url.strip(), height=900, scrolling=True)

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "current_task" not in st.session_state:
    st.session_state.current_task = "Playground"

with st.sidebar:
    st.markdown("## MoMoVoice-MoMo Suite")
    if st.session_state.logged_in:
        st.markdown(f"**User:** {st.session_state.get('username', 'user')}")
    else:
        st.markdown("**User:** guest")
    st.divider()
    st.markdown("### Tasks")
    task = st.radio(
        "Select task",
        ["Playground", "MOS"],
        index=0 if st.session_state.current_task == "Playground" else 1,
        label_visibility="collapsed",
    )
    st.session_state.current_task = task
    st.divider()
    if st.session_state.logged_in and st.button("Sign out"):
        st.session_state.logged_in = False
        st.session_state.current_task = "Playground"
        st.rerun()

if not st.session_state.logged_in:
    render_login()
else:
    if st.session_state.current_task == "MOS":
        render_mos()
    else:
        render_playground()
