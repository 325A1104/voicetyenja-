import glob
import os
import tempfile
import requests
import streamlit as st
from pydub import AudioSegment

st.set_page_config(page_title="ボイスチェンジャーアプリ", page_icon="🌱")
st.title("🌱 ボイスチェンジャーアプリ（VOICEVOX）")
st.caption("①ファイルから全文抽出 ②テキストの読み上げ")

DEFAULT_VOICEVOX_URL = os.environ.get("VOICEVOX_URL", "http://127.0.0.1:50021")
AUDIO_EXTS = (".wav", ".mp3", ".m4a", ".ogg", ".flac")


@st.cache_resource
def load_whisper_model():
    import torch
    import whisper

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return whisper.load_model("base", device=device)


def synthesize_zunda(
    text: str,
    speaker_id: int,
    speed: float,
    pitch: float,
    intonation: float,
    auto_zunda: bool,
    voicevox_url: str,
):
    base_url = (voicevox_url or DEFAULT_VOICEVOX_URL).strip().rstrip("/")
    t = text.strip()[:300]
    if auto_zunda and t and t[-1] not in "。！？!?":
        t += "なのだ！"

    q_res = requests.post(
        f"{base_url}/audio_query",
        params={"text": t, "speaker": speaker_id},
        timeout=20,
    )
    q_res.raise_for_status()
    query_data = q_res.json()
    query_data["speedScale"] = speed
    query_data["pitchScale"] = pitch
    query_data["intonationScale"] = intonation

    s_res = requests.post(
        f"{base_url}/synthesis",
        params={"speaker": speaker_id},
        json=query_data,
        timeout=30,
    )
    s_res.raise_for_status()
    return s_res.content, t


def transcribe_audio_bytes(audio_bytes: bytes, prefix: str = "in", ext: str = ".wav") -> str:
    model = load_whisper_model()
    safe_ext = ext if ext else ".wav"
    in_path = os.path.join(tempfile.gettempdir(), f"{prefix}_raw{safe_ext}")
    out_path = os.path.join(tempfile.gettempdir(), f"{prefix}_16k.wav")
    with open(in_path, "wb") as f:
        f.write(audio_bytes)
    seg = AudioSegment.from_file(in_path).set_channels(1).set_frame_rate(16000)
    seg.export(out_path, format="wav")
    res = model.transcribe(out_path, language="ja")
    return res.get("text", "").strip()


with st.sidebar:
    st.header("ずんだもん設定")
    voicevox_url = st.text_input(
        "VOICEVOX URL",
        value=DEFAULT_VOICEVOX_URL,
        help="例: http://bore.pub:12345",
    )
    speaker_id = st.selectbox(
        "スタイル（話者ID）",
        options=[3, 1, 7, 5, 22, 38, 75, 76],
        format_func=lambda x: {
            3: "ノーマル（ID: 3）",
            1: "あまあま（ID: 1）",
            7: "ツンツン（ID: 7）",
            5: "セクシー（ID: 5）",
            22: "ささやき（ID: 22）",
            38: "ヒソヒソ（ID: 38）",
            75: "ヘロヘロ（ID: 75）",
            76: "なみだめ（ID: 76）",
        }.get(x, f"ID: {x}"),
        index=0,
    )
    speed = st.slider("話す速さ", 0.5, 2.0, 1.0, 0.1)
    pitch = st.slider("声の高さ", -0.15, 0.15, 0.0, 0.01)
    intonation = st.slider("抑揚", 0.0, 2.0, 1.0, 0.1)
    auto_zunda = st.checkbox("語尾に「なのだ！」を自動付与", value=True)
    drive_dir = st.text_input("ドライブ音声フォルダ", value="/content/drive/MyDrive")

tab1, tab2 = st.tabs([
    "📂 1. ファイルから抽出",
    "🗣️ 2. テキストの読み上げ",
])

with tab1:
    up = st.file_uploader(
        "音声ファイルをアップロード",
        type=["wav", "mp3", "m4a", "ogg", "flac"],
    )
    drive_files = []
    if os.path.exists(drive_dir):
        drive_files = sorted([
            p
            for p in glob.glob(os.path.join(drive_dir, "**/*"), recursive=True)
            if os.path.isfile(p) and p.lower().endswith(AUDIO_EXTS)
        ])
    sel_drive = st.selectbox(
        "または Googleドライブ内の音声ファイル",
        options=[""] + drive_files,
        format_func=lambda p: "（選択しない）" if not p else os.path.relpath(p, drive_dir),
    )

    src_bytes = None
    src_label = None
    if up is not None:
        src_bytes = up.getvalue()
        src_label = up.name
    elif sel_drive:
        with open(sel_drive, "rb") as f:
            src_bytes = f.read()
        src_label = os.path.basename(sel_drive)

    if src_bytes is not None:
        st.audio(src_bytes)
        ext = os.path.splitext(src_label or "")[1].lower() or ".wav"
        tmp_src = os.path.join(tempfile.gettempdir(), f"extract_src{ext}")
        with open(tmp_src, "wb") as f:
            f.write(src_bytes)
        seg = AudioSegment.from_file(tmp_src)
        dur = round(len(seg) / 1000.0, 2)
        st.write(f"対象ファイル: **{src_label}**（長さ: **{dur} 秒**）")

        if st.button("ファイル全体から発話テキストを抽出 📝"):
            try:
                with st.spinner("音声全体からテキストを抽出中..."):
                    st.session_state["file_transcript"] = transcribe_audio_bytes(
                        src_bytes, "file_tr", ext=ext
                    )
            except Exception as e:
                st.error(f"テキスト抽出エラー: {e}")

    if "file_transcript" in st.session_state and st.session_state["file_transcript"]:
        transcript_text = st.session_state["file_transcript"]
        st.text_area(
            "抽出したテキスト",
            value=transcript_text,
            height=140,
        )
        try:
            if st.session_state.get("auto_tts_source") != transcript_text:
                with st.spinner("抽出したテキストからずんだもん音声を生成中..."):
                    wav_bytes, spoken = synthesize_zunda(
                        transcript_text, speaker_id, speed, pitch, intonation, auto_zunda, voicevox_url
                    )
                    st.session_state["auto_tts_wav"] = wav_bytes
                    st.session_state["auto_tts_spoken"] = spoken
                    st.session_state["auto_tts_source"] = transcript_text
            if "auto_tts_wav" in st.session_state:
                st.audio(st.session_state["auto_tts_wav"], format="audio/wav", autoplay=True)
        except Exception as e:
            st.error(f"抽出テキストの音声化エラー: {e}")

with tab2:
    text = st.text_area(
        "読み上げるテキスト",
        "なんだ、全然痛くね？つって。は？こんだけ食らってるのに、なんだこれ……なんで俺は死なねえんだ？",
        max_chars=300,
    )
    if st.button("ずんだもんに読み上げさせる 🔊") and text.strip():
        try:
            with st.spinner("ずんだもん音声を生成中..."):
                wav_bytes, spoken = synthesize_zunda(
                    text, speaker_id, speed, pitch, intonation, auto_zunda, voicevox_url
                )
            st.session_state["tts_wav"] = wav_bytes
            st.session_state["tts_spoken"] = spoken
        except Exception as e:
            st.error(f"読み上げエラー: {e}")

    if "tts_wav" in st.session_state:
        st.audio(st.session_state["tts_wav"], format="audio/wav", autoplay=True)
        st.download_button(
            label="読み上げWAVを保存 💾",
            data=st.session_state["tts_wav"],
            file_name="zundamon_tts.wav",
            mime="audio/wav",
        )
        st.success(f"読み上げテキスト: 「{st.session_state.get('tts_spoken', '')}」")
