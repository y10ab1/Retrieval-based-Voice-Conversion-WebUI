import argparse
import logging
import os
import shutil
import subprocess
import sys
import time
import uuid

from dotenv import load_dotenv

now_dir = os.getcwd()
sys.path.append(now_dir)

# 解決 Gradio 與 UVR5 的暫存路徑問題
tmp_dir = os.path.join(now_dir, "TEMP")
work_root = os.path.join(now_dir, "TEMP_SPLIT")
os.makedirs(tmp_dir, exist_ok=True)
os.makedirs(work_root, exist_ok=True)
os.environ["TEMP"] = tmp_dir
os.environ["GRADIO_TEMP_DIR"] = tmp_dir

load_dotenv()

from infer.modules.vc.modules import VC
from infer.modules.uvr5.modules import uvr
from configs.config import Config
from i18n.i18n import I18nAuto
import faiss
import gradio as gr
import scipy.io.wavfile as wavfile
import torch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
config = Config()
vc = VC(config)
i18n = I18nAuto()

weight_root = os.getenv("weight_root", "assets/weights")
weight_uvr5_root = os.getenv("weight_uvr5_root", "assets/uvr5_weights")
index_root = os.getenv("index_root", "logs")

# 暫存保留期限。TEMP 同時是 GRADIO_TEMP_DIR，設太短會讓舊結果的播放器失效
RETENTION_HOURS = 24 * 7
CLEAN_TARGETS = ("TEMP", "TEMP_SPLIT", "TEMP_ONECLICK")

NO_INDEX = "（不使用檢索）"
DEFAULT_UVR = "HP5-主旋律人声vocals+其他instrumentals"


def get_models():
    if not os.path.exists(weight_root):
        return []
    return sorted(f for f in os.listdir(weight_root) if f.endswith(".pth"))


def get_uvr_models():
    if not os.path.exists(weight_uvr5_root):
        return []
    return sorted(
        f.replace(".pth", "")
        for f in os.listdir(weight_uvr5_root)
        if f.endswith(".pth") or "onnx" in f
    )


def list_index_files():
    found = []
    for root, _, files in os.walk(index_root, topdown=False):
        for name in files:
            if name.endswith(".index") and "trained" not in name:
                found.append(os.path.join(root, name))
    return sorted(found)


def find_index_for_model(model_name):
    """比對模型對應的 faiss index。

    上游 get_index_path_from_model 要求模型名整體出現在 index 路徑中，
    像 inori_gstudio_v02_e1000_s26000 對 logs/inori_gstudio_v02/ 就會落空。
    這裡改成允許 logs 子目錄名只是模型名的前綴，取最長者。
    """
    if not model_name:
        return ""
    stem = os.path.splitext(model_name)[0]
    candidates = list_index_files()
    for path in candidates:
        if stem in path:
            return path
    best, best_len = "", 0
    for path in candidates:
        parent = os.path.basename(os.path.dirname(path))
        if parent and stem.startswith(parent) and len(parent) > best_len:
            best, best_len = path, len(parent)
    return best


class FileObj:
    """uvr() 期望帶 .name 屬性的物件"""

    def __init__(self, path):
        self.name = path


_index_status_cache = {}


def index_status(path):
    """驗證 index 是否真的可載入。

    上游 pipeline 讀取失敗時只印 traceback 然後把 index 設成 None 靜默降級，
    而 vc_single 的回報只看檔案存不存在，因此會謊稱檢索已啟用。這裡先驗證。
    """
    if not path:
        return False, "未指定"
    if path in _index_status_cache:
        return _index_status_cache[path]
    try:
        ix = faiss.read_index(path)
        result = (True, f"可用（{ix.ntotal} 筆特徵）")
    except Exception as e:
        detail = str(e).strip().splitlines()[-1][:100]
        result = (False, f"損壞（{detail}）")
    _index_status_cache[path] = result
    return result


def new_work_dir(stage):
    path = os.path.join(work_root, f"{stage}_{uuid.uuid4().hex[:8]}")
    os.makedirs(path, exist_ok=True)
    return path


def _dir_size(path):
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def cleanup_temp(retention_hours=RETENTION_HOURS):
    cutoff = time.time() - retention_hours * 3600
    freed, removed = 0, 0
    for target in CLEAN_TARGETS:
        base = os.path.join(now_dir, target)
        if not os.path.isdir(base):
            continue
        for name in os.listdir(base):
            path = os.path.join(base, name)
            try:
                if os.path.getmtime(path) >= cutoff:
                    continue
                size = _dir_size(path) if os.path.isdir(path) else os.path.getsize(path)
                if os.path.isdir(path):
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    os.remove(path)
                freed += size
                removed += 1
            except OSError:
                pass
    return freed, removed


def cleanup_report(retention_hours=RETENTION_HOURS):
    freed, removed = cleanup_temp(retention_hours)
    if removed == 0:
        return f"沒有超過 {retention_hours // 24} 天的暫存檔可清理。"
    return f"已清理 {removed} 個項目，回收 {freed / 1024 ** 3:.2f} GB。"


_loaded_sid = None


def ensure_model_loaded(sid):
    global _loaded_sid
    if sid and sid != _loaded_sid:
        vc.get_vc(sid)
        _loaded_sid = sid


def on_model_change(sid):
    """切換 RVC 模型時載入權重，並更新 index 選項與說話人上限"""
    if not sid:
        return (
            gr.update(choices=[NO_INDEX], value=NO_INDEX),
            gr.update(visible=False),
            "尚未選擇模型",
        )
    try:
        spk_update = vc.get_vc(sid)
        global _loaded_sid
        _loaded_sid = sid
    except Exception as e:
        logger.exception("load model failed")
        return (
            gr.update(choices=[NO_INDEX], value=NO_INDEX),
            gr.update(visible=False),
            f"❌ 模型載入失敗: {e}",
        )

    auto = find_index_for_model(sid)
    n_spk = spk_update.get("maximum", 1) if isinstance(spk_update, dict) else 1
    info = f"✅ 已載入 {sid}（v{vc.version}, {vc.tgt_sr}Hz, 說話人數 {n_spk}）"
    if auto:
        ok, detail = index_status(auto)
        info += f"\n{'✅' if ok else '⚠'} index {os.path.basename(auto)} — {detail}"
        if not ok:
            info += "\n　此 index 無法使用，轉換會自動略過檢索（不影響出音）"
    else:
        info += "\n⚠ 未找到對應 index，預設不使用檢索"
    return (
        gr.update(choices=[NO_INDEX] + list_index_files(), value=auto or NO_INDEX),
        gr.update(maximum=max(n_spk - 1, 0), value=0, visible=n_spk > 1),
        info,
    )


def refresh_choices():
    return (
        gr.update(choices=get_models()),
        gr.update(choices=get_uvr_models()),
        gr.update(choices=[NO_INDEX] + list_index_files()),
    )


def _locate_separation_outputs(work):
    """UVR5 產出命名為 vocal_<名>_<agg>.<ext> 與 instrument_<名>_<agg>.<ext>。
    HP3 會交換前綴以補償該模型輸出語意相反，因此 vocal_ 前綴在所有模型下都是人聲。
    """
    vocal_path = inst_path = ""
    for name in sorted(os.listdir(work)):
        path = os.path.join(work, name)
        if not os.path.isfile(path):
            continue
        low = name.lower()
        if low.startswith("vocal_") and not vocal_path:
            vocal_path = path
        elif low.startswith("instrument_") and not inst_path:
            inst_path = path
    return vocal_path, inst_path


def run_separation(input_song, uvr_model, agg, out_format, progress=gr.Progress()):
    if not input_song:
        return "❌ 請先上傳歌曲", None, None, None, None
    if not uvr_model:
        return "❌ 請選擇 UVR5 模型", None, None, None, None

    work = new_work_dir("sep")
    try:
        progress(0.1, desc="正在進行人聲分離 (UVR5)...")
        results = list(
            uvr(uvr_model, "", work, [FileObj(input_song)], work, int(agg), out_format)
        )
        detail = results[-1] if results else ""

        vocal_path, inst_path = _locate_separation_outputs(work)
        if not vocal_path or not inst_path:
            listing = ", ".join(os.listdir(work)) or "（無）"
            return f"❌ 分離失敗。產出檔案：{listing}\n{detail}", None, None, None, None

        progress(1.0, desc="完成")
        status = f"✅ 分離完成（模型 {uvr_model}，agg={int(agg)}，格式 {out_format}）"
        return status, vocal_path, inst_path, vocal_path, inst_path
    except Exception as e:
        logger.exception("separation failed")
        return f"❌ 發生錯誤: {e}", None, None, None, None


def run_rvc(
    vocal_input,
    model_name,
    spk_id,
    transpose,
    f0_method,
    index_choice,
    index_rate,
    filter_radius,
    resample_sr,
    rms_mix_rate,
    protect,
    f0_file,
    progress=gr.Progress(),
):
    if not vocal_input:
        return "❌ 請提供人聲音檔（可從①送來或直接上傳）", None, None
    if not model_name:
        return "❌ 請選擇 RVC 聲音模型", None, None

    work = new_work_dir("vc")
    try:
        progress(0.2, desc="確認模型已載入...")
        ensure_model_loaded(model_name)

        file_index = "" if (not index_choice or index_choice == NO_INDEX) else index_choice
        index_note = ""
        if file_index:
            ok, detail = index_status(file_index)
            if not ok:
                # 上游會靜默降級並仍回報 "Index:"，這裡先攔下避免誤導
                index_note = f"\n⚠ 檢索未生效：{os.path.basename(file_index)} {detail}"
                file_index = ""
            else:
                index_note = f"\n✅ 檢索啟用（{detail}，佔比 {index_rate}）"

        progress(0.4, desc="正在進行 RVC 轉換...")
        info, result = vc.vc_single(
            int(spk_id),
            vocal_input,
            transpose,
            f0_file,
            f0_method,
            file_index,
            "",
            index_rate,
            int(filter_radius),
            int(resample_sr),
            rms_mix_rate,
            protect,
        )

        if not isinstance(result, tuple) or result[1] is None:
            return f"❌ 轉換失敗\n{info}", None, None

        sr, data = result
        stem = os.path.splitext(os.path.basename(vocal_input))[0]
        out_path = os.path.join(work, f"converted_{stem}.wav")
        wavfile.write(out_path, sr, data)

        progress(1.0, desc="完成")
        return f"✅ 轉換完成{index_note}\n{info}", out_path, out_path
    except Exception as e:
        logger.exception("rvc failed")
        return f"❌ 發生錯誤: {e}", None, None


def run_mix(
    vocal_input, inst_input, vocal_volume, inst_volume, out_format, progress=gr.Progress()
):
    if not vocal_input:
        return "❌ 請提供人聲音檔", None
    if not inst_input:
        return "❌ 請提供伴奏音檔", None

    work = new_work_dir("mix")
    try:
        progress(0.3, desc="混音中...")
        # 先混成 WAV 再轉檔，避免 MP3 索引表不精準導致結尾卡頓
        mixed_wav = os.path.join(work, "temp_mixed.wav")
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", vocal_input,
                "-i", inst_input,
                "-filter_complex",
                f"[0:a]volume={vocal_volume}[v];[1:a]volume={inst_volume}[i];"
                "[v][i]amix=inputs=2:duration=longest:dropout_transition=0",
                "-c:a", "pcm_s16le",
                mixed_wav,
            ],
            check=True,
            capture_output=True,
        )

        stem = os.path.splitext(os.path.basename(vocal_input))[0]
        out_path = os.path.join(work, f"{stem}_remix.{out_format}")
        if out_format == "mp3":
            progress(0.7, desc="轉檔 mp3...")
            subprocess.run(
                ["ffmpeg", "-y", "-i", mixed_wav, "-c:a", "libmp3lame", "-q:a", "2", out_path],
                check=True,
                capture_output=True,
            )
            os.remove(mixed_wav)
        else:
            os.rename(mixed_wav, out_path)

        progress(1.0, desc="完成")
        return f"✅ 混音完成（人聲 {vocal_volume} / 伴奏 {inst_volume}）", out_path
    except subprocess.CalledProcessError as e:
        detail = (e.stderr or b"").decode("utf-8", "ignore")[-500:]
        return f"❌ ffmpeg 失敗\n{detail}", None
    except Exception as e:
        logger.exception("mix failed")
        return f"❌ 發生錯誤: {e}", None


def send_to_rvc(vocal_path, inst_path):
    if not vocal_path:
        return None, None, "⚠ 還沒有分離結果，請先執行①"
    return vocal_path, inst_path or None, "✅ 已送出：人聲 → ②，伴奏 → ③"


def send_to_mix(converted_path):
    if not converted_path:
        return None, "⚠ 還沒有轉換結果，請先執行②"
    return converted_path, "✅ 已送出：轉換後人聲 → ③"


if __name__ == "__main__":
    # configs.config.Config 在 import 時已用 parse_args 吃過 sys.argv，
    # 新增其他 flag 會讓它直接報錯退出，因此這裡只沿用 --port
    parser = argparse.ArgumentParser(description="RVC 分階段推論")
    parser.add_argument("--port", type=int, help="Port to run the server on")
    args, _ = parser.parse_known_args()

    logger.info("啟動清理：%s", cleanup_report())

    uvr_choices = get_uvr_models()
    default_uvr = DEFAULT_UVR if DEFAULT_UVR in uvr_choices else (uvr_choices[0] if uvr_choices else None)
    f0_choices = ["pm", "harvest", "crepe", "rmvpe"] if not config.dml else ["pm", "harvest", "rmvpe"]

    with gr.Blocks(title="RVC 分階段工具") as app:
        gr.Markdown("# 🎛️ RVC 分階段工具")
        gr.Markdown(
            "人聲分離、聲轉聲、混音三步各自獨立，參數分開調整。"
            "每一步都能單獨使用——只想分離就在①下載，已有人聲檔可直接從②開始。"
        )

        vocal_state = gr.State("")
        inst_state = gr.State("")
        converted_state = gr.State("")

        with gr.Tabs():
            with gr.TabItem("① 人聲分離"):
                with gr.Row():
                    with gr.Column():
                        sep_song = gr.Audio(label="上傳歌曲 (mp3/wav)", type="filepath")
                        sep_model = gr.Dropdown(
                            label="UVR5 分離模型", choices=uvr_choices, value=default_uvr
                        )
                        sep_agg = gr.Slider(
                            label="人聲提取激進程度 (agg)",
                            minimum=0, maximum=20, step=1, value=10, interactive=True,
                        )
                        sep_format = gr.Radio(
                            label="輸出格式", choices=["wav", "flac", "mp3"], value="wav"
                        )
                        sep_btn = gr.Button("🔊 開始分離", variant="primary")
                    with gr.Column():
                        sep_status = gr.Textbox(label="狀態", interactive=False, lines=3)
                        sep_vocal_out = gr.Audio(label="分離後的人聲")
                        sep_inst_out = gr.Audio(label="分離後的伴奏")
                        sep_send_btn = gr.Button("➡️ 送到 ② RVC（人聲）與 ③ 混音（伴奏）")
                        sep_send_info = gr.Textbox(label="", interactive=False, show_label=False)

            with gr.TabItem("② RVC 聲轉聲"):
                with gr.Row():
                    with gr.Column():
                        vc_input = gr.Audio(
                            label="輸入人聲（可從①送來，也可自行上傳已分好的音檔）",
                            type="filepath",
                        )
                        with gr.Row():
                            vc_model = gr.Dropdown(label="RVC 聲音模型", choices=get_models())
                            vc_refresh = gr.Button("🔄 刷新清單", variant="secondary")
                        vc_model_info = gr.Textbox(label="模型狀態", interactive=False, lines=2)
                        vc_spk = gr.Slider(
                            label="說話人 ID", minimum=0, maximum=0, step=1, value=0, visible=False
                        )
                        vc_transpose = gr.Number(label="變調 (半音, 升八度+12, 降八度-12)", value=0)
                        vc_f0method = gr.Radio(
                            label="音高提取算法", choices=f0_choices, value="rmvpe"
                        )
                        vc_btn = gr.Button("🎤 開始轉換", variant="primary")
                    with gr.Column():
                        with gr.Accordion("檢索設定 (Index)", open=True):
                            gr.Markdown(
                                "選擇模型後會自動偵測並驗證對應的 index。"
                                "若顯示損壞則需重新訓練產生，轉換時會自動略過檢索。"
                            )
                            vc_index = gr.Dropdown(
                                label="特徵檢索庫 (自動偵測，可手動更換)",
                                choices=[NO_INDEX] + list_index_files(),
                                value=NO_INDEX,
                                interactive=True,
                            )
                            vc_index_rate = gr.Slider(
                                label="檢索佔比 (index_rate)",
                                minimum=0, maximum=1, value=0.75, interactive=True,
                            )
                        with gr.Accordion("進階參數", open=False):
                            vc_filter_radius = gr.Slider(
                                label="中值濾波半徑 (>=3 對 harvest 生效，可削弱啞音)",
                                minimum=0, maximum=7, step=1, value=3, interactive=True,
                            )
                            vc_resample = gr.Slider(
                                label="後處理重採樣至最終採樣率 (0 = 不重採樣)",
                                minimum=0, maximum=48000, step=1, value=0, interactive=True,
                            )
                            vc_rms = gr.Slider(
                                label="音量包絡融合比例 (越接近 1 越用輸出包絡)",
                                minimum=0, maximum=1, value=0.25, interactive=True,
                            )
                            vc_protect = gr.Slider(
                                label="保護清輔音與呼吸聲 (0.5 = 不啟用)",
                                minimum=0, maximum=0.5, step=0.01, value=0.33, interactive=True,
                            )
                            vc_f0file = gr.File(label="F0 曲線檔 (選填，一行一個音高)")
                        vc_status = gr.Textbox(label="狀態", interactive=False, lines=4)
                        vc_out = gr.Audio(label="轉換後的人聲")
                        vc_send_btn = gr.Button("➡️ 送到 ③ 混音")
                        vc_send_info = gr.Textbox(label="", interactive=False, show_label=False)

            with gr.TabItem("③ 混音"):
                with gr.Row():
                    with gr.Column():
                        mix_vocal = gr.Audio(
                            label="人聲（可從②送來，也可自行上傳）", type="filepath"
                        )
                        mix_inst = gr.Audio(
                            label="伴奏（可從①送來，也可自行上傳）", type="filepath"
                        )
                        mix_vocal_vol = gr.Slider(
                            label="人聲音量", minimum=0, maximum=3, step=0.1, value=1.5
                        )
                        mix_inst_vol = gr.Slider(
                            label="伴奏音量", minimum=0, maximum=3, step=0.1, value=1.0
                        )
                        mix_format = gr.Radio(
                            label="輸出格式 (串流建議 mp3)", choices=["mp3", "wav"], value="mp3"
                        )
                        mix_btn = gr.Button("🎚️ 開始混音", variant="primary")
                    with gr.Column():
                        mix_status = gr.Textbox(label="狀態", interactive=False, lines=3)
                        mix_out = gr.Audio(label="✨ 最終成品")

        with gr.Accordion("🧹 維護", open=False):
            gr.Markdown(
                f"暫存檔保留 {RETENTION_HOURS // 24} 天，啟動時會自動清理。"
                f"目錄：{', '.join(CLEAN_TARGETS)}"
            )
            clean_btn = gr.Button("立即清理暫存檔")
            clean_status = gr.Textbox(label="清理結果", interactive=False)

        sep_btn.click(
            fn=run_separation,
            inputs=[sep_song, sep_model, sep_agg, sep_format],
            outputs=[sep_status, sep_vocal_out, sep_inst_out, vocal_state, inst_state],
        )
        sep_send_btn.click(
            fn=send_to_rvc,
            inputs=[vocal_state, inst_state],
            outputs=[vc_input, mix_inst, sep_send_info],
        )
        vc_model.change(
            fn=on_model_change,
            inputs=[vc_model],
            outputs=[vc_index, vc_spk, vc_model_info],
        )
        vc_refresh.click(
            fn=refresh_choices, inputs=[], outputs=[vc_model, sep_model, vc_index]
        )
        vc_btn.click(
            fn=run_rvc,
            inputs=[
                vc_input, vc_model, vc_spk, vc_transpose, vc_f0method,
                vc_index, vc_index_rate, vc_filter_radius, vc_resample,
                vc_rms, vc_protect, vc_f0file,
            ],
            outputs=[vc_status, vc_out, converted_state],
        )
        vc_send_btn.click(
            fn=send_to_mix, inputs=[converted_state], outputs=[mix_vocal, vc_send_info]
        )
        mix_btn.click(
            fn=run_mix,
            inputs=[mix_vocal, mix_inst, mix_vocal_vol, mix_inst_vol, mix_format],
            outputs=[mix_status, mix_out],
        )
        clean_btn.click(fn=lambda: cleanup_report(), inputs=[], outputs=[clean_status])

    port = args.port or int(os.environ.get("GRADIO_SERVER_PORT", 7867))
    logger.info("Starting split infer UI on port %d", port)
    app.queue(concurrency_count=1, max_size=20).launch(
        server_name="0.0.0.0", server_port=port, share=False, show_error=True
    )
