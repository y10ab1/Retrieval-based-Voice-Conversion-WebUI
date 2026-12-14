import os
import sys
import argparse
from dotenv import load_dotenv
import uuid

# 設定路徑
now_dir = os.getcwd()
sys.path.append(now_dir)

# 解決 Gradio 與 UVR5 的暫存路徑問題
tmp_dir = os.path.join(now_dir, "TEMP")
os.makedirs(tmp_dir, exist_ok=True)
os.environ["TEMP"] = tmp_dir
os.environ["GRADIO_TEMP_DIR"] = tmp_dir

load_dotenv()

from infer.modules.vc.modules import VC
from infer.modules.uvr5.modules import uvr
from configs.config import Config
from i18n.i18n import I18nAuto
import gradio as gr
import logging
import shutil
import torch
import time
import subprocess

# 初始化配置
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
config = Config()
vc = VC(config)
i18n = I18nAuto()

# 獲取模型列表
weight_root = os.getenv("weight_root", "assets/weights")
weight_uvr5_root = os.getenv("weight_uvr5_root", "assets/uvr5_weights")
index_root = os.getenv("index_root", "logs")

def get_models():
    if not os.path.exists(weight_root):
        return []
    models = [f for f in os.listdir(weight_root) if f.endswith(".pth")]
    return sorted(models)

def find_index(model_name):
    # 子目錄名可能只是模型名的前綴（如 inori_gstudio_v02 對 inori_gstudio_v02_e1000_s26000），取最長匹配
    stem = os.path.splitext(model_name)[0]
    candidates = []
    for root in [index_root, os.getenv("outside_index_root")]:
        if not root or not os.path.isdir(root):
            continue
        for dirpath, _, files in os.walk(root):
            for name in files:
                if name.endswith(".index") and "trained" not in name:
                    candidates.append(os.path.join(dirpath, name))
    for path in candidates:
        if stem in path:
            return path
    best, best_len = "", 0
    for path in candidates:
        parent = os.path.basename(os.path.dirname(path))
        if parent and stem.startswith(parent) and len(parent) > best_len:
            best, best_len = path, len(parent)
    return best

def resolve_index(model_name):
    # 上游讀取 index 失敗時會靜默降級，這裡先驗證，回傳 (路徑, 狀態說明)
    path = find_index(model_name)
    if not path:
        return "", "⚠ 未找到 index，檢索未啟用"
    try:
        import faiss
        ntotal = faiss.read_index(path).ntotal
        return path, f"✅ 檢索啟用：{os.path.basename(path)}（{ntotal} 筆特徵）"
    except Exception:
        return "", f"⚠ index 檔損壞，檢索未啟用：{path}"

def get_uvr_models():
    if not os.path.exists(weight_uvr5_root):
        return []
    models = [f.replace(".pth", "") for f in os.listdir(weight_uvr5_root) if f.endswith(".pth") or "onnx" in f]
    return sorted(models)

# 用於傳遞路徑給 uvr 函式的物件
class FileObj:
    def __init__(self, path):
        self.name = path

# 核心一鍵轉換邏輯
def one_click_pipeline(
    model_name, 
    input_song, 
    vc_transform, 
    uvr_model, 
    f0_method, 
    index_rate, 
    vocal_volume, 
    inst_volume,
    output_format,
    progress=gr.Progress()
):
    # 為每個請求建立唯一的暫存子資料夾，避免多人使用時互相覆蓋
    session_id = str(uuid.uuid4())[:8]
    temp_dir = os.path.join(now_dir, "TEMP_ONECLICK", session_id)
    
    try:
        if not model_name:
            return "❌ 請選擇 RVC 聲音模型", None, None, None
        if not input_song:
            return "❌ 請上傳歌曲", None, None, None

        os.makedirs(temp_dir, exist_ok=True)
        
        # 1. 人聲分離 (UVR5)
        progress(0.1, desc="正在進行人聲分離 (UVR5)...")
        logger.info(f"[{session_id}] Step 1: Starting UVR5 vocal separation...")
        
        # uvr(model_choose, dir_wav_input, opt_vocal_root, wav_inputs, opt_ins_root, agg, format0)
        # 使用 list() 消耗 generator
        uvr_results = list(uvr(uvr_model, "", temp_dir, [FileObj(input_song)], temp_dir, 10, "wav"))
        uvr_result = uvr_results[-1] if uvr_results else "Success"
        
        logger.info(f"[{session_id}] UVR completed: {uvr_result}")
        
        # 尋找分離後的檔案
        vocal_path = ""
        inst_path = ""
        files = os.listdir(temp_dir)
        
        for f_name in files:
            f = os.path.join(temp_dir, f_name)
            if "vocal" in f_name.lower() and not vocal_path: vocal_path = f
            if "instrument" in f_name.lower() and not inst_path: inst_path = f
            if vocal_path and inst_path: break
            
        if not vocal_path or not inst_path:
            # 嘗試更寬鬆的匹配
            for f_name in files:
                f = os.path.join(temp_dir, f_name)
                if "(vocals)" in f_name or "_vocal" in f_name.lower(): vocal_path = f
                if "(instrumental)" in f_name or "_instrum" in f_name.lower(): inst_path = f
        
        if not vocal_path or not inst_path:
            return f"❌ 人聲分離失敗。現有檔案：{', '.join(files)}", None, None, None

        # 2. 聲轉聲 (RVC)
        progress(0.5, desc="正在進行 RVC 轉換...")
        logger.info(f"[{session_id}] Step 2: Starting RVC conversion...")
        
        # 加載模型
        vc.get_vc(model_name)
        
        file_index, index_note = resolve_index(model_name)
        logger.info(f"[{session_id}] {index_note}")
        
        # 執行轉換
        info, converted_vocal_tuple = vc.vc_single(
            0, vocal_path, vc_transform, None, f0_method, file_index, "", index_rate, 3, 0, 0.25, 0.33
        )
        
        if isinstance(converted_vocal_tuple, tuple):
            import scipy.io.wavfile as wavfile
            sr, data = converted_vocal_tuple
            converted_vocal_path = os.path.join(temp_dir, "converted_vocal.wav")
            wavfile.write(converted_vocal_path, sr, data)
        else:
            converted_vocal_path = converted_vocal_tuple

        if not converted_vocal_path or not os.path.exists(converted_vocal_path):
            return f"❌ 轉換失敗: {info}", vocal_path, inst_path, None

        # 3. 混音 (Remix)
        progress(0.8, desc="正在進行最後混音...")
        logger.info(f"[{session_id}] Step 3: Mixing...")
        
        clean_model_name = model_name.replace(".pth", "")
        clean_song_name = os.path.splitext(os.path.basename(input_song))[0]
        output_remix_filename = f"{clean_model_name}_{clean_song_name}_remix.{output_format}"
        output_remix_path = os.path.join(temp_dir, output_remix_filename)
        
        # 為了確保 MP3 結尾不卡頓，先混音成暫存的 WAV 再轉檔
        temp_mixed_wav = os.path.join(temp_dir, "temp_mixed.wav")
            
        mix_cmd = [
            'ffmpeg', '-y', 
            '-i', converted_vocal_path, 
            '-i', inst_path, 
            '-filter_complex', f'[0:a]volume={vocal_volume}[v];[1:a]volume={inst_volume}[i];[v][i]amix=inputs=2:duration=longest:dropout_transition=0', 
            '-c:a', 'pcm_s16le', 
            temp_mixed_wav
        ]
        
        subprocess.run(mix_cmd, check=True)

        if output_format == "mp3":
            # 將完整的 WAV 轉為 MP3，這樣索引表才會精準
            convert_cmd = [
                'ffmpeg', '-y', 
                '-i', temp_mixed_wav, 
                '-c:a', 'libmp3lame', '-q:a', '2', 
                output_remix_path
            ]
            subprocess.run(convert_cmd, check=True)
            # 刪除暫存的 WAV
            if os.path.exists(temp_mixed_wav): os.remove(temp_mixed_wav)
        else:
            # 如果本來就是要 WAV，直接更名
            os.rename(temp_mixed_wav, output_remix_path)
        
        progress(1.0, desc="完成！")
        
        if os.path.exists(output_remix_path):
            return f"✅ 一鍵製作完成！\n{index_note}", vocal_path, inst_path, output_remix_path
        else:
            return "❌ 混音失敗", vocal_path, inst_path, converted_vocal_path

    except Exception as e:
        logger.error(f"[{session_id}] Error: {str(e)}")
        return f"❌ 發生錯誤: {str(e)}", None, None, None
    # 這裡不刪除 temp_dir 方便使用者下載，但長期使用需注意磁碟空間

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RVC One-Click Infer")
    parser.add_argument("--port", type=int, help="Port to run the server on")
    parser.add_argument("--format", type=str, default="mp3", choices=["mp3", "wav"], help="Default output format (mp3/wav)")
    args = parser.parse_args()
    
    # 建立 Gradio 介面
    with gr.Blocks(title="RVC 一鍵製作") as app:
        gr.Markdown("# 🎶 RVC 一鍵歌曲轉換工具")
        gr.Markdown("這個介面將自動執行：人聲分離 ➡️ 聲轉聲 ➡️ 伴奏混音。")
        
        with gr.Row():
            with gr.Column():
                with gr.Row():
                    model_dropdown = gr.Dropdown(label="1. 選擇 RVC 聲音模型", choices=get_models())
                    refresh_button = gr.Button("🔄 刷新模型列表", variant="secondary")
                input_audio = gr.Audio(label="2. 上傳完整歌曲 (mp3/wav)", type="filepath")
                vc_transform = gr.Number(label="3. 變調 (半音, 升八度+12, 降八度-12)", value=0)
                
                with gr.Accordion("進階設定 (可跳過)", open=False):
                    uvr_models = get_uvr_models()
                    default_uvr = "HP5-主旋律人声vocals+其他instrumentals"
                    if default_uvr not in uvr_models and uvr_models:
                        default_uvr = uvr_models[0]
                    
                    uvr_dropdown = gr.Dropdown(
                        label="人聲分離模型 (UVR5)", 
                        choices=uvr_models, 
                        value=default_uvr
                    )
                    f0_method = gr.Radio(label="音高提取算法 (推薦 rmvpe)", choices=["pm", "harvest", "crepe", "rmvpe"], value="rmvpe")
                    index_rate = gr.Slider(label="檢索佔比 (Index Rate)", minimum=0, maximum=1, value=0.75)
                    vocal_vol = gr.Slider(label="成品人聲音量", minimum=0, maximum=3, step=0.1, value=1.5)
                    inst_vol = gr.Slider(label="成品伴奏音量", minimum=0, maximum=3, step=0.1, value=1.0)
                    # 使用來自命令列參數的預設值
                    output_format_component = gr.Radio(label="輸出檔案格式 (串流建議 mp3)", choices=["mp3", "wav"], value=args.format)
                
                btn = gr.Button("🚀 開始一鍵轉換", variant="primary")
                
            with gr.Column():
                status_info = gr.Textbox(label="目前狀態", interactive=False)
                with gr.Row():
                    vocal_out = gr.Audio(label="分離後的人聲 (原聲)")
                    inst_out = gr.Audio(label="分離後的伴奏")
                final_out = gr.Audio(label="✨ 最終成品 (轉換人聲 + 原伴奏)")

        btn.click(
            fn=one_click_pipeline,
            inputs=[model_dropdown, input_audio, vc_transform, uvr_dropdown, f0_method, index_rate, vocal_vol, inst_vol, output_format_component],
            outputs=[status_info, vocal_out, inst_out, final_out]
        )

        def refresh_all_models():
            return (
                gr.update(choices=get_models()),
                gr.update(choices=get_uvr_models())
            )

        refresh_button.click(
            fn=refresh_all_models,
            inputs=[],
            outputs=[model_dropdown, uvr_dropdown]
        )

    # 優先順序：命令行參數 > 環境變量 > 7867
    if args.port:
        port = args.port
    elif "GRADIO_SERVER_PORT" in os.environ:
        port = int(os.environ.get("GRADIO_SERVER_PORT"))
    else:
        port = 7867
        
    logger.info(f"Starting One-Click Infer on port {port} with default format {args.format}")
    # 啟用 queue 並限制並發數為 1 (GPU 一次處理一個任務)
    app.queue(concurrency_count=1, max_size=20).launch(
        server_name="0.0.0.0", 
        server_port=port, 
        share=False,
        show_error=True
    )
