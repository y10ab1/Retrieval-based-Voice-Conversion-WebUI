import os
import sys
from dotenv import load_dotenv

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

def get_uvr_models():
    if not os.path.exists(weight_uvr5_root):
        return []
    models = [f.replace(".pth", "") for f in os.listdir(weight_uvr5_root) if f.endswith(".pth") or "onnx" in f]
    return sorted(models)

# 核心一鍵轉換邏輯
def one_click_pipeline(
    model_name, 
    input_song, 
    vc_transform, 
    uvr_model, 
    f0_method, 
    index_rate, 
    vocal_volume, 
    inst_volume
):
    try:
        if not model_name:
            yield "請選擇 RVC 聲音模型", None, None, None
            return
        if not input_song:
            yield "請上傳歌曲", None, None, None
            return

        temp_dir = os.path.join(now_dir, "TEMP_ONECILCK")
        # 清理舊的暫存檔案，確保每次都是乾淨的
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)
        os.makedirs(temp_dir, exist_ok=True)
        
        # 1. 人聲分離 (UVR5)
        yield "正在進行人聲分離 (UVR5)...", None, None, None
        
        # 建立一個相容的物件來傳遞路徑給 uvr 函式，因為 uvr 預期 paths 是 gr.File 物件列表
        class FileObj:
            def __init__(self, path):
                self.name = path
        
        # uvr(model_choose, dir_wav_input, opt_vocal_root, wav_inputs, opt_ins_root, agg, format0)
        uvr_res_generator = uvr(uvr_model, "", temp_dir, [FileObj(input_song)], temp_dir, 10, "wav")
        for res in uvr_res_generator:
            logger.info(f"UVR progress: {res}")
        
        # 尋找分離後的檔案
        vocal_path = ""
        inst_path = ""
        # UVR5 輸出的檔名通常包含模型名稱和原始檔名，我們找最新產生的
        files = sorted([os.path.join(temp_dir, f) for f in os.listdir(temp_dir)], key=os.path.getmtime, reverse=True)
        
        for f in files:
            if "vocal" in f.lower() and not vocal_path: vocal_path = f
            if "instrument" in f.lower() and not inst_path: inst_path = f
            if vocal_path and inst_path: break
            
        if not vocal_path or not inst_path:
            yield "人聲分離失敗，找不到輸出的人聲或伴奏檔案", None, None, None
            return

        # 2. 聲轉聲 (RVC)
        yield "人聲分離完成，正在進行 RVC 轉換...", vocal_path, inst_path, None
        
        # 加載模型
        vc.get_vc(model_name)
        
        # 執行轉換
        # vc_single(sid, input_audio, f0_up_key, f0_file, f0_method, file_index, file_index2, index_rate, filter_radius, resample_sr, rms_mix_rate, protect)
        # 注意：sid 在單人模型通常是 0
        info, converted_vocal_tuple = vc.vc_single(
            0, vocal_path, vc_transform, None, f0_method, "", "", index_rate, 3, 0, 0.25, 0.33
        )
        
        # vc_single 返回的是 (info, (sampling_rate, audio_data)) 或者 (info, path)
        # 在 WebUI 中通常返回 (info, (sr, data))，我們需要將其儲存為檔案
        if isinstance(converted_vocal_tuple, tuple):
            import scipy.io.wavfile as wavfile
            sr, data = converted_vocal_tuple
            converted_vocal_path = os.path.join(temp_dir, "converted_vocal.wav")
            wavfile.write(converted_vocal_path, sr, data)
        else:
            converted_vocal_path = converted_vocal_tuple

        if not converted_vocal_path or not os.path.exists(converted_vocal_path):
            yield f"轉換失敗: {info}", vocal_path, inst_path, None
            return

        # 3. 混音 (Remix)
        yield "轉換完成，正在進行最後混音...", vocal_path, inst_path, converted_vocal_path
        
        output_remix_path = os.path.join(temp_dir, f"final_remix_{os.path.basename(input_song)}")
        if not output_remix_path.endswith(".wav"):
            output_remix_path += ".wav"
            
        # 使用 subprocess 執行 ffmpeg 混音，這比 os.system 更容易被中斷
        import subprocess
        cmd = [
            'ffmpeg', '-y', 
            '-i', converted_vocal_path, 
            '-i', inst_path, 
            '-filter_complex', f'[0:a]volume={vocal_volume}[v];[1:a]volume={inst_volume}[i];[v][i]amix=inputs=2:duration=longest:dropout_transition=0', 
            '-c:a', 'pcm_s16le', 
            output_remix_path
        ]
        
        logger.info(f"Executing remix: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        
        if os.path.exists(output_remix_path):
            yield "一鍵製作完成！", vocal_path, inst_path, output_remix_path
        else:
            yield "混音失敗，請確認是否安裝 ffmpeg", vocal_path, inst_path, converted_vocal_path

    except Exception as e:
        import traceback
        err = traceback.format_exc()
        logger.error(err)
        yield f"發生錯誤: {str(e)}", None, None, None

# Gradio 介面
with gr.Blocks(title="RVC 一鍵製作") as app:
    gr.Markdown("# 🎶 RVC 一鍵歌曲轉換工具")
    gr.Markdown("這個介面將自動執行：人聲分離 ➡️ 聲轉聲 ➡️ 伴奏混音。")
    
    with gr.Row():
        with gr.Column():
            model_dropdown = gr.Dropdown(label="1. 選擇 RVC 聲音模型", choices=get_models())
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
            
            btn = gr.Button("🚀 開始一鍵轉換", variant="primary")
            
        with gr.Column():
            status_info = gr.Textbox(label="目前狀態", interactive=False)
            with gr.Row():
                vocal_out = gr.Audio(label="分離後的人聲 (原聲)")
                inst_out = gr.Audio(label="分離後的伴奏")
            final_out = gr.Audio(label="✨ 最終成品 (轉換人聲 + 原伴奏)")

    btn.click(
        fn=one_click_pipeline,
        inputs=[model_dropdown, input_audio, vc_transform, uvr_dropdown, f0_method, index_rate, vocal_vol, inst_vol],
        outputs=[status_info, vocal_out, inst_out, final_out]
    )

if __name__ == "__main__":
    # 根據 config 自動設定端口
    port = config.listen_port + 1 if hasattr(config, 'listen_port') else 7866
    logger.info(f"Starting One-Click Infer on port {port}")
    # 必須啟用隊列才能使用 generator (yield)
    # 降低 concurrency_count 以利系統資源回收
    app.queue(concurrency_count=10, max_size=20).launch(
        server_name="0.0.0.0", 
        server_port=port, 
        share=False,
        show_error=True
    )

