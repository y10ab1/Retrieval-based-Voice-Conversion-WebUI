import os
import sys
import argparse
import subprocess
import gc
from multiprocessing import Process, Queue
from dotenv import load_dotenv

# 將當前目錄加入 sys.path 以便導入 RVC 模組
now_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(now_dir)

# 載入環境變數
load_dotenv()

# 設定環境變數
tmp = os.path.join(now_dir, "TEMP")
os.makedirs(tmp, exist_ok=True)
os.environ["TEMP"] = tmp

if not os.getenv("weight_uvr5_root"):
    os.environ["weight_uvr5_root"] = os.path.join(now_dir, "assets", "uvr5_weights")

def download_channel_audio(channel_url, output_dir, browser="chrome"):
    """使用 yt-dlp 下載音檔"""
    print(f"正在下載音檔: {channel_url} (Cookies: {browser})")
    os.makedirs(output_dir, exist_ok=True)
    
    cmd = [
        "yt-dlp",
        "--cookies-from-browser", browser,
        "-x",
        "--audio-format", "wav",
        "--audio-quality", "0",
        "-o", os.path.join(output_dir, "%(title)s.%(ext)s"),
        channel_url
    ]
    
    try:
        subprocess.run(cmd, check=True)
        print(f"下載完成。")
    except subprocess.CalledProcessError as e:
        print(f"下載錯誤: {e}")
        sys.exit(1)

def process_single_file_task(file_name, input_dir, vocal_dir, instrumental_dir, model_name, result_queue):
    """
    極簡化的子進程任務：精確處理單一檔案，不掃描目錄。
    """
    try:
        import torch
        # 重置參數以防干擾
        sys.argv = [sys.argv[0]]
        
        # 這裡才載入 RVC 核心模組，確保子進程記憶體乾淨
        from infer.modules.uvr5.modules import uvr
        
        # 重要：將 inp_root 設為空字串，強制 uvr 使用我們提供的單一 path
        # 並且建立一個帶有 .name 屬性的偽裝物件，符合 RVC 內部對 paths 的預期
        class FilePath:
            def __init__(self, name):
                self.name = name
        
        inp_path = os.path.join(input_dir, file_name)
        file_obj = FilePath(inp_path)
        
        # 調用 uvr，參數解釋：
        # model_name: 模型名
        # "": 不使用目錄掃描 (避免 RAM 爆炸)
        # vocal_dir: 人聲輸出
        # [file_obj]: 只處理這一個檔案
        # instrumental_dir: 伴奏輸出
        # 10: 分離強度
        # "wav": 格式
        for _ in uvr(model_name, "", vocal_dir, [file_obj], instrumental_dir, 10, "wav"):
            pass
            
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        result_queue.put((True, file_name))
    except Exception as e:
        import traceback
        result_queue.put((False, f"{file_name} 出錯: {traceback.format_exc()}"))

def process_uvr5_batch(input_dir, vocal_dir, instrumental_dir, model_name):
    """
    批次處理音檔，嚴格限制每個進程只處理一個檔案。
    """
    print(f"正在啟動人聲分離 (模型: {model_name})")
    
    # 獲取所有支援的音檔
    extensions = ('.wav', '.mp3', '.flac', '.m4a')
    all_files = sorted([f for f in os.listdir(input_dir) if f.lower().endswith(extensions)])
    total = len(all_files)
    
    if total == 0:
        print(f"錯誤：在 {input_dir} 中找不到檔案。")
        return

    print(f"共找到 {total} 個檔案。採用「單檔案進程隔離」模式處理...")

    for i, file_name in enumerate(all_files, 1):
        print(f"[{i}/{total}] 正在處理: {file_name}")
        
        result_queue = Queue()
        # 啟動子進程
        p = Process(target=process_single_file_task, 
                    args=(file_name, input_dir, vocal_dir, instrumental_dir, model_name, result_queue))
        p.start()
        p.join() # 等待進程結束（結束後系統會強制回收 RAM）
        
        if not result_queue.empty():
            success, msg = result_queue.get()
            if success:
                print(f"  ✓ 處理完成，RAM 已強制釋放")
            else:
                print(f"  ✗ {msg}")
        
        # 主進程清理
        gc.collect()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="記憶體優化版人聲分離腳本")
    parser.add_argument("channel_url", nargs='?', help="YouTube URL")
    parser.add_argument("--model", default="HP5-主旋律人声vocals+其他instrumentals", help="UVR5 模型")
    parser.add_argument("--output_name", default="youtube_vocal_extraction", help="輸出資料夾")
    parser.add_argument("--browser", default="chrome", help="Cookies 瀏覽器")
    parser.add_argument("--skip_download", action="store_true", help="跳過下載")
    
    args, unknown = parser.parse_known_args()
    
    # 確保路徑
    base_output = os.path.abspath(os.path.join(now_dir, args.output_name))
    raw_audio_dir = os.path.join(base_output, "raw_audio")
    vocal_output_dir = os.path.join(base_output, "vocals")
    instrumental_output_dir = os.path.join(base_output, "instrumentals")
    
    if not args.skip_download:
        if not args.channel_url:
            print("錯誤：未提供網址。")
            sys.exit(1)
        download_channel_audio(args.channel_url, raw_audio_dir, args.browser)
    
    if os.path.exists(raw_audio_dir):
        process_uvr5_batch(raw_audio_dir, vocal_output_dir, instrumental_output_dir, args.model)
    
    print(f"\n全部任務完成！結果於: {base_output}")
