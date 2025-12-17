# Usage: ./remix.sh <vocal.wav> <instrument.wav> <output.wav|mp3|flac>
if [ "$#" -ne 3 ]; then
  echo "Usage: $0 <vocal.wav> <instrument.wav> <output.wav|mp3|flac>"
  exit 1
fi

vocal="$1"
instrument="$2"
output="$3"

vocal_volume=1.5
instrument_volume=1.0

# 根據輸出文件擴展名決定編碼器
ext="${output##*.}"
case "$ext" in
  mp3)
    codec="-c:a libmp3lame -b:a 320k"
    ;;
  flac)
    codec="-c:a flac"
    ;;
  wav)
    codec="-c:a pcm_s16le"
    ;;
  *)
    codec="-c:a pcm_s16le"
    ;;
esac

ffmpeg -y -i "$vocal" -i "$instrument" -filter_complex "[0:a]volume=$vocal_volume[v];[1:a]volume=$instrument_volume[i];[v][i]amix=inputs=2:duration=longest:dropout_transition=0" $codec "$output"
