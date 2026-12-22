#!/bin/sh
# Makes the files in this folder and expected.txt, which has what ffprobe says about them. The tests need neither
# ffmpeg nor this script; it is here to tell how the files were made. It was run with ffmpeg 6.1.
set -e
cd "$(dirname "$0")"
F="ffmpeg -hide_banner -loglevel error -y -threads 1"
E="-fflags +bitexact -flags:v +bitexact -flags:a +bitexact -map_metadata -1"
VIDEO="-f lavfi -i testsrc2=s=96x64:r=25:d=1.6"
SOUND="-f lavfi -i sine=440:d=1.6:r=44100"
SOUND48="-f lavfi -i sine=440:d=1.6:r=48000"
H264="-c:v libx264 -preset veryfast -crf 34 -g 12 -bf 3 -pix_fmt yuv420p"
VP9="-c:v libvpx-vp9 -deadline realtime -cpu-used 8 -g 12 -crf 45 -b:v 0"

$F $VIDEO $SOUND $H264 -c:a aac -b:a 24k $E plain.mp4
C="-c copy $E"
$F -i plain.mp4 $C -movflags +faststart+negative_cts_offsets faststart.mp4
$F -i plain.mp4 $C -movflags frag_keyframe+empty_moov+default_base_moof fragments.mp4
$F -i plain.mp4 $C -movflags frag_keyframe+delay_moov+separate_moof separate.mp4
$F -i plain.mp4 $C -movflags +dash+global_sidx+delay_moov -frag_duration 500000 sidx.mp4
$F -i plain.mp4 -map 0:a $C -movflags frag_keyframe -frag_duration 500000 hybrid.m4a
$F -i plain.mp4 $C h264.mkv
$F $VIDEO $VP9 -an $E vp9.mp4
$F $VIDEO -c:v libsvtav1 -preset 12 -crf 50 -g 12 $E av1.mp4 2>/dev/null
$F $SOUND48 -c:a libopus -b:a 12k $E opus.mp4
$F $SOUND -t 0.5 -ar 16000 -c:a flac $E flac.mp4
$F $SOUND -c:a libmp3lame -b:a 32k $E mp3.mov
$F $SOUND -t 0.08 -ac 2 -c:a pcm_s16be $E pcm.mov
$F $VIDEO $SOUND48 $VP9 -c:a libopus -b:a 12k $E vp9.webm
$F -i vp9.webm $C -live 1 live.webm
$F -i vp9.webm $C -cues_to_front 1 cues.webm
$F $VIDEO $SOUND -c:v libvpx -deadline realtime -cpu-used 8 -g 12 -b:v 40k -c:a libvorbis -q:a -1 $E vp8.webm
$F $SOUND -c:a libmp3lame -b:a 32k $E cbr.mp3
$F $SOUND -c:a libmp3lame -q:a 9 -write_xing 0 -id3v2_version 0 $E plain.mp3
$F $SOUND -c:a aac -b:a 24k $E adts.aac
$F $SOUND -t 0.8 -ar 8000 -c:a flac $E sound.flac
$F $SOUND -t 0.1 -c:a pcm_s16le $E sound.wav
$F $SOUND -c:a libvorbis -q:a -1 $E vorbis.ogg
$F $SOUND48 -c:a libopus -b:a 12k $E sound.opus
$F $SOUND -t 0.8 -ar 8000 -c:a flac $E flac.ogg

# For each packet: the index of the stream, pts, dts and duration in microseconds, whether it is a keyframe, and the
# CRC-32 of its data.
for file in *.mp4 *.m4a *.mov *.webm *.mkv *.mp3 *.aac *.flac *.wav *.ogg *.opus; do
    echo "# $file"
    ffprobe -v error -show_packets -show_data_hash CRC32 -of compact=p=0 \
        -show_entries packet=stream_index,pts_time,dts_time,duration_time,flags,data_hash "$file" |
        awk -F'|' '{
            for (i = 1; i <= NF; i++) { split($i, pair, "="); value[pair[1]] = pair[2] }
            sub("CRC32:", "", value["data_hash"])
            for (name in value) if (name ~ /_time/) value[name] = value[name] == "N/A" ? "-" : sprintf("%.0f", value[name] * 1e6)
            print value["stream_index"], value["pts_time"], value["dts_time"], value["duration_time"], (value["flags"] ~ /K/), value["data_hash"]
        }'
done >expected.txt
