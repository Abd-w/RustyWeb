#!/usr/bin/env python3
"""Makes the video-* files in this folder, which tests/video.rs reads.

This needs ffmpeg with libx264, libvpx, libaom and SVT-AV1. New versions of these make other files, so the .crc files always
have to be made anew with them. Each line of a .crc file has the time of a picture in microseconds and the CRC-32 of
its planes, as ffmpeg decodes them. Samples with more than 8 bits are rounded to 8.

video-vp9-resize.ivf is not made here, only its .crc file. No option of ffmpeg changes the size of the video without a
keyframe. It was made with libvpx itself, by calling vpx_codec_enc_config_set() with another g_w and g_h.
"""

import array
import json
import os
import subprocess
import zlib

X264 = ["-c:v", "libx264", "-preset", "slow", "-crf", "33"]
SVT = ["-c:v", "libsvtav1", "-preset", "6", "-crf", "45"]
NOISE = "noise=alls=4:allf=t"
FILES = {
    # Pictures out of order, references across keyframes, weighted prediction and several slices.
    "video-h264.mp4": (
        ["testsrc2=s=320x180:r=30:d=1.2,fade=out:20:16", "yuv420p"]
        + X264
        + ["-bf", "3", "-slices", "2", "-x264-params"]
        + ["open-gop=1:keyint=12:min-keyint=12:scenecut=0:b-pyramid=normal:weightp=2"]
    ),
    "video-h264-interlaced.mp4": (
        [f"testsrc2=s=176x144:r=50:d=0.8,{NOISE},interlace", "yuv420p"]
        + X264
        + ["-bf", "2", "-flags:v", "+ildct+ilme+bitexact"]
    ),
    "video-h264-10bit.mp4": ["testsrc2=s=176x144:r=30:d=0.5", "yuv420p10le"] + X264 + ["-bf", "2"],
    "video-vp8.ivf": (
        ["testsrc2=s=350x286:r=30:d=0.7,scale=175:143", "yuv420p"]
        + ["-c:v", "libvpx", "-b:v", "150k"]
    ),
    "video-vp9-10bit.ivf": (
        ["testsrc2=s=176x144:r=30:d=0.5", "yuv420p10le"]
        + ["-c:v", "libvpx-vp9", "-crf", "45", "-b:v", "0"]
    ),
    "video-av1.ivf": (
        [f"testsrc2=s=426x242:r=30:d=0.7,scale=213:121,{NOISE}", "yuv420p"]
        + ["-c:v", "libaom-av1", "-cpu-used", "6", "-crf", "45", "-aom-params", "film-grain-test=1"]
    ),
    "video-av1-10bit.ivf": ["testsrc2=s=176x144:r=30:d=0.5", "yuv420p10le"] + SVT,
    "video-vp9-resize.ivf": None,
}


def make(name, options):
    source, pixels, *encoder = options
    command = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", source, "-pix_fmt", pixels]
    command += ["-fflags", "+bitexact", "-flags:v", "+bitexact"]
    subprocess.check_call(command + encoder + [name])


def pictures(name):
    """Gives the time, width, height and depth of each picture."""
    command = ["ffprobe", "-v", "error", "-show_streams", "-of", "json", "-show_entries"]
    command += ["frame=pts,width,height,pix_fmt", name]
    found = json.loads(subprocess.check_output(command))
    over, under = map(int, found["streams"][0]["time_base"].split("/"))
    for frame in found["frames"]:
        time = frame["pts"] * 1_000_000 * over // under
        depth = {"yuv420p": 8, "yuv420p10le": 10}[frame["pix_fmt"]]
        yield time, frame["width"], frame["height"], depth


def write_hashes(name):
    command = ["ffmpeg", "-v", "error", "-i", name, "-fps_mode", "passthrough", "-autoscale", "0"]
    planes = subprocess.check_output(command + ["-f", "rawvideo", "-"])
    at = 0
    with open(os.path.splitext(name)[0] + ".crc", "w") as output:
        for time, width, height, depth in pictures(name):
            samples = width * height + 2 * ((width + 1) // 2) * ((height + 1) // 2)
            size = samples if depth == 8 else samples * 2
            picture = planes[at : at + size]
            at += size
            if depth > 8:
                half = 1 << (depth - 9)
                rounded = (sample + half >> depth - 8 for sample in array.array("H", picture))
                picture = bytes(min(sample, 255) for sample in rounded)
            output.write(f"{time} {zlib.crc32(picture):08x}\n")
    assert at == len(planes)


os.chdir(os.path.dirname(os.path.abspath(__file__)))
for name, options in FILES.items():
    if options:
        make(name, options)
    write_hashes(name)
