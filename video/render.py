"""Render the project video from slides.html.

    python3 render.py                          # silent video with default timing -> video_silent.mp4
    python3 render.py --audio-dir recordings   # one clip per slide (slide01.*, ..., slide10.*) -> video_final.mp4
                                               # (denoised, trimmed and levelled copies go to recordings/cleaned/)
    python3 render.py --voice voice.m4a        # one continuous voice-over recorded against video_silent.mp4
    python3 render.py --stills preview         # one PNG per slide (final state) for checking

With --audio-dir every slide lasts exactly as long as its recording (plus a
short pause), so the animation follows your speaking pace. The script refuses
to write a video longer than the course limit of 3:00 unless --force is given.

Needs: playwright (with its Chromium) and imageio-ffmpeg (pip install imageio-ffmpeg).
"""

import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import imageio_ffmpeg
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
LIMIT = 180.0          # course rule: at most 3 minutes
SAFETY = 178.0         # keep a little margin
AUDIO_EXT = (".wav", ".m4a", ".mp3", ".webm", ".ogg", ".opus", ".flac", ".aac", ".mp4", ".mov")


def prepare_browser_env():
    """Make Playwright's Chromium start on this WSL machine without root access.

    The bundled Node driver needs libatomic (shipped with conda in sys.prefix/lib) and Chromium needs
    nss/nspr/alsa, which live in the small conda env ~/miniforge3/envs/cs289video
    (conda create -p ~/miniforge3/envs/cs289video -c conda-forge nss nspr alsa-lib).
    Returns (executable_path or None, env for the browser)."""
    import os
    extra = [str(Path(sys.prefix) / "lib")]
    for env_dir in (Path(sys.prefix) / "envs" / "cs289video", Path.home() / "miniforge3" / "envs" / "cs289video"):
        if (env_dir / "lib" / "libnss3.so").exists():
            extra.insert(0, str(env_dir / "lib"))
            break
    if (Path(sys.prefix) / "lib" / "libatomic.so.1").exists():
        os.environ["LD_LIBRARY_PATH"] = ":".join([str(Path(sys.prefix) / "lib"), os.environ.get("LD_LIBRARY_PATH", "")]).rstrip(":")
    browser_env = dict(os.environ, LD_LIBRARY_PATH=":".join(extra + [os.environ.get("LD_LIBRARY_PATH", "")]).rstrip(":"))
    cache = Path.home() / ".cache" / "ms-playwright"
    candidates = sorted(cache.glob("chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell")) \
        + sorted(cache.glob("chromium-*/chrome-linux64/chrome"))
    return (str(candidates[0]) if candidates else None), browser_env


def narration():
    text = (HERE / "content.js").read_text(encoding="utf-8")
    return json.loads(text[text.index("["): text.rindex("]") + 1])


def media_duration(path):
    """Decode the file once and read the last timestamp (works for webm without a duration header)."""
    out = subprocess.run([FFMPEG, "-hide_banner", "-nostats", "-i", str(path), "-vn", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    times = re.findall(r"time=(\d+):(\d+):(\d+(?:\.\d+)?)", out)
    if not times:
        m = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", out)
        if not m:
            sys.exit(f"Could not read the length of {path}:\n{out[-800:]}")
        times = [m.groups()]
    h, m, s = times[-1]
    return int(h) * 3600 + int(m) * 60 + float(s)


def find_clips(folder, count):
    folder = Path(folder)
    clips = []
    for i in range(1, count + 1):
        found = sorted(p for p in folder.iterdir()
                       if p.suffix.lower() in AUDIO_EXT and re.fullmatch(rf"slide0?{i}([ _\-.(].*)?", p.stem, re.I))
        if not found:
            sys.exit(f"Missing recording for slide {i}: expected a file like {folder / f'slide{i:02d}.m4a'}")
        if len(found) > 1:
            found.sort(key=lambda p: p.stat().st_mtime)
            print(f"  slide {i}: several files, using the newest: {found[-1].name}")
        clips.append(found[-1])
    return clips


def fmt(seconds):
    return f"{int(seconds // 60)}:{seconds % 60:05.2f}"


def srt_time(seconds):
    ms = int(round(seconds * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def chunks(text, limit=84):
    """Split narration into caption-sized pieces."""
    parts = []
    for sentence in re.split(r"(?<=[.!?:;])\s+", text.strip()):
        while len(sentence) > limit:
            cut = sentence.rfind(", ", 0, limit)
            cut = cut + 1 if cut > 20 else (sentence.rfind(" ", 0, limit) or limit)
            parts.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if sentence:
            parts.append(sentence)
    return parts


def write_srt(path, timeline, slides):
    lines, k = [], 1
    for item, slide in zip(timeline["slides"], slides):
        pieces = chunks(slide["text"])
        total = sum(len(p) for p in pieces)
        t = item["start"] + timeline["lead"]
        for piece in pieces:
            d = item["speech"] * len(piece) / total
            lines += [str(k), f"{srt_time(t)} --> {srt_time(t + d)}", piece, ""]
            t += d
            k += 1
    Path(path).write_text("\n".join(lines), encoding="utf-8")


DEFAULT_MODEL = HERE / "models" / "sh.rnnn"   # RNNoise model (GregorR/rnnoise-models, "somnolent-hogwash")


def ff(args, **kw):
    return subprocess.run([FFMPEG, "-hide_banner", "-nostats", "-y"] + args, check=True, capture_output=True, text=True, **kw)


def process_clip(src, dst, trim=True, model=None, normalize=True):
    """Clean one recording and write it as 48 kHz mono 16-bit WAV.

    1. high-pass at 80 Hz (fan / desk rumble), 2. RNNoise speech denoiser + gentle gate on pauses
       (if a model is given),
    3. cut silence at both ends (button-press gaps), keeping 0.12 s,
    4. two-pass EBU R128 normalisation to -16 LUFS (linear gain, true peak <= -1.5 dBTP),
       so every clip, and every speaker, sounds equally loud.
    """
    chain = "aresample=48000,aformat=sample_fmts=flt:channel_layouts=mono,highpass=f=80"
    if model:
        chain += f",arnndn=m='{Path(model).as_posix()}'"
        # gentle gate: at most -10 dB, only below -48 dBFS (pauses); speech is not touched
        chain += ",agate=threshold=0.004:ratio=2:range=0.3:attack=10:release=200"
    if trim:
        cut = "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.12:detection=rms"
        chain += f",{cut},areverse,{cut},areverse"
    mid = Path(dst).with_suffix(".tmp.wav")
    ff(["-i", str(src), "-vn", "-af", chain, "-c:a", "pcm_f32le", str(mid)])
    if normalize:
        target = "I=-16:TP=-1.5:LRA=11"
        out = ff(["-i", str(mid), "-af", f"loudnorm={target}:print_format=json", "-f", "null", "-"]).stderr
        m = json.loads(out[out.rindex("{"): out.rindex("}") + 1])
        measured = (f"measured_I={m['input_i']}:measured_TP={m['input_tp']}:measured_LRA={m['input_lra']}:"
                    f"measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true")
        ff(["-i", str(mid), "-af", f"loudnorm={target}:{measured},aresample=48000", "-c:a", "pcm_s16le", str(dst)])
    else:
        ff(["-i", str(mid), "-c:a", "pcm_s16le", str(dst)])
    mid.unlink()
    return Path(dst)


def build_audio(clips, timeline, out_wav):
    args = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y"]
    for clip in clips:
        args += ["-i", str(clip)]
    graph = []
    for k, item in enumerate(timeline["slides"]):
        lead_ms = int(round(timeline["lead"] * 1000))
        graph.append(f"[{k}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=mono,"
                     f"adelay={lead_ms}:all=1,apad,atrim=0:{item['dur']:.4f},asetpts=N/SR/TB[a{k}]")
    graph.append("".join(f"[a{k}]" for k in range(len(clips))) + f"concat=n={len(clips)}:v=0:a=1"
                 + "[out]")
    args += ["-filter_complex", ";".join(graph), "-map", "[out]", "-ar", "48000", str(out_wav)]
    subprocess.run(args, check=True)


def render(page, timeline, out_path, fps):
    total = timeline["total"]
    frames = math.ceil(total * fps)
    enc = subprocess.Popen([FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
                            "-f", "image2pipe", "-c:v", "png", "-framerate", str(fps), "-i", "-",
                            "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", str(out_path)], stdin=subprocess.PIPE)
    last, prev_slide, prev_anim, shots = None, None, True, 0
    started = time.time()
    for k in range(frames):
        state = page.evaluate("t => setTime(t)", k / fps)
        if last is None or state["anim"] or prev_anim or state["i"] != prev_slide:
            last = page.screenshot(type="png", clip={"x": 0, "y": 0, "width": 1920, "height": 1080})
            shots += 1
        enc.stdin.write(last)
        prev_slide, prev_anim = state["i"], state["anim"]
        if k % (fps * 10) == 0:
            print(f"  {fmt(k / fps)} / {fmt(total)}  ({time.time() - started:.0f}s)", flush=True)
    enc.stdin.close()
    if enc.wait():
        sys.exit("ffmpeg failed while encoding the video")
    print(f"  {frames} frames, {shots} rendered, {time.time() - started:.0f}s")


def mux(video, audio, out_path):
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-i", str(video), "-i", str(audio),
                    "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                    "-shortest", "-movflags", "+faststart", str(out_path)], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio-dir", help="folder with slide01.* ... slide10.* recordings")
    ap.add_argument("--voice", help="one continuous voice-over recorded against video_silent.mp4")
    ap.add_argument("--out", help="output file (default: video_final.mp4 with audio, video_silent.mp4 without)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--stills", help="write one PNG per slide into this folder and stop")
    ap.add_argument("--no-normalize", action="store_true", help="do not level the loudness of the recordings")
    ap.add_argument("--no-trim", action="store_true", help="keep the silence at the start and end of each clip")
    ap.add_argument("--no-denoise", action="store_true", help="skip the high-pass + RNNoise denoiser")
    ap.add_argument("--model", default=str(DEFAULT_MODEL), help="RNNoise model file (.rnnn)")
    ap.add_argument("--force", action="store_true", help="write the video even if it is longer than 2:58")
    args = ap.parse_args()

    slides = narration()
    cfg, clips = {}, None
    work = tempfile.TemporaryDirectory()
    if args.audio_dir:
        found = find_clips(args.audio_dir, len(slides))
        model = None if args.no_denoise else args.model
        if model and not Path(model).exists():
            sys.exit(f"Denoiser model not found: {model} (or pass --no-denoise)")
        cleaned = Path(args.audio_dir) / "cleaned"
        cleaned.mkdir(exist_ok=True)
        print("Cleaning recordings" + (" (high-pass + RNNoise denoise, trim, loudness)" if model else " (trim, loudness)") + " ...")
        clips = [process_clip(c, cleaned / f"slide{i:02d}.wav", not args.no_trim, model, not args.no_normalize)
                 for i, c in enumerate(found, 1)]
        cfg["speech"] = [media_duration(c) for c in clips]
        for i, (c, d) in enumerate(zip(found, cfg["speech"]), 1):
            print(f"  slide {i:2d}: {d:5.1f}s  {c.name}")

    executable, browser_env = prepare_browser_env()
    with sync_playwright() as pw:
        try:
            browser = pw.chromium.launch(env=browser_env)
        except Exception:
            if not executable:
                raise
            browser = pw.chromium.launch(executable_path=executable, env=browser_env)
        page = browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto((HERE / "slides.html").as_uri() + "?render=1")
        page.evaluate("fontsReady()")
        timeline = page.evaluate("cfg => init(cfg)", cfg)
        if errors:
            sys.exit("slides.html raised an error:\n" + "\n".join(errors))
        total = timeline["total"]
        print(f"Video length: {fmt(total)}")
        for i, item in enumerate(timeline["slides"], 1):
            print(f"  {i:2d} {item['id']:<12} starts {fmt(item['start'])}  lasts {item['dur']:5.1f}s")

        if args.stills:
            folder = Path(args.stills)
            folder.mkdir(exist_ok=True)
            for i, item in enumerate(timeline["slides"], 1):
                page.evaluate("t => setTime(t)", item["start"] + item["dur"] - 0.01)
                page.screenshot(path=str(folder / f"slide{i:02d}.png"), clip={"x": 0, "y": 0, "width": 1920, "height": 1080})
            print(f"Wrote {len(timeline['slides'])} stills to {folder}")
            return

        if total > SAFETY and not args.force:
            sys.exit(f"\nToo long: {fmt(total)}. The course limit is 3:00 (strict). Re-record faster, trim the "
                     f"script in content.js, or pass --force if you are sure.")
        if total < 120:
            print("Note: the video is shorter than 2:00 (the course asks for 2-3 minutes).")

        audio = clips or args.voice
        out = Path(args.out) if args.out else HERE / ("video_final.mp4" if audio else "video_silent.mp4")
        with tempfile.TemporaryDirectory() as tmp:
            silent = Path(tmp) / "silent.mp4" if audio else out
            print("Rendering frames ...")
            render(page, timeline, silent, args.fps)
            browser.close()
            if audio:
                wav = Path(tmp) / "voice.wav"
                if clips:
                    build_audio(clips, timeline, wav)
                else:
                    length = media_duration(args.voice)
                    if abs(length - total) > 2:
                        print(f"Warning: the voice-over lasts {fmt(length)} but the video {fmt(total)}.")
                    wav = Path(args.voice)
                mux(silent, wav, out)
        write_srt(out.with_suffix(".srt"), timeline, slides)
        final = media_duration(out)
        print(f"\nWrote {out}  ({fmt(final)})  and captions {out.with_suffix('.srt').name}")
        if final > LIMIT:
            print("WARNING: longer than 3:00. The course will not grade it.")


if __name__ == "__main__":
    main()
