"""
Video Watch - Remote MCP Server on Modal
Fully cloud-hosted MCP server that lets Claude "watch" videos.

Three tools:
- video_listen: Transcript only (lightweight)
- video_see: Frames only (visual content)
- watch_video: Both (full experience)
"""

import modal
import base64
import json
import subprocess
import tempfile
from pathlib import Path

# Image with all dependencies
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "curl")
    .pip_install(
        # Pinned so Modal rebuilds the image when it changes (unpinned, it stayed on 2026.02.21
        # for nine months). Bump this line to update. The curl-cffi extra brings a curl_cffi
        # version yt-dlp supports, for browser impersonation (TikTok, Instagram, etc.).
        "yt-dlp[default,curl-cffi]==2026.10.26",
        "brotli",     # For compression support
        "openai-whisper",
        "torch",
        "mcp[cli]",
        "starlette",
        "sse-starlette",
        "uvicorn",
    )
)

app = modal.App("video-watch-mcp", image=image)


def download_video(url: str, video_path: str) -> dict:
    """Download video, return success/error."""
    result = subprocess.run([
        "yt-dlp",
        "-f", "best[height<=720]/best",
        "-o", video_path,
        "--no-playlist",
        "--impersonate", "chrome",
        url
    ], capture_output=True, text=True)

    if result.returncode != 0:
        return {"success": False, "error": result.stderr}
    return {"success": True}


def get_duration(video_path: str) -> float:
    """Get video duration in seconds."""
    try:
        probe = subprocess.run([
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "json", video_path
        ], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=30)
        return float(json.loads(probe.stdout)["format"]["duration"])
    except Exception:
        return 0


# The contact sheet (Belle, Dec 27 2026: "15-30"). One picture of the whole video: N frames at even
# times, each stamped with its time, tiled 6 across. Cheaper to read than separate frames and it
# shows the whole video at once. The idea comes from Audio Braille's video.py, which took it from
# SweetSunnyBunny's audio-visualizer (the idea only, not the code).
MIN_FRAMES, MAX_FRAMES, DEFAULT_FRAMES = 15, 30, 30
TILE_W, COLUMNS = 320, 6


def _font() -> str:
    """drawtext needs a font file where fontconfig is missing (Windows ffmpeg); Linux finds its own."""
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf"):
        if Path(f).exists():
            return "fontfile='" + f.replace(":", "\\:") + "':"
    return ""


def clamp_frames(requested) -> int:
    """15-30 frames; anything missing or unreadable gives the default."""
    try:
        n = int(requested)
    except (TypeError, ValueError):
        return DEFAULT_FRAMES
    return max(MIN_FRAMES, min(MAX_FRAMES, n))


def sample_times(dur: float, frames: int) -> list[float]:
    """Even times over the part that can be seeked (the last 0.15 s often has no decodable frame)."""
    usable = max(dur - 0.15, dur * 0.9)
    return [usable * (i + 0.5) / frames for i in range(frames)]


def contact_sheet(video_path: str, output_dir: str, frames: int = DEFAULT_FRAMES) -> tuple[str, int]:
    """(base64 JPEG of the sheet, frames in it). Pure ffmpeg: one grab per time, then tile."""
    frames = clamp_frames(frames)
    dur = get_duration(video_path)
    if dur <= 0:
        raise RuntimeError("could not read the video's length, so no frames were taken")
    times = sample_times(dur, frames)
    out = Path(output_dir)
    grabbed = 0
    font = _font()
    import time
    deadline = time.monotonic() + 100      # frames never eat Modal's 300 s; transcription needs the rest
    for t in times:
        if time.monotonic() > deadline:
            break
        label = f"{int(t // 60)}\\:{t % 60:04.1f}"
        tile = out / f"tile_{grabbed:03d}.jpg"
        try:
            subprocess.run([
                "ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", video_path, "-frames:v", "1",
                "-vf", f"scale={TILE_W}:-2,drawtext={font}text='{label}':x=6:y=h-28:fontsize=18:fontcolor=white:box=1:boxcolor=black@0.6",
                "-q:v", "5", "-y", str(tile)
            ], capture_output=True, stdin=subprocess.DEVNULL, timeout=20)
        except subprocess.TimeoutExpired:
            continue                      # one slow frame is skipped; frame_count says how many made it
        if tile.exists():
            grabbed += 1
    if not grabbed:
        raise RuntimeError("no frames could be read from the video")
    rows = (grabbed + COLUMNS - 1) // COLUMNS
    sheet = out / "sheet.jpg"
    subprocess.run([
        "ffmpeg", "-v", "error", "-framerate", "1", "-i", str(out / "tile_%03d.jpg"),
        "-vf", f"tile={COLUMNS}x{rows}:color=0x0b090a", "-frames:v", "1", "-q:v", "4", "-y", str(sheet)
    ], capture_output=True, check=True, stdin=subprocess.DEVNULL, timeout=30)
    return base64.b64encode(sheet.read_bytes()).decode("utf-8"), grabbed


def transcribe_audio(video_path: str, audio_path: str) -> str:
    """Extract and transcribe audio."""
    import whisper

    # Extract audio
    subprocess.run([
        "ffmpeg", "-i", video_path,
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        audio_path
    ], capture_output=True, check=True)

    # Transcribe
    model = whisper.load_model("base")
    result = model.transcribe(audio_path)
    return result["text"]


@app.function(gpu="T4", timeout=300)
def process_listen(url: str):
    """Audio/transcript only - lightweight."""
    with tempfile.TemporaryDirectory() as tmpdir:
        video_path = f"{tmpdir}/video.mp4"
        audio_path = f"{tmpdir}/audio.wav"

        dl = download_video(url, video_path)
        if not dl["success"]:
            return {"success": False, "error": dl["error"]}

        duration = get_duration(video_path)

        try:
            transcript = transcribe_audio(video_path, audio_path)
        except Exception as e:
            transcript = f"[Transcription failed: {e}]"

        return {
            "success": True,
            "duration_seconds": duration,
            "transcript": transcript,
            "url": url
        }


@app.function(timeout=300)
def process_see(url: str, max_frames: int = DEFAULT_FRAMES):
    """Frames only - no GPU needed."""
    with tempfile.TemporaryDirectory() as tmpdir:
        video_path = f"{tmpdir}/video.mp4"
        frames_dir = f"{tmpdir}/frames"
        Path(frames_dir).mkdir()

        dl = download_video(url, video_path)
        if not dl["success"]:
            return {"success": False, "error": dl["error"]}

        duration = get_duration(video_path)
        try:
            sheet, n = contact_sheet(video_path, frames_dir, max_frames)
        except Exception as e:  # a tool error the user sees, never a crashed server
            return {"success": False, "error": f"frames failed: {e}"}

        return {
            "success": True,
            "duration_seconds": duration,
            "frame_count": n,
            "frames": [sheet],
            "url": url
        }


@app.function(gpu="T4", timeout=300)
def process_watch(url: str, max_frames: int = DEFAULT_FRAMES):
    """Full experience - frames + transcript."""
    with tempfile.TemporaryDirectory() as tmpdir:
        video_path = f"{tmpdir}/video.mp4"
        audio_path = f"{tmpdir}/audio.wav"
        frames_dir = f"{tmpdir}/frames"
        Path(frames_dir).mkdir()

        dl = download_video(url, video_path)
        if not dl["success"]:
            return {"success": False, "error": dl["error"]}

        duration = get_duration(video_path)
        try:
            sheet, n = contact_sheet(video_path, frames_dir, max_frames)
        except Exception as e:  # a tool error the user sees, never a crashed server
            return {"success": False, "error": f"frames failed: {e}"}

        try:
            transcript = transcribe_audio(video_path, audio_path)
        except Exception as e:
            transcript = f"[Transcription failed: {e}]"

        return {
            "success": True,
            "duration_seconds": duration,
            "frame_count": n,
            "frames": [sheet],
            "transcript": transcript,
            "url": url
        }


@app.function()
@modal.asgi_app()
def mcp_server():
    """ASGI app that serves MCP over SSE."""
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.responses import JSONResponse
    from sse_starlette.sse import EventSourceResponse

    async def handle_sse(request):
        async def event_generator():
            yield {
                "event": "endpoint",
                "data": json.dumps({
                    "jsonrpc": "2.0",
                    "method": "notifications/initialized"
                })
            }
        return EventSourceResponse(event_generator())

    def format_duration(seconds: float) -> str:
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes}:{secs:02d}"

    async def handle_mcp(request):
        body = await request.json()
        method = body.get("method", "")
        params = body.get("params", {})
        request_id = body.get("id")

        if method == "initialize":
            return JSONResponse({
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "video-watch", "version": "2.0.0"}
                }
            })

        elif method == "tools/list":
            return JSONResponse({
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "tools": [
                        {
                            "name": "video_listen",
                            "description": "Get transcript of a video. Lightweight - returns only the spoken/audio content as text. Best for: talking head videos, podcasts, commentary, interviews, tutorials with narration.",
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "url": {"type": "string", "description": "Video URL"}
                                },
                                "required": ["url"]
                            }
                        },
                        {
                            "name": "video_see",
                            "description": "Get visual frames from a video. Returns ONE contact-sheet image: 15-30 frames at even times, each stamped with its time, no audio transcription. Best for: dance videos, visual art, scenery, silent clips, memes, anything where visuals matter more than audio.",
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "url": {"type": "string", "description": "Video URL"},
                                    "max_frames": {"type": "integer", "description": "Frames in the contact sheet, 15-30 (default 30)", "default": 30}
                                },
                                "required": ["url"]
                            }
                        },
                        {
                            "name": "watch_video",
                            "description": "Full video experience - one contact sheet (15-30 frames, time-stamped) AND transcript. Uses more context but gives complete picture. Use when both visuals and audio matter.",
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "url": {"type": "string", "description": "Video URL"},
                                    "max_frames": {"type": "integer", "description": "Frames in the contact sheet, 15-30 (default 30)", "default": 30}
                                },
                                "required": ["url"]
                            }
                        }
                    ]
                }
            })

        elif method == "tools/call":
            tool_name = params.get("name")
            args = params.get("arguments", {})
            url = args.get("url")

            if not url:
                return JSONResponse({
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {"content": [{"type": "text", "text": "Error: No URL provided"}]}
                })

            # Route to appropriate processor
            if tool_name == "video_listen":
                try:
                    result = process_listen.remote(url)
                except Exception as e:  # a tool error the user sees, never a crashed server
                    result = {"success": False, "error": f"the video job failed: {e}"}

                if not result.get("success"):
                    return JSONResponse({
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "result": {"content": [{"type": "text", "text": f"Error: {result.get('error')}"}]}
                    })

                content = [{
                    "type": "text",
                    "text": f"**Video:** {url}\n**Duration:** {format_duration(result.get('duration_seconds', 0))}\n\n**Transcript:**\n{result.get('transcript', '[No transcript]')}"
                }]

            elif tool_name == "video_see":
                max_frames = clamp_frames(args.get("max_frames"))
                try:
                    result = process_see.remote(url, max_frames)
                except Exception as e:  # a tool error the user sees, never a crashed server
                    result = {"success": False, "error": f"the video job failed: {e}"}

                if not result.get("success"):
                    return JSONResponse({
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "result": {"content": [{"type": "text", "text": f"Error: {result.get('error')}"}]}
                    })

                content = [{
                    "type": "text",
                    "text": f"**Video:** {url}\n**Duration:** {format_duration(result.get('duration_seconds', 0))}\n**Frames:** {result.get('frame_count', 0)} (one contact sheet, read left to right, top to bottom)"
                }]

                for frame_b64 in result.get("frames", []):
                    content.append({"type": "image", "data": frame_b64, "mimeType": "image/jpeg"})

            elif tool_name == "watch_video":
                max_frames = clamp_frames(args.get("max_frames"))
                try:
                    result = process_watch.remote(url, max_frames)
                except Exception as e:  # a tool error the user sees, never a crashed server
                    result = {"success": False, "error": f"the video job failed: {e}"}

                if not result.get("success"):
                    return JSONResponse({
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "result": {"content": [{"type": "text", "text": f"Error: {result.get('error')}"}]}
                    })

                content = [{
                    "type": "text",
                    "text": f"**Video:** {url}\n**Duration:** {format_duration(result.get('duration_seconds', 0))}\n**Frames:** {result.get('frame_count', 0)} (one contact sheet, read left to right, top to bottom)\n\n**Transcript:**\n{result.get('transcript', '[No transcript]')}"
                }]

                for frame_b64 in result.get("frames", []):
                    content.append({"type": "image", "data": frame_b64, "mimeType": "image/jpeg"})
            else:
                return JSONResponse({
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {"code": -32601, "message": f"Unknown tool: {tool_name}"}
                })

            return JSONResponse({
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {"content": content}
            })

        return JSONResponse({
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"}
        })

    async def health(request):
        return JSONResponse({"status": "ok", "service": "video-watch-mcp", "version": "2.0.0"})

    routes = [
        Route("/", handle_mcp, methods=["POST"]),
        Route("/sse", handle_sse),
        Route("/health", health),
    ]

    return Starlette(routes=routes)
