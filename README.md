# JamTube Lyrics Worker

Takes the vocals out of songs for a [JamTube Lyrics](https://github.com/WASDHarrison/jamtube-lyrics) server, and hears what's sung in them, on another computer, ideally one with a GPU. They're the slow part of making a karaoke song: a few minutes on a small server's CPU, seconds on a GPU.

Run as many workers as you like, wherever you like: your laptop, a gaming PC, a cloud GPU for the night. Each one connects to the server, asks for a song, takes its vocals out, hears what's sung in them (for lining the lyrics up), sends both back and asks for the next. The server gives each song to a free worker, soonest-needed first, and does it itself when none is free. If a worker fails, is stopped or goes quiet (switched off, lost its connection), its song goes to another worker, or back to the server. So a worker can come and go at any time, and nothing breaks.

A worker keeps nothing: each song is downloaded into the worker's own temporary folder and deleted once it's sent back, and the folder goes when the worker stops. (A worker killed outright, without the chance to stop, leaves its folder to the system, which clears temporary files; a cloud machine or container takes it with it.) Only the models are kept (the vocal remover's, about 50 MB, and the singing model, about 57 MB), so they're downloaded once, from the server, and again only when the server's changes. A worker gets them ready as soon as it starts, and says "Ready for songs.", so its first song doesn't wait for them. It removes the vocals exactly as the server would, with the same separator, model and settings, which the server sends with each song: the result is the same, sample for sample. And it hears the singing as the server would, with the server's own code for it (`singing.py`, which it gets from the server each time it starts).

## On the server

Set `WORKER_KEY` in JamTube Lyrics' `.env` to a long random secret (`openssl rand -hex 32`), and restart it. The server also has to be reachable from where the workers are. By default it only listens on its own machine (`HOST=127.0.0.1`). Either put it behind your web server with HTTPS (the same way as JamTube), at an address like `https://lyrics.example.com`, or set `HOST=0.0.0.0` and open its port. Only the `/workers` addresses (and `/downloaders`, for [downloaders](https://github.com/WASDHarrison/jamtube-lyrics#downloaders)) need to be reachable, and they only work with `WORKER_KEY`. Behind a web server, have it pass on `X-Forwarded-Proto` (nginx: `proxy_set_header X-Forwarded-Proto $scheme;`), so workers started from the server are given its `https://` address.

Workers start from the server, which hands out this worker: keep a copy of this repository next to JamTube Lyrics' folder (`git clone` it beside it, and `git pull` it when you update the server), or say where it is with `WORKER_FILES_DIR`.

A worker hears the singing too, the way the server does (its singing model, and Whisper when the server's `WHISPER_MODEL` says: downloaded the first time, about 1 GB, loaded as the worker starts, and kept in memory, on the GPU when there is one). A song's sent back as soon as its vocals are out and the singing model's heard it; Whisper reads it afterwards, in the background, so the worker takes its next song straight away, and it doesn't hold up the next song's singing model. It reads one song at a time: first the songs the server's waiting for (the singing model wasn't sure of their lyrics), and not at all songs it's made without it. How each goes (loading it, how long reading took, how much GPU memory it took, what went wrong) is in the server's log too, with the song.

Workers keep themselves up to date: when the server's updated (this worker, how it hears the singing, or its settings for workers, such as `MAX_WORKER_JOBS`), a running worker finishes the songs it has, gets the update from the server (waiting for it while it restarts), and starts again by itself, saying so in its log: run.sh and run.ps1 install anything new it needs first, with nothing loaded (on Windows, PyTorch's files can't be replaced while they're in use). If that install can't be done (no internet), it starts with what it has and tries again at the next update. Nothing has to be restarted by hand. A worker run from a git checkout of this repository restarts too, but its own files are yours to `git pull`.

`GET /health` on the server lists the workers connected right now (`workers`).

### Whole songs

A worker makes whole songs too when the server gives it one (its `WORKER_SONGS`, on by default), not only their vocals removed: it runs the server's own `prepare.py` (fetched from the server, again only when it changes), which downloads the song, finds its lyrics and official audio, matches them and encodes it, while the worker removes the vocals, hears the singing and reads it with Whisper on its GPU, as it does for songs sent to it. What's made is sent to the server, which only keeps it. So the server's own CPU and memory don't limit how many songs are made at once: each worker adds as many as its slots (`MAX_WORKER_JOBS`).

A cloud GPU's address is often blocked by YouTube, so the song asks YouTube as the server does: the server's downloaders first (what one downloads, the worker fetches from the server), then the server's residential proxy (`YOUTUBE_PROXY`, sent with each song), and only then from the worker's own address. If anything goes wrong on the worker, the song goes back to the server, which starts it again on another worker or makes it itself. When `prepare.py` crashes (a segfault, most often in librosa's compiled parts, which it keeps in the models folder: one written by two songs at once crashes every song after it), the worker throws those away, and the next song compiles them again.

It needs what the server's `prepare.py` needs: the packages in `requirements-gpu.txt` (and `-cpu.txt`: yt-dlp, the romanizers, Deno for yt-dlp and the rest), ffmpeg and ffprobe (the computer's, or else static-ffmpeg's, downloaded once), and the server's singing model loaded. It says as it starts whether it makes whole songs ("It makes whole songs too…"), or what it lacks to. Without them, or started with `--no-songs`, it only removes vocals.

## Starting a worker

One line, on any computer, with nothing to install first. It gets the worker from the server, sets everything up the first time (a few minutes: Python, and what vocal removal needs, a few GB, with the GPU build when there's an NVIDIA GPU) and starts it. After that, the same line starts it in seconds, with the server's latest worker.

**macOS or Linux**

```sh
curl -fsSL https://lyrics.example.com/workers/start/<WORKER_KEY> | sh
```

**Windows** (PowerShell)

```powershell
irm https://lyrics.example.com/workers/start/<WORKER_KEY> | iex
```

Stop it with Ctrl+C: a song it was working on goes straight to another worker or back to the server. Options go after it: `... | sh -s -- --name gaming-pc` on macOS and Linux.

It says what it's running on when it starts: an NVIDIA GPU (CUDA), a Mac's GPU (Core ML), or the CPU. Everything goes in one folder, `~/.jamtube-lyrics-worker` (Windows: `%LOCALAPPDATA%\jamtube-lyrics-worker`; or `JAMTUBE_WORKER_DIR`): [uv](https://docs.astral.sh/uv/) and the Python it brings, what the worker needs, ffmpeg if the computer has none, and the models. Deleting the folder removes the worker completely.

**From a copy of this repository** (no server to get it from): `./run.sh --server https://lyrics.example.com --key <WORKER_KEY>`, or on Windows `powershell -ExecutionPolicy Bypass -File run.ps1 --server ... --key ...`. It's the same script, keeping everything in this folder.

**Cloud machines**

The worker is ready to run as a container: `ghcr.io/wasdharrison/jamtube-lyrics-worker`, `latest` for an NVIDIA GPU and `cpu` without one, built from `main` on every push. It's public, so nothing needs logging in.

- **Vast.ai, RunPod** and the like: make a template with the image `ghcr.io/wasdharrison/jamtube-lyrics-worker:latest`, the environment variables `JAMTUBE_LYRICS_URL`, `WORKER_KEY` and `WORKER_NAME`, the launch mode that runs the image's own command (Vast.ai: Docker ENTRYPOINT), and 25 GB of disk (the image is about 10 GB). Pick a machine whose CUDA is 13.0 or newer (vocal removal runs on ONNX Runtime, built for CUDA 13: with an older driver it quietly uses the CPU); one RTX 3060 is plenty. A machine rented with it starts working as soon as it's up, and it's fine to destroy it any time: its song goes to another worker or back to the server. Or rent any machine with a terminal and use the one line above.
- **GCP, AWS, Azure** (a VM with an NVIDIA GPU): use a GPU-ready image (it has the NVIDIA driver and Docker with GPU support), then:

```sh
docker run -d --restart unless-stopped --gpus all \
  -e JAMTUBE_LYRICS_URL=https://lyrics.example.com -e WORKER_KEY=<WORKER_KEY> -e WORKER_NAME=cloud-gpu \
  -v jamtube-models:/models ghcr.io/wasdharrison/jamtube-lyrics-worker
```

`--gpus all` needs the NVIDIA Container Toolkit, which GPU images on the clouds have. Without a GPU, use the `cpu` image and leave out `--gpus all`. The volume keeps the models between runs; without it, they're downloaded from the server each time the container starts (seconds). Stop it with `docker stop`. To build the image yourself: `docker build -t jamtube-lyrics-worker .` (without a GPU: `--build-arg KIND=cpu`).

## Settings

| Option | Environment | Default | |
|---|---|---|---|
| `--server` | `JAMTUBE_LYRICS_URL` | | The server's address. |
| `--key` | `WORKER_KEY` | | The server's `WORKER_KEY`. |
| `--name` | `WORKER_NAME` | the computer's name | What the server calls it. |
| `--models-dir` | `MODELS_DIR` | `models`, in its folder | Where the models are kept between runs. |
| `--no-songs` | `WORKER_SONGS=false` | | Only remove vocals, never make whole songs (see [Whole songs](#whole-songs)). |
| `--gpu-memory-whisper` | `GPU_MEMORY_WHISPER_MB` | `4500` | GPU memory Whisper takes, in MB, when the server has it (its `WHISPER_MODEL`): kept free of vocal removal, so fewer songs may have their vocals removed at once (3 on a 12 GB RTX 3060, still). |
| `--gpu-memory-per-song` | `GPU_MEMORY_PER_SONG_MB` | `2500` | GPU memory one song's vocal removal takes, in MB. Nothing about the machine is assumed: it looks at what it runs on as it starts (CPU threads, memory, each GPU and its memory free, in its log). On an NVIDIA GPU, the slots (the server's `MAX_WORKER_JOBS`) download and send back songs side by side, but only as many as the GPU's memory free then fits remove vocals at once (4 on a 12 GB RTX 3060): the others wait their turn, instead of running out of GPU memory. On a CPU (or a Mac's GPU), one at a time, as each takes every core. `0`: one for each slot, whatever it runs on. |

And for the start script (`run.sh`, `run.ps1`):

| Environment | Default | |
|---|---|---|
| `JAMTUBE_WORKER_DIR` | `~/.jamtube-lyrics-worker` (Windows: `%LOCALAPPDATA%\jamtube-lyrics-worker`) | Its folder, started from the server. |
| `PYTHON_VERSION` | `3.12` | The Python it runs on (3.10 to 3.13). |
| `UV_INSTALLER` | uv's installer from astral.sh | Where it gets uv the first time. |

How often a worker checks in, and how long one can go quiet before its song goes elsewhere, are set on the server (`WORKER_POLL_SECONDS`, `WORKER_HEARTBEAT_SECONDS`, `WORKER_TIMEOUT_SECONDS`; see its README).

## How it talks to the server

Plain HTTPS, always started by the worker. It works behind home routers, firewalls and cloud networks with nothing opened on the worker's side.

- `GET /workers/setup`: how the server removes vocals and the singing model it hears them with (`{ separator, model, overlap, singing, jobs }`; `singing` is null when it has none), so the worker can get them ready when it starts, and how many songs to take at once (`jobs`, the server's `MAX_WORKER_JOBS`): the worker runs that many slots, each asking for songs on its own, so while one has its vocals taken out, the next downloads and the last is sent back.
- `GET /workers/models/:file`: those models (`HEAD` for their size, to tell when one's changed).
- `GET /workers/singing.py`: the server's code for hearing the singing.
- `POST /workers/jobs/next` `{ name }`: asks for a song. The server holds the request until it has one (up to `WORKER_POLL_SECONDS`), and answers `204` when it has none, so the worker asks again. A worker waiting here is free.
- `GET /workers/jobs/:id/audio`: the music video's sound to take the vocals out of (FLAC, lossless, 16-bit, 44.1 kHz).
- `POST /workers/jobs/:id/heartbeat`: every `heartbeatSeconds` while on it. `410` means the server doesn't want it anymore (the song was dropped, or went elsewhere), so the worker drops it.
- `POST /workers/jobs/:id/heard`: what's sung, frame by frame (a NumPy `.npy` file), when the job's `hear` says to. Before the result. The server uses it as it is: workers are trusted, so keep the key secret.
- `POST /workers/jobs/:id/result`: the instrumental (FLAC). That ends the job.
- `POST /workers/jobs/:id/failed` `{ error }`: couldn't, so the song goes to another worker or back to the server.

A whole song (a job with `kind: 'song'`, given only to a worker that says `songs` when it asks) is:

- `GET /workers/code/:file`: the server's `prepare.py`, `singing.py` and `gemini.py` (the job's `code` says which they are).
- `GET /workers/jobs/:id/lyrics/:name`: the server's custom lyrics files (the job's `lyrics`).
- `POST /downloaders/ask`: YouTube asked through a downloader, as `prepare.py` on the server does; what one downloads is fetched from `GET /downloaders/fetch/:id`.
- `POST /workers/jobs/:id/lines` `{ lines: [[stream, text]] }`: what `prepare.py` says, in order.
- `POST /workers/jobs/:id/files/:name`: each file it makes, before saying that version's ready.
- `POST /workers/jobs/:id/exit` `{ code }`: `prepare.py` ended. That ends the job.

Each needs `Authorization: Bearer <WORKER_KEY>`.

## Files

```
worker.py               The worker
run.sh                  Sets it up and starts it on macOS and Linux (what the server hands out)
run.ps1                 The same on Windows
requirements-cpu.txt    What it needs without an NVIDIA GPU (Macs too)
requirements-gpu.txt    What it needs with one (CUDA)
Dockerfile              The worker in a container, GPU or CPU
.github/workflows/      Builds the container image on every push to main
```
