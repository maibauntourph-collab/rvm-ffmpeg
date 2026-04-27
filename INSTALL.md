# Local install — pick your OS

The repo ships with one-shot installers that:
- check Python and ffmpeg
- create a virtualenv (`.venv/`)
- install `requirements.txt`
- download the RVM mobilenetv3 fp32 weights (~15 MB)

## Windows

### Option A — cmd.exe / Explorer double-click
```cmd
git clone -b main https://github.com/maibauntourph-collab/rvm-ffmpeg.git
cd rvm-ffmpeg
scripts\install.bat
scripts\run.bat
```

### Option B — PowerShell
```powershell
git clone -b main https://github.com/maibauntourph-collab/rvm-ffmpeg.git
cd rvm-ffmpeg
.\scripts\install.ps1
.\scripts\run.bat
```
If PowerShell blocks the script:
```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

### Prerequisites
- **Python 3.10+** — https://www.python.org/  *(tick "Add Python to PATH")*
- **ffmpeg** — `winget install Gyan.FFmpeg`  *(or `choco install ffmpeg`)*
- **Git** — https://git-scm.com/download/win

## macOS / Linux

```bash
git clone -b main https://github.com/maibauntourph-collab/rvm-ffmpeg.git
cd rvm-ffmpeg
./scripts/install.sh
./scripts/run.sh
```

### Prerequisites
- **macOS:** `brew install python ffmpeg git`
- **Ubuntu/Debian:** `sudo apt install python3 python3-venv python3-pip ffmpeg git`

## Docker (any OS, fully isolated)

```bash
docker build -t rvm-studio .
docker run --rm -p 7860:7860 \
    -v "$PWD/models:/app/models" \
    -v "$PWD/outputs:/app/outputs" \
    rvm-studio
```

## After install

UI opens at <http://localhost:7860>.

To stop the venv and start fresh later:
```bash
deactivate                           # exit the venv shell
rm -rf .venv                         # if you want to reinstall
```

## Troubleshooting

| Error | Fix |
|-------|-----|
| `python: command not found` | Install Python 3.10+, restart terminal |
| `ffmpeg: command not found` | See platform-specific install above |
| `Cannot find empty port in range: 7860-7860` | Run with `GRADIO_SERVER_PORT=7870 python app.py` |
| `ModuleNotFoundError: torch` | Run `python -m pip install -r requirements.txt` again |
| `403 Host not in allowlist` (model download) | Network restricted — drop a `*.torchscript` into `models/` manually |

## CLI quick reference

```bash
python app.py                                        # UI
python scripts/run_chroma_demo.py --help             # chroma + props pipeline
python -m rvm_pipeline.app --help                    # RVM matter for outdoors
python scripts/make_castle_background.py             # procedural castle bg
python scripts/make_castle_approach.py               # flight-to-castle bg
```
