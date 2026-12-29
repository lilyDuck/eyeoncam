# 👁️ EYEONCAM - Smart Surveillance System

**Face Recognition-Based Visitor Detection System for Smart Surveillance**

A real-time facial recognition doorbell prototype using OpenCV, YOLOv8, SCRFD, and ArcFace with Supabase database and Telegram stranger alerts.

![Python](https://img.shields.io/badge/Python-3.9+-green)
![OpenCV](https://img.shields.io/badge/OpenCV-4.11-red)
![Flask](https://img.shields.io/badge/Flask-3.1-white)
![License](https://img.shields.io/badge/License-MIT-blue)

---

## 🎯 Features

- **Real-time face detection** via webcam (OpenCV / YOLOv8 / SCRFD)
- **Face recognition** with ArcFace embeddings & cosine similarity
- **Supabase integration** for visitor image & embedding storage
- **Telegram alerts** with photo + timestamp for stranger detection
- **Telegram face management** — add, rename and delete faces from chat
- **Streamlit admin panel** — manage faces, browse detections and storage
- **Cloudflare Tunnel ready** — share the camera and admin panel over HTTPS
- **Latency monitoring** (detection, recognition, total, FPS)
- **Live visitor panel** showing detected names in real-time
- **Pixelated retro UI** with green/white/red surveillance theme
- **One-click visitor registration** from the web dashboard

---

## 📁 Project Structure

```
EYEONCAM/
├── app.py                     # Main Flask application
├── register_visitor.py        # CLI tool to register visitors
├── requirements.txt           # Python dependencies
├── CLOUDFLARE.md              # HTTPS tunnel + Zero Trust Access guide
├── .gitignore                 # Git ignore rules
│
├── config/                    # ⚙️ Configuration (tokens go here)
│   ├── supabase_config.py     # Supabase URL + API key
│   ├── telegram_config.py     # Telegram bot token + chat ID
│   ├── supabase_config.example.py
│   └── telegram_config.example.py
│
├── backend/                   # 🧠 Backend logic
│   ├── camera.py              # OpenCV webcam capture
│   ├── face_detector.py       # Face detection (Haar/YOLOv8/SCRFD)
│   ├── face_recognizer.py     # Face recognition (LBPH/ArcFace)
│   ├── database.py            # Supabase CRUD operations
│   ├── telegram_notifier.py   # Telegram stranger alerts
│   └── telegram_bot.py        # Telegram command listener (/add /delete /rename)
│
├── templates/                 # 🖥️ HTML templates
│   └── index.html             # Main surveillance dashboard
│
├── static/                    # 🎨 Frontend assets
│   ├── css/style.css          # Pixelated green/white/red theme
│   └── js/app.js              # Real-time Socket.IO client
│
├── tools/                     # 🛠️ Admin & helper scripts
│   ├── admin_dashboard.py     # Streamlit admin panel
│   ├── run_admin.ps1          # Start the admin panel on :8501
│   ├── start_all.ps1          # Start camera + admin + tunnel
│   └── stop_all.ps1           # Stop whatever is on :5000 / :8501
│
├── start_doorcam.bat          # Double-click local launcher (no tunnel)
├── stop_doorcam.bat           # Double-click to stop local services
│
└── models/                    # 🤖 AI models (not in git)
    └── README.md              # Model placement guide
```

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/YOUR_USERNAME/EYEONCAM.git
cd EYEONCAM
pip install -r requirements.txt
```

### 2. Configure Tokens

Edit the two config files with your credentials:

**Supabase** — `config/supabase_config.py`:
```python
SUPABASE_URL = "https://your-project.supabase.co"
SUPABASE_KEY = "your-anon-key"
```

**Telegram** — `config/telegram_config.py`:
```python
TELEGRAM_BOT_TOKEN = "123456:ABCdef..."
TELEGRAM_CHAT_ID = "your-chat-id"
```

### 3. Set Up Supabase Database

Run [`database_schema.sql`](database_schema.sql) in your Supabase dashboard:

1. Open **SQL Editor → New query**
2. Paste the contents of `database_schema.sql`
3. Click **Run**

It creates all tables, indexes, RLS policies and the `visitor-faces` storage bucket in one go.

> ⚠️ The script is destructive: it drops the existing `visitors` / `detection_logs`
> tables (and the optional multi-tenant tables) before recreating them.

### 4. Place AI Models (Optional)

Place your models in the `models/` folder:
- `scrfd.onnx` — SCRFD face detection
- `yolov8_face.pt` — YOLOv8 face detection
- `arcface.onnx` — ArcFace face recognition

See [`models/README.md`](models/README.md) for download links and details.

> Without models, the system uses OpenCV Haar Cascade (built-in, no download needed).

### 5. Run

The easiest local start is the double-click launcher at the repo root:

```powershell
.\start_doorcam.bat
```

It starts the camera dashboard (`:5000`) and the Streamlit admin panel
(`:8501`) in the background and opens **http://localhost:5000**. Stop
everything again with:

```powershell
.\stop_doorcam.bat
```

You can also run just the camera app directly:

```bash
python app.py
```

Open **http://localhost:5000** in your browser.

> **Start / Stop Doorcam button** — the dashboard has a button that starts and
> stops *camera capture* without shutting down the app or losing the database /
> Telegram connection. The whole process can be stopped with
> `stop_doorcam.bat`.

### 6. Register Visitors

**Option A** — Web UI: Click the `+ REGISTER` button on the dashboard.

**Option B** — CLI Tool:
```bash
python register_visitor.py
```

**Option C** — Telegram Bot (see [Telegram commands](#-telegram-bot-setup)):
```
/add Alice        → then send a photo of Alice
```

---

## 🖥️ Streamlit Admin Panel

A web UI for the same Supabase data the camera and the bot use. It never opens
the camera, so it can stay running while the main app detects faces.

```powershell
.\tools\run_admin.ps1
```

Open **http://127.0.0.1:8501**.

It binds to localhost only and offers three tabs:

| Tab            | What it does                                                        |
| -------------- | ------------------------------------------------------------------- |
| **👤 Faces**    | Gallery, register a face (name + photo), rename, delete + photo     |
| **📊 Detections** | Events / known / stranger metrics, hourly chart, top visitors, log |
| **🗄️ Storage**  | Bucket objects, sizes, and which are linked to a visitor            |

Add / rename / delete call the exact same `TelegramBot` and `Database`
methods as the bot, so behaviour stays identical.

Install it with:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Remote access

See [`CLOUDFLARE.md`](CLOUDFLARE.md) for a two-hostname Cloudflare Tunnel
(`cam.` → `:5000`, `admin.` → `:8501`) protected by Cloudflare Access.
`tools\start_all.ps1` starts all three processes at once.

---

## 🧠 Model Integration Guide

### Detection Priority (auto-selected)
1. **SCRFD** → Best accuracy for faces + landmarks
2. **YOLOv8** → Fast, works for faces or full-body
3. **OpenCV Haar** → Always available fallback

### Recognition Priority (auto-selected)
1. **ArcFace ONNX** → 512-dim embeddings, cosine similarity
2. **OpenCV LBPH** → Basic histogram matching fallback

### Recognition safety

- ArcFace matches require cosine similarity **≥ 0.60** (configurable in
  `models/arcface_metadata.json`, with a hard 0.60 runtime floor). The older
  `0.45` value is an equal-error benchmark point, not a security threshold.
- A name is only confirmed after **temporal confirmation**: at least 3 hits in
  the last 5 frames, 2 of the last 3, and a 5-frame mean score above the
  threshold. A single lucky frame cannot label a stranger as a known person.
- A confirmed identity is cleared after 3 unsupported frames, and stranger
  alerts are delayed ~5 frames so confirmation can settle first.
- Quality gates reject faces smaller than **80 px** or with Laplacian
  sharpness below **40.0**.

### How It Works
```
Camera Frame
    │
    ▼
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  SCRFD /     │────▶│  ArcFace     │────▶│  Compare vs  │
│  YOLOv8 /    │     │  Embedding   │     │  Known DB    │
│  Haar Detect │     │  Extraction  │     │  Visitors    │
└──────────────┘     └──────────────┘     └──────┬───────┘
                                                  │
                                          ┌───────┴───────┐
                                          │               │
                                     KNOWN ✅         STRANGER ⚠️
                                     Show name        Telegram alert
```

---

## 📡 Telegram Bot Setup

1. Message [@BotFather](https://t.me/BotFather) on Telegram
2. Send `/newbot` and follow the prompts
3. Copy the bot token to `config/telegram_config.py`
4. Message [@userinfobot](https://t.me/userinfobot) to get your chat ID
5. Start a chat with your new bot (send `/start`)
6. Test from the dashboard with the `📡 TEST` button

The bot starts automatically with `python app.py`. The chat ID set in
`TELEGRAM_CHAT_ID` is the admin. Other Telegram users can also use the bot:
they get `/help`, `/list`, `/add`, `/cancel`, and they can `/delete` or
`/rename` the faces they added. The bot stores who added each face in
`data/telegram_visitor_owners.json`. The admin can manage every face and
gets the stranger alerts and alert buttons.

### Bot Commands

| Command | Action |
|---|---|
| `/add <name>` | Wait for the next photo, then register that face under `<name>` |
| photo with caption `/add <name>` | Register immediately in one step |
| `/delete <name>` | Ask for confirmation to delete `<name>` and their stored photo |
| `/confirm` | Confirm the pending delete |
| `/rename <old> \| <new>` | Rename a registered face |
| `/list` | Show every registered name |
| `/cancel` | Drop a pending add/delete |
| `/help` | Show the command list |

**Registering a face**

1. Send `/add Alice`
2. Send a clear, front-facing, well-lit photo with one face
3. The bot replies `Registered 'Alice'` and the camera recognises her immediately

The bot detects the largest face in the photo, crops it with padding,
computes the ArcFace embedding and stores both the crop and the embedding
in Supabase — exactly like the web dashboard.

**Deleting a face**

```
/delete Alice
/confirm
```

Deletion also removes the stored face image from the `visitor-faces` bucket.
Names are matched case-insensitively; if several rows share a name, all of
them are updated or deleted.

**Renaming a face**

```
/rename Alice | Alicia
```

Renaming is rejected if the new name is already registered.

> Tips: send the photo as a normal **photo**, not as a file, and make sure the
> face fills a good part of the frame. Very small or side-profile faces may not
> be detected by the Haar cascade.

---

## 🔧 Pushing to GitHub

```bash
cd EYEONCAM
git init
git add .
git commit -m "Initial commit - EYEONCAM surveillance system"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/EYEONCAM.git
git push -u origin main
```

> ⚠️ The `.gitignore` already excludes `config/supabase_config.py` and `config/telegram_config.py` so your tokens are safe. The `.example.py` files ARE pushed as reference.

---

## 📄 License

MIT License - See [LICENSE](LICENSE) for details.
