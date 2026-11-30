# EYEONCAM — Exposing the app with Cloudflare Tunnel

This guide puts two hostnames on the internet:

| Hostname              | Local service | What it is                                  |
| --------------------- | ------------- | ------------------------------------------- |
| `cam.example.com`     | `localhost:5000` | Live camera dashboard (Flask + Socket.IO) |
| `admin.example.com`   | `localhost:8501` | Streamlit admin panel (faces, logs, storage) |

Nothing is opened on your router. `cloudflared` makes **outbound** connections
to Cloudflare, so there are no port forwards and no public IP required.

> Replace `example.com` with your own domain. The domain must be added to
> Cloudflare (free plan is enough) and its nameservers pointed at Cloudflare.

---

## 0. Before you start

Make sure both local services already run:

```powershell
cd D:\EYEONCAM
.\tools\run_admin.ps1          # Streamlit  -> http://127.0.0.1:8501
.\.venv\Scripts\python.exe app.py   # Flask     -> http://localhost:5000
```

Check them:

```powershell
(Invoke-WebRequest http://localhost:5000/api/status -UseBasicParsing).Content
# {"camera":true,"database":true,"detector":"opencv","recognizer":"arcface","telegram":true}

(Invoke-WebRequest http://localhost:8501 -UseBasicParsing).StatusCode
# 200
```

> The camera app binds `0.0.0.0:5000`. After the tunnel works, block inbound
> 5000/8501 in Windows Defender Firewall so only the tunnel can reach them.

---

## 1. Install cloudflared

```powershell
winget install --id Cloudflare.cloudflared
```

or download `cloudflared-windows-amd64.exe` from
<https://github.com/cloudflare/cloudflared/releases> and rename it
`cloudflared.exe`.

Verify:

```powershell
cloudflared --version
```

---

## 2. Quick test tunnel (5 minutes, temporary)

Good for checking that Streamlit and the camera survive a proxy. **Do not keep
this** — the URL is public and unauthenticated.

```powershell
# Terminal 1 — camera dashboard
cloudflared tunnel --url http://localhost:5000

# Terminal 2 — admin panel
cloudflared tunnel --url http://localhost:8501
```

Each command prints a `https://<random>.trycloudflare.com` URL. Open it.

If the Streamlit page loads but stays on "Connecting…" / "Please wait", stop it
and restart with:

```powershell
.\.venv\Scripts\streamlit.exe run tools\admin_dashboard.py `
  --server.address 127.0.0.1 --server.port 8501 `
  --server.headless true `
  --server.enableCORS false `
  --server.enableXsrfProtection false
```

That is only acceptable because a named tunnel + Cloudflare Access will be in
front of it (step 5). Never expose Streamlit without Access.

---

## 3. Create a named tunnel

```powershell
cloudflared tunnel login
```

A browser opens; pick the zone (e.g. `example.com`) and authorize it.

```powershell
cloudflared tunnel create eyeoncam
```

Note the tunnel UUID printed (also stored in
`%USERPROFILE%\.cloudflared\<UUID>.json`).

Create DNS routes (one per hostname):

```powershell
cloudflared tunnel route dns eyeoncam cam.example.com
cloudflared tunnel route dns eyeoncam admin.example.com
```

---

## 4. Config file

Create `C:\Users\<you>\.cloudflared\config.yml`:

```yaml
tunnel: eyeoncam
credentials-file: C:\Users\<you>\.cloudflared\<TUNNEL-UUID>.json

ingress:
  # Live camera dashboard (Socket.IO / WebSocket video)
  - hostname: cam.example.com
    service: http://localhost:5000
    originRequest:
      connectTimeout: 30s
      noTLSVerify: true
      # keep WebSocket frames flowing
      http2Origin: false

  # Streamlit admin panel
  - hostname: admin.example.com
    service: http://localhost:8501
    originRequest:
      connectTimeout: 30s
      noTLSVerify: true
      http2Origin: false
      disableChunkedEncoding: true

  # Required catch-all
  - service: http_status:404
```

Run it in the foreground first:

```powershell
cloudflared tunnel run eyeoncam
```

Then open `https://cam.example.com` and `https://admin.example.com`.

Run it manually whenever you need it — or install it as a Windows service so it
starts with the machine:

```powershell
cloudflared service install
# starts automatically; config is read from the path above
```

---

## 5. Protect both hostnames with Cloudflare Access (required)

Without this, anyone with the URL sees your camera and can delete faces.

1. Cloudflare dashboard → **Zero Trust** → **Access** → **Applications**.
2. **Add an application** → **Self-hosted**.
3. Application 1:
   - Name: `EYEONCAM camera`
   - Session duration: `8 hours`
   - Application domain: `cam.example.com`
4. Application 2:
   - Name: `EYEONCAM admin`
   - Application domain: `admin.example.com`
5. For each, add a policy:
   - Action: **Allow**
   - Include → **Emails** → your email address (add each person who needs it)
   - (Optional) require **One-time PIN** or Google/Microsoft login under
     **Authentication → Login methods**.
6. Save. Visiting either hostname now asks for email + PIN first.

> Access works with WebSockets, so the live video keeps streaming after login.

---

## 6. Tighten the machine

The app is a surveillance system with a database key and a Telegram token in
`config/`. Treat the host as sensitive.

- **Do not** expose `5000`/`8501` on the LAN once the tunnel works:
  ```powershell
  New-NetFirewallRule -DisplayName "Block EYEONCAM LAN 5000" -Direction Inbound -Protocol TCP -LocalPort 5000 -Action Block
  New-NetFirewallRule -DisplayName "Block EYEONCAM LAN 8501" -Direction Inbound -Protocol TCP -LocalPort 8501 -Action Block
  ```
  (Cloudflare Tunnel is outbound, so these rules do not affect it.)
- Keep `--server.address 127.0.0.1` for Streamlit — never `0.0.0.0`.
- The Streamlit panel is now the same power as `/delete` in Telegram. Access
  policies are the only lock; do not share the URLs.
- `cloudflared` needs outbound 7844/TCP + UDP/QUIC. If your network blocks QUIC,
  add `protocol: http2` under `originRequest` or run
  `cloudflared tunnel run --protocol http2 eyeoncam`.

---

## 7. Start everything on boot (optional)

Three processes must be alive: Flask, Streamlit, cloudflared.

Easiest is a single PowerShell script started by Task Scheduler ("At startup",
"Run whether user is logged on or not"):

```powershell
# tools\start_all.ps1
$root = "D:\EYEONCAM"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

Start-Process -FilePath "$root\.venv\Scripts\python.exe" `
  -ArgumentList "app.py" -WorkingDirectory $root -WindowStyle Hidden

Start-Process -FilePath "$root\.venv\Scripts\streamlit.exe" `
  -ArgumentList "run","tools\admin_dashboard.py","--server.address","127.0.0.1",`
                "--server.port","8501","--server.headless","true" `
  -WorkingDirectory $root -WindowStyle Hidden

Start-Process -FilePath "cloudflared" `
  -ArgumentList "tunnel","run","eyeoncam" -WindowStyle Hidden
```

If you prefer real services, use [NSSM](https://nssm.cc/) once per process:
`nssm install EYEONCAM-App`, `nssm install EYEONCAM-Admin`,
`nssm install EYEONCAM-Tunnel`.

---

## 8. Troubleshooting

| Symptom | Fix |
| --- | --- |
| `cloudflared` says tunnel not found | Run `cloudflared tunnel list`; check the name and `credentials-file` path. |
| `502 Bad Gateway` from Cloudflare | Local service is down or on the wrong port. Re-run the `Invoke-WebRequest` checks. |
| Streamlit stuck on "Connecting…" | Add `--server.enableCORS false --server.enableXsrfProtection false` and restart Streamlit. |
| Streamlit redirects to `localhost:8501` | Set `--server.enableXsrfProtection false`, or `--server.baseUrlPath ""`; confirm Access is not rewriting `Host`. |
| Live video freezes after a minute | Add `protocol: http2` under `originRequest` for the `cam.` host. |
| Access loop / "too many redirects" | The app must be reached through the tunnel hostname, not `localhost`; clear cookies for the domain. |
| Both sites show the same app | `ingress` rules are order-sensitive; each `hostname` needs its own entry before the catch-all. |
| Works for hours then dies | USB SSD dropped off the bus. Move `D:\EYEONCAM` to `C:\` (see README) and re-point paths. |

---

## 9. What is left for you

1. `winget install --id Cloudflare.cloudflared`
2. `cloudflared tunnel login` (needs your Cloudflare account + domain)
3. `cloudflared tunnel create eyeoncam`
4. Add the two DNS routes and the `config.yml` above.
5. Create the two Access applications.
6. `cloudflared tunnel run eyeoncam`

The local side — Flask, Streamlit, Supabase, ArcFace, Telegram — is already
running and verified. Only the Cloudflare account steps need you.
