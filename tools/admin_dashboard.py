# ============================================
#  EYEONCAM - Streamlit Admin Panel (v2 schema)
# ============================================

import os
import sys
from datetime import datetime, timedelta, timezone

import pandas as pd
import streamlit as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

try:
    from config.supabase_config import STORAGE_BUCKET, SUPABASE_KEY, SUPABASE_URL
except Exception as exc:  # noqa: BLE001
    st.set_page_config(page_title="EYEONCAM // Admin", page_icon="👁️", layout="wide")
    st.error("Cannot load `config/supabase_config.py`.")
    st.code(str(exc))
    st.stop()

from supabase import create_client  # noqa: E402
from backend import tunnel as cf_tunnel  # noqa: E402

st.set_page_config(page_title="EYEONCAM // Admin", page_icon="👁️", layout="wide")
LOCAL_TZ = datetime.now().astimezone().tzinfo

st.markdown(
    """
    <style>
      .block-container { padding-top: 2.2rem; }
      h1, h2, h3 { letter-spacing: .05em; }
      div[data-testid="stMetricValue"] { color: #00b32d; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_client():
    return create_client(SUPABASE_URL, SUPABASE_KEY)


@st.cache_resource(show_spinner=False)
def get_database():
    from backend.database import Database

    db = Database()
    db.connect()
    return db


@st.cache_resource(show_spinner="Loading face detector and ArcFace...")
def get_bot():
    from backend.database import Database
    from backend.face_detector import FaceDetector
    from backend.face_recognizer import FaceRecognizer
    from backend.telegram_bot import TelegramBot

    db = Database()
    db.connect()
    return TelegramBot(FaceDetector(backend="auto"), FaceRecognizer(backend="auto"), db)


@st.cache_data(ttl=10, show_spinner=False)
def load_visitors():
    client = get_client()
    rows = (
        client.table("known_person")
        .select("id, known_person_name, image_url, created_at, owner_id")
        .order("created_at", desc=True)
        .execute()
        .data
        or []
    )
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["id", "name", "image_url", "created_at", "owner_id"])
    df = df.rename(columns={"known_person_name": "name"})
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce")
    return df


@st.cache_data(ttl=10, show_spinner=False)
def load_embedding_counts():
    client = get_client()
    rows = client.table("visitor_face_embeddings").select("visitor_id").execute().data or []
    if not rows:
        return {}
    counts = {}
    for r in rows:
        vid = r.get("visitor_id")
        counts[vid] = counts.get(vid, 0) + 1
    return counts


@st.cache_data(ttl=10, show_spinner=False)
def load_events(start_iso, end_iso, limit=1000):
    client = get_client()
    rows = (
        client.table("intrusion_events")
        .select("event_id,user_id,camera_id,tracking_key,known_person_id,recognition_status,confidence,image_path,first_detected_at,last_detected_at,status,created_at")
        .gte("created_at", start_iso)
        .lt("created_at", end_iso)
        .order("created_at", desc=True)
        .limit(int(limit))
        .execute()
        .data
        or []
    )
    df = pd.DataFrame(rows)
    for col in ["first_detected_at", "last_detected_at", "created_at"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")
    return df


@st.cache_data(ttl=10, show_spinner=False)
def load_event_reviews(limit=200):
    client = get_client()
    rows = (
        client.table("event_reviews")
        .select("id,event_id,user_id,telegram_id,action,known_person_id,note,created_at")
        .order("created_at", desc=True)
        .limit(int(limit))
        .execute()
        .data
        or []
    )
    df = pd.DataFrame(rows)
    if not df.empty and "created_at" in df.columns:
        df["created_at"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce")
    return df


@st.cache_data(ttl=30, show_spinner=False)
def load_storage():
    client = get_client().storage.from_(STORAGE_BUCKET)
    items, offset = [], 0
    while True:
        batch = client.list(path="", options={"limit": 100, "offset": offset}) or []
        if not batch:
            break
        items.extend(batch)
        if len(batch) < 100:
            break
        offset += 100
        if offset >= 5000:
            break

    rows = []
    for item in items:
        meta = item.get("metadata") or {}
        rows.append(
            {
                "object": item.get("name", ""),
                "size_kb": round((meta.get("size") or 0) / 1024, 1),
                "updated_at": item.get("updated_at") or item.get("created_at") or "",
            }
        )
    return pd.DataFrame(rows, columns=["object", "size_kb", "updated_at"])


def to_local(series):
    return (
        pd.to_datetime(series, utc=True, errors="coerce")
        .dt.tz_convert(LOCAL_TZ)
        .dt.strftime("%Y-%m-%d %H:%M:%S")
    )


def flash(kind, message):
    st.session_state["flash"] = (kind, message)


def show_flash():
    item = st.session_state.pop("flash", None)
    if item:
        kind, message = item
        getattr(st, kind, st.info)(message)


def refresh_and_rerun():
    st.cache_data.clear()
    st.rerun()


try:
    visitors = load_visitors()
    emb_counts = load_embedding_counts()
    storage = load_storage()
except Exception as exc:  # noqa: BLE001
    st.error("Cannot reach Supabase.")
    st.code(str(exc))
    st.stop()

st.title("👁️ EYEONCAM // Admin")
st.caption("v2 schema: known_person, visitor_face_embeddings, intrusion_events, Telegram confirm-as-known flow.")
show_flash()

if not visitors.empty:
    visitors["embeddings"] = visitors["id"].map(lambda x: emb_counts.get(x, 0))
else:
    visitors["embeddings"] = []

names = sorted({n for n in visitors.get("name", pd.Series(dtype=str)).dropna() if str(n).strip()})
referenced = set()
for col in ["image_url"]:
    for url in visitors.get(col, pd.Series(dtype=str)).fillna("") if col in visitors else []:
        if url:
            referenced.add(str(url).split("/")[-1].split("?")[0])

orphans = 0 if storage.empty else len([o for o in storage["object"] if o and o not in referenced])

m1, m2, m3, m4 = st.columns(4)
m1.metric("Known persons", len(visitors))
m2.metric("Embeddings", int(sum(emb_counts.values())) if emb_counts else 0)
m3.metric("Stored images", len(storage))
m4.metric("Storage used", f"{storage['size_kb'].sum() / 1024:.2f} MB" if not storage.empty else "0 MB")

with st.sidebar:
    st.header("Data")
    if st.button("🔄 Refresh now"):
        refresh_and_rerun()
    st.caption("Cached reads (10-30s).")
    st.divider()
    st.markdown(f"**Supabase**  \n`{SUPABASE_URL.split('//')[-1]}`")
    st.markdown(f"**Bucket**  \n`{STORAGE_BUCKET}`")
    st.divider()
    st.link_button("Open camera dashboard", "http://localhost:5000")
    _tunnel = cf_tunnel.status()
    if _tunnel.get("running") and _tunnel.get("url"):
        st.success("Tunnel live")
        st.caption(_tunnel["url"])
    elif _tunnel.get("running"):
        st.info("Tunnel starting")
    else:
        st.caption("Tunnel: stopped")
    if orphans:
        st.warning(f"{orphans} stored object(s) not linked to a known person image_url.")

tab_faces, tab_events, tab_reviews, tab_storage, tab_tunnel = st.tabs(
    ["👤 Known Persons", "📊 Events", "✅ Reviews", "🗄️ Storage", "🌐 Tunnel"]
)

with tab_faces:
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Registered known persons")
        if visitors.empty:
            st.info("No known persons registered yet. Add one from the form, web dashboard, or Telegram /add.")
        else:
            table = pd.DataFrame(
                {
                    "Name": visitors["name"],
                    "Embeddings": visitors["embeddings"],
                    "Registered": to_local(visitors["created_at"]),
                    "ID": visitors["id"],
                }
            )
            st.dataframe(table, hide_index=True, width="stretch")
            with st.expander("Photo gallery", expanded=False):
                n = st.slider("Photos to show", 4, max(4, min(len(visitors), 40)), min(8, len(visitors)), step=4)
                cols = st.columns(4)
                for i, (_, row) in enumerate(visitors.head(n).iterrows()):
                    with cols[i % 4]:
                        if row.get("image_url"):
                            st.image(row["image_url"], caption=row["name"], width=160)
                        else:
                            st.caption(f"{row['name']} (no photo)")

    with right:
        st.subheader("Add a known person")
        with st.form("add_face_form", clear_on_submit=False):
            new_name = st.text_input("Name", placeholder="e.g. Alice")
            photo = st.file_uploader("Photo (JPG / PNG)", type=["jpg", "jpeg", "png"])
            add_clicked = st.form_submit_button("Register face")
        if add_clicked:
            if not new_name.strip():
                st.error("Name is required.")
            elif photo is None:
                st.error("Choose a photo first.")
            else:
                with st.spinner("Detecting face and computing ArcFace embedding..."):
                    ok, message = get_bot().register_face(new_name.strip(), photo.getvalue())
                if ok:
                    flash("success", message)
                    refresh_and_rerun()
                else:
                    st.error(message)

        st.divider()
        with st.expander("✏️ Rename"):
            if not names:
                st.caption("Nothing to rename yet.")
            else:
                old_name = st.selectbox("Current name", names, key="rename_old")
                renamed_to = st.text_input("New name", key="rename_new")
                if st.button("Rename", key="rename_button"):
                    if not renamed_to.strip():
                        st.error("New name is required.")
                    elif get_database().find_visitors_by_name(renamed_to.strip()):
                        st.error(f"'{renamed_to.strip()}' is already registered.")
                    else:
                        ok, count = get_database().rename_visitor(old_name, renamed_to.strip())
                        if ok:
                            flash("success", f"Renamed '{old_name}' to '{renamed_to.strip()}' ({count}).")
                            refresh_and_rerun()
                        else:
                            st.error("Rename failed.")

        with st.expander("🗑️ Delete"):
            if not names:
                st.caption("Nothing to delete yet.")
            else:
                doomed = st.selectbox("Name", names, key="delete_name")
                typed = st.text_input(f'Type "{doomed}" to confirm', key="delete_confirm")
                confirmed = typed.strip().casefold() == doomed.casefold()
                if st.button("Delete permanently", key="delete_button", type="primary", disabled=not confirmed):
                    ok, count = get_database().delete_visitor_by_name(doomed)
                    if ok:
                        flash("success", f"Deleted '{doomed}' ({count} record(s)).")
                        refresh_and_rerun()
                    else:
                        st.error("Delete failed.")

with tab_events:
    st.subheader("Intrusion / visit events")
    c1, c2, c3 = st.columns([1, 1, 1])
    days = c1.number_input("Days back", min_value=1, max_value=90, value=7, step=1)
    status_filter = c2.selectbox("Status", ["All", "open", "known", "ignored", "closed"], index=0)
    limit = c3.selectbox("Rows", [200, 500, 1000, 2000], index=1)

    end = datetime.now(timezone.utc)
    start = end - timedelta(days=int(days))
    try:
        events = load_events(start.isoformat(), end.isoformat(), int(limit))
    except Exception as exc:  # noqa: BLE001
        st.error("Cannot load intrusion_events.")
        st.code(str(exc))
        events = pd.DataFrame()

    if not events.empty and status_filter != "All" and "status" in events.columns:
        events = events[events["status"] == status_filter]

    if events.empty:
        st.info("No events in this window.")
    else:
        name_map = {str(r["id"]): r["name"] for _, r in visitors.iterrows()} if not visitors.empty else {}
        total = len(events)
        known_count = int((events.get("status") == "known").sum()) if "status" in events else 0
        open_count = int((events.get("status") == "open").sum()) if "status" in events else 0
        ignored_count = int((events.get("status") == "ignored").sum()) if "status" in events else 0
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Events", total)
        d2.metric("Open/Stranger", open_count)
        d3.metric("Known", known_count)
        d4.metric("Ignored", ignored_count)

        view = pd.DataFrame(
            {
                "First seen": to_local(events.get("first_detected_at", events.get("created_at"))),
                "Last seen": to_local(events.get("last_detected_at", events.get("created_at"))),
                "Status": events.get("status", ""),
                "Recognition": events.get("recognition_status", ""),
                "Person": events.get("known_person_id", pd.Series(dtype=str)).map(lambda x: name_map.get(str(x), "—" if not x else str(x)[:8])),
                "Confidence": pd.to_numeric(events.get("confidence"), errors="coerce").round(4),
                "Tracking": events.get("tracking_key", ""),
                "Event ID": events.get("event_id", ""),
            }
        )
        st.dataframe(view, hide_index=True, width="stretch")

with tab_reviews:
    st.subheader("Telegram event reviews")
    try:
        reviews = load_event_reviews(200)
    except Exception as exc:  # noqa: BLE001
        st.error("Cannot load event_reviews.")
        st.code(str(exc))
        reviews = pd.DataFrame()
    if reviews.empty:
        st.info("No reviews yet. Stranger alerts with buttons will create reviews when you tap Known/Ignore/Still a stranger.")
    else:
        name_map = {str(r["id"]): r["name"] for _, r in visitors.iterrows()} if not visitors.empty else {}
        view = pd.DataFrame(
            {
                "Time": to_local(reviews.get("created_at")),
                "Action": reviews.get("action", ""),
                "Event": reviews.get("event_id", "").astype(str).str.slice(0, 8),
                "Person": reviews.get("known_person_id", pd.Series(dtype=str)).map(lambda x: name_map.get(str(x), "—" if not x else str(x)[:8])),
                "Telegram ID": reviews.get("telegram_id", ""),
                "Note": reviews.get("note", ""),
            }
        )
        st.dataframe(view, hide_index=True, width="stretch")

with tab_storage:
    st.subheader("Stored face images")
    if storage.empty:
        st.info("The bucket is empty.")
    else:
        st.caption(f"{len(storage)} object(s), {storage['size_kb'].sum() / 1024:.2f} MB total.")
        if orphans:
            st.warning(f"{orphans} object(s) are not referenced by any known person image_url (some may be event snapshots).")
        view = pd.DataFrame(
            {
                "Object": storage["object"],
                "Size (KB)": storage["size_kb"],
                "Linked to known person": [o in referenced for o in storage["object"]],
            }
        )
        st.dataframe(view, hide_index=True, width="stretch")

with tab_tunnel:
    st.subheader("Cloudflare Tunnel")
    info = cf_tunnel.status()
    t1, t2, t3 = st.columns(3)
    t1.metric("cloudflared", "Installed" if info.get("installed") else "Missing")
    t2.metric("Tunnel", "Running" if info.get("running") else "Stopped")
    t3.metric("Mode", "Named" if info.get("logged_in") and info.get("named_tunnel") else "Quick test")
    if not info.get("installed"):
        st.error("`cloudflared.exe` not found at `tools/bin/cloudflared.exe`.")
    elif info.get("running") and info.get("url"):
        st.success("Tunnel is live:")
        st.code(info["url"], language=None)
        st.link_button("Open public URL", info["url"])
        st.warning("Quick tunnels are public/unauthenticated. Protect named tunnels with Cloudflare Access.")
    elif info.get("running"):
        st.info("Tunnel starting...")
    else:
        st.info("No tunnel running.")

    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("🚀 Start quick tunnel", disabled=(not info.get("installed")) or info.get("running")):
            ok, message = cf_tunnel.start_quick()
            flash("success" if ok else "error", message)
            st.rerun()
    with b2:
        if st.button("🔒 Start named tunnel", disabled=(not info.get("installed")) or info.get("running") or not info.get("logged_in")):
            ok, message = cf_tunnel.start_named()
            flash("success" if ok else "error", message)
            st.rerun()
    with b3:
        if st.button("⏹ Stop tunnel", disabled=not info.get("running")):
            ok, message = cf_tunnel.stop()
            flash("success" if ok else "error", message)
            st.rerun()
    with st.expander("Tunnel log", expanded=bool(info.get("running"))):
        st.code(cf_tunnel.log_tail(40) or "No log yet.", language=None)