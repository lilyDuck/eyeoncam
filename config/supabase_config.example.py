# ============================================
#  SUPABASE CONFIGURATION (EXAMPLE)
#  EYEONCAM - Smart Surveillance System
# ============================================
#  Copy this file to config/supabase_config.py and fill in your values.
#  config/supabase_config.py is git-ignored; this example is safe to commit.
# ============================================

import os

# Supabase project URL and service-role / secret key.
SUPABASE_URL = "https://YOUR_PROJECT_REF.supabase.co"
SUPABASE_KEY = "sb_secret_YOUR_SERVICE_ROLE_KEY"

# Supabase Storage bucket for face images.
STORAGE_BUCKET = "visitor-faces"

# Owner = Supabase Auth user UUID (auth.users.id).
# You can also set the EYEONCAM_OWNER_ID environment variable.
OWNER_ID = os.getenv("EYEONCAM_OWNER_ID", "YOUR_AUTH_USER_UUID")
DEFAULT_CAMERA_NAME = os.getenv("EYEONCAM_CAMERA_NAME", "Front Door Camera")

# Table names used by the v2 schema.
VISITORS_TABLE = "known_person"
DETECTION_TABLE = "intrusion_events"
