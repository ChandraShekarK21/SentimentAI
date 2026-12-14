import os

APP_MODE = os.getenv(
    "SENTIMENTAI_MODE", "public"
).strip().lower()

ENABLE_HISTORY = APP_MODE == "local"