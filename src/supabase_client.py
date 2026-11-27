import os
from dotenv import load_dotenv
from supabase import create_client

# Load backend/.env reliably regardless of current working directory
_backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(_backend_dir, ".env"), override=True)
load_dotenv()

_supabase = None


def is_supabase_configured() -> bool:
    """Return True if SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY are set."""
    url = os.getenv("SUPABASE_URL", "").strip()
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    return bool(url and key)


def get_supabase():
    """Lazy-init Supabase client using service role key."""
    global _supabase
    if _supabase is None:
        url = os.getenv("SUPABASE_URL", "").strip()
        key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
        if not url or not key:
            raise RuntimeError("SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY must be set in .env")
        _supabase = create_client(url, key)
    return _supabase

