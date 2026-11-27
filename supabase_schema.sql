-- ============================================================
-- MindPulse Supabase Schema (Run in Supabase SQL Editor)
-- ============================================================

-- TABLE 1: users
CREATE TABLE IF NOT EXISTS users (
    id              UUID DEFAULT gen_random_uuid() PRIMARY KEY,
    firebase_uid    TEXT UNIQUE NOT NULL,
    email           TEXT,
    display_name    TEXT,
    photo_url       TEXT,
    auth_provider   TEXT DEFAULT 'email',
    is_guest        BOOLEAN DEFAULT FALSE,
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    last_login_at   TIMESTAMPTZ DEFAULT NOW(),
    total_analyses  INTEGER DEFAULT 0,
    total_sessions  INTEGER DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_users_firebase_uid ON users(firebase_uid);

-- TABLE 2: analysis_history
CREATE TABLE IF NOT EXISTS analysis_history (
    id              UUID DEFAULT gen_random_uuid() PRIMARY KEY,
    user_uid        TEXT NOT NULL REFERENCES users(firebase_uid),
    input_text      TEXT NOT NULL,
    predicted_label TEXT NOT NULL,
    confidence      REAL NOT NULL,
    sentiment       TEXT,
    risk_level      TEXT,
    is_sarcastic    BOOLEAN DEFAULT FALSE,
    depression_level TEXT,
    anxiety_level   TEXT,
    stress_level    TEXT,
    all_scores      JSONB,
    keyword_flags   JSONB,
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_analysis_user ON analysis_history(user_uid);
CREATE INDEX IF NOT EXISTS idx_analysis_date ON analysis_history(created_at);

-- TABLE 3: chat_sessions
CREATE TABLE IF NOT EXISTS chat_sessions (
    id              UUID DEFAULT gen_random_uuid() PRIMARY KEY,
    session_id      TEXT UNIQUE NOT NULL,
    user_uid        TEXT NOT NULL REFERENCES users(firebase_uid),
    started_at      TIMESTAMPTZ DEFAULT NOW(),
    ended_at        TIMESTAMPTZ,
    crisis_flagged  BOOLEAN DEFAULT FALSE,
    report_json     JSONB,
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_sessions_user ON chat_sessions(user_uid);
CREATE INDEX IF NOT EXISTS idx_sessions_session_id ON chat_sessions(session_id);

-- TABLE 4: chat_messages
CREATE TABLE IF NOT EXISTS chat_messages (
    id              UUID DEFAULT gen_random_uuid() PRIMARY KEY,
    session_id      TEXT NOT NULL REFERENCES chat_sessions(session_id),
    msg_index       INTEGER NOT NULL,
    role            TEXT NOT NULL CHECK (role IN ('user', 'bot')),
    text            TEXT NOT NULL,
    timestamp       TIMESTAMPTZ DEFAULT NOW(),
    analysis_json   JSONB
);

CREATE INDEX IF NOT EXISTS idx_messages_session ON chat_messages(session_id);

-- Row Level Security (service_role key bypasses RLS on backend)
ALTER TABLE users ENABLE ROW LEVEL SECURITY;
ALTER TABLE analysis_history ENABLE ROW LEVEL SECURITY;
ALTER TABLE chat_sessions ENABLE ROW LEVEL SECURITY;
ALTER TABLE chat_messages ENABLE ROW LEVEL SECURITY;

-- Counter RPC Functions
CREATE OR REPLACE FUNCTION increment_analyses(uid TEXT)
RETURNS VOID AS $$
BEGIN
    UPDATE users SET total_analyses = COALESCE(total_analyses, 0) + 1 WHERE firebase_uid = uid;
END;
$$ LANGUAGE plpgsql;

CREATE OR REPLACE FUNCTION increment_sessions(uid TEXT)
RETURNS VOID AS $$
BEGIN
    UPDATE users SET total_sessions = COALESCE(total_sessions, 0) + 1 WHERE firebase_uid = uid;
END;
$$ LANGUAGE plpgsql;

