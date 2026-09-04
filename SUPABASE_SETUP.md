# Supabase Setup Guide

## 1. Create a Supabase project

1. Go to [supabase.com](https://supabase.com) and sign in
2. Click **New project**
3. Choose a name (e.g. `alzcare`), set a strong database password, pick a region
4. Wait ~2 minutes for provisioning

---

## 2. Get your connection details

Go to **Project Settings → Database** and find:

| Setting | Where to find it |
|---|---|
| Project reference ID | Settings → General → Reference ID |
| Database password | The one you set at creation |
| Region | e.g. `ap-south-1` for Mumbai |

---

## 3. Fill in your `.env`

Open `backend/.env` and replace the placeholders:

```env
# Transaction pooler (recommended)
DATABASE_URL=postgresql://postgres.<your-project-ref>:<your-db-password>@aws-0-<region>.pooler.supabase.com:6543/postgres

# Example for Mumbai region, project ref = abcdefghijkl, password = MyPass123
DATABASE_URL=postgresql://postgres.abcdefghijkl:MyPass123@aws-0-ap-south-1.pooler.supabase.com:6543/postgres

SUPABASE_URL=https://abcdefghijkl.supabase.co
SUPABASE_ANON_KEY=eyJhbG...   # Settings → API → anon public
SUPABASE_SERVICE_KEY=eyJhbG... # Settings → API → service_role secret
```

> The pooler host and user can be copied directly from
> **Project Settings → Database → Connection pooling → Transaction mode**

---

## 4. Run the backend (creates all tables automatically)

```powershell
cd c:\Users\hp\Desktop\alz\backend
pip install -r requirements.txt
uvicorn backend.main:app --reload
```

SQLAlchemy calls `Base.metadata.create_all()` on startup, which creates every
table in your Supabase database automatically. You don't need to write any SQL.

---

## 5. Verify

Open `http://localhost:8000/api/health` — you should see:
```json
{ "status": "ok", "database": "connected" }
```

You can also check **Supabase Dashboard → Table Editor** and see all tables
(`users`, `patient_profiles`, `patient_visits`, etc.) created there.

---

## Notes

- **Row Level Security (RLS)** — Supabase enables RLS on tables by default.
  Since we connect via SQLAlchemy with the database password (not the anon key),
  RLS is bypassed. This is fine for a server-side API.
  If you later add Supabase's JS client on the frontend to query directly,
  you'll need to add RLS policies.

- **Connection limit** — the free Supabase tier allows up to 60 direct
  connections. Using the transaction pooler (port 6543) means your app only
  uses 1–2 actual connections regardless of how many FastAPI workers are running.

- **File storage** — MRI scan uploads are stored locally in `backend/uploads/`.
  For production, replace this with Supabase Storage:
  `supabase.storage.from_("mri-scans").upload(...)`.
