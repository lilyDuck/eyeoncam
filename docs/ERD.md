# EYEONCAM v2 - Database ERD

Target schema: `database/eyeoncam_schema_v2.sql` (Supabase / PostgreSQL `public`).
Embeddings are `vector(1024)` (current ArcFace model). `owner_id` / `user_id`
reference `auth.users.id`, and the composite FKs keep every row scoped to its owner.
`AUTH_USERS` is Supabase-managed. EYEONCAM references only its `id`, but it is
shown with `phone` because a Supabase auth user requires at least one identity
attribute (`email` or `phone`), and phone is the preferred identity for this model.
The recognition/matching logic never reads it.

```mermaid
erDiagram
    AUTH_USERS {
        uuid id PK
        text phone
    }

    TELEGRAM_LINK_CODES {
        text code_hash PK
        uuid user_id FK
        timestamptz created_at
        timestamptz expires_at
    }

    TELEGRAM_USERS {
        bigint telegram_id PK
        uuid user_id FK
        text username
        timestamptz linked_at
    }

    CAMERAS {
        uuid id PK
        uuid owner_id FK
        text name
        timestamptz created_at
    }

    KNOWN_PERSON {
        uuid id PK
        uuid owner_id FK
        text known_person_name
        text image_url
        timestamptz created_at
    }

    VISITOR_FACE_EMBEDDINGS {
        uuid id PK
        uuid owner_id FK
        uuid visitor_id FK
        vector_1024 embedding
        text model_name
        text image_url
        timestamptz created_at
    }

    INTRUSION_EVENTS {
        uuid event_id PK
        uuid user_id FK
        uuid camera_id FK
        text tracking_key
        uuid known_person_id FK
        text recognition_status
        numeric_6_5 confidence
        text image_path
        timestamptz first_detected_at
        timestamptz last_detected_at
        text status
        timestamptz telegram_photo_sent_at
        timestamptz telegram_followup_claimed_at
        timestamptz telegram_followup_sent_at
        timestamptz created_at
    }

    TELEGRAM_ALERTS {
        uuid id PK
        uuid event_id FK
        uuid user_id FK
        bigint telegram_id FK
        bigint message_id
        text kind
        timestamptz sent_at
    }

    EVENT_REVIEWS {
        uuid id PK
        uuid event_id FK
        uuid user_id FK
        bigint telegram_id FK
        text action
        uuid known_person_id FK
        text note
        timestamptz created_at
    }

    AUTH_USERS ||--o{ TELEGRAM_LINK_CODES : "issues"
    AUTH_USERS ||--|| TELEGRAM_USERS : "links"
    AUTH_USERS ||--o{ CAMERAS : "owns"
    AUTH_USERS ||--o{ KNOWN_PERSON : "owns"
    AUTH_USERS ||--o{ VISITOR_FACE_EMBEDDINGS : "owns"
    AUTH_USERS ||--o{ INTRUSION_EVENTS : "owns"
    AUTH_USERS ||--o{ TELEGRAM_ALERTS : "owns"
    AUTH_USERS ||--o{ EVENT_REVIEWS : "owns"

    KNOWN_PERSON ||--o{ VISITOR_FACE_EMBEDDINGS : "has"
    KNOWN_PERSON |o--o{ INTRUSION_EVENTS : "recognized as"
    KNOWN_PERSON |o--o{ EVENT_REVIEWS : "confirmed as"

    CAMERAS ||--o{ INTRUSION_EVENTS : "captures"

    INTRUSION_EVENTS ||--o{ TELEGRAM_ALERTS : "alerted via"
    INTRUSION_EVENTS ||--o{ EVENT_REVIEWS : "reviewed in"

    TELEGRAM_USERS ||--o{ TELEGRAM_ALERTS : "receives"
    TELEGRAM_USERS ||--o{ EVENT_REVIEWS : "acts on"
```

## Tables

| Table | Purpose |
|---|---|
| `auth.users` | Supabase-managed auth table. EYEONCAM references only `auth.users.id` as `owner_id` / `user_id`. It is shown with `phone` because a Supabase auth user needs at least one identity attribute (`email` or `phone`); the matching logic does not use it. |
| `telegram_link_codes` | Short-lived codes to link a Telegram account to an app account. |
| `telegram_users` | One linked Telegram account per owner (`telegram_id` PK, `user_id` unique). |
| `cameras` | Cameras owned by a user; composite `(id, owner_id)` is the FK target. |
| `known_person` | Enrolled/recognized people. `image_url` is the enrolled face image. |
| `visitor_face_embeddings` | ArcFace embeddings, `vector(1024)`, many per person. HNSW cosine index. |
| `intrusion_events` | One row per visit (`tracking_key`). `known_person_id` NULL = stranger. |
| `telegram_alerts` | Telegram messages sent for an event (buttons point back via `message_id`). |
| `event_reviews` | Telegram decisions: `known_person`, `ignore`, `still_stranger`, `add_person`. |

Cardinality notes:

- `AUTH_USERS ||--|| TELEGRAM_USERS`: `telegram_users.user_id` is `UNIQUE`.
- `KNOWN_PERSON |o--o{ INTRUSION_EVENTS` / `EVENT_REVIEWS`: nullable FKs, `ON DELETE SET NULL`.
- `VISITOR_FACE_EMBEDDINGS`, `INTRUSION_EVENTS`, `TELEGRAM_ALERTS`, `EVENT_REVIEWS`
  cascade with the owner (`ON DELETE CASCADE`).
- `cameras` and `known_person` composite unique keys `(id, owner_id)` exist so the
  child FKs cannot cross owners.

## Live database status

The live project currently has the earlier schema: `visitor_face_embeddings.embedding`
is `vector(512)`, and `known_person.image_url`, `visitor_face_embeddings.image_url`,
`telegram_link_codes.expires_at` are missing. Apply
`database/migrate_v2_fix.sql` before enrolling 1024-d faces.

> Diagram source: [`docs/erd.mmd`](erd.mmd)
