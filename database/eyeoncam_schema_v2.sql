-- =====================================================================
-- EYEONCAM v2 schema (revised for current EYEONCAM system)
-- Target: Supabase / PostgreSQL (public schema)
--
-- Changes vs previous draft:
--   - vector(512) -> vector(1024) to match current ArcFace model
--     (models/arcface_metadata.json: output_dim=1024)
--   - added known_person.image_url for enrolled face image
--   - added storage bucket setup for visitor-faces (public, matching
--     current backend/database.py get_public_url behavior)
--   - added optional single-owner bootstrap helper comment
--   - added match_known_person RPC for vector similarity search
--   - added RLS policies (service_role bypasses; authenticated owner)
--   - kept composite owner FKs for tenant integrity
--
-- WARNING: destructive. Drops/recreates EYEONCAM tables listed below.
-- Does NOT drop auth.users. Back up data first.
-- =====================================================================

begin;

-- ---------------------------------------------------------------------
-- 0. Extensions
-- ---------------------------------------------------------------------
create extension if not exists pgcrypto with schema extensions;
create extension if not exists vector   with schema extensions;

-- ---------------------------------------------------------------------
-- 1. Drop old/new EYEONCAM tables (children first)
-- ---------------------------------------------------------------------
drop table if exists public.event_reviews            cascade;
drop table if exists public.telegram_alerts          cascade;
drop table if exists public.intrusion_events         cascade;
drop table if exists public.visitor_face_embeddings  cascade;
drop table if exists public.known_person             cascade;
drop table if exists public.cameras                  cascade;
drop table if exists public.telegram_link_codes      cascade;
drop table if exists public.telegram_users           cascade;

-- Legacy tables from current system
drop table if exists public.detection_logs           cascade;
drop table if exists public.visitors                 cascade;

-- Optional old names seen in earlier drafts
drop table if exists public.known_people             cascade;
drop table if exists public.events                   cascade;
drop table if exists public.telegram_links           cascade;
drop table if exists public.people                  cascade;

-- ---------------------------------------------------------------------
-- 2. Telegram link codes (auth.users 1 --- 0..* telegram_link_codes)
-- ---------------------------------------------------------------------
create table public.telegram_link_codes (
  code_hash   text        primary key,
  user_id     uuid        not null references auth.users(id) on delete cascade,
  created_at  timestamptz not null default now(),
  expires_at  timestamptz
);

-- ---------------------------------------------------------------------
-- 3. Telegram users (one Telegram account linked to one EyeOnCam user)
-- ---------------------------------------------------------------------
create table public.telegram_users (
  telegram_id bigint      primary key,
  user_id     uuid        not null unique references auth.users(id) on delete cascade,
  username    text,
  linked_at   timestamptz not null default now(),

  unique (telegram_id, user_id)
);

-- ---------------------------------------------------------------------
-- 4. Cameras
-- ---------------------------------------------------------------------
create table public.cameras (
  id          uuid        primary key default gen_random_uuid(),
  owner_id    uuid        not null references auth.users(id) on delete cascade,
  name        text        not null,
  created_at  timestamptz not null default now(),

  unique (id, owner_id)
);

-- ---------------------------------------------------------------------
-- 5. Known person (registered/enrolled face owner record)
-- ---------------------------------------------------------------------
create table public.known_person (
  id                uuid        primary key default gen_random_uuid(),
  owner_id          uuid        not null references auth.users(id) on delete cascade,
  known_person_name text        not null,
  image_url         text,                 -- enrolled face image (Storage URL/path)
  created_at        timestamptz not null default now(),

  unique (id, owner_id)
);

-- ---------------------------------------------------------------------
-- 6. Visitor face embeddings (known_person 1 --- 0..* embeddings)
--    VECTOR(1024) matches current ArcFace ONNX output_dim=1024.
-- ---------------------------------------------------------------------
create table public.visitor_face_embeddings (
  id          uuid          primary key default gen_random_uuid(),
  owner_id    uuid          not null references auth.users(id) on delete cascade,
  visitor_id  uuid          not null,
  embedding   vector(1024)  not null,
  model_name  text          not null default 'arcface_resnetv2_50_1024',
  image_url   text,                    -- optional: image/crop used for this embedding
  created_at  timestamptz   not null default now(),

  foreign key (visitor_id, owner_id)
    references public.known_person(id, owner_id)
    on delete cascade
);

-- ---------------------------------------------------------------------
-- 7. Intrusion / detection events
--    known_person_id NULL => unknown/stranger event.
-- ---------------------------------------------------------------------
create table public.intrusion_events (
  event_id                     uuid        primary key default gen_random_uuid(),
  user_id                      uuid        not null references auth.users(id) on delete cascade,
  camera_id                    uuid        not null,
  tracking_key                 text,
  known_person_id              uuid,

  recognition_status           text        not null
    check (recognition_status in ('unknown', 'known', 'low_confidence', 'ignored', 'pending_review')),
  confidence                   numeric(6,5)
    check (confidence is null or (confidence >= 0 and confidence <= 1)),

  image_path                   text,       -- storage path/object key; avoid storing known-face snapshots by policy

  first_detected_at            timestamptz not null,
  last_detected_at             timestamptz not null,
  status                       text        not null
    check (status in ('open', 'known', 'ignored', 'closed')),

  telegram_photo_sent_at       timestamptz,
  telegram_followup_claimed_at timestamptz,
  telegram_followup_sent_at    timestamptz,

  created_at                   timestamptz not null default now(),

  foreign key (camera_id, user_id)
    references public.cameras(id, owner_id)
    on delete cascade,

  foreign key (known_person_id, user_id)
    references public.known_person(id, owner_id)
    on delete set null,

  unique (event_id, user_id),
  check (last_detected_at >= first_detected_at)
);

-- ---------------------------------------------------------------------
-- 8. Telegram alerts (message sent for an event)
-- ---------------------------------------------------------------------
create table public.telegram_alerts (
  id          uuid        primary key default gen_random_uuid(),
  event_id    uuid        not null,
  user_id     uuid        not null,
  telegram_id bigint      not null,
  message_id  bigint      not null,
  kind        text        not null check (kind in ('stranger_alert', 'followup', 'test', 'info')),
  sent_at     timestamptz not null default now(),

  foreign key (event_id, user_id)
    references public.intrusion_events(event_id, user_id)
    on delete cascade,

  foreign key (telegram_id, user_id)
    references public.telegram_users(telegram_id, user_id)
    on delete cascade,

  unique (telegram_id, message_id)
);

-- ---------------------------------------------------------------------
-- 9. Event reviews (Telegram confirm-as-known / ignore actions)
-- ---------------------------------------------------------------------
create table public.event_reviews (
  id              uuid        primary key default gen_random_uuid(),
  event_id        uuid        not null,
  user_id         uuid        not null,
  telegram_id     bigint      not null,
  action          text        not null check (action in ('known_person', 'ignore', 'still_stranger', 'add_person')),
  known_person_id uuid,
  note            text,
  created_at      timestamptz not null default now(),

  foreign key (event_id, user_id)
    references public.intrusion_events(event_id, user_id)
    on delete cascade,

  foreign key (telegram_id, user_id)
    references public.telegram_users(telegram_id, user_id)
    on delete cascade,

  foreign key (known_person_id, user_id)
    references public.known_person(id, owner_id)
    on delete set null
);

-- ---------------------------------------------------------------------
-- 10. Indexes
-- ---------------------------------------------------------------------
create index idx_telegram_link_codes_user      on public.telegram_link_codes (user_id);
create index idx_telegram_link_codes_expires   on public.telegram_link_codes (expires_at);
create index idx_telegram_users_user           on public.telegram_users (user_id);
create index idx_cameras_owner                 on public.cameras (owner_id);
create index idx_known_person_owner            on public.known_person (owner_id);
create index idx_known_person_owner_name       on public.known_person (owner_id, known_person_name);
create index idx_face_embeddings_owner         on public.visitor_face_embeddings (owner_id);
create index idx_face_embeddings_visitor       on public.visitor_face_embeddings (visitor_id);
create index idx_face_embeddings_model         on public.visitor_face_embeddings (model_name);

-- HNSW index for cosine similarity. Use vector_cosine_ops to match
-- current app behavior (cosine similarity / 1 - cosine distance).
create index idx_face_embeddings_vector_hnsw
  on public.visitor_face_embeddings
  using hnsw (embedding vector_cosine_ops);

create index idx_intrusion_events_user_time    on public.intrusion_events (user_id, first_detected_at desc);
create index idx_intrusion_events_camera       on public.intrusion_events (camera_id);
create index idx_intrusion_events_tracking     on public.intrusion_events (user_id, tracking_key, last_detected_at desc);
create index idx_intrusion_events_status       on public.intrusion_events (status);
create index idx_intrusion_events_recognized   on public.intrusion_events (known_person_id);
create index idx_telegram_alerts_event         on public.telegram_alerts (event_id);
create index idx_telegram_alerts_telegram      on public.telegram_alerts (telegram_id, sent_at desc);
create index idx_event_reviews_event           on public.event_reviews (event_id);
create index idx_event_reviews_telegram        on public.event_reviews (telegram_id, created_at desc);

-- ---------------------------------------------------------------------
-- 11. Similarity search RPC (optional but useful)
-- ---------------------------------------------------------------------
create or replace function public.match_known_person(
  query_embedding  vector(1024),
  match_owner      uuid,
  match_model_name text    default null,
  match_threshold  float   default 0.45,
  match_count      int     default 1
)
returns table (
  person_id   uuid,
  person_name text,
  embedding_id uuid,
  similarity  float
)
language sql
stable
set search_path = public, extensions
as $$
  select
    kp.id as person_id,
    kp.known_person_name as person_name,
    vfe.id as embedding_id,
    1 - (vfe.embedding <=> query_embedding) as similarity
  from public.visitor_face_embeddings vfe
  join public.known_person kp
    on kp.id = vfe.visitor_id
   and kp.owner_id = vfe.owner_id
  where vfe.owner_id = match_owner
    and (match_model_name is null or vfe.model_name = match_model_name)
    and 1 - (vfe.embedding <=> query_embedding) > match_threshold
  order by vfe.embedding <=> query_embedding
  limit greatest(match_count, 1);
$$;

-- ---------------------------------------------------------------------
-- 12. RLS (service_role bypasses; authenticated users see own rows)
-- ---------------------------------------------------------------------
alter table public.telegram_link_codes     enable row level security;
alter table public.telegram_users          enable row level security;
alter table public.cameras                 enable row level security;
alter table public.known_person            enable row level security;
alter table public.visitor_face_embeddings enable row level security;
alter table public.intrusion_events        enable row level security;
alter table public.telegram_alerts         enable row level security;
alter table public.event_reviews           enable row level security;

create policy telegram_link_codes_owner on public.telegram_link_codes
  for all to authenticated using (user_id = auth.uid()) with check (user_id = auth.uid());

create policy telegram_users_owner on public.telegram_users
  for all to authenticated using (user_id = auth.uid()) with check (user_id = auth.uid());

create policy cameras_owner on public.cameras
  for all to authenticated using (owner_id = auth.uid()) with check (owner_id = auth.uid());

create policy known_person_owner on public.known_person
  for all to authenticated using (owner_id = auth.uid()) with check (owner_id = auth.uid());

create policy visitor_face_embeddings_owner on public.visitor_face_embeddings
  for all to authenticated using (owner_id = auth.uid()) with check (owner_id = auth.uid());

create policy intrusion_events_owner on public.intrusion_events
  for all to authenticated using (user_id = auth.uid()) with check (user_id = auth.uid());

create policy telegram_alerts_owner on public.telegram_alerts
  for all to authenticated using (user_id = auth.uid()) with check (user_id = auth.uid());

create policy event_reviews_owner on public.event_reviews
  for all to authenticated using (user_id = auth.uid()) with check (user_id = auth.uid());

-- ---------------------------------------------------------------------
-- 13. Privileges
-- ---------------------------------------------------------------------
grant usage on schema public to authenticated;
grant select, insert, update, delete on all tables in schema public to authenticated;
grant execute on function public.match_known_person(vector(1024), uuid, text, float, int) to authenticated;

grant all on all tables in schema public to service_role;
grant all on all functions in schema public to service_role;
grant all on all sequences in schema public to service_role;

-- ---------------------------------------------------------------------
-- 14. Storage bucket (public to match current app behavior)
--     Current backend/database.py uses get_public_url().
--     If you switch to private+signed URLs, update app code accordingly.
-- ---------------------------------------------------------------------
insert into storage.buckets (id, name, public)
values ('visitor-faces', 'visitor-faces', true)
on conflict (id) do update set public = excluded.public;

-- Storage object policies for authenticated owners (optional; service_role bypasses).
-- Adjust if you use signed URLs/private bucket.
-- drop policy if exists "visitor_faces_read" on storage.objects;
-- create policy "visitor_faces_read" on storage.objects
--   for select to authenticated
--   using (bucket_id = 'visitor-faces');

notify pgrst, 'reload schema';

commit;

-- ---------------------------------------------------------------------
-- SINGLE-OWNER BOOTSTRAP NOTES (for current local/single-user EYEONCAM)
-- ---------------------------------------------------------------------
-- This schema requires auth.users rows. For a single local owner:
-- 1. Create/sign in a Supabase Auth user (Dashboard or Auth API).
-- 2. Store that user's UUID in app config/env as EYEONCAM_OWNER_ID.
-- 3. Seed a default camera:
--      insert into public.cameras (owner_id, name)
--      values ('<OWNER_UUID>', 'Front Door Camera');
-- 4. After linking Telegram, insert into telegram_users for that owner.
--
-- Because the model changed to 1024-d ArcFace, re-enroll known faces;
-- old embeddings are not compatible.
