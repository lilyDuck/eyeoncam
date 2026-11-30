-- =====================================================================
-- EYEONCAM v2 - FULL DATABASE SETUP / RESET
-- Supabase PostgreSQL (public schema)
--
-- ⚠ DESTRUCTIVE: drops and recreates every EYEONCAM table below.
--   Face rows and event history will be lost. Supabase Storage objects
--   are NOT deleted. Take a backup first if you need the old data.
--
-- This file is 100% SQL (comments only). Paste the whole file into the
-- Supabase SQL Editor and run it once. It is safe to re-run.
--
-- What it fixes vs. the earlier applied schema:
--   - visitor_face_embeddings.embedding is vector(1024)
--     (current ArcFace model, models/arcface_metadata.json output_dim=1024)
--   - known_person.image_url exists
--   - visitor_face_embeddings.image_url exists
--   - telegram_link_codes.expires_at exists
--   - composite "on delete set null" only nulls known_person_id (PG15+)
--   - index on intrusion_events.known_person_id (not a typo column)
--   - match_known_person RPC rebuilt for vector(1024)
-- =====================================================================

begin;

-- ---------------------------------------------------------------------
-- 0. Extensions
-- ---------------------------------------------------------------------
create extension if not exists pgcrypto with schema extensions;
create extension if not exists vector   with schema extensions;

-- This schema uses ON DELETE SET NULL (column_list), added in PG15.
do $$
begin
  if current_setting('server_version_num')::int < 150000 then
    raise exception 'EYEONCAM v2 requires PostgreSQL 15 or newer (found %)',
      current_setting('server_version');
  end if;
end $$;

-- ---------------------------------------------------------------------
-- 1. Drop the similarity RPC (any old signature/dimension)
-- ---------------------------------------------------------------------
do $$
declare
  r record;
begin
  for r in
    select p.oid, p.proname
    from pg_proc p
    join pg_namespace n on n.oid = p.pronamespace
    where n.nspname = 'public'
      and p.proname = 'match_known_person'
  loop
    execute format(
      'drop function if exists public.%I(%s)',
      r.proname,
      pg_get_function_identity_arguments(r.oid)
    );
  end loop;
end $$;

-- ---------------------------------------------------------------------
-- 2. Drop EYEONCAM tables (children first)
-- ---------------------------------------------------------------------
drop table if exists public.event_reviews           cascade;
drop table if exists public.telegram_alerts         cascade;
drop table if exists public.intrusion_events        cascade;
drop table if exists public.visitor_face_embeddings cascade;
drop table if exists public.known_person            cascade;
drop table if exists public.cameras                 cascade;
drop table if exists public.telegram_link_codes     cascade;
drop table if exists public.telegram_users          cascade;

-- Legacy tables from the old application version
drop table if exists public.detection_logs          cascade;
drop table if exists public.visitors                cascade;

-- Optional old names from earlier drafts
drop table if exists public.known_people            cascade;
drop table if exists public.events                  cascade;
drop table if exists public.telegram_links          cascade;
drop table if exists public.people                  cascade;

-- ---------------------------------------------------------------------
-- 3. Telegram link codes (auth.users 1 --- 0..* telegram_link_codes)
-- ---------------------------------------------------------------------
create table public.telegram_link_codes (
  code_hash   text        primary key,
  user_id     uuid        not null references auth.users(id) on delete cascade,
  created_at  timestamptz not null default now(),
  expires_at  timestamptz
);

-- ---------------------------------------------------------------------
-- 4. Telegram users (one Telegram account linked to one owner)
-- ---------------------------------------------------------------------
create table public.telegram_users (
  telegram_id bigint      primary key,
  user_id     uuid        not null unique references auth.users(id) on delete cascade,
  username    text,
  linked_at   timestamptz not null default now(),

  unique (telegram_id, user_id)
);

-- ---------------------------------------------------------------------
-- 5. Cameras
-- ---------------------------------------------------------------------
create table public.cameras (
  id          uuid        primary key default gen_random_uuid(),
  owner_id    uuid        not null references auth.users(id) on delete cascade,
  name        text        not null,
  created_at  timestamptz not null default now(),

  unique (id, owner_id)
);

-- ---------------------------------------------------------------------
-- 6. Known person (enrolled face owner record)
-- ---------------------------------------------------------------------
create table public.known_person (
  id                uuid        primary key default gen_random_uuid(),
  owner_id          uuid        not null references auth.users(id) on delete cascade,
  known_person_name text        not null,
  image_url         text,
  created_at        timestamptz not null default now(),

  unique (id, owner_id)
);

-- ---------------------------------------------------------------------
-- 7. Visitor face embeddings (known_person 1 --- 0..* embeddings)
--    VECTOR(1024) matches the current ArcFace ONNX output.
-- ---------------------------------------------------------------------
create table public.visitor_face_embeddings (
  id          uuid          primary key default gen_random_uuid(),
  owner_id    uuid          not null references auth.users(id) on delete cascade,
  visitor_id  uuid          not null,
  embedding   vector(1024)  not null,
  model_name  text          not null default 'arcface_resnetv2_50_1024',
  image_url   text,
  created_at  timestamptz   not null default now(),

  foreign key (visitor_id, owner_id)
    references public.known_person(id, owner_id)
    on delete cascade
);

-- ---------------------------------------------------------------------
-- 8. Intrusion / visit events (one row per visit/tracking_key)
--    known_person_id NULL => stranger/unknown.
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

  image_path                   text,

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

  -- PG15+: only null the person column, keep NOT NULL user_id.
  foreign key (known_person_id, user_id)
    references public.known_person(id, owner_id)
    on delete set null (known_person_id),

  unique (event_id, user_id),
  check (last_detected_at >= first_detected_at)
);

-- ---------------------------------------------------------------------
-- 9. Telegram alerts (message sent for an event)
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
-- 10. Event reviews (Telegram confirm-as-known / ignore actions)
-- ---------------------------------------------------------------------
create table public.event_reviews (
  id              uuid        primary key default gen_random_uuid(),
  event_id        uuid        not null,
  user_id         uuid        not null,
  telegram_id     bigint      not null,
  action          text        not null
    check (action in ('known_person', 'ignore', 'still_stranger', 'add_person')),
  known_person_id uuid,
  note            text,
  created_at      timestamptz not null default now(),

  foreign key (event_id, user_id)
    references public.intrusion_events(event_id, user_id)
    on delete cascade,

  foreign key (telegram_id, user_id)
    references public.telegram_users(telegram_id, user_id)
    on delete cascade,

  -- PG15+: only null the person column, keep NOT NULL user_id.
  foreign key (known_person_id, user_id)
    references public.known_person(id, owner_id)
    on delete set null (known_person_id)
);

-- ---------------------------------------------------------------------
-- 11. Indexes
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

-- HNSW cosine index for vector(1024)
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
-- 12. Similarity search RPC (cosine, vector(1024))
-- ---------------------------------------------------------------------
create or replace function public.match_known_person(
  query_embedding  vector(1024),
  match_owner      uuid,
  match_model_name text    default null,
  match_threshold  float   default 0.45,
  match_count      int     default 1
)
returns table (
  person_id    uuid,
  person_name  text,
  embedding_id uuid,
  similarity   float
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
-- 13. Row Level Security (service_role bypasses RLS)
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
-- 14. Privileges
-- ---------------------------------------------------------------------
grant usage on schema public to authenticated;

grant select, insert, update, delete on all tables in schema public to authenticated;
grant execute on function public.match_known_person(vector(1024), uuid, text, float, int) to authenticated;

grant all on all tables in schema public to service_role;
grant all on all functions in schema public to service_role;
grant all on all sequences in schema public to service_role;

-- ---------------------------------------------------------------------
-- 15. Storage bucket (public, matches backend/database.py get_public_url)
-- ---------------------------------------------------------------------
insert into storage.buckets (id, name, public)
values ('visitor-faces', 'visitor-faces', true)
on conflict (id) do update set public = excluded.public;

-- ---------------------------------------------------------------------
-- 16. Single-owner bootstrap: seed default camera for the first auth user
--     (the app also creates it on start if missing)
-- ---------------------------------------------------------------------
do $$
declare
  uid uuid;
begin
  select u.id into uid
  from auth.users u
  order by u.created_at asc
  limit 1;

  if uid is not null then
    insert into public.cameras (owner_id, name)
    select uid, 'Front Door Camera'
    where not exists (
      select 1
      from public.cameras c
      where c.owner_id = uid
        and c.name = 'Front Door Camera'
    );
  end if;
end $$;

notify pgrst, 'reload schema';

commit;

-- =====================================================================
-- 17. VERIFICATION (read-only, runs after commit)
--     Expected: embedding = vector(1024), the new columns exist,
--     and the 8 EYEONCAM tables are present.
-- =====================================================================
select
  c.relname  as table_name,
  a.attname  as column_name,
  format_type(a.atttypid, a.atttypmod) as data_type
from pg_attribute a
join pg_class c      on c.oid = a.attrelid
join pg_namespace n  on n.oid = c.relnamespace
where n.nspname = 'public'
  and c.relkind = 'r'
  and c.relname in (
    'cameras',
    'known_person',
    'visitor_face_embeddings',
    'intrusion_events',
    'telegram_users',
    'telegram_link_codes',
    'telegram_alerts',
    'event_reviews'
  )
  and a.attnum > 0
  and not a.attisdropped
order by c.relname, a.attnum;
