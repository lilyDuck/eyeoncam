-- =====================================================================
-- EYEONCAM v2 schema hotfix migration
-- Run this in Supabase SQL Editor AFTER the schema you already applied.
-- Fixes mismatches with the current app code:
--   - visitor_face_embeddings.embedding vector(512) -> vector(1024)
--   - adds known_person.image_url
--   - adds visitor_face_embeddings.image_url
--   - adds telegram_link_codes.expires_at
-- Safe when tables are empty (current state). If embeddings exist, back up first.
-- =====================================================================

begin;

-- 1) known_person.image_url
alter table public.known_person
  add column if not exists image_url text;

-- 2) visitor_face_embeddings.image_url
alter table public.visitor_face_embeddings
  add column if not exists image_url text;

-- 3) telegram_link_codes.expires_at
alter table public.telegram_link_codes
  add column if not exists expires_at timestamptz;

-- 4) embedding dimension 512 -> 1024
-- Drop HNSW index first (it depends on the column type/opclass).
drop index if exists public.idx_face_embeddings_vector;
drop index if exists public.idx_face_embeddings_vector_hnsw;

-- If there is existing data, this ALTER will fail if vectors aren't 1024-d.
-- Current EYEONCAM model requires 1024-d; re-enroll faces after migration.
alter table public.visitor_face_embeddings
  alter column embedding type vector(1024);

-- Recreate cosine HNSW index
create index if not exists idx_face_embeddings_vector_hnsw
  on public.visitor_face_embeddings
  using hnsw (embedding vector_cosine_ops);

-- 5) Optional: match RPC (1024-d) used by app/future features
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

grant execute on function public.match_known_person(vector(1024), uuid, text, float, int) to authenticated;
grant all on function public.match_known_person(vector(1024), uuid, text, float, int) to service_role;

notify pgrst, 'reload schema';

commit;