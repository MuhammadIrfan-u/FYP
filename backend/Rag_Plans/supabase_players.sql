-- Player tables and FICTIONAL demo data for the training-plan RAG.
-- Run once in the Supabase SQL Editor. Safe to run again.

create table if not exists public.players (
  id uuid primary key,
  name text not null unique,
  position text not null check (position in ('Forward','Winger','Midfielder','Defender'))
);

create table if not exists public.player_match_stats (
  player_id uuid not null references public.players(id) on delete cascade,
  match_date date not null,
  minutes int not null default 0 check (minutes >= 0),
  passes_attempted int not null default 0 check (passes_attempted >= 0),
  passes_completed int not null default 0 check (passes_completed >= 0),
  shots int not null default 0 check (shots >= 0),
  shots_on_target int not null default 0 check (shots_on_target >= 0),
  goals int not null default 0 check (goals >= 0),
  dribbles_attempted int not null default 0 check (dribbles_attempted >= 0),
  dribbles_successful int not null default 0 check (dribbles_successful >= 0),
  tackles_attempted int not null default 0 check (tackles_attempted >= 0),
  tackles_won int not null default 0 check (tackles_won >= 0),
  interceptions int not null default 0 check (interceptions >= 0),
  ball_losses int not null default 0 check (ball_losses >= 0),
  primary key (player_id, match_date)
);

-- Read-only through the API; there is deliberately no insert/update/delete policy.
alter table public.players enable row level security;
drop policy if exists "Anyone can read" on public.players;
create policy "Anyone can read" on public.players for select to anon, authenticated using (true);
grant select on public.players to anon, authenticated;
alter table public.player_match_stats enable row level security;
drop policy if exists "Anyone can read" on public.player_match_stats;
create policy "Anyone can read" on public.player_match_stats for select to anon, authenticated using (true);
grant select on public.player_match_stats to anon, authenticated;

insert into public.players (id, name, position) values
  ('0e4a3571-a3a0-5d86-952a-e5293293b00d', 'Ayaan Malik', 'Forward'),
  ('87bf28fa-38ca-55a4-b21b-0abb419ce034', 'Bilal Ahmed', 'Winger'),
  ('a02309f4-b5a8-5576-8b50-7eddc02aeb65', 'Daniyal Khan', 'Midfielder'),
  ('2c8f219e-5c07-544a-805c-771fefd7b27c', 'Hassan Raza', 'Midfielder'),
  ('78aeb605-edc3-5e36-a270-8f6413e113b0', 'Usman Tariq', 'Defender'),
  ('68492c17-c672-5d79-85b9-802263498e7a', 'Zain Abbas', 'Defender'),
  ('b37f0359-46f9-5008-83d8-534c5ed62d47', 'Faris Iqbal', 'Winger'),
  ('ae54be0a-47ec-54d3-a882-2574a696bd2c', 'Saad Nadeem', 'Forward')
on conflict do nothing;

insert into public.player_match_stats (player_id, match_date, minutes, passes_attempted, passes_completed, shots, shots_on_target, goals, dribbles_attempted, dribbles_successful, tackles_attempted, tackles_won, interceptions, ball_losses) values
  ('0e4a3571-a3a0-5d86-952a-e5293293b00d', '2026-10-03', 90, 33, 24, 4, 1, 0, 4, 2, 1, 0, 0, 13),
  ('0e4a3571-a3a0-5d86-952a-e5293293b00d', '2026-10-10', 90, 29, 22, 4, 1, 1, 4, 2, 1, 0, 1, 11),
  ('0e4a3571-a3a0-5d86-952a-e5293293b00d', '2026-10-17', 70, 23, 18, 3, 1, 1, 4, 2, 1, 0, 0, 11),
  ('0e4a3571-a3a0-5d86-952a-e5293293b00d', '2026-10-24', 62, 21, 17, 2, 1, 0, 3, 2, 1, 0, 0, 11),
  ('0e4a3571-a3a0-5d86-952a-e5293293b00d', '2026-10-31', 78, 20, 16, 4, 1, 0, 5, 3, 1, 0, 0, 12),
  ('0e4a3571-a3a0-5d86-952a-e5293293b00d', '2026-11-07', 90, 31, 26, 4, 1, 0, 5, 3, 1, 0, 0, 12),
  ('87bf28fa-38ca-55a4-b21b-0abb419ce034', '2026-10-03', 62, 21, 16, 2, 1, 0, 7, 3, 1, 0, 0, 12),
  ('87bf28fa-38ca-55a4-b21b-0abb419ce034', '2026-10-10', 78, 35, 25, 2, 1, 0, 7, 3, 1, 0, 1, 17),
  ('87bf28fa-38ca-55a4-b21b-0abb419ce034', '2026-10-17', 90, 37, 28, 3, 1, 1, 9, 4, 2, 1, 1, 20),
  ('87bf28fa-38ca-55a4-b21b-0abb419ce034', '2026-10-24', 90, 30, 21, 3, 1, 1, 9, 4, 1, 0, 1, 18),
  ('87bf28fa-38ca-55a4-b21b-0abb419ce034', '2026-10-31', 62, 21, 15, 2, 1, 0, 6, 2, 1, 0, 0, 12),
  ('87bf28fa-38ca-55a4-b21b-0abb419ce034', '2026-11-07', 62, 20, 14, 1, 0, 0, 7, 3, 1, 1, 1, 14),
  ('a02309f4-b5a8-5576-8b50-7eddc02aeb65', '2026-10-03', 90, 62, 49, 2, 1, 0, 4, 3, 3, 2, 1, 12),
  ('a02309f4-b5a8-5576-8b50-7eddc02aeb65', '2026-10-10', 78, 59, 41, 1, 1, 1, 3, 2, 3, 2, 1, 11),
  ('a02309f4-b5a8-5576-8b50-7eddc02aeb65', '2026-10-17', 62, 51, 37, 1, 0, 0, 3, 2, 2, 1, 1, 9),
  ('a02309f4-b5a8-5576-8b50-7eddc02aeb65', '2026-10-24', 62, 40, 32, 1, 0, 0, 3, 2, 2, 1, 1, 7),
  ('a02309f4-b5a8-5576-8b50-7eddc02aeb65', '2026-10-31', 62, 41, 29, 1, 0, 0, 3, 2, 3, 2, 1, 10),
  ('a02309f4-b5a8-5576-8b50-7eddc02aeb65', '2026-11-07', 78, 57, 48, 1, 1, 1, 4, 2, 3, 2, 1, 13),
  ('2c8f219e-5c07-544a-805c-771fefd7b27c', '2026-10-03', 90, 47, 42, 1, 0, 0, 3, 1, 3, 2, 2, 10),
  ('2c8f219e-5c07-544a-805c-771fefd7b27c', '2026-10-10', 70, 44, 35, 1, 0, 0, 2, 1, 2, 1, 2, 6),
  ('2c8f219e-5c07-544a-805c-771fefd7b27c', '2026-10-17', 78, 53, 46, 1, 0, 0, 2, 1, 3, 2, 1, 6),
  ('2c8f219e-5c07-544a-805c-771fefd7b27c', '2026-10-24', 90, 58, 52, 1, 0, 0, 3, 1, 3, 2, 2, 9),
  ('2c8f219e-5c07-544a-805c-771fefd7b27c', '2026-10-31', 78, 50, 48, 1, 0, 0, 3, 1, 3, 2, 2, 7),
  ('2c8f219e-5c07-544a-805c-771fefd7b27c', '2026-11-07', 90, 48, 46, 1, 0, 0, 2, 1, 3, 2, 2, 10),
  ('78aeb605-edc3-5e36-a270-8f6413e113b0', '2026-10-03', 78, 37, 30, 0, 0, 0, 1, 1, 3, 2, 1, 9),
  ('78aeb605-edc3-5e36-a270-8f6413e113b0', '2026-10-10', 90, 45, 33, 0, 0, 0, 1, 1, 4, 2, 1, 13),
  ('78aeb605-edc3-5e36-a270-8f6413e113b0', '2026-10-17', 90, 57, 40, 0, 0, 0, 1, 1, 3, 2, 1, 11),
  ('78aeb605-edc3-5e36-a270-8f6413e113b0', '2026-10-24', 62, 37, 28, 0, 0, 0, 1, 1, 3, 2, 1, 7),
  ('78aeb605-edc3-5e36-a270-8f6413e113b0', '2026-10-31', 90, 44, 33, 0, 0, 0, 1, 1, 4, 2, 1, 13),
  ('78aeb605-edc3-5e36-a270-8f6413e113b0', '2026-11-07', 78, 49, 34, 0, 0, 0, 1, 1, 4, 2, 1, 9),
  ('68492c17-c672-5d79-85b9-802263498e7a', '2026-10-03', 90, 56, 46, 0, 0, 0, 1, 1, 4, 3, 2, 6),
  ('68492c17-c672-5d79-85b9-802263498e7a', '2026-10-10', 90, 55, 49, 0, 0, 0, 1, 1, 4, 3, 3, 6),
  ('68492c17-c672-5d79-85b9-802263498e7a', '2026-10-17', 90, 66, 58, 0, 0, 0, 1, 1, 4, 3, 2, 5),
  ('68492c17-c672-5d79-85b9-802263498e7a', '2026-10-24', 62, 44, 37, 0, 0, 0, 1, 1, 3, 2, 2, 3),
  ('68492c17-c672-5d79-85b9-802263498e7a', '2026-10-31', 90, 47, 44, 0, 0, 0, 1, 1, 5, 4, 2, 6),
  ('68492c17-c672-5d79-85b9-802263498e7a', '2026-11-07', 90, 51, 42, 0, 0, 0, 1, 1, 4, 3, 2, 6),
  ('b37f0359-46f9-5008-83d8-534c5ed62d47', '2026-10-03', 78, 22, 18, 2, 1, 0, 6, 4, 1, 0, 1, 13),
  ('b37f0359-46f9-5008-83d8-534c5ed62d47', '2026-10-10', 90, 28, 23, 3, 1, 0, 7, 4, 2, 1, 1, 15),
  ('b37f0359-46f9-5008-83d8-534c5ed62d47', '2026-10-17', 90, 35, 26, 3, 1, 1, 9, 5, 2, 1, 1, 14),
  ('b37f0359-46f9-5008-83d8-534c5ed62d47', '2026-10-24', 62, 22, 19, 2, 1, 0, 5, 3, 1, 1, 1, 10),
  ('b37f0359-46f9-5008-83d8-534c5ed62d47', '2026-10-31', 90, 28, 24, 3, 1, 0, 7, 4, 1, 0, 1, 14),
  ('b37f0359-46f9-5008-83d8-534c5ed62d47', '2026-11-07', 90, 28, 23, 3, 1, 1, 7, 4, 1, 0, 1, 13),
  ('ae54be0a-47ec-54d3-a882-2574a696bd2c', '2026-10-03', 78, 23, 15, 3, 2, 1, 4, 2, 1, 0, 0, 17),
  ('ae54be0a-47ec-54d3-a882-2574a696bd2c', '2026-10-10', 90, 20, 13, 3, 1, 0, 4, 1, 1, 0, 0, 16),
  ('ae54be0a-47ec-54d3-a882-2574a696bd2c', '2026-10-17', 90, 19, 14, 3, 1, 1, 4, 2, 1, 0, 0, 20),
  ('ae54be0a-47ec-54d3-a882-2574a696bd2c', '2026-10-24', 62, 13, 8, 2, 1, 0, 2, 1, 0, 0, 0, 10),
  ('ae54be0a-47ec-54d3-a882-2574a696bd2c', '2026-10-31', 62, 15, 11, 3, 2, 1, 2, 1, 0, 0, 0, 14),
  ('ae54be0a-47ec-54d3-a882-2574a696bd2c', '2026-11-07', 70, 16, 12, 2, 1, 1, 4, 2, 1, 0, 0, 13)
on conflict do nothing;

notify pgrst, 'reload schema';
