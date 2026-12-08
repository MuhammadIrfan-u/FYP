# Player training-plan RAG

Player name -> match stats -> weak areas -> passages from the coaching PDFs -> training plan.
It uses only the player tables and the knowledge set, not any video-model output.

## Setup
1. Supabase: create the `players` and `player_match_stats` tables (columns below) and fill them
   with real player data. If they cannot be read, the page shows a warning and an empty list.
2. Build the embeddings: `..\venv\Scripts\python plan_ingest.py`
3. Start the backend and frontend; open the **Training Plans** tab.

CLI: `..\venv\Scripts\python planner.py "Ayaan Malik"`

## Tables
- `players`: id, name, position
- `player_match_stats`: player_id, match_date, minutes, passes_attempted, passes_completed, shots,
  shots_on_target, goals, dribbles_attempted, dribbles_successful, tackles_attempted, tackles_won,
  interceptions, ball_losses

## Notes
- `backend/tests/fixtures/players_seed.json` is a fictional squad used only by the tests.
- Benchmarks in `player_analysis.py` are project conventions, not measured league norms.
- Knowledge set: FIFA Training Centre session plans from fifatrainingcentre.com (check FIFA's
  terms before redistributing them). Fitness, pressing, chance creation and
  goalkeeping are not tracked.
- Add a PDF to `knowledge_base/`, list it in `DOCUMENT_AREAS` (`plan_config.py`), rebuild.
