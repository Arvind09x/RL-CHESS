"""Offline duplicate-event regression checks; run with the bot bridge's Python.

No client is constructed, no credentials are read, and no games are started.
"""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bridge-dir", type=Path,
                        default=Path(__file__).resolve().parents[1] / "artifacts/lichess-bot")
    args = parser.parse_args()
    sys.path.insert(0, str(args.bridge_dir.resolve()))
    import lib.lichess_bot as bridge
    start_game = bridge.start_game

    class Pool:
        def __init__(self):
            self.jobs = []

        def apply_async(self, function, *, kwds, error_callback):
            # Save a snapshot as multiprocessing does; never execute a worker.
            self.jobs.append((function, dict(kwds), error_callback))

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    class DuplicateStartTests(unittest.TestCase):
        def setUp(self):
            self.pool, self.active, self.scheduled = Pool(), {}, set()

        def start(self, game_id):
            event = {"type": "gameStart", "game": {"id": game_id,
                     "opponent": {"username": "offline-fixture"}}}
            start_game(event, self.pool, {}, None, [], None, self.active, [],
                       scheduled_game_ids=self.scheduled)

        def test_duplicate_delivery_cannot_launch_a_second_worker(self):
            self.start("game-one")
            self.start("game-one")
            self.assertEqual(len(self.pool.jobs), 1)
            self.assertEqual(self.scheduled, {"game-one"})
            self.assertEqual(self.active, {"game-one": "offline-fixture"})

        def test_startup_resume_still_launches_its_first_worker(self):
            self.active["resumed-game"] = "offline-fixture"
            self.start("resumed-game")
            self.start("resumed-game")
            self.assertEqual(len(self.pool.jobs), 1)
            self.assertEqual(self.pool.jobs[0][1]["game_id"], "resumed-game")

        def test_finished_worker_can_be_scheduled_again_to_resume(self):
            self.start("resumed-game")
            self.scheduled.discard("resumed-game")
            self.active.pop("resumed-game")
            self.start("resumed-game")
            self.assertEqual(len(self.pool.jobs), 2)
            self.assertEqual(len(self.active), 1)

        def test_distinct_game_ids_are_not_mistaken_for_duplicates(self):
            self.start("game-one")
            self.start("game-two")
            self.assertEqual([job[1]["game_id"] for job in self.pool.jobs],
                             ["game-one", "game-two"])

        def test_coordinator_replay_does_not_free_an_active_slot(self):
            def start_event(game_id):
                return {"type": "gameStart", "game": {"id": game_id,
                        "opponent": {"username": "offline-fixture"}}}
            events = iter([start_event("game-one"), start_event("game-one"),
                           {"type": "local_game_done", "game": {"id": "game-one"}},
                           start_event("game-two"), {"type": "terminated"}])
            queue = SimpleNamespace(get=lambda: next(events), task_done=lambda: None)
            li = SimpleNamespace(get_ongoing_games=lambda: [
                {"gameId": "game-one", "speed": "rapid",
                 "opponent": {"username": "offline-fixture"}}])
            cfg = SimpleNamespace(challenge=SimpleNamespace(concurrency=1,
                    games_reserved_for_humans=0, online_block_list=[]),
                    quit_after_all_games_finish=False)
            seen_active = []
            matchmaker = SimpleNamespace(show_earliest_challenge_time=lambda: None,
                    accepted_challenge=lambda _: None, game_done=lambda: None,
                    challenge=lambda active, *_: seen_active.append(set(active)))
            with (patch.object(bridge, "stop", SimpleNamespace(terminated=False, restart=False)),
                  patch.object(bridge.multiprocessing.pool, "Pool", return_value=self.pool),
                  patch.object(bridge.matchmaking, "Matchmaking", return_value=matchmaker),
                  patch.object(bridge, "OnlineBlocklist"),
                  patch.object(bridge, "prune_takeback_records"),
                  patch.object(bridge, "start_low_time_games"),
                  patch.object(bridge, "check_in_on_correspondence_games"),
                  patch.object(bridge, "accept_challenges"),
                  patch.object(bridge, "check_online_status")):
                bridge.lichess_bot_main(li, {}, cfg, [], queue, None, None, None, False)
            self.assertEqual([job[1]["game_id"] for job in self.pool.jobs], ["game-one", "game-two"])
            self.assertEqual(seen_active, [{"game-one"}, {"game-one"}, set(), {"game-two"}])

    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(DuplicateStartTests))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
