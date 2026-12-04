# Chuddler: local UCI engine and initial unrated lichess setup

The initial model is the selected R1-mix update 2303. Its checkpoint path and
SHA-256 are configuration fields, not source constants. The wrapper loads the
model once with `RealEvaluator`, which calls the repo's `load_inference` and
sets eval mode, exactly as match workers do. It checks the checkpoint hash
before and after loading. It never restores training state.

## Verify the engine locally

From the repository root, with the locked model environment installed:

```sh
.venv/bin/python scripts/uci_engine.py --config configs/uci-r1-mix.json --check-config
scripts/chuddler-engine.sh
```

The second command speaks UCI on stdin/stdout. Example commands:

```text
uci
isready
ucinewgame
position startpos moves e2e4
go wtime 900000 btime 900000 winc 10000 binc 10000
```

Wait for `bestmove` before sending the next position or `quit`. `isready` and
`stop` work while search runs. `go nodes N` caps completed simulations at N
(also bounded by the configured 128); this is an explicitly documented local
mapping, not a count of evaluated neural positions. `movetime` is a maximum
allowance after overhead. `go infinite` computes the configured budget and
waits for `stop`. Pondering, depth/mate limits and searchmoves are unsupported;
keep pondering disabled in the client. There are no runtime UCI options;
change configuration and restart between games.

## Clock policy

Normal clocked searches use **128 completed simulations**, a fresh root, the
same default `SearchConfig`, no exploration, and maximum-visit selection with
the existing smallest-ID tie break. The bridge calls the accepted expansion,
traversal, backup and selection primitives. Search code is unchanged.

Only the side-to-move clock/increment is used. With at least 60 seconds
remaining, the target remains 128. Below that threshold, allocate
`remaining / movestogo + 0.8 * increment` (default movestogo 30), capped by
`remaining - 1000 ms`. Future increment is never spendable before this move.
Divide this allocation by a conservative per-simulation estimate with a 1.5
safety factor and reserve one evaluation for root preparation. The initial
estimate is 100 ms; longer root/simulation measurements raise it during the
process. These controls are all in the JSON configuration.

The maintained [lichess-bot engine bridge](https://github.com/lichess-bot-devs/lichess-bot/blob/master/lib/engine_wrapper.py)
sends a 10-second `movetime` for each side's
first move, then uses the game clocks. An explicit movetime keeps the target
at 128 with deadline checks between simulations; it does not pre-emptively
lower a normal first move's simulation count. The wrapper subtracts its reserve
from the supplied movetime, including this first-move allowance.

Check the stop event and remaining allowance before root evaluation and every
simulation. An already-running neural evaluation cannot be interrupted;
deadline/stop response can overrun by that one operation. This is a practical
clock guard, not a hard real-time guarantee. Validate timing on the intended
hardware before rated play. An emergency with no search time returns a legal
move; if only root evaluation completed, choose the top root prior. Both are
explicitly logged as fallbacks. A model/search error is fatal for subsequent
searches and is never silently replaced by another engine.

Positions retain the full supplied move history. Explicit FEN roots retain
incomplete-history provenance. For a reached threefold/50-move claim which the
adapter adjudicates but the server has not ended, return a legal move and log
the adapter-terminal fallback rather than a null move that looks like a
resignation. Checkmate/stalemate with no legal moves returns `bestmove 0000`.

UCI stdout contains protocol only. JSON stderr records the loaded checkpoint
and loader identity, runtime, clocks, target and completed simulations, time,
fallbacks and suppressed/cancelled outputs. Retain it with PGNs when assessing
the online engine. Its rating describes the configured maximum of 128 plus
this guard; clock-reduced moves are not 128-simulation match observations.

## Round-2 switch, only after selection

The alternative config points to
`runs/train/r2-mix-617f26a9327a21e6/update-002610.pt` with its actual SHA-256.
It is not automatically selected. Stop accepting games, finish the current
game, then change `CHUDDLER_CONFIG` and restart:

```sh
export CHUDDLER_CONFIG="/Users/arvindsrinivass/Desktop/RL-Chess/configs/uci-r2-mix.example.json"
scripts/chuddler-engine.sh --check-config
```

Use repository code at or after **5bb1e10** for the round-sampling checkpoint
format. `scripts/uci_engine.py` explicitly puts this checkout's `src` first on
the import path, including when launched from a separate bot virtualenv, so a
stale installed chess_rl package cannot shadow the current inference loader.
The startup identity includes the actual loader path and SHA-256. The launch
script uses this repo's `.venv/bin/python` by default; set `CHUDDLER_PYTHON` to
an absolute compatible Python path if a separate environment is needed. That
environment needs the repo's locked model dependencies. Re-run `--check-config`
with the exact launch environment before switching, and record the switch date
and checkpoint alongside the online rating history.

## Connect to lichess after local checks

Use the maintained [lichess-bot](https://github.com/lichess-bot-devs/lichess-bot)
in its own directory/environment. Follow its installation guide, copy
`configs/lichess-bot.example.yml` into that directory as `config.yml`, and
adjust the two absolute repository paths if relocating. Export your token
privately as `LICHESS_BOT_TOKEN`; never commit it or paste it into chat.

The template accepts only **standard, 15+10, one concurrent game, casual
(unrated)**. Matchmaking and greetings are disabled. Books, cloud/explorer
moves, tablebases, draw offers, automatic resignation and pondering are off.
The bridge's 1000 ms overhead is additional to the wrapper reserve; both are
conservative allowances. Engine protocol logging stays enabled on stderr.

After checking the exact account/token and configuration, the upstream
`python lichess-bot.py -u` command **permanently converts that account to BOT
and starts the bridge**. Do this only for chuddler, after the wrapper is ready.
An account that has played games cannot be converted. Test unrated games first;
later enabling `rated` is a deliberate configuration change after inspecting
move legality, timing, disconnect handling, logs and completed PGNs. No online
game, account conversion or token operation is performed by the local wrapper.

## Local verification, 19 October 2026

The current checkout descends from 5bb1e10. Both real R1-mix update 2303 and
R2-mix update 2610 passed hash checks and loaded in eval mode through the
current inference loader. Each played both colours at 128 simulations through
python-chess's UCI client. Those opening probes took about 5–6 seconds per move
while the broader test suite was also running; they are not a whole-game
latency guarantee. Both also completed 128 simulations under the bridge's
10-second first-move limit. A 100 ms remaining-clock probe returned a legal
emergency move with zero simulations, without starting model inference.

`tests/test_uci.py` and `tests/test_search_runner.py`: **136 passed**. Coverage
includes exact root-visit parity with existing search, active-side clocks and
increments, explicit limits, deadlines, stop/readiness, history, castling,
en passant, promotion, hash failure and UCI client integration. Shell syntax,
Python compilation and whitespace checks passed.

The full suite finished with **1,865 passed, 1 CUDA skip, 5 failures**. All five
are in the existing `tests/test_selfplay_rounds.py`: two GNU `du` byte-unit
assumptions and three Linux extension-job tests encountering macOS `date` and
missing `flock`. The exact five failures reproduced against an unchanged HEAD
archive using read-only Git metadata. These pipeline files were not edited.
Focused wrapper/search verification was rerun after the first-move guard change.

Small local logs and checkpoint identities are under
`runs/uci-smoke-20261019/` (ignored), including both configs' first-move probes.
No token was accessed, account converted, bot bridge started or online game
played during these checks. The lichess YAML is prepared against the upstream
configuration schema; a live bridge/account smoke remains to be performed.

## Live check and bridge event guard, 19 October 2026

Both human test games completed, one in each colour, at casual 15+10. Rated
matchmaking then created standard 15+10 challenges against the configured
1200–2200 rapid range. Live protocol logs confirm 128 completed simulations on
recent moves, typically around five seconds, with adequate remaining clocks.

The installed upstream bridge, revision
`f2b38b4f3ec4fc990001c05a4000fcf8adbb339d`, schedules another worker when a
`gameStart` event for an already-running game is replayed. This occurred for
KMTZYPuq and QzxXSQT7. When one duplicate worker exits, the coordinator removes
the game's active slot even while the other worker continues, allowing a new
game to overlap despite `concurrency: 1`. Process inspection found one bridge
coordinator; this was duplicate event handling, not two independent bot starts.

The local fix tracks scheduled game IDs separately from the startup ongoing-game
map. Replayed starts reuse the reservation; the first worker for an already
ongoing startup game still starts correctly. Worker completion releases the
reservation. The installed bridge source is patched and the reproducible diff
is saved at `patches/lichess-bot-duplicate-start.patch`. It is a local vendor
patch, not an upstream change. Check/reapply it deliberately when updating the
bridge, then run:

```sh
artifacts/lichess-bot/venv/bin/python scripts/check_lichess_bridge.py
```

All five offline checks pass, including the real coordinator loop with replayed
events, startup resume and slot release. The coordinator regression fails on
the unpatched upstream source. These checks construct no API client, access no
token and send no challenge. Python compilation and whitespace checks pass.

The running coordinator must restart to load the guard. In its existing
Terminal, press Ctrl+C once, wait for current games to finish and for the shell
prompt to return, then run the normal launch command (without `-u`). Avoid
starting a second instance while the first is still finishing games. After
restart, inspect the logs for duplicate-event messages and serial game starts.

## Faster rated collection, 19 October 2026

After the first five completed rated 15+10 games, the active local config was
prepared for outgoing **rated 10+5** challenges. Both controls belong to
Lichess rapid. Incoming 15+10 remains supported (base range 600–900 seconds,
increment range 5–10 seconds). Standard chess, one simultaneous game, the
1200–2200 outgoing opponent range and the 128-simulation model configuration
are unchanged. Restart is required to activate the new clocks.

The latest 100 logged searches all completed 128 simulations, with a median
time of about 4.99 seconds. Shorter clocks may reduce opponent thinking time;
they do not reduce our per-move search cost or guarantee a particular increase
in games/hour. The existing one-minute challenge interval and server-rate-limit
handling remain in place. Keep the time-control mix in the rating-run record.

The installed bridge's configuration validation and an offline opponent-choice
check passed: the generated challenge is rated standard 600+5 in the rapid
category. No API client was constructed and no online challenge was sent by
the check.
