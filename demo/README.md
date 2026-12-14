# Episode explorer

Install the release wheel in a clean Python environment and use Node 22 or newer. Run `CONTENT_FILTER=/absolute/path/to/filter bash demo/build.sh` from the repository root. The filter is a newline-separated list of extended regular expressions for unwanted content. Serve the result with `python -m http.server -d demo/site`.

Each task and version file contains rows of seed, controller, ball coordinates and frames. Two consecutive frames form an agent step. Frames contain the two joint angles in microradians, measured fingertip x and y in micrometres, concatenated onset labels, signal, updated state and reward. The second frame carries the step reward. The comparison uses task-ball onsets only. The wrong-order planner uses the scheduled branch on Switch to construct a counterexample.

Run `node demo/scripts/verify_js.mjs demo/site/data` to check geometry, reward, transitions and comparison pairs.

## Matched episodes

With FFmpeg (including libx264) on PATH, run `uv run --extra evidence python demo/render.py` from the repository root.
The script draws overhead views from MuJoCo body coordinates and asserts the common layout, event orders and final rewards.
It writes looping GIFs, silent MP4s and full-resolution PNGs to `renders/`. Each frame represents one agent step,
slowed to ten steps per second with pauses at reset and payment. The trail connects sampled fingertip positions.
Dark rings mark visited targets. Letters identify colours and numbers give onset steps.

Both examples use seed 0 and the v1 registrations. Sequence4 compares the oracle with a single reversed tour.
Switch compares two oracle runs with `p_signal=0` and `p_signal=1` on the same layout. The pulse label records
the first signal step for viewers. Only the impulse itself appears in the default observation.
