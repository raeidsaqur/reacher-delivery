# Episode explorer

Install the release wheel in a clean Python environment and use Node 22 or newer. Run `CONTENT_FILTER=/absolute/path/to/filter bash demo/build.sh` from the repository root. The filter is a newline-separated list of extended regular expressions for unwanted content. Serve the result with `python -m http.server -d demo/site`.

Each task and version file contains rows of seed, controller, ball coordinates and frames. Two consecutive frames form an agent step. Frames contain the two joint angles in microradians, measured fingertip x and y in micrometres, concatenated onset labels, signal, updated state and reward. The second frame carries the step reward. The comparison uses task-ball onsets only. The wrong-order planner uses the scheduled branch on Switch to construct a counterexample.

Run `node demo/scripts/verify_js.mjs demo/site/data` to check geometry, reward, transitions and comparison pairs.
