# Qdrant verification records

The transport and implementation directories contain the controls and raw measurements from the Windows-host and Docker experiments. These are read-only probes. They use the existing collection and a locally cached MiniLM model. Run fresh probes from the repository root with offline model loading enabled. Save new outputs in a separate directory.

| Path | Contents |
| --- | --- |
| `transport/` | Timed adapter runs, frozen-vector payload comparisons, idle socket probes, fixed panel inputs, and the measurement scripts |
| `implementation/` | Pre-change rank baseline, frozen inputs and paired source snapshots, final Windows and Docker timing traces, collection and Redis fingerprints, corpus span results, and the read-only verification scripts |
| `deployment.json` | Verification against the rebuilt API image, including the installed source hash, live health response, request counts, rank parity, and retrieval timings |
| `verify_deployment.py` | Checks the running image from inside its API container, using the installed retriever and the archived ranks |

The archived traces use labels for the Docker bridge address and ephemeral connection ports. The corpus archive retains source paths, line spans, chunk IDs, applicability witnesses, and explicit gap flags. It omits copied excerpts and free-text token samples. All source paths are relative to the pinned checkouts. No provider credentials, process environment, or machine-specific filesystem paths are present.

To recompute the main transport tables from the saved rows, run:

```bash
python -B diagnostics/qdrant/transport/summarize.py diagnostics/qdrant/transport
```

Use the repository virtual environment for fresh runs. To repeat the implementation timing from Windows, copy `implementation/input.json` into an empty output directory, set offline model options, and pass that directory to `implementation/verify.py timing host`. The benchmark uses the two captured source snapshots in the input file. For Docker, stream the program to the API container's Python interpreter with the JSON object loaded into its `INPUT` global. Run `implementation/audit.py` against the pinned local checkouts and current collection to regenerate exact source comparisons. Pass the same fresh directory to `implementation/scope_witnesses.py` for the targeted applicability checks.

For the deployed check, supply a JSON object on stdin with `questions` from `implementation/input.json`, the contents of `implementation/ranks-before.json` as `baseline`, and the workspace retriever file's SHA-256 as `retriever_sha256`. The script must execute inside the running API container so it can check port 8000 and import the installed application module. The 450-case test measures live local embedding and retrieval. It does not invoke the answer-generation endpoint.
