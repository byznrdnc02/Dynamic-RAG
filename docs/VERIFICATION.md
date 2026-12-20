# Release verification

- **Source integrity** — 37 selected input files matched their SHA-256 values. The frozen chooser in this checkout has the same Python syntax tree as the chooser in the archived optimization script. All three feature and rule module hashes also matched.
- **Package integrity** — The release inventory and credential-pattern scan passed. Git excludes local credentials, private material and experiment outputs. The local repository has no configured remote.
- **Environment** — Python 3.12.10 on Windows. The installed environment passed dependency compatibility checks. An offline dry run against requirements.lock resolved 147 packages and reported no changes. Installation from an empty environment was not exercised.
- **Automated checks** — Eight tests passed. They cover split and score matrices, the frozen gate, deterministic bootstrap, local planning, the shared-metric cache, the mock prompt and the budget-guarded mock HTTP transport.
- **Retrieval smoke** — A synthetic PDF was parsed and retrieved with the pinned cached MiniLM encoder, FAISS/BM25 and the cross-encoder. The prompt was passed to a mock generator. The RAGAS and TruLens adapter imported from the pinned environment. A dependency logged an optional jsonschema warning. No remote judge validation was performed.
- **Analysis replay** — 945 accepted generations and 5,664 valid links were checked. All 168 bootstrap intervals and 882 paper-level rows matched the release archive. The three documented SVG figures were regenerated and parsed as valid SVG.
- **Execution boundary** — No paid calls, key access, replay of live experiments, or GitHub upload occurred during verification.
