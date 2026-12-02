### 3.1 Actual Pooled Baseline Evaluation (Read-Only Local Retrieval on `5,195` Indexed Chunks, $k=5$)

Candidate pooling combined unfiltered Qdrant cosine `SIM@10`, Qdrant native `MMR@10` (`candidates_limit=20, diversity=0.5`, exact production path in [retriever.py](file:///C:/pretrieve/app/retriever/retriever.py#L98-L111)), local Okapi `BM25@10`, and source-section audits (`17–23` unique pooled chunks per question). Evaluated blind to rank/similarity scores:

| System (Unfiltered `@5`) | Mean `E-Recall@5` | Mean `P@5` | Mean `nDCG@5` | Mean `MRR@5` | Mean `Aspect-Cov@5` | Mean `Cond-Comp@5` *(9 cond Qs)* | Mean `Redundancy@5` | Mean `Context-Tokens@5` | Key Observed Diagnostics |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Qdrant `SIM@5`** | `0.7950` | `0.3800` | `0.6831` | `0.7667` | `0.7333` | `0.7407` | `0.1500` | `864.9` | **P09:** returns both verbatim `AppC` duplicates (`cd091350`, `afec55d8` -> `Red=0.50, E-Rec=0.3333`). **P05/P06/P10:** misses `06f6881b`, `e271bd93+c7837498`, `9.1.2`, `9.2.4`. |
| **Qdrant `MMR@5`** | `0.5200` | `0.2000` | `0.4322` | `0.6750` | `0.4667` | `0.4556` | `0.0000` | `859.7` | Eliminates `P09` duplicate bloat (`Red=0.00`), but diversity penalty pushes `P01 (6.6.1)` and `P03 (L103-105)` out of top 5 (`E-Rec=0.00`). |
| **Local `BM25@5`** | `0.7433` | `0.3800` | `0.6969` | `0.9000` | `0.7167` | `0.8111` | `0.1783` | `857.4` | Beats `SIM@5` on `P09` (`E-Rec=1.0`), `P04` (`nDCG=1.0`), `P10` (`E-Rec=0.6`), yet fails **P07** completely (`0.00` due to term spam in `Microservices_based_Security_Arch_Doc`) and misses `06f6881b` (`P05`). |

Per-query `SIM@5` vs. `MMR@5` vs. `BM25@5` verified breakdown (for cross-checking):
* **`P01`**: `SIM` (`g=[1,1,3,0,1]`, `ERec=1.0, nDCG=0.7712, Red=0.5`); `MMR` (`g=[1,0,0,0,0]`, `ERec=0.0, nDCG=0.2192`); `BM25` (`g=[3,1,1,0,0]`, `ERec=1.0, nDCG=0.9056, Red=0.3333`).
* **`P02`**: `SIM` (`g=[3,0,1,1,0]`, `ERec=1.0, nDCG=0.8617, Contra=['P02-C1']` from `f89ff467` at rank 2); `MMR` (`ERec=1.0, nDCG=0.7521, Contra=[]`); `BM25` (`ERec=1.0, nDCG=0.8521, Contra=['P02-C1']`).
* **`P04` (`deadline`)**: `SIM` (`g=[3,3,0,0,0]`, `e28eb632` then `53e17b0c`, `ERec=1.0, nDCG=1.0, Red=0.0`); `MMR` (`e28eb632` only, `ERec=0.5, Cond=0.5, nDCG=0.6131`); `BM25` (`53e17b0c` then `e28eb632`, `ERec=1.0, nDCG=1.0, Red=0.5`).
* **`P05`**: Both `SIM` & `BM25` (`g=[3,3,0,0,0]`, `ERec=0.6667, Cond=0.6667, nDCG=0.7171`) miss `06f6881b` (`P05-eu2`), which was only surfaced via source-section pooling!
* **`P10`**: Unfiltered `SIM` & `MMR` score `ERec=0.2000`; even ASVS-filtered `SIM@10` reaches `9.1.2` (`e62bc3de`) at rank `#8` while still missing `9.2.4` (`e9834d47`, ASVS uses `"self-contained tokens"` rather than `"JWT"`).

