# Historical retrieval ablation archive

These files preserve the four JSON reports from the local ablation work. The `verified` reports are the final runs. The two `retrieval-ablation` reports are earlier outputs. Keep both versions when comparing the recorded configurations. All runs used the frozen historical questions for diagnostic verification. They contain no holdout runs.

The files are gzip streams. Decompress each stream to recover the original JSON bytes. The manifest lists SHA-256 values for both representations, original lengths, replay seeds, and trial counts. [Archive manifest](manifest.json) · [Ablation runner](../../ablation.py)
