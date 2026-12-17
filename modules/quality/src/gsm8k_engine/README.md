# EXP26 · Paired GSM8K on Qwen2.5-7B-Instruct

Run from $WORKDIR in the existing EXP12 installation.

    python3 exp26_7b.zip --check
    python3 exp26_7b.zip
    python3 exp26_7b.zip --status
    python3 exp26_7b.zip --collect

The default starts a detached full run. Use --quick for a separate 4-question smoke test. Check only verifies local assets. The run does GPU preflight. No downloads. The scaled cache adapter is confined to its worker. Archive files include raw questions and model outputs. Failed runs collect diagnostics.

Native SGLang BF16 vs CH_A INT8 cached fused decode. Two serial engines, identical input IDs, 14,848 logical slots, B4 greedy, 1,024 generated tokens maximum. Context limit 2,048. No overlap, prefix reuse or CUDA graph. Decode can shrink as requests finish. Each active batch size gets a separate slab and an initial 28-layer validation. The INT8 worker checks decode step and summed slot counts on all calls.

The selection is deterministic by SHA256 of salt and decimal row ID. Exclude EXP06, EXP09 and EXP19 IDs plus duplicate questions. Use 256 test rows for the full comparison and 4 others for smoke. Count EOS with a correct last numeric box. All other outcomes score zero. The primary comparison is Cached minus BF16 accuracy with a two-sided exact McNemar test. This compares complete paths. It cannot establish numerical equivalence or isolate the source of differences. No long-context or throughput claim.
