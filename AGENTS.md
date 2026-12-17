# Sampling and JAX

- Keep the standard AR-HMM discrete sampler's memory budget independent of
  `mixed_map_iters`. Keypoint-MoSeq may set that count for the parallel
  Kalman sampler, and every discrete pass repeats the entire time scan.
- Pass mutable chunk settings into JIT as static arguments through
  `mixed_map_jit` so calls and `.lower()` see changes after the first trace.
- When changing chunking, check both traced intermediate shapes and exact
  seeded draws in `tests/test_arhmm_chunked.py`. Split keys before chunking
  because the final chunk can overlap the preceding one.
