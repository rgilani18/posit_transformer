# Posit16 with quire accumulation

The standard `posit16` run rounds each multiply/add result in Posit16. The
separate `posit16-quire` run uses Universal's quire for model sum-of-products
reductions, then rounds each completed reduction back to Posit16. Other model
operations, including softmax and optimizer updates, remain Posit16 arithmetic.
This is a numerical-method variant and may run slower; it is not the standard
Posit16 baseline.

```bash
./build-release/trans_posit --format posit16-quire --epochs 1 \
  --max-train-batches 1 --max-eval-batches 1
```

Run the focused quire smoke test with:

```bash
ctest --test-dir build-release -R posit16_quire_smoke --output-on-failure
```

## Optional CPU timing profile

Set `TRANS_POSIT_PROFILE=1` to print per-training-batch timings for linear
forward/backward, attention core forward/backward, and the tied output
projection. The attention-core timings include score/value calculations and
related softmax/dropout work; the linear timings include bias and gradient
work. `other` is the remaining batch time, including optimizer and loss work.
Profiling does not change numeric types or arithmetic.

For one Posit16 training batch in MSYS2 UCRT64:

```bash
TRANS_POSIT_PROFILE=1 OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
  ./build-release/trans_posit --format posit16 --epochs 1 \
  --max-train-batches 1 --max-eval-batches 1
```

This also runs one validation batch and one test batch after training.