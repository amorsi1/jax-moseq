# JAX MoSeq

Code for fitting state-space models with Gibbs sampling. 

## Installation

```
pip install jax-moseq # CPU
pip install jax-moseq[cuda] # GPU (CUDA 12)
```

## Training on large datasets

When fitting a standard keypoint-MoSeq model, leave the Kalman sampler's
`mixed_map_iters` setting in place. The AR-HMM discrete sampler chooses its
own pass count during initialization and fitting. It processes all segments
in one pass when they fit its estimate, since each pass repeats the full
scan over time.

The default budget is 15% of the memory limit reported by JAX, or 4 GiB if
no limit is available. To leave more room for other allocations, set a
smaller per-device budget **before initializing the model**.

```python
from jax_moseq.utils import set_discrete_sampler_budget

set_discrete_sampler_budget(2 * 1024**3)  # 2 GiB per device
```

Use `set_discrete_sampler_budget(None)` to restore automatic sizing.
Increasing the budget can reduce the number of passes if you have memory
to spare. The estimate covers two likelihood-sized buffers per segment
and excludes resident model data and other workspace. At least one
segment must fit on each participating device.

# License
MoSeq is freely available for academic use under a license provided by Harvard University. Please refer to the license file for details. If you are interested in using MoSeq for commercial purposes please contact Bob Datta directly at srdatta@hms.harvard.edu, who will put you in touch with the appropriate people in the Harvard Technology Transfer office.

