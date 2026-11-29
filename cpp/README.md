# ectbn-fast

Optional compiled backend for [`ectbn`](https://github.com/Shadowknight9284/ectbn):
the Gillespie simulator and the exposure/count replay in C++. It has no
user-facing API of its own. Install it with `pip install "ectbn[fast]"` and
select it with `backend="cpp"`:

```python
from ectbn import simulate_gillespie
traj = simulate_gillespie(network, T_max=1000.0, seed=1, backend="cpp")
```

The C++ simulator samples exactly the same process as the Python one, but
from a different random-number stream, so the same seed gives a different
(equally valid) trajectory.
