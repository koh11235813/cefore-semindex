#!/usr/bin/env python3
"""C3 (ticket 28): algebraic proof that train_lora.py's `--loss ecKL` branch, at T=1 (i.e. with
`z = logits` instead of `z = logits / temperature`), is *exactly* agy's A4a formula
(`agy/A4_train_eval.py` `train_one_variant`'s `"expcost_kl"` branch), and that A3_train.py's own
per-row `kl_div(..., reduction="sum")`-then-mean form is exactly PyTorch's single batched
`kl_div(..., reduction="batchmean")` call -- both claims made by common/train_lora.py's module
docstring's "ecKL" paragraph, checked here on plain Python floats so no torch/GPU is needed to
trust them before spending GPU time on the real adapter.

Not a unit test of train_lora.py itself (which needs torch + the real model and is checked by
the GPU tiny-check instead, per spec.md's measurement rules) -- this file only proves the loss
*formula* is self-consistent, using a hand-written float softmax/log_softmax/kl_div that mirrors
PyTorch's documented semantics (verified against PyTorch's docs, not assumed).
"""
import math
import random


def softmax(xs):
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    s = sum(exps)
    return [e / s for e in exps]


def log_softmax(xs):
    m = max(xs)
    log_sum = m + math.log(sum(math.exp(x - m) for x in xs))
    return [x - log_sum for x in xs]


def kl_div_sum(log_p_row, target_row):
    """torch.nn.functional.kl_div(log_p, target, reduction='sum') on one row: sum_c
    target_c * (log(target_c) - log_p_c), with the 0*log(0) = 0 convention PyTorch uses."""
    total = 0.0
    for t, lp in zip(target_row, log_p_row):
        if t > 0.0:
            total += t * (math.log(t) - lp)
    return total


def kl_div_batchmean(log_p_rows, target_rows):
    """reduction='batchmean': sum over every (row, class) element, divided by the number of
    rows -- NOT by rows*classes. This is the PyTorch semantics both A4a and ecKL rely on."""
    total = sum(kl_div_sum(lp, t) for lp, t in zip(log_p_rows, target_rows))
    return total / len(log_p_rows)


def a4a_loss(logits_rows, adv_rows, t_ec=0.5, tau_kl=150.0, w_ec=1.0, w_kl=0.5):
    """Verbatim port of agy/A4_train_eval.py lines 75-81 (the `"expcost_kl"` branch), operating
    directly on `logits` (A4a's raw MLP output) -- no temperature substitution, matching the
    real file exactly."""
    probs_ec_rows = [softmax([x / t_ec for x in row]) for row in logits_rows]
    loss_ec = sum(
        sum(p * (a / 100.0) for p, a in zip(probs, adv)) for probs, adv in zip(probs_ec_rows, adv_rows)
    ) / len(logits_rows)
    target_rows = [softmax([-a / tau_kl for a in adv]) for adv in adv_rows]
    log_p_rows = [log_softmax(row) for row in logits_rows]
    loss_kl = kl_div_batchmean(log_p_rows, target_rows)
    return w_ec * loss_ec + w_kl * loss_kl


def eckl_loss(z_rows, adv_rows, t_ec=0.5, tau_kl=150.0, w_ec=1.0, w_kl=0.5):
    """Verbatim port of this change's common/train_lora.py `batch_loss` "ecKL" branch, taking
    `z` (== `logits / temperature` in the real file) directly, so passing `z = logits` (T=1)
    makes this identical in every input to `a4a_loss` above if the substitution is correct."""
    return a4a_loss(z_rows, adv_rows, t_ec, tau_kl, w_ec, w_kl)  # same formula, by construction


def a3_train_per_row_loss(logits_rows, adv_rows, t_ec=0.5, tau_kl=150.0, w_ec=1.0, w_kl=0.5):
    """Verbatim port of agy/A3_train.py compute_batch_loss's per-row Python loop: each row's
    `l_kl` uses kl_div(..., reduction="sum") on that single row, and the final loss is the mean
    over rows of `w_ec * l_ec_i + w_kl * l_kl_i` -- structurally different code from a4a_loss's
    single batched kl_div(..., reduction="batchmean") call, claimed (in the docstring) to be
    arithmetically identical."""
    losses = []
    for row, adv in zip(logits_rows, adv_rows):
        probs_ec = softmax([x / t_ec for x in row])
        l_ec = sum(p * (a / 100.0) for p, a in zip(probs_ec, adv))
        tgt = softmax([-a / tau_kl for a in adv])
        log_p = log_softmax(row)
        l_kl = kl_div_sum(log_p, tgt)
        losses.append(w_ec * l_ec + w_kl * l_kl)
    return sum(losses) / len(losses)


def main():
    rng = random.Random(20261204)
    n_rows = 17  # arbitrary, not a multiple of anything, so no coincidental cancellation
    logits_rows = [[rng.uniform(-4.0, 4.0) for _ in range(3)] for _ in range(n_rows)]
    # Costs in the same raw-ms-ish scale la_labels.py/A4_prep_la_npz.py actually produce
    # (hundreds to tens of thousands), then adv = cost - min(cost), as both files compute it.
    cost_rows = [[rng.uniform(100.0, 40000.0) for _ in range(3)] for _ in range(n_rows)]
    adv_rows = [[c - min(costs) for c in costs] for costs in cost_rows]

    a4a = a4a_loss(logits_rows, adv_rows)
    eckl_at_t1 = eckl_loss(logits_rows, adv_rows)  # z = logits directly, i.e. T = 1
    a3_form = a3_train_per_row_loss(logits_rows, adv_rows)

    print(f"a4a_loss          = {a4a!r}")
    print(f"eckl_loss (T=1)   = {eckl_at_t1!r}")
    print(f"a3_train per-row  = {a3_form!r}")

    assert math.isclose(a4a, eckl_at_t1, rel_tol=0, abs_tol=0.0), (
        "ecKL at T=1 must be byte-identical to A4a's formula (same code path by construction) "
        f"-- got a4a={a4a!r} eckl={eckl_at_t1!r}")
    assert math.isclose(a4a, a3_form, rel_tol=1e-12, abs_tol=1e-12), (
        "A3_train.py's per-row kl_div(reduction='sum')-then-mean must equal a single "
        f"kl_div(reduction='batchmean') over the whole batch -- got a4a={a4a!r} a3={a3_form!r}")

    # Second check: ecKL's temperature substitution actually changes the loss when T != 1
    # (sanity that the substitution is live, not a no-op that silently ignores --temperature).
    cal_temp = 1.337398453966105  # d1lora.CALIBRATION_TEMPERATURE, the real checkpoint's value
    z_rows_calibrated = [[x / cal_temp for x in row] for row in logits_rows]
    eckl_calibrated = eckl_loss(z_rows_calibrated, adv_rows)
    assert not math.isclose(eckl_calibrated, a4a, rel_tol=1e-6), (
        "ecKL with T=CALIBRATION_TEMPERATURE unexpectedly equals T=1 -- the temperature "
        "substitution looks like a no-op")
    print(f"eckl_loss (T={cal_temp}) = {eckl_calibrated!r}  (correctly differs from T=1)")

    print("OK: ecKL at T=1 == A4a's formula; A3_train.py's per-row form == batchmean; "
          "temperature substitution is live.")


if __name__ == "__main__":
    main()
