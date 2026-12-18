from __future__ import annotations


import math

import numpy as np
import torch


__all__ = ['afm', 'omega_loss', 'cosine_schedule_s', 'sigmoid_schedule_s', 'linear_schedule_s', 'apply_observed_trace_mask']


def cosine_schedule_s(k, total_epochs, s_start, s_end):
    k = min(k, total_epochs)
    progress = k / total_epochs
    s_k = s_end + 0.5 * (s_start - s_end) * (1 + math.cos(math.pi * progress))
    return s_k


def sigmoid_schedule_s(k, total_epochs, s_start, s_end, center_fraction=0.33, sharpness=10.0):
    center = total_epochs * center_fraction
    z = (k - center) / sharpness
    sigmoid_val = 1.0 / (1.0 + np.exp(-z))
    s = s_start - (s_start - s_end) * sigmoid_val
    return s


def linear_schedule_s(k, total_epochs, s_start=4.0, s_end=2.0):
    if total_epochs <= 1:
        return float(s_end)
    progress = k / (total_epochs - 1)
    progress = np.clip(progress, 0.0, 1.0)
    s = s_start + (s_end - s_start) * progress
    return s


def omega_loss(f, g, nt, dt, trans_type, theta, p=2, s=2):
    assert f.shape == g.shape
    assert len(f.shape) == 3
    num_time_steps, num_shots_per_batch, num_receivers_per_shot = f.shape
    f = f.reshape(num_time_steps, num_shots_per_batch * num_receivers_per_shot)
    g = g.reshape(num_time_steps, num_shots_per_batch * num_receivers_per_shot)
    if trans_type != "linear":
        raise ValueError("Only the common linear shift used in the paper is provided.")
    minimum = torch.min(f.detach().min(), g.detach().min())
    shift = (-minimum if minimum < 0 else 0) * theta
    mu, nu = f + shift + 1e-18, g + shift + 1e-18
    assert mu.min() > 0
    assert nu.min() > 0
    mu = mu / (mu.sum(dim=0, keepdim=True) + 1e-18)
    nu = nu / (nu.sum(dim=0, keepdim=True) + 1e-18)
    k = torch.fft.fftfreq(n=nt, d=dt, device=f.device)
    denominator = (torch.abs(k[nt // 2:]) ** (-s)).reshape(-1, 1)
    numerator = torch.abs(torch.fft.fft(mu - nu, dim=0, norm='ortho')[nt // 2:]) ** p
    return (numerator * denominator).sum(0).mean()


_SCHEDULES = {'cosine': cosine_schedule_s, 'sigmoid': sigmoid_schedule_s, 'linear': linear_schedule_s}

def afm(f, g, nt, dt, trans_type, theta, k, total_epochs, s_start, s_end, p=2, *, schedule='sigmoid'):
    if schedule not in _SCHEDULES:
        raise ValueError("schedule must be 'cosine', 'sigmoid', or 'linear'.")
    s = _SCHEDULES[schedule](k, total_epochs, s_start, s_end)
    return omega_loss(f, g, nt, dt, trans_type, theta, p=p, s=s)


def apply_observed_trace_mask(f, g, use_trace_mask=False, relative_trace_cut=1e-06):
    if not use_trace_mask:
        return (f, g)
    obs_energy = g.detach().square().sum(dim=0)
    energy_ref = obs_energy.max()
    if energy_ref <= 0:
        raise RuntimeError('All observed traces have zero energy.')
    trace_mask = obs_energy > relative_trace_cut * energy_ref
    if not torch.any(trace_mask):
        raise RuntimeError('All traces were removed by the observed-data energy mask.')
    return (f[:, trace_mask], g[:, trace_mask])
