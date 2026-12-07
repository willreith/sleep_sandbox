"""Score one midday chunk of an abcEphys02 epoch on raw smoothed metrics (no min-max) with fixed thresholds from a fit chunk.

Channels (by id) and the PC1 basis come from the fit; EMG is this epoch's compute_emg.py output. --write-fit takes
channels/basis from this epoch's channel_selection/fit_summary.json + pc1_basis/fit_basis.npz, derives the three KDE
thresholds from this chunk's own bins and writes --fit; otherwise --fit is read. Every chunk also records its own
troughs in summary.json (diagnostic only, not used). Writes result.npz/.yml + summary.json to
{out_base}/{epoch}/{probe}_shanks0123/scoring_fixed/{chunk label}/.

Usage: python score_fixed.py --epoch-dir DIR --chunk N --fit FIT.json [--write-fit]
"""

import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from sleep_sandbox.io import midday_chunks, load_clump_recordings
from sleep_sandbox.analysis import log_spectrogram, broadband_pc1, theta_ratio, find_thresh
from sleep_sandbox.scoring import classify, save_run

repo_root = Path(__file__).resolve().parent.parent
parser = argparse.ArgumentParser()
parser.add_argument("--epoch-dir", type=Path, required=True, help="upstream clump-folder epoch dir (name = start time)")
parser.add_argument("--chunk", type=int, required=True, help="midday_chunks index")
parser.add_argument("--fit", type=Path, required=True, help="fit json: read, or written with --write-fit")
parser.add_argument("--write-fit", action="store_true", help="derive thresholds from this chunk and write --fit")
parser.add_argument("--probe", default="ProbeB")
parser.add_argument("--pad-s", type=float, default=60.0, help="context scored either side of the chunk, then trimmed")
parser.add_argument("--out-base", type=Path, default=repo_root / "data/derivatives/abcEphys02")
parser.add_argument("--config", type=Path, default=repo_root / "config/sleep_scoring_abcEphys02.yml")
args = parser.parse_args()

cfg = yaml.safe_load(args.config.read_text())
pp = cfg["preprocessing"]
spec_kw = {k: cfg["spectrogram"][k] for k in ("window_s", "step_s", "freq_min", "freq_max", "n_freq_bins")}
step = spec_kw["step_s"]
ep_dir = args.out_base / args.epoch_dir.name / f"{args.probe}_shanks0123"

lfp, _ = load_clump_recordings(args.epoch_dir, args.probe, pp)
if args.write_fit:
    sel = json.loads((ep_dir / "channel_selection/fit_summary.json").read_text())
    fit = {"epoch_dir": str(args.epoch_dir), "chunk": args.chunk, "basis": str(ep_dir / "pc1_basis/fit_basis.npz"),
           "basis_key": f"ch{sel['sw_channel']}", "sw_channel_id": str(lfp.channel_ids[sel["sw_channel"]]),
           "theta_channel_id": str(lfp.channel_ids[sel["theta_channel"]])}
else:
    fit = json.loads(args.fit.read_text())
b = np.load(fit["basis"])
basis = {k: b[f"{fit['basis_key']}_{k}"] for k in ("loading", "mu", "sd")}

fs = lfp.get_sampling_frequency()
chunks = midday_chunks(pd.Timestamp(args.epoch_dir.name), lfp.get_num_frames(), fs)   # nominal fs, as run_scoring_chunked
c = chunks[args.chunk]
pad = int(args.pad_s * fs)
a0, a1 = max(0, c["start_frame"] - pad), min(lfp.get_num_frames(), c["end_frame"] + pad)
srec = lfp.frame_slice(start_frame=a0, end_frame=a1)
print(f"{args.epoch_dir.name} {c['label']}: frames {a0}-{a1} ({(a1 - a0) / fs / 3600:.2f} h); "
      f"sw {fit['sw_channel_id']}, theta {fit['theta_channel_id']}", flush=True)

sw_pc1, _, _, _, times = broadband_pc1(
    srec.get_traces(channel_ids=[fit["sw_channel_id"]]).squeeze(), fs, pc=cfg["slow_wave"]["pc_index"],
    orientation_freq_hz=cfg["slow_wave"]["orientation_freq_hz"], mode="global", basis=basis, **spec_kw)
spec, freqs, _ = log_spectrogram(srec.get_traces(channel_ids=[fit["theta_channel_id"]]).squeeze(), fs, **spec_kw)
th = theta_ratio(spec, freqs, {k: tuple(cfg["theta"][k]) for k in ("theta", "denom")})
del spec

# A missing chunk file would be interpolated across silently, and EMG at another filter margin shifts the r scale.
emg_files = sorted(ep_dir.glob("emg_chunk*.npz"))
assert len(emg_files) == len(chunks), f"{len(emg_files)} EMG files for {len(chunks)} chunks in {ep_dir}"
for f in emg_files:
    assert json.loads(f.with_suffix(".json").read_text())["preprocessing"] == pp, f"{f}: preprocessing differs from config"
emg = [np.load(f) for f in emg_files]
mo = np.interp(times + a0 / fs, np.concatenate([e["times"] for e in emg]), np.concatenate([e["emg"] for e in emg]))

edge = int(round(cfg["missing_data"]["gap_margin_s"] / step))
nodata = (np.convolve(np.isnan(sw_pc1), np.ones(2 * edge + 1), mode="same") > 0) | np.isnan(mo)


def smooth(x):
    """smooth_norm without the [0, 1] min-max; nodata bins stay NaN."""
    n = max(1, int(round(cfg["smoothing"]["window_s"] / step)))
    n += n % 2 == 0
    x = np.where(nodata, np.nan, x)
    real = ~np.isnan(x)
    sm = np.convolve(np.where(real, x, 0.0), np.ones(n), "same") / np.convolve(real.astype(float), np.ones(n), "same")
    return np.where(real, sm, np.nan)


S = {"sw": smooth(sw_pc1), "th": smooth(th), "mo": smooth(mo)}
t_abs = times + a0 / fs
keep = (t_abs >= c["start_frame"] / fs) & (t_abs < c["end_frame"] / fs)

tc, dc = cfg["threshold"], cfg["duration_criteria"]
tkw = dict(grid_n=tc["kde_grid_n"], min_prominence_frac=tc["min_prominence_frac"])
ckw = dict(method="kde", dt=step, merge_shorter_than_s=dc["merge_shorter_than_s"], min_state_s=dc["min_state_s"],
           microarousal_max_s=dc["microarousal_max_s"], theta_conditioned=cfg["theta"]["movement_conditioned"],
           theta_fallback_all=cfg["theta"]["fallback_all_bins"], theta_exclude_mov=True, **tkw)

own_sw = find_thresh(S["sw"][keep], "kde", label="sw", **tkw)
own = classify(S["sw"][keep], S["th"][keep], S["mo"][keep], own_sw, **ckw)
own_thr = {"sw": float(own_sw), "mo": float(own["motion_thresh"]), "th": float(own["th_thresh"]),
           "th_source": own["th_thresh_source"]}
if args.write_fit:
    fit |= {"thresholds": own_thr, "config": cfg}
    args.fit.parent.mkdir(parents=True, exist_ok=True)
    args.fit.write_text(json.dumps(fit, indent=2))
    print(f"wrote {args.fit}: {own_thr}", flush=True)
thr = fit["thresholds"]

st = classify(S["sw"], S["th"], S["mo"], thr["sw"], motion_thresh=thr["mo"], th_thresh=thr["th"], **ckw)
for k in ("nrem", "rem", "wake", "qwake", "ma"):
    st[k] &= ~nodata
result = {"times": times, "sw_pc1": sw_pc1, "theta_ratio": th, "emg": mo, "sw_metric": S["sw"],
          "theta_metric": S["th"], "motion_metric": S["mo"], "nodata": nodata,
          **{k: v for k, v in st.items() if isinstance(v, np.ndarray)}}
result = {k: v[keep] for k, v in result.items()}
result |= {"times_abs": t_abs[keep], "sw_thresh": thr["sw"], "motion_thresh": thr["mo"], "th_thresh": thr["th"]}

out_dir = ep_dir / "scoring_fixed" / c["label"]
out_dir.mkdir(parents=True, exist_ok=True)
valid = ~result["nodata"]
summary = {"chunk": c["label"], "n_bins": int(len(valid)), "nodata_s": int((~valid).sum() * step),
           "state_fractions_of_valid": {s: float(result[s][valid].mean()) for s in ("nrem", "rem", "wake", "qwake", "ma")},
           "fixed_thresholds": thr, "own_thresholds_diagnostic": own_thr}
(out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
save_run(result, cfg, out_dir / "result.npz", source_dirs={}, provenance={
    "epoch_dir": str(args.epoch_dir), "rec_start": str(pd.Timestamp(args.epoch_dir.name)),
    "chunk": {k: str(v) if isinstance(v, pd.Timestamp) else v for k, v in c.items()},
    "scored_frames": [a0, a1], "pad_s": args.pad_s, "fit": str(args.fit.resolve()),
    "sw_channel_id": fit["sw_channel_id"], "theta_channel_id": fit["theta_channel_id"],
    "emg_files": [str(f) for f in emg_files]})
print(json.dumps(summary, indent=2), f"\nwrote {out_dir}/", flush=True)
