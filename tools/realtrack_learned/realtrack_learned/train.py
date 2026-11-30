"""Train one design on a pool of synthetic frames for a fixed wall-clock budget.

GPU rules (the GPU is the user's): the run uses CUDA only if nvidia-smi shows >= 5 GB free just
before it starts; the allocator is capped (--max-gpu-gb, default 2.4 GB plus the CUDA context, below
3 GB in total); a watchdog thread stops the run (checkpoint saved) if the card's free memory drops
under 3 GB or this process goes over 3 GB. Otherwise it runs on the CPU.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import threading
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import model as M
from . import tracks as T
from .data import TorchPool

DATA = os.path.expanduser("~/.cache/claude-agent-scratch/learned-projection/data")


def gpu_free_mb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
        used, total = (float(v) for v in out.split(","))
        return total - used, used, total
    except Exception:  # noqa: BLE001
        return 0.0, 0.0, 0.0


def proc_gpu_mb(pid):
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        for line in out.strip().splitlines():
            p, m = line.split(",")
            if int(p) == pid:
                return float(m)
    except Exception:  # noqa: BLE001
        pass
    return 0.0


class Watchdog(threading.Thread):
    def __init__(self, log):
        super().__init__(daemon=True)
        self.stop = threading.Event()
        self.reason = None
        self.peak_proc_mb = 0.0
        self.min_free_mb = 1e9
        self.log = log

    def run(self):
        pid = os.getpid()
        while not self.stop.is_set():
            free, used, total = gpu_free_mb()
            mine = proc_gpu_mb(pid)
            self.peak_proc_mb = max(self.peak_proc_mb, mine)
            self.min_free_mb = min(self.min_free_mb, free)
            if free < 3000:
                self.reason = f"GPU free memory {free:.0f} MB < 3000 MB"
            elif mine > 3000:
                self.reason = f"this process uses {mine:.0f} MB > 3000 MB"
            if self.reason:
                self.log(f"[watchdog] STOP: {self.reason}")
                self.stop.set()
                return
            time.sleep(10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", choices=["A", "B", "C"], default="B")
    ap.add_argument("--tracks", default="quarter,oval,reinvent", help="tracks to train on (leave-one-track-out)")
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--steps", type=int, default=0, help="stop after this many steps (0 = time budget only); the lr schedule follows the steps")
    ap.add_argument("--init", default=None, help="start from this checkpoint (same design)")
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--width", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-gpu-gb", type=float, default=2.4)
    ap.add_argument("--train", default=os.path.join(DATA, "train"))
    ap.add_argument("--val", default=os.path.join(DATA, "val"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "train_log.txt"), "a")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    try:
        os.nice(19 - os.nice(0))
    except OSError:
        pass
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = a.device
    free, used, total = gpu_free_mb()
    if dev == "auto":
        dev = "cuda" if (torch.cuda.is_available() and free >= 5000) else "cpu"
    log(f"GPU before start: free {free:.0f} MB, used {used:.0f} / {total:.0f} MB -> device {dev}")
    if dev == "cuda" and free < 5000:
        raise SystemExit("refusing to use the GPU: less than 5 GB free")
    wd = None
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.max_gpu_gb * 1024 / total))
        wd = Watchdog(log)
        wd.start()
    else:
        torch.set_num_threads(6)
    tracks = tuple(a.tracks.split(","))
    ds = TorchPool(a.train, tracks)
    if a.design == "C":
        ds.idx = ds.idx[ds.p.car_ok[ds.idx]]
    dl = DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                    pin_memory=(dev == "cuda"), persistent_workers=True, prefetch_factor=4)
    vds = TorchPool(a.val, tracks)
    vidx = np.arange(len(vds))
    if a.design == "C":
        vidx = vidx[vds.p.car_ok[vds.idx]]
    vsub = torch.utils.data.Subset(vds, vidx[:512].tolist())
    vdl = DataLoader(vsub, batch_size=64, num_workers=2)
    net = M.Net(a.design, a.width)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=False)["state"])
    net = net.to(dev)
    log(f"design {a.design}, tracks {tracks}, {M.n_params(net) / 1e6:.2f} M params, train frames {len(ds)}, batch {a.batch}")
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    lossf = M.LOSSES[a.design]
    budget = a.minutes * 60
    t0 = time.time()
    step, seen = 0, 0
    last_val = t0
    hist = []
    amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else dict(device_type="cpu", dtype=torch.bfloat16, enabled=False)

    def to_dev(b):
        return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}

    def validate():
        net.eval()
        tot, parts = [], {}
        with torch.no_grad(), torch.autocast(**amp):
            for b in vdl:
                b = to_dev(b)
                b["track"] = torch.as_tensor(b["track"], device=dev)
                b["car_ok"] = torch.as_tensor(b["car_ok"], device=dev)
                l, info = lossf(net(b["image"]), b)
                tot.append(float(l))
                for k, v in info.items():
                    parts.setdefault(k, []).append(v)
        net.train()
        return float(np.mean(tot)), {k: float(np.mean(v)) for k, v in parts.items()}

    stop = False
    while not stop:
        for b in dl:
            el = time.time() - t0
            if el > budget or (wd is not None and wd.stop.is_set()) or (a.steps and step >= a.steps):
                stop = True
                break
            frac = step / a.steps if a.steps else el / budget
            lr = a.lr * (min(1.0, frac / 0.03)) * 0.5 * (1 + math.cos(math.pi * frac))
            for g in opt.param_groups:
                g["lr"] = lr
            b = to_dev(b)
            b["track"] = torch.as_tensor(b["track"], device=dev)
            b["car_ok"] = torch.as_tensor(b["car_ok"], device=dev)
            img = b["image"]
            # cheap extra photometric jitter on the device (the pool is re-used for several epochs)
            g_ = torch.empty(img.shape[0], 1, 1, 1, device=dev).uniform_(0.8, 1.2)
            c_ = torch.empty(img.shape[0], 3, 1, 1, device=dev).uniform_(0.92, 1.08)
            o_ = torch.empty(img.shape[0], 1, 1, 1, device=dev).uniform_(-0.05, 0.05)
            img = (img * g_ * c_ + o_ + 0.01 * torch.randn_like(img)).clamp(0, 1)
            with torch.autocast(**amp):
                out = net(img)
                loss, info = lossf(out, b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            step += 1
            seen += img.shape[0]
            if step % 50 == 0:
                log(f"step {step} seen {seen} t {el:.0f}s lr {lr:.2e} loss {float(loss):.4f} " + " ".join(f"{k} {v:.4f}" for k, v in info.items()))
            if time.time() - last_val > 120:
                vl, vp = validate()
                hist.append(dict(step=step, t=time.time() - t0, val=vl, **vp))
                log(f"VAL step {step}: {vl:.4f} {vp}")
                last_val = time.time()
    vl, vp = validate()
    hist.append(dict(step=step, t=time.time() - t0, val=vl, **vp))
    log(f"VAL final step {step}: {vl:.4f} {vp}")
    wall = time.time() - t0
    info = dict(design=a.design, tracks=tracks, init=a.init, max_steps=a.steps, width=a.width, steps=step, seen=seen, wall_s=wall, device=dev,
                params=M.n_params(net), batch=a.batch, lr=a.lr, minutes=a.minutes, train=a.train,
                stopped_by_watchdog=(wd.reason if wd else None),
                peak_proc_gpu_mb=(wd.peak_proc_mb if wd else 0.0), min_gpu_free_mb=(wd.min_free_mb if wd else None),
                torch_max_reserved_mb=(torch.cuda.max_memory_reserved() / 2 ** 20 if dev == "cuda" else 0.0), hist=hist)
    torch.save(dict(state=net.state_dict(), info=info), os.path.join(a.out, "model.pt"))
    json.dump(info, open(os.path.join(a.out, "train_info.json"), "w"), indent=1)
    log(f"saved {a.out}/model.pt; wall {wall:.0f}s; peak proc GPU {info['peak_proc_gpu_mb']:.0f} MB; torch reserved {info['torch_max_reserved_mb']:.0f} MB")
    if wd:
        wd.stop.set()


if __name__ == "__main__":
    main()
