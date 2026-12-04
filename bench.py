"""
Оптимизация GPU-инференса модели анализа кадров онлайн-прокторинга
(адаптация кейс-задачи №3 под Университет «Синергия»).

Сценарий: во время онлайн-экзамена в LMS университета кадры с веб-камер
студентов классифицируются нейросетью (ResNet-18) на «норма / возможное
нарушение». Скрипт сравнивает базовую реализацию (baseline) с
оптимизированной и измеряет скорость, память, энергопотребление и точность.

Запуск:  python bench.py --frames 2048 --batch 64
"""
import argparse, json, statistics, threading, time

import torch
import torchvision

try:
    import pynvml
    pynvml.nvmlInit()
    _NVML = pynvml.nvmlDeviceGetHandleByIndex(0)
except Exception:  # без NVML энергию не меряем
    _NVML = None


class PowerMeter:
    """Фоновый замер мощности GPU через NVML (Вт), интеграл -> Дж."""
    def __init__(self, period=0.02):
        self.period, self.samples, self._stop = period, [], threading.Event()

    def __enter__(self):
        if _NVML:
            self._t = threading.Thread(target=self._run, daemon=True)
            self._t.start()
        self.t0 = time.perf_counter()
        return self

    def _run(self):
        while not self._stop.is_set():
            self.samples.append(pynvml.nvmlDeviceGetPowerUsage(_NVML) / 1000)
            time.sleep(self.period)

    def __exit__(self, *a):
        self.elapsed = time.perf_counter() - self.t0
        self._stop.set()
        if _NVML:
            self._t.join()
        self.avg_w = statistics.mean(self.samples) if self.samples else float("nan")
        self.joules = self.avg_w * self.elapsed


def make_frames(n, seed=0):
    """Синтетические кадры веб-камеры 224x224 uint8 (как приходят из видеопотока)."""
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (n, 3, 224, 224), dtype=torch.uint8, generator=g)


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def build_model():
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
    m.fc = torch.nn.Linear(512, 2)          # 2 класса: норма / нарушение
    torch.nn.init.normal_(m.fc.weight, std=0.01, generator=torch.Generator().manual_seed(1))
    torch.nn.init.zeros_(m.fc.bias)
    return m.eval()


# ---------------------------------------------------------------- baseline
def run_baseline(model, frames):
    """Как было: покадровая обработка, FP32, нормализация на CPU, синхронные копии."""
    dev = "cuda"
    model = model.to(dev)
    torch.backends.cudnn.benchmark = False
    preds, lat = [], []
    with torch.no_grad():
        for f in frames:
            t = time.perf_counter()
            x = (f.unsqueeze(0).float() / 255 - MEAN) / STD    # препроцессинг на CPU
            x = x.to(dev)                                       # pageable -> GPU
            y = model(x)
            preds.append(y.float().cpu())                       # синхронизация каждый кадр
            lat.append(time.perf_counter() - t)
    return torch.cat(preds), lat


# ---------------------------------------------------------------- optimized
class GPUPreprocess(torch.nn.Module):
    """Нормализация перенесена на GPU и выполняется вместе с моделью."""
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", MEAN * 255)
        self.register_buffer("std", STD * 255)

    def forward(self, x_uint8):
        return (x_uint8.float() - self.mean) / self.std


def run_optimized(model, frames, batch, use_graph=True):
    """Батчинг + pinned memory + non_blocking + channels_last + AMP FP16
    + cudnn.benchmark + inference_mode + CUDA Graphs."""
    dev = "cuda"
    torch.backends.cudnn.benchmark = True
    pre = GPUPreprocess().to(dev)
    model = model.to(dev).to(memory_format=torch.channels_last).half()

    def step(xu8):
        x = pre(xu8).half().contiguous(memory_format=torch.channels_last)
        return model(x)

    frames = frames.pin_memory()
    n = len(frames)
    preds, lat = [], []
    with torch.inference_mode():
        static_in = torch.empty((batch, 3, 224, 224), dtype=torch.uint8, device=dev)
        # прогрев (cudnn подбирает алгоритмы)
        for _ in range(3):
            step(static_in)
        torch.cuda.synchronize()
        graph = None
        if use_graph:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    step(static_in)
            torch.cuda.current_stream().wait_stream(s)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_out = step(static_in)
        for i in range(0, n, batch):
            t = time.perf_counter()
            chunk = frames[i:i + batch]
            k = len(chunk)
            if graph is not None and k == batch:
                static_in.copy_(chunk, non_blocking=True)
                graph.replay()
                y = static_out
            else:
                y = step(chunk.to(dev, non_blocking=True))
            preds.append(y.float().cpu())
            lat.append((time.perf_counter() - t) / k)   # время на кадр
    return torch.cat(preds)[:n], lat


def measure(fn, *args):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    with PowerMeter() as pm:
        preds, lat = fn(*args)
        torch.cuda.synchronize()
    n = len(preds)
    return preds, {
        "frames": n,
        "total_s": round(pm.elapsed, 3),
        "fps": round(n / pm.elapsed, 1),
        "latency_ms_per_frame_mean": round(1000 * statistics.mean(lat), 3),
        "latency_ms_p95": round(1000 * sorted(lat)[int(0.95 * len(lat)) - 1], 3),
        "latency_cv_percent": round(100 * statistics.pstdev(lat) / statistics.mean(lat), 1),
        "peak_gpu_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "avg_power_w": round(pm.avg_w, 1),
        "energy_j": round(pm.joules, 1),
        "energy_mj_per_frame": round(1000 * pm.joules / n, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="results.json")
    a = ap.parse_args()

    torch.manual_seed(0)
    frames = make_frames(a.frames)
    print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__)

    runs = {"baseline": [], "optimized": [], "optimized_no_graph": []}
    for r in range(a.repeats):
        p_base, m = measure(run_baseline, build_model(), frames); runs["baseline"].append(m)
        p_opt, m = measure(run_optimized, build_model(), frames, a.batch); runs["optimized"].append(m)
        _, m = measure(run_optimized, build_model(), frames, a.batch, False); runs["optimized_no_graph"].append(m)
        print(f"run {r+1}: base {runs['baseline'][-1]['fps']} fps | opt {runs['optimized'][-1]['fps']} fps")

    # качество: совпадение решений и отклонение вероятностей
    pb, po = p_base.softmax(1), p_opt.softmax(1)
    quality = {
        "top1_agreement_percent": round(100 * (pb.argmax(1) == po.argmax(1)).float().mean().item(), 3),
        "max_abs_prob_diff": float(f"{(pb - po).abs().max().item():.2e}"),
        "mean_abs_logit_diff": float(f"{(p_base - p_opt).abs().mean().item():.2e}"),
    }

    def med(lst, k):
        return statistics.median(x[k] for x in lst)

    summary = {k: {f: med(v, f) for f in v[0]} for k, v in runs.items()}
    summary["speedup_x"] = round(summary["optimized"]["fps"] / summary["baseline"]["fps"], 2)
    summary["energy_reduction_x"] = round(summary["baseline"]["energy_mj_per_frame"] / summary["optimized"]["energy_mj_per_frame"], 2)
    summary["quality"] = quality
    summary["env"] = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                      "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                      "frames": a.frames, "batch": a.batch, "repeats": a.repeats}
    json.dump({"summary": summary, "runs": runs}, open(a.out, "w"), ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
