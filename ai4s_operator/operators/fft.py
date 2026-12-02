#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GPU FFT 算子性能评测套件
========================

设计目标
--------
1. 规模覆盖: 幂二基数 / 混合基数(2,3,5,7) / 大素数(Bluestein 路径) / 1D~3D
2. 访存模式: 单变换延迟、连续批量吞吐、跨步(leading-axis)批量、R2C/C2R 半谱打包
3. 数据类型: fp32 / fp64
4. 正确性: 与 NumPy fp64 参考实现对比相对 L2 误差; FFT+IFFT 往返校验缩放约定
5. 指标口径:
   - 逐次计时(min/median/mean/p95/max), GPU 端 CUDA Event 计时(排除主机侧开销)
   - 等效算力 GFLOP/s: C2C 采用 5*N*log2(N)*B 实数 FLOPs 模型; R2C/C2R 减半
   - 有效带宽 GB/s: 输入+输出字节数下界(不含多维变换的中间显存读写)
   - 冷启动时间: 首次调用耗时(可暴露 JIT / 内核加载 / 懒初始化)

后端
----
- numpy : CPU 参考基线(无 GPU 时可验证套件自身正确性)
- torch : torch.fft (NVIDIA / AMD / 国产芯片 PyTorch 适配层均可用)
- cupy  : cupy.fft (cuFFT / hipFFT 兼容层)

用法
----
  python fft_bench.py --list
  python fft_bench.py --backend torch --device cuda:0 --out result.json
  python fft_bench.py --backend cupy --filter TC01,TC07 --iters 50
  python fft_bench.py --backend numpy --warmup 1 --iters 2 --max-elems 300000  # 冒烟

KernelSwift
-----------
  model = Model(*get_init_inputs())
  output = model(*get_inputs())
  给两个 get_*_inputs 函数传入同一个 profile 名称即可切换测试点。
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
import zlib
from dataclasses import asdict, dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

# ----------------------------- 常量与口径 -----------------------------

RSIZE = {"float32": 4, "float64": 8}               # 实数元素字节数
CSIZE = {"float32": 8, "float64": 16}              # 复数元素字节数
RDTYPE = {"float32": np.float32, "float64": np.float64}
CDTYPE = {"float32": np.complex64, "float64": np.complex128}

# 相对 L2 误差阈值(对比 fp64 NumPy 参考); FFT+IFFT 往返阈值放宽 2 倍
ERR_THR = {"float32": 2e-3, "float64": 1e-10}

KINDS = ("c2c", "c2c_inv_pair", "r2c", "c2r")
DEFAULT_SEED = 42


# ----------------------------- 测试用例定义 -----------------------------

@dataclass(frozen=True)
class Case:
    cid: str                    # 用例类别编号, 如 TC07
    name: str                   # 用例名(含规模)
    kind: str                   # c2c | c2c_inv_pair | r2c | c2r
    shape: Tuple[int, ...]      # 输入实空间形状(c2r 时为输出实形状, 输入为半谱)
    dims: Tuple[int, ...]       # 变换轴(已归一化为非负)
    dtype: str                  # float32 | float64
    note: str = ""


def _norm_dims(shape: Sequence[int], dims: Sequence[int]) -> Tuple[int, ...]:
    return tuple(d % len(shape) for d in dims)


def build_cases() -> List[Case]:
    cs: List[Case] = []

    def mk(cid, name, kind, shape, dims, dtype, note=""):
        cs.append(Case(cid, name, kind, tuple(shape), _norm_dims(shape, dims), dtype, note))

    # TC01 1D 幂二规模扫描(batch=1): 单变换延迟曲线, 观察随 N 的扩展性
    for n in (256, 1024, 4096, 16384, 65536, 262144, 1048576):
        mk("TC01", f"1D基2延迟_N{n}", "c2c", (n,), (-1,), "float32")

    # TC02 1D 批量吞吐: 固定 N=4096, 增大批量, 考察吞吐饱和点
    for b in (16, 256, 4096):
        mk("TC02", f"1D批量吞吐_N4096_B{b}", "c2c", (b, 4096), (-1,), "float32")

    # TC03 混合基数: N 仅含 2/3/5/7 因子, 考验多基数分解内核
    for n in (1000, 1152, 2400, 5000, 7200, 12000):
        mk("TC03", f"1D混合基数_N{n}_B64", "c2c", (64, n), (-1,), "float32",
           "N=2^a*3^b*5^c*7^d")

    # TC04 大素数长度: 触发 Bluestein / 大素数专用内核
    for n, b in ((1009, 16), (4093, 8), (10007, 4), (65537, 1)):
        mk("TC04", f"1D大素数_N{n}_B{b}", "c2c", (b, n), (-1,), "float32",
           "素数长度 -> Bluestein 路径")

    # TC05 跨步批量: 沿 leading 轴变换, 访存跨步大, 压力测试非连续访存
    mk("TC05", "跨步批量_axis0_4096x256", "c2c", (4096, 256), (0,), "float32")
    mk("TC05", "跨步批量_axis0_16384x128", "c2c", (16384, 128), (0,), "float32")

    # TC06 R2C / C2R: 半谱打包, 频域实信号典型工作负载
    for n, b in ((1024, 256), (16384, 16), (1048576, 1)):
        mk("TC06", f"R2C_N{n}_B{b}", "r2c", (b, n), (-1,), "float32")
        mk("TC06", f"C2R_N{n}_B{b}", "c2r", (b, n), (-1,), "float32")

    # TC07 2D FFT: 图像/偏微分方程典型规模
    for n in (64, 256, 1024, 2048, 4096):
        mk("TC07", f"2D_FFT_{n}x{n}", "c2c", (n, n), (0, 1), "float32")

    # TC08 3D FFT: 体积数据典型规模
    for n in (32, 64, 128):
        mk("TC08", f"3D_FFT_{n}^3", "c2c", (n, n, n), (0, 1, 2), "float32")

    # TC09 双精度: 考察 fp64 计算单元与寄存器压力
    mk("TC09", "1D_fp64_N1M_B4", "c2c", (4, 1048576), (-1,), "float64")
    mk("TC09", "2D_fp64_1024x1024", "c2c", (1024, 1024), (0, 1), "float64")

    # TC10 FFT+IFFT 往返: 检验缩放约定(1/N 位置)与前向+逆向联合精度
    for n, b in ((1048576, 1), (4096, 256)):
        mk("TC10", f"FFT+IFFT往返_N{n}_B{b}", "c2c_inv_pair", (b, n), (-1,), "float32")

    return cs


def profile_name(case: Case) -> str:
    shape = "x".join(str(n) for n in case.shape)
    kind = case.kind.replace("_", "-")
    precision = case.dtype.replace("float", "fp")
    return f"{case.cid.lower()}-{kind}-{shape}-{precision}"


PROFILES = {profile_name(case): asdict(case) for case in build_cases()}
DEFAULT_PROFILE = "tc07-c2c-256x256-fp32"


def get_profile(profile_name: Optional[str] = None) -> dict:
    name = DEFAULT_PROFILE if profile_name is None else profile_name
    try:
        return PROFILES[name].copy()
    except KeyError:
        raise ValueError(f"未知 FFT profile {name!r}，可用名称见 PROFILES") from None


def get_init_inputs(profile_name: Optional[str] = None) -> list:
    return [get_profile(profile_name)]


def case_seed(case: Case, seed: int = DEFAULT_SEED) -> int:
    return seed + zlib.crc32(f"{case.cid}|{case.name}".encode()) % 100000


def make_source_input(case: Case, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    real = rng.standard_normal(case.shape)
    if case.kind == "r2c":
        return real
    if case.kind == "c2r":
        # 对实信号生成半谱，满足 C2R 对共轭对称性的要求。
        return np.fft.rfftn(real, axes=case.dims)
    return real + 1j * rng.standard_normal(case.shape)


def input_dtype(case: Case):
    return RDTYPE[case.dtype] if case.kind == "r2c" else CDTYPE[case.dtype]


def transform_shape(case: Case) -> tuple:
    return tuple(case.shape[axis] for axis in case.dims)


# ----------------------------- 结果结构 -----------------------------

@dataclass
class Result:
    cid: str
    name: str
    kind: str
    shape: list
    dims: list
    dtype: str
    elems: int                 # 变换总点数(实空间)
    flops: float
    bytes_lb: int              # 有效带宽字节数下界
    cold_ms: float
    t_min_ms: float
    t_med_ms: float
    t_mean_ms: float
    t_p95_ms: float
    t_max_ms: float
    gflops: float              # 按 t_med 计算
    gbps: float                # 按 t_med 计算
    rel_l2: float
    rel_max: float
    passed: bool


# ----------------------------- 后端适配层 -----------------------------

class NumpyBackend:
    name = "numpy"

    def __init__(self, device: Optional[str] = None):
        pass

    def array(self, a: np.ndarray) -> np.ndarray:
        return a

    def to_numpy(self, x) -> np.ndarray:
        return np.asarray(x)

    def fftn(self, x, dims):
        return np.fft.fftn(x, axes=dims)

    def ifftn(self, x, dims):
        return np.fft.ifftn(x, axes=dims)

    def rfftn(self, x, dims):
        return np.fft.rfftn(x, axes=dims)

    def irfftn(self, x, dims, s):
        return np.fft.irfftn(x, s=s, axes=dims)

    def synchronize(self):
        pass

    def time_call(self, fn: Callable[[], object]) -> Tuple[float, object]:
        t0 = time.perf_counter()
        out = fn()
        t1 = time.perf_counter()
        return (t1 - t0) * 1e3, out       # 统一返回 ms

    def device_desc(self) -> str:
        return "CPU (numpy 参考)"

    def extra_info(self) -> dict:
        return {"numpy": np.__version__}


class TorchFftOps:
    def __init__(self, torch):
        self.torch = torch

    def fftn(self, x, dims):
        return self.torch.fft.fftn(x, dim=dims)

    def ifftn(self, x, dims):
        return self.torch.fft.ifftn(x, dim=dims)

    def rfftn(self, x, dims):
        return self.torch.fft.rfftn(x, dim=dims)

    def irfftn(self, x, dims, s):
        return self.torch.fft.irfftn(x, s=s, dim=dims)


class TorchBackend(TorchFftOps):
    name = "torch"

    def __init__(self, device: str):
        import torch
        super().__init__(torch)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.is_cuda = self.device.type == "cuda"
        if self.is_cuda and not torch.cuda.is_available():
            raise RuntimeError("指定了 CUDA 设备但 torch.cuda 不可用")
        if self.is_cuda:
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
            torch.cuda.set_device(self.device)

    def array(self, a: np.ndarray):
        return self.torch.from_numpy(a.copy()).to(self.device)

    def to_numpy(self, x) -> np.ndarray:
        return x.detach().cpu().numpy()

    def synchronize(self):
        if self.is_cuda:
            self.torch.cuda.synchronize(self.device)

    def time_call(self, fn: Callable[[], object]) -> Tuple[float, object]:
        if self.is_cuda:
            self.synchronize()
            s = self.torch.cuda.Event(enable_timing=True)
            e = self.torch.cuda.Event(enable_timing=True)
            s.record()
            out = fn()
            e.record()
            self.synchronize()
            return s.elapsed_time(e), out          # ms
        t0 = time.perf_counter()
        out = fn()
        t1 = time.perf_counter()
        return (t1 - t0) * 1e3, out                # 统一返回 ms

    def device_desc(self) -> str:
        if self.is_cuda:
            return f"{self.device} ({self.torch.cuda.get_device_name(self.device)})"
        return str(self.device)

    def extra_info(self) -> dict:
        return {"torch": self.torch.__version__,
                "cuda": self.torch.version.cuda}


class CuPyBackend:
    name = "cupy"

    def __init__(self, device: Optional[str] = None):
        import cupy as cp
        self.cp = cp
        self.dev_id = 0
        if device:
            # 兼容 "cuda:1" / "1" 写法
            tail = device.split(":")[-1]
            if tail.isdigit():
                self.dev_id = int(tail)
        n = cp.cuda.runtime.getDeviceCount()
        if self.dev_id >= n:
            raise RuntimeError(f"无效设备 {device}: 仅有 {n} 个 CUDA 设备")
        self.dev = cp.cuda.Device(self.dev_id)
        self.dev.use()

    def array(self, a: np.ndarray):
        return self.cp.asarray(a)

    def to_numpy(self, x) -> np.ndarray:
        return self.cp.asnumpy(x)

    def fftn(self, x, dims):
        return self.cp.fft.fftn(x, axes=dims)

    def ifftn(self, x, dims):
        return self.cp.fft.ifftn(x, axes=dims)

    def rfftn(self, x, dims):
        return self.cp.fft.rfftn(x, axes=dims)

    def irfftn(self, x, dims, s):
        return self.cp.fft.irfftn(x, s=s, axes=dims)

    def synchronize(self):
        self.cp.cuda.runtime.deviceSynchronize()

    def time_call(self, fn: Callable[[], object]) -> Tuple[float, object]:
        self.synchronize()
        s = self.cp.cuda.Event()
        e = self.cp.cuda.Event()
        s.record()
        out = fn()
        e.record()
        e.synchronize()
        return self.cp.cuda.get_elapsed_time(s, e), out  # ms

    def device_desc(self) -> str:
        props = self.cp.cuda.runtime.getDeviceProperties(self.dev_id)
        return f"cuda:{self.dev_id} ({props.get('name', '?')})"

    def extra_info(self) -> dict:
        return {"cupy": self.cp.__version__,
                "cuda_runtime": self.cp.cuda.runtime.runtimeGetVersion()}


def auto_backend(device: Optional[str]):
    """优先 GPU: torch-cuda -> cupy -> torch-cpu -> numpy"""
    if device == "cpu":
        try:
            return TorchBackend("cpu")
        except Exception:
            return NumpyBackend()
    try:
        be = TorchBackend(device or "cuda")
        if be.is_cuda:
            return be
    except Exception:
        pass
    try:
        return CuPyBackend("cuda:0" if device is None else device)
    except Exception:
        pass
    try:
        return TorchBackend("cpu")
    except Exception:
        pass
    return NumpyBackend()


# ----------------------------- 精度指标 -----------------------------

def rel_errors(out: np.ndarray, ref: np.ndarray) -> Tuple[float, float]:
    d = np.asarray(out, dtype=np.complex128)
    r = np.asarray(ref, dtype=np.complex128)
    diff = d - r
    l2_ref = float(np.linalg.norm(r))
    rel_l2 = float(np.linalg.norm(diff) / l2_ref) if l2_ref > 0 else float(np.linalg.norm(diff))
    rel_max = float(np.max(np.abs(diff) / (np.abs(r) + 1e-300)))
    return rel_l2, rel_max


# ----------------------------- 单用例执行 -----------------------------

def execute_fft(be, x, case: Case):
    dims = case.dims
    if case.kind == "c2c":
        return be.fftn(x, dims)
    if case.kind == "c2c_inv_pair":
        return be.ifftn(be.fftn(x, dims), dims)
    if case.kind == "r2c":
        return be.rfftn(x, dims)
    if case.kind == "c2r":
        return be.irfftn(x, dims, transform_shape(case))
    raise ValueError(f"未知 FFT 类型 {case.kind!r}")


def run_case(be, case: Case, warmup: int, iters: int, seed: int) -> Result:
    m = math.prod(transform_shape(case))
    elems = math.prod(case.shape)
    b_n = elems // m
    packed_axis_length = case.shape[case.dims[-1]]
    packed_elems = elems // packed_axis_length * (packed_axis_length // 2 + 1)
    in_n = packed_elems if case.kind == "c2r" else elems
    out_n = packed_elems if case.kind == "r2c" else elems

    src = make_source_input(case, seed)
    ref = src if case.kind == "c2c_inv_pair" else execute_fft(NumpyBackend(), src, case)
    x = be.array(src.astype(input_dtype(case), copy=False))
    del src

    def fn():
        return execute_fft(be, x, case)

    # 计时: 首次调用(冷) -> 预热 -> 逐次事件计时
    cold_ms, _ = be.time_call(fn)
    for _ in range(max(0, warmup - 1)):
        fn()
    times_ms = []
    out = None
    for _ in range(iters):
        t, out = be.time_call(fn)
        times_ms.append(t)
    be.synchronize()

    # 精度(取最后一次输出, 避免额外运行)
    out_np = np.asarray(be.to_numpy(out), dtype=np.complex128)
    rel_l2, rel_max = rel_errors(out_np, ref)
    thr = ERR_THR[case.dtype] * (2.0 if case.kind == "c2c_inv_pair" else 1.0)
    passed = rel_l2 <= thr

    # 性能模型
    lg = math.log2(m)
    unit = 5.0 if case.kind in ("c2c", "c2c_inv_pair") else 2.5   # C2C 每点 5*N*log2N
    mult = 2.0 if case.kind == "c2c_inv_pair" else 1.0            # 往返 = 正 + 逆
    flops = unit * mult * b_n * m * lg

    if case.kind == "c2c":
        bytes_lb = 2 * in_n * CSIZE[case.dtype]
    elif case.kind == "c2c_inv_pair":
        bytes_lb = 4 * in_n * CSIZE[case.dtype]                    # 两次读+两次写下界
    elif case.kind == "r2c":
        bytes_lb = in_n * RSIZE[case.dtype] + out_n * CSIZE[case.dtype]
    else:
        bytes_lb = in_n * CSIZE[case.dtype] + out_n * RSIZE[case.dtype]

    ts = sorted(times_ms)
    t_med = statistics.median(times_ms)
    return Result(
        cid=case.cid, name=case.name, kind=case.kind,
        shape=list(case.shape), dims=list(case.dims), dtype=case.dtype,
        elems=elems, flops=flops, bytes_lb=bytes_lb,
        cold_ms=cold_ms,
        t_min_ms=ts[0], t_med_ms=t_med,
        t_mean_ms=statistics.fmean(times_ms),
        t_p95_ms=ts[max(0, math.ceil(0.95 * len(ts)) - 1)],
        t_max_ms=ts[-1],
        gflops=flops / (t_med / 1e3) / 1e9,
        gbps=bytes_lb / (t_med / 1e3) / 1e9,
        rel_l2=rel_l2, rel_max=rel_max, passed=passed,
    )


# ----------------------------- 报告输出 -----------------------------

def print_table(results: List[Result]):
    if not results:
        print("\n[无结果]")
        return
    hdr = (f"{'用例':<6} {'名称':<24} {'类型':<14} {'dtype':<8}"
           f"{'med/us':>9} {'min/us':>9} {'p95/us':>9} {'GFLOP/s':>9} {'GB/s':>8} {'relL2':>10} {'判定':>4}")
    print("\n" + "=" * 118)
    print(hdr)
    print("-" * 118)
    for r in results:
        print(f"{r.cid:<6} {r.name:<24} {r.kind:<14} {r.dtype:<8}"
              f"{r.t_med_ms * 1000:>9.3f} {r.t_min_ms * 1000:>9.3f} "
              f"{r.t_p95_ms * 1000:>9.3f} "
              f"{r.gflops:>9.1f} {r.gbps:>8.1f} {r.rel_l2:>10.2e} {'PASS' if r.passed else 'FAIL':>4}")
    print("=" * 118)


def print_list(cases: List[Case]):
    print(f"共 {len(cases)} 个测试点:")
    for c in cases:
        print(f"  {c.cid:<6} {c.kind:<14} {str(c.shape):<18} dims={str(c.dims):<10}"
              f" {c.dtype:<8} {c.name}  {c.note}")


# ----------------------------- 主流程 -----------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="GPU FFT 算子性能评测套件",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--backend", choices=["auto", "torch", "cupy", "numpy"], default="auto")
    ap.add_argument("--device", default=None, help="设备, 如 cuda:0 / cpu(torch)")
    ap.add_argument("--filter", default="", help="用例过滤: 逗号分隔的 cid/用例名/profile 名称子串")
    ap.add_argument("--dtype", choices=["float32", "float64"], default=None, help="仅运行该精度")
    ap.add_argument("--warmup", type=int, default=5, help="预热次数(含 1 次冷启动计时)")
    ap.add_argument("--iters", type=int, default=20, help="正式计时次数(建议正式评测 >=50)")
    ap.add_argument("--max-elems", type=int, default=None, help="跳过元素数超过该值的用例")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--out", default=None, help="JSON 结果输出路径")
    ap.add_argument("--list", action="store_true", help="仅列出测试用例")
    args = ap.parse_args()

    cases = build_cases()
    if args.list:
        print_list(cases)
        return 0

    # 过滤
    tokens = [t.strip().lower() for t in args.filter.split(",") if t.strip()]
    if tokens:
        cases = [c for c in cases if any(t in key for t in tokens
                                        for key in (c.cid.lower(), c.name.lower(), profile_name(c)))]
    if args.dtype:
        cases = [c for c in cases if c.dtype == args.dtype]
    if args.max_elems is not None:
        cases = [c for c in cases if math.prod(c.shape) <= args.max_elems]
    if not cases:
        print("过滤后没有匹配的用例", file=sys.stderr)
        return 2

    if args.backend == "torch":
        be = TorchBackend(args.device or ("cuda" if __import__("torch").cuda.is_available() else "cpu"))
    elif args.backend == "cupy":
        be = CuPyBackend(args.device)
    elif args.backend == "numpy":
        be = NumpyBackend(args.device)
    else:
        be = auto_backend(args.device)

    env = {
        "backend": be.name,
        "device": be.device_desc(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }
    env.update(be.extra_info())
    print("环境:", json.dumps(env, ensure_ascii=False))

    results: List[Result] = []
    errors = []
    for i, c in enumerate(cases, 1):
        print(f"[{i}/{len(cases)}] {c.cid} {c.name} ...", flush=True)
        seed = case_seed(c, args.seed)
        try:
            results.append(run_case(be, c, max(1, args.warmup), args.iters, seed))
        except Exception as e:
            errors.append({"cid": c.cid, "name": c.name, "error": repr(e)})
            print(f"  !! 失败: {e!r}", flush=True)

    print_table(results)
    npass = sum(1 for r in results if r.passed)
    print(f"精度判定: {npass}/{len(results)} PASS; 异常用例: {len(errors)}")
    for err in errors:
        print(f"  ERROR {err['cid']} {err['name']}: {err['error']}")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"env": env, "args": vars(args),
                       "results": [asdict(r) for r in results], "errors": errors},
                      f, ensure_ascii=False, indent=2)
        print(f"结果已写入 {args.out}")

    return 0 if not errors and npass == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())


# CLI 已处理完毕。导入测例时提供 PyTorch 接口，NumPy CLI 无需安装 PyTorch。
try:
    import torch as _torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    _torch = None

_Module = _torch.nn.Module if _torch is not None else object
_TORCH_FFT = TorchFftOps(_torch) if _torch is not None else None


class Model(_Module):
    def __init__(self, profile: Optional[dict] = None):
        if _torch is None:
            raise ModuleNotFoundError("FFT Model 需要安装 PyTorch", name="torch")
        super().__init__()
        self.case = Case(**(get_profile() if profile is None else profile))

    @classmethod
    def from_profile(cls, profile_name: Optional[str] = None):
        return cls(*get_init_inputs(profile_name))

    def forward(self, x):
        return execute_fft(_TORCH_FFT, x, self.case)


def get_inputs(profile_name: Optional[str] = None) -> list:
    if _torch is None:
        raise ModuleNotFoundError("FFT get_inputs 需要安装 PyTorch", name="torch")
    case = Case(**get_profile(profile_name))
    source = make_source_input(case, case_seed(case))
    return [_torch.from_numpy(source.astype(input_dtype(case), copy=False))]
