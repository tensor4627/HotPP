"""Native CUDA ABI, lazy build and one-time weight conversion."""
import ctypes as ct
from functools import lru_cache
import hashlib
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import torch

from ..fused_inference import _Projection, _START, _BODY, _END
from ..fused_radial import _build_table, build_radial
from ..fused_linear import _pack
from ..inference import _make_inference_variant
from ..layer.activate import TensorSilu
from ..layer.embedding import AtomicEmbedding
from ..layer.readout import ElementReadoutMLP, ReadoutLayer, ReadoutMLP
from ..layer.utils import ElementTypeLinear
from ..model.ground_energy import GroundEnergy

P, I, F = ct.c_void_p, ct.c_int, ct.c_float


class Linear(ct.Structure):
    _fields_ = [("k", I), ("n", I)] + [(k, P) for k in ("w", "bias", "hi", "lo", "inverse")]


class Pair(ct.Structure):
    _fields_ = [("forward", Linear), ("reverse", Linear)]


class Radial(ct.Structure):
    _fields_ = [("table", P), ("origin", I), ("scale", I), ("power", I),
                ("cutoff", F), ("start", F)]


class Layer(ct.Structure):
    _fields_ = [("radial", Radial), ("channel", Pair*3), ("projection", Pair*3),
                ("gate_weight", P*3), ("gate_bias", P*3)]


class Potential(ct.Structure):
    _fields_ = [("width", I), ("count", I), ("elements", I), ("mean", F),
                ("stddev", F), ("embedding", P), ("ground", P),
                ("layers", ct.POINTER(Layer)), ("readout", Pair), ("last", P), ("bias", F)]


class Frame(ct.Structure):
    _fields_ = [(name, P) for name in ("species", "src", "dst", "positions", "offsets",
                                       "scaling", "volume", "energy", "forces", "virial", "stress")]


class Geometry64(ct.Structure):
    _fields_ = [("positions", P), ("offsets", P)]


class MultipoleHead(ct.Structure):
    _fields_ = [(k, P) for k in ("weight", "transpose", "bias", "last", "gain", "offset")] + [
        ("last_bias", F), ("element_bias", P)]


class PmeSpec(ct.Structure):
    _fields_ = ([("head", MultipoleHead*3), ("cell", P)]
                + [(k, I) for k in ("nx", "ny", "nz", "self_interaction")]
                + [(k, F) for k in ("alpha", "normalization", "power", "eps", "clamp", "spacing")]
                + [("types", P), ("site_bias", P)])


def _element_slices(layer, numbers):
    """Canonicalize each element map independently to the embedding order."""
    rows = layer.atomic_number_to_type[numbers]
    if (layer.weights.shape[0] != numbers.numel() or
            not torch.equal(rows.sort().values, torch.arange(len(rows), device=rows.device))):
        raise ValueError("Element maps must cover exactly the embedding species")
    weight = layer.weights.index_select(0, rows).transpose(1, 2)
    bias = layer.bias.index_select(0, rows) if layer.bias is not None else None
    return weight, bias


def _element_head(head, rank, numbers, c, keep):
    if type(head) is not ElementReadoutMLP or type(head.activate_fn) is not TensorSilu:
        raise ValueError("Expected element-conditioned TensorSilu heads")
    w, b = _element_slices(head.layer1, numbers)
    v, offset = _element_slices(head.layer2, numbers)
    if rank and (b is not None or offset is not None):
        raise ValueError("Native tensor multipoles must be bias free")
    count = len(numbers)
    return MultipoleHead(
        keep(w, (count, c, c)), keep(w.transpose(1, 2), (count, c, c)),
        keep(b, (count, c)) if b is not None else None, keep(v, (count, 1, c)),
        keep(head.activate_fn.weights, (c,)) if rank else None,
        keep(head.activate_fn.bias, (c,)) if rank else None, 0.,
        keep(offset, (count, 1)) if offset is not None else None)


def _element_radial(node, numbers, c, on_fit=None):
    weights = []
    for mix in node.graph_conv.rbf_mixing_list:
        if type(mix.linear) is not ElementTypeLinear or mix.linear.bias is not None:
            raise ValueError("Expected bias-free center-element radial mixing")
        w, _ = _element_slices(mix.linear, numbers)
        if w.shape[1] != c:
            raise ValueError("Native radial width must match the embedding width")
        weights.append(w.flatten(0, 1))
    # Select one knot spacing for all species at this layer. The same
    # FP64 value and derivative checks apply to every column.
    fitted = _build_table(node, weights, on_fit=on_fit)
    knots = len(fitted.table)
    slab = fitted.table.view(knots, 4, 3, len(numbers), c)
    return fitted, slab.permute(3, 0, 1, 2, 4).flatten(0, 1)


@lru_cache(maxsize=2048)
def _smooth_axis(n):
    # Cache just the integer rounding rule, never a cell or a fractional position.
    from ..model.pme import _next_smooth_size
    return _next_smooth_size(n)


class ExtraWeights:
    """Native element readouts and optional reciprocal-space parameters."""

    def __init__(self, main, c, keep, numbers=None):
        from ..model.pme import DifferentiablePME
        self.types = self.site = None
        self.heads = (MultipoleHead*3)()
        self.rank = 0
        if numbers is not None:
            if c not in (32, 64):
                raise ValueError("Native element tables require 32 or 64 channels")
            mapping = torch.full((main.embedding_layer.z_weights.num_embeddings,), -1,
                                 device=numbers.device, dtype=torch.int32)
            mapping[numbers] = torch.arange(len(numbers), device=numbers.device, dtype=torch.int32)
            self.types = keep(mapping)
            self.site = _element_head(main.readout_layer.layer_dict["site_energy"], 0, numbers, c, keep)
        src = main.lr_model
        if src is None:
            if main.target_way != {"site_energy": 0}:
                raise ValueError("Expected a scalar short-range readout")
            return
        if (type(src) is not DifferentiablePME or src.interpolation_order != 7
                or src.interpolator.method != "PME" or c not in (32, 64)):
            raise ValueError("native_cuda expects seventh-order PME with 32 or 64 channels")
        names = ("charge", "dipole_pme", "quadrupole")
        targets = main.target_way
        if (set(targets) - {"site_energy", *names} or not set(targets).intersection(names)
                or any(targets.get(key, rank) != rank for rank, key in enumerate(names))):
            raise ValueError("Unsupported native PME readout targets")
        self.rank = max(targets.values())
        for rank, name in enumerate(names):
            if name not in targets:
                continue
            h = main.readout_layer.layer_dict[name]
            if numbers is not None:
                self.heads[rank] = _element_head(h, rank, numbers, c, keep)
                continue
            if type(h) is not ReadoutMLP or type(h.activate_fn) is not TensorSilu:
                raise ValueError("Native multipole heads require the standard SiLU readout")
            first, last = h.layer1.linear, h.layer2.linear
            if rank and (first.bias is not None or last.bias is not None):
                raise ValueError("Native tensor multipoles must be bias free")
            self.heads[rank] = MultipoleHead(
                keep(first.weight, (c, c)), keep(first.weight.T, (c, c)),
                keep(first.bias, (c,)) if first.bias is not None else None,
                keep(last.weight, (1, c)), keep(h.activate_fn.weights, (c,)) if rank else None,
                keep(h.activate_fn.bias, (c,)) if rank else None,
                float(last.bias.item()) if last.bias is not None else 0.)
        self.spacing = float(src.grid_space)
        self.kwargs = dict(explicit_grid_size=src.explicit_grid_size,
                           strategy=src.mesh_strategy, smooth_primes=src.smooth_primes)
        self.constants = (int(src.self_interaction), float(src.alpha), float(src.norm_factor),
                          src.influence_power if src.apply_influence_correction else 0.,
                          src.influence_eps,
                          math.inf if src.influence_max is None else src.influence_max,
                          self.spacing if src.explicit_grid_size is None else 0.)

    def mesh(self, cell, scaling):
        from ..model.pme import compute_mesh_size
        effective = cell if scaling is None else cell @ scaling.to(cell.dtype)
        host = effective[0].detach().cpu()
        # One 3x3 determinant per changing cell. Avoid a general-purpose LU
        # factorization and extra scalar tensor operations on the host.
        a, b, c, d, e, f, g, h, i = host.reshape(-1).tolist()
        det = a*(e*i-f*h) - b*(d*i-f*g) + c*(d*h-e*g)
        if not math.isfinite(det) or abs(det) < 1e-12:
            raise ValueError("Native PME needs a finite nonsingular cell")
        sizes = []
        if (self.kwargs["explicit_grid_size"] is None and self.kwargs["strategy"] == "smooth"
                and tuple(self.kwargs["smooth_primes"]) == (2, 3, 5)
                and 0 < self.spacing < math.inf):
            # A short host path avoids launching tiny CPU tensor operations
            # after the NPT copy. At a ceil boundary use the original dtype
            # and reduction so that a rounding difference cannot change FFT size.
            tol = 16 * torch.finfo(host.dtype).eps
            for u, v, w in ((a, b, c), (d, e, f), (g, h, i)):
                target = 2 * math.sqrt(u*u + v*v + w*w) / self.spacing + 1
                if not math.isfinite(target) or target >= 1 << 28:
                    raise ValueError("Native PME mesh exceeds the CUDA indexing limit")
                if abs(target - round(target)) <= tol * target:
                    break
                sizes.append(_smooth_axis(max(8, math.ceil(target))))
        if len(sizes) != 3:
            sizes = compute_mesh_size(host, self.spacing, **self.kwargs).tolist()
        x, y, z = sizes
        # Reject oversized shapes before narrowing the fields for the C ABI.
        bins = x * y * (z // 2 + 1)
        if min(x, y, z) < 1 or max(x, y, z) >= 1 << 28 or bins >= 1 << 31:
            raise ValueError("Native PME mesh exceeds the CUDA indexing limit")
        # The sparse solver addresses the packed complex spectrum directly.
        # Keep the stricter real-grid limit for explicit and fallback meshes.
        if 2 * bins >= 1 << 31 and (self.kwargs["explicit_grid_size"] is not None
                or max(x, y, z) > 1600 or any(n < 60 or _smooth_axis(n) != n for n in sizes)):
            raise ValueError("Native PME mesh exceeds the dense CUDA indexing limit")
        return x, y, z

    def descriptor(self, shape, cell):
        site_bias = self.site.element_bias if self.site is not None else None
        if cell is None:
            return PmeSpec(head=self.heads, types=self.types, site_bias=site_bias)
        return PmeSpec(self.heads, cell.data_ptr(), *shape, *self.constants, self.types, site_bias)


@lru_cache(None)
def library(arch, pme=False, elements=False):
    """Build only the selected SM. The shared object contains no model data."""
    prebuilt = os.environ.get("HOTPP_NATIVE_LIBRARY")
    if prebuilt:
        if not Path(prebuilt).is_absolute():
            raise ValueError("HOTPP_NATIVE_LIBRARY must be an absolute path")
        return bind(Path(prebuilt).resolve(strict=True))
    root = Path(__file__).resolve().parent
    nvcc = shutil.which("nvcc") or str(Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "bin/nvcc")
    if not Path(nvcc).is_file():
        raise RuntimeError("native_cuda requires a CUDA toolkit with nvcc on PATH or in CUDA_HOME")
    files = [root / f for f in ("engine.cu", "messages.cu", "linear.cu", "engine.h", "abi.h",
                                "exact_radial.cuh", "packed_linear.cuh",
                                "dense_backward.cuh", "dense_forward.cuh",
                                "grouped_backward.cuh", "grouped_forward.cuh",
                                "projection.cuh", "endpoints.cuh", "channels64.cuh",
                                "endpoints32.cuh", "moment_channels.cuh", "start_channels.cuh",
                                "feature_replay.cuh", "mma_bf16.cuh", "adjoint64.cuh",
                                "body32_forward.cuh",
                                "body32_tensor.cuh", "body64_tensor.cuh", "body32_backward.cuh")]
    args = [nvcc, "-O3", "-std=c++17", f"-arch=sm_{arch}", "-Xcompiler=-fPIC",
            "--shared", *(str(p) for p in files[:3]), "-lcublas"]
    if pme:
        files.extend([root / "pme.h", root / "pme.cu", root / "pme_fft.cuh"])
        args.extend(["-DHOTPP_WITH_PME=1", str(root / "pme.cu"), "-lcufft"])
    if elements:
        args.append("-DHOTPP_WITH_ELEMENTS=1")
    digest = hashlib.sha256(subprocess.check_output([nvcc, "--version"]))
    digest.update(repr(args).encode())
    for file in files:
        digest.update(file.read_bytes())
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home()/".cache")) / "hotpp/native_cuda"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / (digest.hexdigest() + ".so")
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            out = Path(tmp)/"engine.so"
            subprocess.run([*args, "-o", str(out)], check=True)
            out.replace(path)
    return bind(path)


def bind(path):
    lib = ct.CDLL(str(path))
    if lib.hotpp_abi_version() != 1:
        raise RuntimeError("Incompatible HotPP native library ABI")
    lib.hotpp_prepare.argtypes = [ct.POINTER(Potential), ct.POINTER(Frame), I, I, P,
                                 ct.POINTER(P), ct.POINTER(ct.c_size_t)]
    lib.hotpp_replay.argtypes = [P, P]
    if hasattr(lib, "hotpp_recomputed_inputs"):
        lib.hotpp_recomputed_inputs.argtypes = [P]
        lib.hotpp_recomputed_inputs.restype = I
    if hasattr(lib, "hotpp_prepare_exact"):
        lib.hotpp_prepare_exact.argtypes = [*lib.hotpp_prepare.argtypes, P]
        lib.hotpp_prepare_exact.restype = ct.c_char_p
    if hasattr(lib, "hotpp_prepare_float4"):
        lib.hotpp_accepts_float4.argtypes = [ct.POINTER(Potential)]
        lib.hotpp_accepts_float4.restype = I
        lib.hotpp_prepare_float4.argtypes = lib.hotpp_prepare.argtypes
        lib.hotpp_prepare_float4.restype = ct.c_char_p
    if hasattr(lib, "hotpp_prepare_sized"):
        lib.hotpp_prepare_sized.argtypes = [*lib.hotpp_prepare.argtypes, Geometry64, I, P,
                                             ct.c_size_t, ct.POINTER(ct.c_size_t), ct.POINTER(I)]
        if hasattr(lib, "hotpp_prepare_pme"):
            lib.hotpp_prepare_pme.argtypes = [*lib.hotpp_prepare_sized.argtypes, ct.POINTER(PmeSpec), I]
            lib.hotpp_prepare_pme.restype = ct.c_char_p
            if hasattr(lib, "hotpp_pme_select"):
                lib.hotpp_pme_select.argtypes = [P, I, I, I, P, ct.POINTER(I)]
                lib.hotpp_pme_select.restype = ct.c_char_p
            if hasattr(lib, "hotpp_pme_info"):
                lib.hotpp_pme_info.argtypes = [P, ct.POINTER(I), ct.POINTER(I), ct.POINTER(ct.c_float)]
                lib.hotpp_pme_info.restype = I
        lib.hotpp_prepare_sized.restype = ct.c_char_p
        if hasattr(lib, "hotpp_prepare_sized_tc"):
            lib.hotpp_prepare_sized_tc.argtypes = lib.hotpp_prepare_sized.argtypes
            lib.hotpp_prepare_sized_tc.restype = ct.c_char_p
    if hasattr(lib, "hotpp_prepare_geometry64"):
        lib.hotpp_prepare_geometry64.argtypes = [*lib.hotpp_prepare.argtypes, Geometry64, I, P]
        lib.hotpp_prepare_geometry64.restype = ct.c_char_p
    lib.hotpp_executable.argtypes = [P]
    lib.hotpp_executable.restype = P
    lib.hotpp_prepare.restype = lib.hotpp_replay.restype = ct.c_char_p
    lib.hotpp_destroy.argtypes = [P]
    lib.hotpp_destroy.restype = None
    return lib


class Weights(torch.nn.Module):
    """Retain only the frozen GPU data referenced by the native graph."""
    @torch.no_grad()
    def __init__(self, model, compensated, radial_table="inline", *, check_tables=False):
        super().__init__()
        self.storage = []
        self.vector_tables = self.centered_tables = False
        self._full_tables = []
        self.compensated = compensated
        self.packed = 0
        # Match the FP32 deployment copy, including floating metadata buffers
        # saved as doubles by some training pipelines. The original stays intact.
        frozen = _make_inference_variant(model).to(device=next(model.parameters()).device,
                                                    dtype=torch.float32)
        modules = frozen.models if hasattr(frozen, "models") else {"main": frozen}
        main = modules["main"]
        if (type(main.embedding_layer) is not AtomicEmbedding or
                type(main.readout_layer) is not ReadoutLayer or
                main.target_way.get("site_energy") != 0):
            raise ValueError("native_cuda needs a standard MiaoNet with AtomicEmbedding and a site energy head")
        head = main.readout_layer.layer_dict["site_energy"]
        typed = type(head) is ElementReadoutMLP
        if (not typed and type(head) is not ReadoutMLP) or type(head.activate_fn) is not TensorSilu:
            raise ValueError("native_cuda needs a scalar SiLU MLP readout")
        emb = main.embedding_layer.z_weights.weight
        nz, c = emb.shape
        if c not in (16, 32, 64, 128) or nz < 1:
            raise ValueError("Expected embedding width 16, 32, 64 or 128")
        elements = main.embedding_layer.elements
        idx = torch.as_tensor(elements, device=emb.device, dtype=torch.long)
        if typed and radial_table != "inline":
            raise ValueError("Native element-conditioned models require radial_table='inline'")
        self.extra = (ExtraWeights(main, c, self.keep, idx if typed else None)
                      if typed or main.lr_model is not None else None)
        self.pme = self.extra if main.lr_model is not None else None
        embedding = torch.full_like(emb, torch.nan)
        embedding[idx] = emb[idx]
        ground = emb.new_zeros(nz)
        for name, component in modules.items():
            if name == "main":
                continue
            if type(component) is not GroundEnergy:
                raise ValueError("Only GroundEnergy can accompany the native short-range model")
            ground[idx] += component.calculate({"atomic_number": idx})["site_energy"]
        depth = len(main.en_equivalent_blocks)
        if depth < 2:
            raise ValueError("Expected at least two message layers")
        self.layers = (Layer*depth)()
        self._checks = None
        if check_tables and compensated and c in (32, 64) and radial_table == "inline":
            from .cubic import CheckedCubics
            self._checks = CheckedCubics(c)
        self.exact = None
        if radial_table is False:
            from .exact_radial import ExactRadial, exact_layer
            self.exact = (ExactRadial*depth)()
        elif radial_table != "inline":
            raise ValueError("native_cuda expects radial_table=False or 'inline'")
        for l, block in enumerate(main.en_equivalent_blocks):
            node = block.node_block
            conv = node.graph_conv
            rank = (self.pme.rank if self.pme else 0) if l+1 == depth else 2
            expected = _START if l == 0 else tuple(path for path in _BODY if path[2] <= rank)
            if (tuple(conv.tensor_product.combinations) != expected or
                    len(conv.U.linear_list) != (1 if l==0 else 3) or
                    len(node.non_linear.activate_list) != rank+1 or
                    not all(type(a) is TensorSilu for a in node.non_linear.activate_list)):
                raise ValueError(f"Unsupported native tensor paths or activation in block {l}")
            layer = self.layers[l]
            if self.exact is not None:
                desc, cutoff, power, start = exact_layer(node, c, self.keep)
                self.exact[l] = desc
                layer.radial = Radial(None, 0, 0, power, cutoff, start)
            elif typed:
                radial, table = _element_radial(node, idx, c, self._checks)
                layer.radial = Radial(self.keep(table), radial.table.shape[0]-1,
                                      radial.scale, radial.power, radial.cutoff, radial.start)
            else:
                radial = (build_radial(node, on_fit=self._checks) if self._checks else build_radial(node))
                if radial.table.shape[2:] != (3,c):
                    raise ValueError("Native radial width must match the embedding width")
                layer.radial = Radial(self.keep(radial.table), radial.table.shape[0]-1,
                                      radial.scale, radial.power, radial.cutoff, radial.start)
            for q, module in enumerate(conv.U.linear_list):
                layer.channel[q] = self.pair(module, c, c)
            for q, act in enumerate(node.non_linear.activate_list):
                paths = sum(item[-1] == q for item in expected)
                layer.projection[q] = self.pair(_Projection(node, q), c*paths, c)
                if q:
                    layer.gate_weight[q] = self.keep(act.weights, (c,))
                    layer.gate_bias[q] = self.keep(act.bias, (c,))
            if rank == 1:
                # A dipole readout uses the scalar and vector paths of the
                # body exactly. The unused tensor path is identically zero.
                zeros = emb.new_zeros((c, 4*c))
                layer.projection[2] = Pair(Linear(4*c, c, self.keep(zeros), None),
                                           Linear(c, 4*c, self.keep(zeros.T), None))
                layer.gate_weight[2] = layer.gate_bias[2] = self.keep(emb.new_zeros(c))
        if typed:
            site = self.extra.site
            readout = Pair(Linear(c, c, site.weight, site.bias), Linear(c, c, site.transpose, None))
            last_weight, last_bias = site.last, 0.
        else:
            readout = self.pair(head.layer1.linear, c, c, False)
            last = head.layer2.linear
            last_weight = self.keep(last.weight, (1,c))
            last_bias = float(last.bias.item()) if last.bias is not None else 0.
        self.potential = Potential(
            c, depth, nz, float(main.mean), float(main.std), self.keep(embedding),
            self.keep(ground, (nz,)), self.layers, readout, last_weight, last_bias)

    @torch.no_grad()
    def prepare_layout(self, lib):
        """Pack once before any plans borrow these addresses."""
        checks, self._checks = self._checks, None
        if (self.vector_tables or self.exact is not None or
                not hasattr(lib, "hotpp_prepare_float4") or
                not lib.hotpp_accepts_float4(ct.byref(self.potential))):
            return
        self.centered_tables = (checks is not None and checks.tables is not None
                                and len(checks.tables) == len(self.layers)
                                and hasattr(lib, "hotpp_centered_table_version")
                                and lib.hotpp_centered_table_version() == 1)
        slots = {t.data_ptr(): i for i, t in enumerate(self.storage)}
        for i, layer in enumerate(self.layers):
            index = slots[layer.radial.table]
            source = self.storage[index]
            if self.centered_tables:
                # Preserve the exact canonical v1 export on the host. Extended
                # readouts cannot use the v1 archive, so need no second copy.
                if self.extra is None:
                    self._full_tables.append(source.cpu())
                packed = checks.tables[i].to(source.device)
            else:
                packed = source.permute(0, 2, 3, 1).contiguous()
            setattr(self, "packed_" + str(index), packed)
            self.storage[index] = packed
            layer.radial.table = packed.data_ptr()
        self.vector_tables = True

    @property
    def table_layout(self):
        return 2 if self.centered_tables else int(self.vector_tables)

    def keep(self, t, shape=None):
        if shape is not None and t.shape != shape:
            raise ValueError(f"Expected shape {shape}, got {tuple(t.shape)}")
        item = t.detach().contiguous()
        self.register_buffer("packed_" + str(len(self.storage)), item)
        self.storage.append(item)
        return item.data_ptr()

    def pair(self, layer, k, n, allow=True):
        w = layer.weight.detach().contiguous()
        b = self.keep(layer.bias, (n,)) if layer.bias is not None else None
        matrices = (w, w.t().contiguous())
        result = Pair(Linear(k, n, self.keep(w, (n,k)), b), Linear(n, k, self.keep(matrices[1]), None))
        if not (allow and self.compensated and k in (64,128,192,256) and n in (64,128,192,256)):
            return result
        # Check both directions before enabling either packed matrix.
        packs = []
        for matrix in matrices:
            if not torch.all((matrix == 0) | ((matrix.abs() >= 2.**-64) & (matrix.abs() <= 2.**64))):
                return result
            hi, lo, inv = _pack(matrix)
            approx = (hi.float() + lo.float()/1024.) * inv[:,None]
            if not torch.all((approx - matrix).abs() <= 2.e-6 * matrix.abs()):
                return result
            packs.append((hi,lo,inv))
        for linear, packed in zip((result.forward, result.reverse), packs):
            linear.hi, linear.lo, linear.inverse = map(self.keep, packed)
        self.packed += 1
        return result
