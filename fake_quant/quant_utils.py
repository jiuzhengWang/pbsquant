import math
import transformers
import torch
import hadamard_utils


def get_minq_maxq(bits, sym):
    if sym:
        maxq = torch.tensor(2 ** (bits - 1) - 1)
        minq = -maxq - 1
    else:
        maxq = torch.tensor(2**bits - 1)
        minq = 0

    return minq, maxq


def asym_quant(x, scale, zero, maxq):
    scale = scale.to(x.device)
    zero = zero.to(x.device)
    q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
    return q, scale, zero


def asym_dequant(q, scale, zero):
    return scale * (q - zero)


def asym_quant_dequant(x, scale, zero, maxq):
    return asym_dequant(*asym_quant(x, scale, zero, maxq))


def sym_quant(x, scale, maxq):
    scale = scale.to(x.device)
    q = torch.clamp(torch.round(x / scale), -(maxq + 1), maxq)
    return q, scale


def sym_dequant(q, scale):
    return scale * q


def sym_quant_dequant(x, scale, maxq):
    return sym_dequant(*sym_quant(x, scale, maxq))


def two_compl(x, bits: int):
    return torch.where(x < 0, 2**bits + x, x)


# Pack the int tensor. Each uint8 stores two int4 value.
def pack_i4(q):
    assert torch.is_signed(q), "The tensor to be packed should be signed int"
    minq, maxq = get_minq_maxq(4, True)
    assert torch.all(torch.logical_and(q >= minq, q <= maxq))

    q_i8 = two_compl(q.to(dtype=torch.int8), 4).to(torch.uint8)
    q_i4 = q_i8[:, 0::2] | (q_i8[:, 1::2] << 4)
    return q_i4


# Unpack the quantized int4 tensor (stored in uint8) into int32 tensor.
def unpack_i4(x: torch.Tensor):
    assert x.dtype == torch.uint8, "The tensor to be unpacked should be stored in uint8"

    out_shape = list(x.shape)
    out_shape[-1] *= 2  # Each uint8 packs two numbers

    # Low 4 bits
    x0 = (x & 0x0F).to(torch.int8)
    x0[x0 >= 8] -= 16
    x0 = x0.view(-1, x0.shape[-1])

    # High 4 bits
    x1 = ((x & 0xF0) >> 4).to(torch.int8)
    x1[x1 >= 8] -= 16
    x1 = x1.view(-1, x1.shape[-1])

    out = torch.empty(out_shape, device=x.device, dtype=torch.int32)
    out = out.view(-1, out.shape[-1])
    # Interleaving
    out[:, 0::2] = x0
    out[:, 1::2] = x1

    return out.view(out_shape)


class ActQuantizer(torch.nn.Module):

    """
    A class for quantizing the activations. We only support (both sym. and asym.) per-token quantization
    for the activations.
    """

    def __init__(self):
        super(ActQuantizer, self).__init__()
        self.register_buffer("maxq", torch.tensor(0))
        self.register_buffer("scale", torch.zeros(1))
        self.register_buffer("zero", torch.zeros(1))
        self.bits = 16

    def free(self):
        self.zero = None
        self.scale = None

    def forward(self, x):
        x_dtype = x.dtype
        if self.bits == 16:
            return x
        elif self.sym:
            return sym_quant_dequant(x, self.scale, self.maxq).to(x_dtype)
        return asym_quant_dequant(x, self.scale, self.zero, self.maxq).to(x_dtype)

    # Different from `forward`, this method returns quantized integers, scales (and zeros if asymmetric).
    def quantize(self, x):
        if self.sym:
            return sym_quant(x, self.scale, self.maxq)
        else:
            return asym_quant(x, self.scale, self.zero, self.maxq)

    def configure(self, bits, groupsize=-1, sym=False, clip_ratio=1.0):
        _, self.maxq = get_minq_maxq(bits, sym)
        self.bits = bits
        self.groupsize = groupsize
        self.sym = sym
        self.clip_ratio = clip_ratio
        assert (
            self.clip_ratio <= 1 and self.clip_ratio > 0
        ), "Clip ratio should be in (0, 1]"

    def find_params_per_token_groupwise(self, x):
        init_shape = x.shape
        reshaped_x = x.reshape(
            -1, x.shape[-2], x.shape[-1] // self.groupsize, self.groupsize
        )

        xmax = torch.amax(reshaped_x, dim=3, keepdim=True) * self.clip_ratio
        xmin = torch.amin(reshaped_x, dim=3, keepdim=True) * self.clip_ratio
        if self.sym:
            xmax = torch.maximum(torch.abs(xmin), xmax)
            tmp = xmax == 0
            self.scale = xmax / self.maxq
            self.scale[tmp] = 1
            self.zero = torch.zeros_like(self.scale)
        else:
            tmp = (xmin == 0) & (xmax == 0)
            xmin[tmp] = -1
            xmax[tmp] = +1
            self.scale = (xmax - xmin) / self.maxq
            self.zero = torch.round(-xmin / self.scale)

        self.scale = self.scale.repeat(1, 1, 1, self.groupsize).reshape(init_shape)
        self.zero = self.zero.repeat(1, 1, 1, self.groupsize).reshape(init_shape)

    def find_params(self, x):
        if self.bits == 16:
            return

        dev = x.device
        self.maxq = self.maxq.to(dev)

        init_shape = x.shape

        if self.groupsize > 0:
            # group-wise per-token quantization
            self.find_params_per_token_groupwise(x)
            return

        reshaped_x = x.reshape((-1, x.shape[-1]))

        tmp = torch.zeros(reshaped_x.shape[0], device=dev)
        xmin = torch.minimum(reshaped_x.min(1)[0], tmp) * self.clip_ratio
        xmax = torch.maximum(reshaped_x.max(1)[0], tmp) * self.clip_ratio
        if self.sym:
            xmax = torch.maximum(torch.abs(xmin), xmax)
            tmp = xmax == 0
            self.scale = (xmax / self.maxq).unsqueeze(1).repeat(1, reshaped_x.shape[-1])
            self.scale[tmp] = 1
            self.scale = self.scale.reshape(init_shape)
            self.zero = torch.zeros_like(self.scale)
        else:
            tmp = (xmin == 0) & (xmax == 0)
            xmin[tmp] = -1
            xmax[tmp] = +1
            self.scale = (xmax - xmin) / self.maxq
            self.zero = torch.round(-xmin / self.scale)

            self.scale = (
                self.scale.unsqueeze(1)
                .repeat(1, reshaped_x.shape[-1])
                .reshape(init_shape)
            )
            self.zero = (
                self.zero.unsqueeze(1)
                .repeat(1, reshaped_x.shape[-1])
                .reshape(init_shape)
            )


class BlockActQuantizer(torch.nn.Module):
    """
    Per-block activation quantizer.
    Input is expected as (..., num_blocks, block_size).
    Each block is quantized independently with its own scale.
    """

    def __init__(self):
        super(BlockActQuantizer, self).__init__()
        self.register_buffer("maxq", torch.tensor(0))
        self.register_buffer("scale", torch.zeros(1))
        self.register_buffer("zero", torch.zeros(1))
        self.bits = 16
        self.sym = True
        self.clip_ratio = 1.0

    def configure(self, bits, sym=True, clip_ratio=1.0):
        _, self.maxq = get_minq_maxq(bits, sym)
        self.bits = bits
        self.sym = sym
        self.clip_ratio = clip_ratio
        assert (
            self.clip_ratio <= 1 and self.clip_ratio > 0
        ), "Clip ratio should be in (0, 1]"

    def find_params(self, x):
        if self.bits == 16:
            return

        dev = x.device
        self.maxq = self.maxq.to(dev)

        init_shape = x.shape
        reshaped = x.reshape(-1, init_shape[-2], init_shape[-1])
        # reshaped.shape = [N=bsz*seq, num_blocks, block_size]
        # TBS quantization granularity: per-(token, block) — each (token, block)
        # gets its own absmax. scale.shape = [N, num_blocks, 1].
        # The accelerated kernel must accept ratio of shape [M, num_blocks].

        if self.sym:
            xmax = (
                torch.amax(torch.abs(reshaped), dim=-1, keepdim=True) * self.clip_ratio
            )
            tmp = xmax == 0
            self.scale = xmax / self.maxq
            # Avoid 0-division without hijacking per-token max_scale in PBS-int
            # (matches tbs_int_quant/kernel.cu:170 and e2e/tbs/nn.py:140).
            self.scale[tmp] = 1e-9
        else:
            xmin = torch.amin(reshaped, dim=-1, keepdim=True) * self.clip_ratio
            xmax = torch.amax(reshaped, dim=-1, keepdim=True) * self.clip_ratio
            tmp = (xmin == 0) & (xmax == 0)
            xmin[tmp] = -1
            xmax[tmp] = +1
            self.scale = (xmax - xmin) / self.maxq
            self.zero = torch.round(-xmin / self.scale)

    def quantize(self, x):
        if self.bits == 16:
            return x
        if self.sym:
            q = torch.clamp(torch.round(x / self.scale), -(self.maxq + 1), self.maxq)
            return q
        else:
            q = torch.clamp(torch.round(x / self.scale) + self.zero, 0, self.maxq)
            return q

    def dequantize(self, q):
        if self.bits == 16:
            return q
        if self.sym:
            return self.scale * q
        else:
            return self.scale * (q - self.zero)

    def forward(self, x):
        if self.bits == 16:
            return x
        x_dtype = x.dtype
        q = self.quantize(x)
        return self.dequantize(q).to(x_dtype)


class ActQuantWrapper(torch.nn.Module):
    """
    This class is a wrapper for the activation quantization.
    We extract the FP features in the forward pass and quantize the rest using
    the self.quantizer object.
    If a rotation Q is provided, the weight matrix will be rotated,
    a pre-forward hook will be registerd to rotate the activation before quantization.
    """

    def __init__(self, module: torch.nn.Linear):
        super(ActQuantWrapper, self).__init__()
        assert isinstance(module, torch.nn.Linear)
        self.module = module
        self.weight = module.weight
        self.bias = module.bias
        self.quantizer = ActQuantizer()
        self.out_quantizer = ActQuantizer()
        self.block_quantizer = BlockActQuantizer()
        self.register_buffer("had_K", torch.tensor(0))
        self._buffers["had_K"] = None
        self.K = 1
        self.online_full_had = False
        self.online_partial_had = False
        self.had_dim = 0
        self.fp32_had = False
        self.use_block_quant = False
        # use_perm_block_rotation: block Hadamard online + per-token quant + standard GEMM.
        # Pairs with offline-folded permutation (see permutation_utils.fold_perm_into_mlp).
        self.use_perm_block_rotation = False
        self.block_size = -1
        # TBS INT-ratio scheme (per-(token,block) fp scale → INT ratio + per-token global)
        # Mathematically equivalent to fp scale, but maps to an integer kernel mainloop.
        self.tbs_intratio = False
        self.tbs_ratio_max = 1023

    def extra_repr(self) -> str:
        if self.use_block_quant:
            str_ = f"Block Quantizer Bits: {self.block_quantizer.bits} (block_size={self.block_size}"
            if self.tbs_intratio:
                str_ += f", INT ratio R={self.tbs_ratio_max}"
            str_ += ")"
            if self.block_quantizer.bits < 16:
                str_ += (
                    " (Symmetric Per-Block)"
                    if self.block_quantizer.sym
                    else " (Asymmetric Per-Block)"
                )
        elif self.use_perm_block_rotation:
            str_ = f"Input Quantizer Bits: {self.quantizer.bits} (block_H + per-token, block_size={self.block_size})"
            if self.quantizer.bits < 16:
                str_ += (
                    " (Asymmetric Per-Token)"
                    if not self.quantizer.sym
                    else " (Symmetric Per-Token)"
                )
        else:
            str_ = f"Input Quantizer Bits: {self.quantizer.bits}"
            if self.quantizer.bits < 16:
                str_ += (
                    " (Asymmetric Per-Token)"
                    if not self.quantizer.sym
                    else " (Symmetric Per-Token)"
                )

        str_ += f"\nOutput Quantizer Bits: {self.out_quantizer.bits}"
        if self.out_quantizer.bits < 16:
            str_ += (
                " (Asymmetric Per-Token)"
                if not self.out_quantizer.sym
                else " (Symmetric Per-Token)"
            )

        return str_

    def _forward_block_quant(self, x, x_dtype):
        """Block-wise Hadamard + per-block quantization + block-wise GEMM with per-block dequantization."""
        init_shape = x.shape
        hidden_size = init_shape[-1]
        num_blocks = hidden_size // self.block_size

        # Step 1: Block-wise Hadamard rotation (on block_size dimension, per block)
        assert hadamard_utils.is_pow2(
            self.block_size
        ), f"TBS block_size must be power of 2 for Hadamard, got {self.block_size}"
        if self.fp32_had:
            x = x.float()
        x = x.reshape(-1, num_blocks, self.block_size)
        x = hadamard_utils.hadamard_transform_safe(
            x, scale=1 / math.sqrt(self.block_size)
        )
        if self.fp32_had:
            x = x.to(x_dtype)
        x = x.reshape(init_shape)

        # Step 2-4: Quantization + GEMM
        if self.block_quantizer.bits == 16:
            # Quantizer not configured yet (e.g., during GPTQ weight quant before activation config)
            x = x.reshape(init_shape)
            x = self.module(x).to(x_dtype)
        else:
            # Block quantization + block-wise GEMM with per-block dequantization
            x_blocks = x.reshape(-1, num_blocks, self.block_size)
            self.block_quantizer.find_params(x_blocks)
            x_quant = self.block_quantizer.quantize(x_blocks)

            W = self.module.weight
            out_features = W.shape[0]
            N = x_quant.shape[0]

            if self.tbs_intratio:
                # ── INT ratio path: per-(token, block) ──
                # block_quantizer.scale.shape = [N, num_blocks, 1]   (per-(token, block))
                #
                # Math:
                #   ratio[m, g]   = round(scale[m, g] / max_g(scale[m, g]) * R)   # [N, num_blocks]
                #   a_global[m]   = max_g(scale[m, g]) / R                         # [N]
                #   output[m, n]  = a_global[m] * Σ_g ratio[m, g] * (x_int @ W.T)[m, n, g]
                #                 = a_global[m] * ([ratio * x_int] @ W.T)[m, n]
                # Folding ratio into x_quant before a single pure-FP32 GEMM (TF32 off)
                # is algebraically identical to the per-block loop (rel_l2 < 1e-7)
                # while avoiding 64-112 small Python-loop kernel launches.
                R = float(self.tbs_ratio_max)
                scale_2d = self.block_quantizer.scale[
                    :, :, 0
                ].float()  # [N, num_blocks]
                max_scale = scale_2d.amax(dim=-1).clamp_(min=1e-9)  # [N]
                ratio = (
                    (scale_2d / max_scale.unsqueeze(-1) * R).round().clamp_(0.0, R)
                )  # [N, num_blocks]
                a_global = max_scale / R  # [N]

                x_scaled = (x_quant.float() * ratio.unsqueeze(-1)).reshape(
                    N, hidden_size
                )
                prev_tf32 = torch.backends.cuda.matmul.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = False
                try:
                    output = (x_scaled @ W.float().T) * a_global.unsqueeze(-1)
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = prev_tf32
            else:
                # FP-scale path: per-(token, block) FP32 dequant folded into single pure-FP32 GEMM.
                x_deq = (
                    x_quant.float() * self.block_quantizer.scale.float()
                ).reshape(N, hidden_size)
                prev_tf32 = torch.backends.cuda.matmul.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = False
                try:
                    output = x_deq @ W.float().T
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = prev_tf32

            if self.bias is not None:
                output += self.bias.float()

            x = output.to(x_dtype).reshape(*init_shape[:-1], out_features)

        # Step 5: Output quantization (per-token, unchanged)
        if self.out_quantizer.bits < 16:
            self.out_quantizer.find_params(x)
            x = self.out_quantizer(x).to(x_dtype)
            self.out_quantizer.free()

        return x

    def _forward_perm(self, x, x_dtype):
        """Block-wise Hadamard + per-token quantization + standard GEMM.

        Used by both calibrated-permutation and identity-permutation (Naive) paths.
        Only the block rotation and per-token quantization run online; any calibrated
        permutation has already been folded into the MLP weights offline.
        """
        init_shape = x.shape
        num_blocks = init_shape[-1] // self.block_size
        assert hadamard_utils.is_pow2(
            self.block_size
        ), f"permute block_size must be power of 2 for Hadamard, got {self.block_size}"

        # Block-wise Hadamard rotation.
        if self.fp32_had:
            x = x.float()
        x = x.reshape(-1, num_blocks, self.block_size)
        x = hadamard_utils.hadamard_transform_safe(
            x, scale=1 / math.sqrt(self.block_size)
        )
        if self.fp32_had:
            x = x.to(x_dtype)
        x = x.reshape(init_shape)

        # Per-token quantization (same as the default path tail).
        if self.quantizer.bits < 16:
            self.quantizer.find_params(x)
            x = self.quantizer(x).to(x_dtype)
            self.quantizer.free()

        x = self.module(x).to(x_dtype)

        if self.out_quantizer.bits < 16:
            self.out_quantizer.find_params(x)
            x = self.out_quantizer(x).to(x_dtype)
            self.out_quantizer.free()

        return x

    def forward(self, x):
        x_dtype = x.dtype

        if self.use_block_quant:
            return self._forward_block_quant(x, x_dtype)

        if self.use_perm_block_rotation:
            return self._forward_perm(x, x_dtype)

        # Rotate, if needed
        if self.online_full_had:
            if self.fp32_had:  # Full Hadamard in FP32
                x = hadamard_utils.matmul_hadU_cuda(x.float(), self.had_K, self.K).to(
                    x_dtype
                )
            else:  # Full Hadamard in FP16
                x = hadamard_utils.matmul_hadU_cuda(x, self.had_K, self.K)

        elif self.online_partial_had:
            # todo: implement this in QAttention to avoid reshaping!

            if self.fp32_had:
                x = x.float()

            init_shape = x.shape
            num_blocks = init_shape[-1] // self.had_dim
            # Apply normalized H_num_blocks across the num_blocks dim, per head_dim coord.
            # matmul_hadU_cuda already handles the K-decomposition (H_num_blocks = had_K ⊗ H_(num_blocks/K)),
            # so it works for both K==1 (Llama) and K!=1 with num_blocks > K (e.g. Llama-3.2-3B, 24 heads, K=12).
            x = x.reshape(-1, num_blocks, self.had_dim).transpose(1, 2).contiguous()
            x = hadamard_utils.matmul_hadU_cuda(x, self.had_K, self.K)
            x = x.transpose(1, 2)

            if self.fp32_had:
                x = x.to(x_dtype)
            x = x.reshape(init_shape)

        if self.quantizer.bits < 16:  # Quantize, if needed
            self.quantizer.find_params(x)
            x = self.quantizer(x).to(x_dtype)
            self.quantizer.free()

        x = self.module(x).to(x_dtype)

        if self.out_quantizer.bits < 16:  # Quantize the output, if needed
            self.out_quantizer.find_params(x)
            x = self.out_quantizer(x).to(x_dtype)
            self.out_quantizer.free()

        return x


class WeightQuantizer(torch.nn.Module):
    """From GPTQ Repo"""

    def __init__(self, shape=1):
        super(WeightQuantizer, self).__init__()
        self.register_buffer("maxq", torch.tensor(0))
        self.register_buffer("scale", torch.zeros(shape))
        self.register_buffer("zero", torch.zeros(shape))

    def configure(
        self,
        bits,
        perchannel=False,
        sym=True,
        mse=False,
        norm=2.4,
        grid=100,
        maxshrink=0.8,
    ):
        self.bits = bits
        self.perchannel = perchannel
        self.sym = sym
        self.mse = mse
        self.norm = norm
        self.grid = grid
        self.maxshrink = maxshrink
        if sym:
            self.maxq = torch.tensor(2 ** (bits - 1) - 1)
        else:
            self.maxq = torch.tensor(2**bits - 1)

    def find_params(self, x):
        if self.bits == 16:
            return
        dev = x.device
        self.maxq = self.maxq.to(dev)

        shape = x.shape
        if self.perchannel:
            x = x.flatten(1)
        else:
            x = x.flatten().unsqueeze(0)

        tmp = torch.zeros(x.shape[0], device=dev)
        xmin = torch.minimum(x.min(1)[0], tmp)
        xmax = torch.maximum(x.max(1)[0], tmp)

        if self.sym:
            xmax = torch.maximum(torch.abs(xmin), xmax).clamp(min=1e-5)
            self.scale = xmax / self.maxq
            self.zero = torch.zeros_like(self.scale)
        else:
            tmp = (xmin == 0) & (xmax == 0)
            xmin[tmp] = -1
            xmax[tmp] = +1
            self.scale = (xmax - xmin).clamp(min=1e-5) / self.maxq
            self.zero = torch.round(-xmin / self.scale)

        if self.mse:
            best = torch.full([x.shape[0]], float("inf"), device=dev)
            for i in range(int(self.maxshrink * self.grid)):
                p = 1 - i / self.grid
                xmin1 = p * xmin
                xmax1 = p * xmax

                if self.sym:
                    scale1 = xmax1 / self.maxq
                    zero1 = torch.zeros_like(scale1)
                    q = sym_quant_dequant(x, scale1.unsqueeze(1), self.maxq)
                else:
                    scale1 = (xmax1 - xmin1) / self.maxq
                    zero1 = torch.round(-xmin1 / scale1)
                    q = asym_quant_dequant(
                        x, scale1.unsqueeze(1), zero1.unsqueeze(1), self.maxq
                    )

                q -= x
                q.abs_()
                q.pow_(self.norm)
                err = torch.sum(q, 1)
                tmp = err < best
                if torch.any(tmp):
                    best[tmp] = err[tmp]
                    self.scale[tmp] = scale1[tmp]
                    self.zero[tmp] = zero1[tmp]
        if not self.perchannel:
            tmp = shape[0]
            self.scale = self.scale.repeat(tmp)
            self.zero = self.zero.repeat(tmp)

        shape = [-1] + [1] * (len(shape) - 1)
        self.scale = self.scale.reshape(shape)
        self.zero = self.zero.reshape(shape)
        return

    # TODO: This should be better refactored into `forward`, which applies quantize and dequantize. A new method `quantize` should be added (if needed) to return the quantized integers and scales, like in ActQuantizer.
    def quantize(self, x):
        x_dtype = x.dtype
        if self.ready() and self.bits < 16:
            if self.sym:
                return sym_quant_dequant(x, self.scale, self.maxq).to(x_dtype)
            return asym_quant_dequant(x, self.scale, self.zero, self.maxq).to(x_dtype)
        return x

    def enabled(self):
        return self.maxq > 0

    def ready(self):
        return torch.all(self.scale != 0)


def add_actquant(
    module,
    name="",
    layers=[
        torch.nn.Linear,
        ActQuantWrapper,
        transformers.models.falcon.modeling_falcon.FalconLinear,
    ],
):
    if isinstance(module, ActQuantWrapper):
        return
    for attr in dir(module):
        tmp = getattr(module, attr)
        if type(tmp) in layers:
            setattr(module, attr, ActQuantWrapper(tmp))
        if type(tmp) == torch.nn.Sequential:
            replaced = []
            for i, child in enumerate(tmp.children()):
                if type(child) in layers:
                    replaced.append(ActQuantWrapper(child))
                else:
                    replaced.append(child)
            setattr(module, attr, torch.nn.Sequential(*replaced))
        if type(tmp) == torch.nn.ModuleList:
            replaced = []
            for i, child in enumerate(tmp.children()):
                if type(child) in layers:
                    replaced.append(ActQuantWrapper(child))
                else:
                    replaced.append(child)
            setattr(module, attr, torch.nn.ModuleList(replaced))
    for name1, child in module.named_children():
        add_actquant(child, name + "." + name1 if name != "" else name1, layers)


def find_qlayers(module, layers=[torch.nn.Linear, ActQuantWrapper], name=""):
    if type(module) in layers:
        return {name: module}
    res = {}
    for name1, child in module.named_children():
        res.update(
            find_qlayers(
                child, layers=layers, name=name + "." + name1 if name != "" else name1
            )
        )
    return res
