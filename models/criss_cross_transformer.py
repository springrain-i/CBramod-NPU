import copy
from typing import Optional, Any, Union, Callable

import torch
import torch.nn as nn
from torch_npu.contrib.module import MultiheadAttention  #用于替换GPU中的multihead attention
from torch_npu.contrib.module.multihead_attention import _MHAConfig
_MHAConfig.set_fussion()  #使用Ascend的Multihead需额外设置的开关
# import torch.nn.functional as F
import warnings
from torch import Tensor
from torch.nn import functional as F
from torch_npu.contrib import transfer_to_npu


class TransformerEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers, norm=None, enable_nested_tensor=True, mask_check=True):
        super().__init__()
        torch._C._log_api_usage_once(f"torch.nn.modules.{self.__class__.__name__}")
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm

    def forward(
            self,
            src: Tensor,
            mask: Optional[Tensor] = None,
            src_key_padding_mask: Optional[Tensor] = None,
            is_causal: Optional[bool] = None) -> Tensor:

        output = src
        for mod in self.layers:
            output = mod(output, src_mask=mask)
        if self.norm is not None:
            output = self.norm(output)
        return output


class TransformerEncoderLayer(nn.Module):
    __constants__ = ['norm_first']

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 2048, dropout: float = 0.1,
                 activation: Union[str, Callable[[Tensor], Tensor]] = F.relu,
                 layer_norm_eps: float = 1e-5, batch_first: bool = False, norm_first: bool = False,
                 bias: bool = True, device=None, dtype=None) -> None:
        factory_kwargs = {'device': device, 'dtype': dtype}
        super().__init__()
        # self.self_attn_s = nn.MultiheadAttention(d_model//2, nhead // 2, dropout=dropout,
        #                                          bias=bias, batch_first=batch_first,
        #                                          **factory_kwargs)
        # self.self_attn_t = nn.MultiheadAttention(d_model//2, nhead // 2, dropout=dropout,
        #                                          bias=bias, batch_first=batch_first,
        #                                          **factory_kwargs)
        # 无batch_first的参数

        # Fit for NPU,which requires the d_model align to 16
        self.required_model = 256 * 2  # NPU ,when a head = 16, required_model = 256, then attn_dim_per_head = 16
        self.expand = nn.Linear(d_model, self.required_model)
        self.compress = nn.Linear(self.required_model, d_model)
        # print("---------------------")
        # print("d_model",d_model)
        # print("nhead",nhead)
        # print("required model",self.required_model)
        # print(f"attn_head_num:{nhead // 2}, attn_dim_per_head:{self.required_model // 2 // (nhead // 2)}")
        # print("---------------------")

        self.self_attn_s = MultiheadAttention(self.required_model//2, nhead // 2, dropout=dropout,
                                              bias=bias)
        self.self_attn_t = MultiheadAttention(self.required_model//2,nhead // 2, dropout=dropout,
                                              bias=bias)

        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model, bias=bias, **factory_kwargs)

        self.norm_first = norm_first
        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps, **factory_kwargs)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps, **factory_kwargs)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        # Legacy string support for activation function.
        if isinstance(activation, str):
            activation = _get_activation_fn(activation)

        # We can't test self.activation in forward() in TorchScript,
        # so stash some information about it instead.
        if activation is F.relu or isinstance(activation, torch.nn.ReLU):
            self.activation_relu_or_gelu = 1
        elif activation is F.gelu or isinstance(activation, torch.nn.GELU):
            self.activation_relu_or_gelu = 2
        else:
            self.activation_relu_or_gelu = 0
        self.activation = activation

    def __setstate__(self, state):
        super().__setstate__(state)
        if not hasattr(self, 'activation'):
            self.activation = F.relu


    def forward(
            self,
            src: Tensor,
            src_mask: Optional[Tensor] = None,
            src_key_padding_mask: Optional[Tensor] = None,
            is_causal: bool = False) -> Tensor:

        x = src
        x = x + self._sa_block(self.norm1(x), src_mask, src_key_padding_mask, is_causal=is_causal)
        x = x + self._ff_block(self.norm2(x))
        return x

    # self-attention block
    def _sa_block(self, x: Tensor,
                  attn_mask: Optional[Tensor], key_padding_mask: Optional[Tensor], is_causal: bool = False) -> Tensor:
        bz, ch_num, patch_num, patch_size = x.shape
        x = self.expand(x) # change 200 to 256 (patch_size -> required_model)
        # expand patch_num to 16
        target_patch_num = ((patch_num + 15) // 16) * 16  # 计算最近的16的倍数
        pad_length = target_patch_num - patch_num
        # print("---------------------")
        # print("bz:",bz)
        # print("ch_num",ch_num)
        # print("patch_num",patch_num)
        # print(f"xs->tgt_len:{ch_num}, src_len:{ch_num}")
        # print("---------------------")
        #xs = x[:, :, :, :patch_size // 2]
        #xt = x[:, :, :, patch_size // 2:]
        current_model = self.required_model // 2
        xs = x[:, :, :, :current_model]
        xt = x[:, :, :, current_model:]
        xt_padded = F.pad(xt, (0, 0, 0, pad_length, 0, 0))   # xs的patch_num无需pad,因为其不是src_len或tgt_len

        xs = xs.transpose(1, 2).contiguous().view(bz*patch_num*ch_num, current_model) #NPU only support 2D
        xt = xt_padded.contiguous().view(bz*ch_num*target_patch_num, current_model)

        
        # 另外似乎也无need_weights参数,后续再看看,不过默认为False,而NPU对应的`need_head_weight`也默认为False,所以理论上不用再设置
        if key_padding_mask is None:  #当前NPU的Multihead Attention必须要求传入key_padding_mask，不可以为None
            xs_key_padding_mask = torch.zeros((bz*patch_num*ch_num, current_model), 
                                              dtype = torch.bool, device = xs.device)
            xt_key_padding_mask = torch.zeros((bz*ch_num*target_patch_num, current_model), 
                                              dtype = torch.bool, device = xt.device)
        else:
            xs_key_padding_mask = key_padding_mask
            xt_key_padding_mask = F.pad(key_padding_mask, (0, pad_length), value=True)
        xs = self.self_attn_s(xs, xs, xs,
                             bsz = bz*patch_num,
                             tgt_len = ch_num,
                             s_len = ch_num,
                             attn_mask = attn_mask,
                             key_padding_mask=xs_key_padding_mask,
                             )[0]
        xs = xs.contiguous().view(bz, patch_num, ch_num, current_model).transpose(1, 2)
        xt = self.self_attn_t(xt, xt, xt,
                              bsz = bz*ch_num,
                              tgt_len = target_patch_num,
                              s_len = target_patch_num,
                              attn_mask = attn_mask,
                              key_padding_mask=xt_key_padding_mask,
                              )[0]
        xt = xt.contiguous().view(bz, ch_num, target_patch_num, current_model)
        xt = xt[:, :, :patch_num,:]
        x = torch.concat((xs, xt), dim=3)
        x = self.compress(x) # change 256 to 200
        return self.dropout1(x)

    # feed forward block
    def _ff_block(self, x: Tensor) -> Tensor:
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.dropout2(x)



def _get_activation_fn(activation: str) -> Callable[[Tensor], Tensor]:
    if activation == "relu":
        return F.relu
    elif activation == "gelu":
        return F.gelu

    raise RuntimeError(f"activation should be relu/gelu, not {activation}")

def _get_clones(module, N):
    # FIXME: copy.deepcopy() is not defined on nn.module
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def _get_seq_len(
        src: Tensor,
        batch_first: bool
) -> Optional[int]:

    if src.is_nested:
        return None
    else:
        src_size = src.size()
        if len(src_size) == 2:
            # unbatched: S, E
            return src_size[0]
        else:
            # batched: B, S, E if batch_first else S, B, E
            seq_len_pos = 1 if batch_first else 0
            return src_size[seq_len_pos]


def _detect_is_causal_mask(
        mask: Optional[Tensor],
        is_causal: Optional[bool] = None,
        size: Optional[int] = None,
) -> bool:
    """Return whether the given attention mask is causal.

    Warning:
    If ``is_causal`` is not ``None``, its value will be returned as is.  If a
    user supplies an incorrect ``is_causal`` hint,

    ``is_causal=False`` when the mask is in fact a causal attention.mask
       may lead to reduced performance relative to what would be achievable
       with ``is_causal=True``;
    ``is_causal=True`` when the mask is in fact not a causal attention.mask
       may lead to incorrect and unpredictable execution - in some scenarios,
       a causal mask may be applied based on the hint, in other execution
       scenarios the specified mask may be used.  The choice may not appear
       to be deterministic, in that a number of factors like alignment,
       hardware SKU, etc influence the decision whether to use a mask or
       rely on the hint.
    ``size`` if not None, check whether the mask is a causal mask of the provided size
       Otherwise, checks for any causal mask.
    """
    # Prevent type refinement
    make_causal = (is_causal is True)

    if is_causal is None and mask is not None:
        sz = size if size is not None else mask.size(-2)
        causal_comparison = _generate_square_subsequent_mask(
            sz, device=mask.device, dtype=mask.dtype)

        # Do not use `torch.equal` so we handle batched masks by
        # broadcasting the comparison.
        if mask.size() == causal_comparison.size():
            make_causal = bool((mask == causal_comparison).all())
        else:
            make_causal = False

    return make_causal


def _generate_square_subsequent_mask(
        sz: int,
        device: torch.device = torch.device(torch._C._get_default_device()),  # torch.device('cpu'),
        dtype: torch.dtype = torch.get_default_dtype(),
) -> Tensor:
    r"""Generate a square causal mask for the sequence. The masked positions are filled with float('-inf').
        Unmasked positions are filled with float(0.0).
    """
    return torch.triu(
        torch.full((sz, sz), float('-inf'), dtype=dtype, device=device),
        diagonal=1,
    )


if __name__ == '__main__':
    encoder_layer = TransformerEncoderLayer(
        d_model=256, nhead=4, dim_feedforward=1024, batch_first=True, norm_first=True,
        activation=F.gelu
    )
    encoder = TransformerEncoder(encoder_layer, num_layers=2, enable_nested_tensor=False)
    encoder = encoder.cuda()

    a = torch.randn((4, 19, 30, 256)).cuda()
    b = encoder(a)
    print(a.shape, b.shape)