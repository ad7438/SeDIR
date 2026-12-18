"""Reliability-guided Semantic-Detail Interaction, using channel attention."""
import copy,math
import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange
from torch.utils.checkpoint import checkpoint
from model.net import modulate_2d

class SemanticDetailConsistency(nn.Module):
    def __init__(self,semantic_channels,detail_channels,channels):
        super().__init__()
        self.semantic_proj=nn.Conv2d(semantic_channels,channels,1,bias=False)
        self.detail_proj=nn.Conv2d(detail_channels,channels,1,bias=False)
        self.semantic_local=nn.Conv2d(channels,channels,3,padding=1,groups=channels,bias=False)
        self.detail_local=nn.Conv2d(channels,channels,3,padding=1,groups=channels,bias=False)

    def forward(self,semantic,detail):
        if detail.shape[-2:]!=semantic.shape[-2:]:
            detail=F.interpolate(detail,size=semantic.shape[-2:],mode='bilinear',align_corners=False)
        s=self.semantic_proj(semantic);d=self.detail_proj(detail)
        high=d-F.avg_pool2d(d,3,stride=1,padding=1,count_include_pad=False)
        sl=self.semantic_local(s);dl=self.detail_local(d)
        with torch.autocast(device_type='cuda',enabled=False):
            agreement=(1+F.cosine_similarity(sl.float(),dl.float(),dim=1,eps=1e-6).clamp(-1,1))[:,None]*.5
        return s,d,high,agreement

class ReliabilityDetailDemand(nn.Module):
    def __init__(self,channels,condition_channels=256,epsilon=.2):
        super().__init__()
        if not 0<epsilon<=1:raise ValueError('epsilon must be in (0,1]')
        self.epsilon=float(epsilon)
        hidden=max(8,min(64,channels//4))
        self.condition_proj=nn.Linear(condition_channels,4)
        self.demand=nn.Sequential(nn.Conv2d(3*channels+5,hidden,1,bias=False),
                                  nn.GroupNorm(8,hidden),nn.SiLU(),
                                  nn.Conv2d(hidden,hidden,3,padding=1,groups=hidden,bias=False),
                                  nn.SiLU(),nn.Conv2d(hidden,1,1))
        nn.init.normal_(self.demand[-1].weight,std=.01)
        nn.init.constant_(self.demand[-1].bias,-1.)

    def forward(self,x,semantic,high,agreement,condition):
        c=self.condition_proj(condition)[:,:,None,None].expand(-1,-1,*x.shape[-2:])
        strength=high.abs().mean(dim=1,keepdim=True)
        features=torch.cat((x,semantic,(x-semantic).abs(),strength,c),dim=1)
        need=torch.sigmoid(self.demand(features).float())
        reliability=need*(self.epsilon+(1-self.epsilon)*agreement)
        return need,reliability

class ReliabilityConditionalAttention(nn.Module):
    def __init__(self,original,channels,detail_scale_init=.1):
        super().__init__()
        self.num_heads=original.num_heads
        if channels%self.num_heads:raise ValueError('Channels must be divisible by heads')
        # Keep the original semantic attention path and its initialization.
        self.q_proj=copy.deepcopy(original.q_proj)
        self.q_dw=copy.deepcopy(original.q_dw)
        self.kv_proj=copy.deepcopy(original.kv_proj)
        self.kv_dw=copy.deepcopy(original.kv_dw)
        self.project_out=copy.deepcopy(original.project_out)
        self.temperature=nn.Parameter(original.temperature.detach().clone())
        def detail_projection():
            return nn.Sequential(nn.Conv2d(channels,channels,1,bias=False),
                                 nn.Conv2d(channels,channels,3,padding=1,groups=channels,bias=False))
        self.detail_key=detail_projection();self.high_value=detail_projection()
        initial=math.log(math.expm1(detail_scale_init))
        self.alpha_raw=nn.Parameter(torch.tensor(initial))
        self.beta_raw=nn.Parameter(torch.tensor(initial))

    def forward(self,x,semantic,detail,high,reliability):
        b,c,h,w=x.shape
        q=self.q_dw(self.q_proj(x))
        ks,vs=self.kv_dw(self.kv_proj(semantic)).chunk(2,dim=1)
        k=ks+F.softplus(self.alpha_raw)*reliability*self.detail_key(detail)
        v=vs+F.softplus(self.beta_raw)*reliability*self.high_value(high)
        output_dtype=q.dtype
        # FP32 normalized attention also supports autocast without an HW x HW matrix.
        with torch.autocast(device_type='cuda',enabled=False):
            q=rearrange(q.float(),'b (heads c) h w -> b heads c (h w)',heads=self.num_heads)
            k=rearrange(k.float(),'b (heads c) h w -> b heads c (h w)',heads=self.num_heads)
            v=rearrange(v.float(),'b (heads c) h w -> b heads c (h w)',heads=self.num_heads)
            q=F.normalize(q,dim=-1);k=F.normalize(k,dim=-1)
            attention=((q@k.transpose(-2,-1))*self.temperature.float()).softmax(dim=-1)
            out=attention@v
            out=rearrange(out,'b heads c (h w) -> b (heads c) h w',h=h,w=w)
        return self.project_out(out.to(output_dtype))

class ReliabilitySemanticDetailInteraction(nn.Module):
    def __init__(self,original,channels,semantic_channels,detail_channels,epsilon=.2,detail_scale_init=.1,activation_checkpointing=True):
        super().__init__()
        self.activation_checkpointing=bool(activation_checkpointing)
        self.normq=copy.deepcopy(original.normq)
        self.normkv=copy.deepcopy(original.normkv)
        self.norm2=copy.deepcopy(original.norm2)
        self.ffn=copy.deepcopy(original.ffn)
        self.adaLN_modulation=copy.deepcopy(original.adaLN_modulation)
        self.sdc=SemanticDetailConsistency(semantic_channels,detail_channels,channels)
        self.rde=ReliabilityDetailDemand(channels,epsilon=epsilon)
        self.rca=ReliabilityConditionalAttention(original.cross_attention,channels,detail_scale_init)

    def forward(self,x,c,cond,detail):
        if self.activation_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(self._forward,x,c,cond,detail,use_reentrant=False,preserve_rng_state=True)
        return self._forward(x,c,cond,detail)

    def _forward(self,x,c,cond,detail):
        if x.shape[-2:]!=cond.shape[-2:]:raise ValueError('Semantic condition must match diffusion resolution')
        semantic=self.normkv(cond)
        aligned_s,aligned_d,high,agreement=self.sdc(semantic,detail)
        need,reliability=self.rde(x,aligned_s,high,agreement,c)
        shift_a,scale_a,gate_a,shift_f,scale_f,gate_f=self.adaLN_modulation(c).chunk(6,dim=1)
        query=modulate_2d(self.normq(x),shift_a,scale_a)
        x=x+gate_a[:,:,None,None]*self.rca(query,semantic,aligned_d,high,reliability)
        x=x+gate_f[:,:,None,None]*self.ffn(modulate_2d(self.norm2(x),shift_f,scale_f))
        return x
