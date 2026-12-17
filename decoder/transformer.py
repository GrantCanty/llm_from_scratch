import torch
from . import model
from . import self_attention


class TransformerBlock(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = self_attention.MultiHeadedAttention(
            d_in = cfg['emb_dim'],
            d_out = cfg['emb_dim'],
            context_len=cfg['context_length'],
            num_heads=cfg['n_heads'],
            dropout=cfg['drop_rate'],
            qkv_bias=cfg['qkv_bias'],
            attention_backend=cfg.get('attention_backend', 'sdpa'),
            flash_attn_func=cfg.get('flash_attn_func'),
            flash_attn_varlen_func=cfg.get('flash_attn_varlen_func'),
            use_rope=(cfg.get('pos_encoding', 'learned') == 'rope'),
            rope_theta=cfg.get('rope_theta', 10000.0))
        self.ff = model.FeedForward(cfg)
        self.norm1 = model.build_norm(cfg)
        self.norm2 = model.build_norm(cfg)
        self.drop_shortcut = torch.nn.Dropout(cfg['drop_rate'])
    
    def forward(self, x, attention_mask=None, document_ids=None, seq_meta=None, position_ids=None):
        shortcut = x
        x = self.norm1(x)
        x = self.att(x, attention_mask=attention_mask, document_ids=document_ids,
                     seq_meta=seq_meta, position_ids=position_ids)
        x = self.drop_shortcut(x)
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut
        return x

        
