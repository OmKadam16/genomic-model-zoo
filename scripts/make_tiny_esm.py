"""Create a tiny random HF EsmForMaskedLM (for Rust parity tests). Usage: make_tiny_esm.py OUT [--token-dropout] [--emb-ln-before] [--absolute]"""
import sys, torch
from transformers import EsmConfig, EsmForMaskedLM
out = sys.argv[1]
torch.manual_seed(0)
cfg = EsmConfig(vocab_size=33, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64,
                max_position_embeddings=1026, position_embedding_type="absolute" if "--absolute" in sys.argv else "rotary", pad_token_id=1, mask_token_id=32,
                token_dropout="--token-dropout" in sys.argv, emb_layer_norm_before="--emb-ln-before" in sys.argv,
                layer_norm_eps=1e-5)
m = EsmForMaskedLM(cfg).eval()
for p in m.parameters():
    torch.nn.init.normal_(p, std=0.2) if p.dim() > 1 else torch.nn.init.normal_(p, std=0.1)
m.save_pretrained(out, safe_serialization=True)
print("saved", out, "token_dropout", cfg.token_dropout, "emb_ln_before", cfg.emb_layer_norm_before)
