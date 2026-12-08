//! ESM-2 / ESM-1v protein language models in pure Rust (candle), CPU, no Python.
//!
//! Matches Hugging Face `EsmModel` / `EsmForMaskedLM` (rotary attention, pre-LayerNorm, GELU, token-dropout
//! rescale, optional embedding LayerNorm). Weights are read from `model.safetensors` + `config.json` in a
//! directory (the Hugging Face layout). Parity with PyTorch is tested in `tests/test_rust_esm.py`.
//!
//! The two feature functions replicate the Python training job exactly:
//! * [`variant_features`]: `[h_mut[j]-h_wt[j], h_mut[j], mean(h_mut[lo:hi]-h_wt[lo:hi])]` (`esm_block`)
//! * [`masked_marginal_llr`]: `log p(alt) - log p(wt)` at the masked position (`esm1v_llr`)

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor, D};
use candle_nn::{embedding, layer_norm, linear, ops::softmax, Embedding, LayerNorm, Linear, Module, VarBuilder};
use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct EsmConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    #[serde(default = "default_eps")]
    pub layer_norm_eps: f64,
    #[serde(default)]
    pub token_dropout: bool,
    #[serde(default)]
    pub emb_layer_norm_before: bool,
    #[serde(default = "default_mask")]
    pub mask_token_id: u32,
    #[serde(default = "default_theta")]
    pub rope_theta: f64,
    /// "rotary" (ESM-2) or "absolute" (ESM-1b / ESM-1v: learned position embeddings, no rotary).
    #[serde(default = "default_pos")]
    pub position_embedding_type: String,
    #[serde(default = "default_pad")]
    pub pad_token_id: u32,
    #[serde(default = "default_maxpos")]
    pub max_position_embeddings: usize,
}
fn default_pos() -> String {
    "rotary".to_string()
}
fn default_pad() -> u32 {
    1
}
fn default_maxpos() -> usize {
    1026
}

fn default_eps() -> f64 {
    1e-12
}
fn default_mask() -> u32 {
    32
}
fn default_theta() -> f64 {
    10000.0
}

const ALPHABET: &str = "<cls> <pad> <eos> <unk> L A G V S E R T I D P K Q N F Y M H W C X B U Z O . - <null_1> <mask>";
pub const CLS: u32 = 0;
pub const EOS: u32 = 2;

/// Token id of one residue letter (the ESM alphabet; unknown letters map to `<unk>`).
pub fn token_id(c: char) -> u32 {
    let s = c.to_string();
    ALPHABET.split(' ').position(|t| t == s).map(|i| i as u32).unwrap_or(3)
}

/// `<cls>` + residues + `<eos>`.
pub fn encode(seq: &str) -> Vec<u32> {
    let mut v = vec![CLS];
    v.extend(seq.chars().map(token_id));
    v.push(EOS);
    v
}

struct Layer {
    attn_ln: LayerNorm,
    q: Linear,
    k: Linear,
    v: Linear,
    attn_out: Linear,
    ffn_ln: LayerNorm,
    inter: Linear,
    out: Linear,
}

struct LmHead {
    dense: Linear,
    ln: LayerNorm,
    decoder: Tensor, // (vocab, hidden), tied to the word embeddings when the checkpoint omits it
    bias: Tensor,
}

pub struct Esm {
    pub cfg: EsmConfig,
    emb: Embedding,
    pos_emb: Option<Embedding>,
    emb_ln: Option<LayerNorm>,
    layers: Vec<Layer>,
    ln_after: LayerNorm,
    lm: Option<LmHead>,
    device: Device,
}

impl Esm {
    /// Load from a Hugging Face style directory holding `config.json` and `model.safetensors`.
    pub fn load(dir: &Path) -> Result<Self> {
        let cfg: EsmConfig = serde_json::from_str(
            &std::fs::read_to_string(dir.join("config.json")).with_context(|| format!("{}/config.json", dir.display()))?,
        )?;
        let device = Device::Cpu;
        let weights = dir.join("model.safetensors");
        if !weights.exists() {
            bail!("{} not found (convert .bin checkpoints with scripts/export_esm_safetensors.py)", weights.display());
        }
        // SAFETY: the file is only read, and not modified while the model is alive.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[weights], DType::F32, &device)? };
        let vb = if vb.contains_tensor("esm.embeddings.word_embeddings.weight") { vb.pp("esm") } else { vb };
        Self::from_vb(cfg, vb, device)
    }

    fn from_vb(cfg: EsmConfig, vb: VarBuilder, device: Device) -> Result<Self> {
        let h = cfg.hidden_size;
        let emb = embedding(cfg.vocab_size, h, vb.pp("embeddings.word_embeddings"))?;
        let pos_emb = if cfg.position_embedding_type == "absolute" {
            Some(embedding(cfg.max_position_embeddings, h, vb.pp("embeddings.position_embeddings"))?)
        } else {
            None
        };
        let emb_ln = if cfg.emb_layer_norm_before {
            Some(layer_norm(h, cfg.layer_norm_eps, vb.pp("embeddings.layer_norm"))?)
        } else {
            None
        };
        let mut layers = Vec::new();
        for i in 0..cfg.num_hidden_layers {
            let l = vb.pp(format!("encoder.layer.{i}"));
            layers.push(Layer {
                attn_ln: layer_norm(h, cfg.layer_norm_eps, l.pp("attention.LayerNorm"))?,
                q: linear(h, h, l.pp("attention.self.query"))?,
                k: linear(h, h, l.pp("attention.self.key"))?,
                v: linear(h, h, l.pp("attention.self.value"))?,
                attn_out: linear(h, h, l.pp("attention.output.dense"))?,
                ffn_ln: layer_norm(h, cfg.layer_norm_eps, l.pp("LayerNorm"))?,
                inter: linear(h, cfg.intermediate_size, l.pp("intermediate.dense"))?,
                out: linear(cfg.intermediate_size, h, l.pp("output.dense"))?,
            });
        }
        let ln_after = layer_norm(h, cfg.layer_norm_eps, vb.pp("encoder.emb_layer_norm_after"))?;
        // The LM head lives next to (not inside) the "esm" prefix.
        let root = vb.root();
        let lm = if root.contains_tensor("lm_head.dense.weight") {
            let decoder = if root.contains_tensor("lm_head.decoder.weight") {
                root.get((cfg.vocab_size, h), "lm_head.decoder.weight")?
            } else {
                emb.embeddings().clone()
            };
            Some(LmHead {
                dense: linear(h, h, root.pp("lm_head.dense"))?,
                ln: layer_norm(h, cfg.layer_norm_eps, root.pp("lm_head.layer_norm"))?,
                decoder,
                bias: root.get(cfg.vocab_size, "lm_head.bias")?,
            })
        } else {
            None
        };
        Ok(Self { cfg, emb, pos_emb, emb_ln, layers, ln_after, lm, device })
    }

    /// Last hidden state, shape (len, hidden), for ids that already include `<cls>`/`<eos>`.
    pub fn hidden(&self, ids: &[u32]) -> Result<Tensor> {
        let n = ids.len();
        let (h, nh) = (self.cfg.hidden_size, self.cfg.num_attention_heads);
        let hd = h / nh;
        let t = Tensor::from_slice(ids, n, &self.device)?;
        let mut x = self.emb.forward(&t)?;
        if self.cfg.token_dropout {
            let masked: Vec<f32> = ids.iter().map(|&i| if i == self.cfg.mask_token_id { 0.0 } else { 1.0 }).collect();
            let keep = Tensor::from_vec(masked.clone(), (n, 1), &self.device)?;
            x = x.broadcast_mul(&keep)?;
            let ratio = masked.iter().filter(|&&m| m == 0.0).count() as f64 / n as f64;
            x = (x * ((1.0 - 0.15 * 0.8) / (1.0 - ratio)))?;
        }
        if let Some(pe) = &self.pos_emb {
            // HF: position ids count from padding_idx + 1 when there is no padding.
            let start = self.cfg.pad_token_id + 1;
            let pos: Vec<u32> = (0..n as u32).map(|i| start + i).collect();
            x = (&x + pe.forward(&Tensor::from_vec(pos, n, &self.device)?)?)?;
        }
        if let Some(ln) = &self.emb_ln {
            x = ln.forward(&x)?;
        }
        let rope = if self.pos_emb.is_none() { Some(rotary(n, hd, self.cfg.rope_theta, &self.device)?) } else { None };
        for l in &self.layers {
            let y = l.attn_ln.forward(&x)?;
            let split = |t: Tensor| -> Result<Tensor> { Ok(t.reshape((n, nh, hd))?.transpose(0, 1)?.contiguous()?) };
            let q = split(l.q.forward(&y)?)?;
            let k = split(l.k.forward(&y)?)?;
            let v = split(l.v.forward(&y)?)?;
            let q = (q * (hd as f64).powf(-0.5))?;
            let (q, k) = match &rope {
                Some((cos, sin)) => (apply_rotary(&q, cos, sin)?, apply_rotary(&k, cos, sin)?),
                None => (q, k),
            };
            let p = softmax(&q.matmul(&k.transpose(1, 2)?.contiguous()?)?, D::Minus1)?;
            let ctx = p.matmul(&v)?.transpose(0, 1)?.contiguous()?.reshape((n, h))?;
            x = (&x + l.attn_out.forward(&ctx)?)?;
            let y = l.ffn_ln.forward(&x)?;
            x = (&x + l.out.forward(&l.inter.forward(&y)?.gelu_erf()?)?)?;
        }
        Ok(self.ln_after.forward(&x)?)
    }

    /// Log-probabilities over the vocabulary at row `row` of the sequence (needs the LM head).
    pub fn log_probs_at(&self, ids: &[u32], row: usize) -> Result<Vec<f32>> {
        let Some(lm) = &self.lm else { bail!("this checkpoint has no LM head") };
        let x = self.hidden(ids)?.narrow(0, row, 1)?;
        let x = lm.ln.forward(&lm.dense.forward(&x)?.gelu_erf()?)?;
        let logits = x.matmul(&lm.decoder.t()?)?.broadcast_add(&lm.bias)?;
        Ok(candle_nn::ops::log_softmax(&logits, D::Minus1)?.flatten_all()?.to_vec1::<f32>()?)
    }
}

fn rotary(n: usize, hd: usize, theta: f64, dev: &Device) -> Result<(Tensor, Tensor)> {
    let inv: Vec<f32> = (0..hd / 2).map(|i| (1.0 / theta.powf(2.0 * i as f64 / hd as f64)) as f32).collect();
    let mut cos = Vec::with_capacity(n * hd);
    let mut sin = Vec::with_capacity(n * hd);
    for p in 0..n {
        let f: Vec<f32> = inv.iter().map(|w| p as f32 * w).collect();
        for _ in 0..2 {
            cos.extend(f.iter().map(|a| a.cos()));
            sin.extend(f.iter().map(|a| a.sin()));
        }
    }
    Ok((Tensor::from_vec(cos, (n, hd), dev)?, Tensor::from_vec(sin, (n, hd), dev)?))
}

fn apply_rotary(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let hd = x.dim(D::Minus1)?;
    let (x1, x2) = (x.narrow(D::Minus1, 0, hd / 2)?, x.narrow(D::Minus1, hd / 2, hd / 2)?);
    let rot = Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)?;
    Ok((x.broadcast_mul(cos)? + rot.broadcast_mul(sin)?)?)
}

/// Window start used by the Python jobs: centred on the variant, clamped to the sequence.
pub fn window_start(len: usize, i: usize, window: usize) -> usize {
    let lo = i.saturating_sub(window / 2);
    lo.min(len.saturating_sub(window))
}

fn rows(t: &Tensor) -> Result<Vec<Vec<f32>>> {
    Ok(t.to_vec2::<f32>()?)
}

/// `esm_block` for several alt residues at one position: the unchanged window is run once and reused.
/// Returns 3 * hidden floats per alt, in the order given.
pub fn position_features(m: &Esm, seq: &str, pos: usize, alts: &[char], window: usize, context: usize) -> Result<Vec<Vec<f32>>> {
    let s: Vec<char> = seq.chars().collect();
    let i = pos - 1;
    if i >= s.len() {
        bail!("position {pos} beyond the sequence ({})", s.len());
    }
    let start = window_start(s.len(), i, window);
    let end = (start + window).min(s.len());
    let wt: String = s[start..end].iter().collect();
    let hw = rows(&m.hidden(&encode(&wt))?)?;
    let hw = &hw[1..hw.len() - 1]; // drop <cls>/<eos>
    let j = i - start;
    let (lo, hi) = (j.saturating_sub(context), (j + context + 1).min(hw.len()));
    let d = hw[0].len();
    let mut res = Vec::with_capacity(alts.len());
    for &alt in alts {
        let mut mt = s.clone();
        mt[i] = alt;
        let mt: String = mt[start..end].iter().collect();
        let hm = rows(&m.hidden(&encode(&mt))?)?;
        let hm = &hm[1..hm.len() - 1];
        let mut out = Vec::with_capacity(3 * d);
        out.extend((0..d).map(|c| hm[j][c] - hw[j][c]));
        out.extend_from_slice(&hm[j]);
        out.extend((0..d).map(|c| (lo..hi).map(|r| hm[r][c] - hw[r][c]).sum::<f32>() / (hi - lo) as f32));
        res.push(out);
    }
    Ok(res)
}

/// `esm_block` for one variant (1-based `pos`, alt residue). Returns 3 * hidden floats.
pub fn variant_features(m: &Esm, seq: &str, pos: usize, alt: char, window: usize, context: usize) -> Result<Vec<f32>> {
    Ok(position_features(m, seq, pos, &[alt], window, context)?.remove(0))
}

/// ESM-1v masked-marginal LLR for several alts at one position. The masked input does not depend on the alt,
/// so one forward pass serves all of them.
pub fn position_llr(m: &Esm, seq: &str, pos: usize, alts: &[char], window: usize) -> Result<Vec<f32>> {
    let s: Vec<char> = seq.chars().collect();
    let i = pos - 1;
    if i >= s.len() {
        bail!("position {pos} beyond the sequence ({})", s.len());
    }
    let start = window_start(s.len(), i, window);
    let end = (start + window).min(s.len());
    let mut ids = encode(&s[start..end].iter().collect::<String>());
    let row = i - start + 1;
    let wt = ids[row];
    ids[row] = m.cfg.mask_token_id;
    let lp = m.log_probs_at(&ids, row)?;
    Ok(alts.iter().map(|&a| lp[token_id(a) as usize] - lp[wt as usize]).collect())
}

/// ESM-1v masked-marginal LLR for one variant: log p(alt) - log p(wt) with the position masked.
pub fn masked_marginal_llr(m: &Esm, seq: &str, pos: usize, alt: char, window: usize) -> Result<f32> {
    Ok(position_llr(m, seq, pos, &[alt], window)?[0])
}
