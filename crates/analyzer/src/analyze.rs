//! 端到端分析:prefill/decode roofline 计时聚合与内存报告。
//! 对齐 GenZ llm_prefill.py / llm_decode.py + analyse_model.py 的聚合口径。

use std::collections::HashMap;
use std::fmt;

use crate::comm;
use crate::model::{decode_ops, prefill_ops, ModelConfig};
use crate::npu::NpuSpec;
use crate::ops::{Op, OpCategory};
use crate::roofline::{self, Bound};
use crate::units::{mem_gb_to_bytes, Bits, Formats};

/// batch 上限:超过即拒绝。Web UI 的输入框刻意收得更紧(`crates/web/src/panels.rs`
/// 里 NumField 的 max,256),不绑定本常量;这里给库使用者留余量,
/// 同时挡住会让 u64 规模运算溢出的输入。
pub const MAX_BATCH_SIZE: u64 = 4096;
/// 输入 token 上限(256K)。同上,Web UI 的输入框上限更紧(32768)且不绑定。
pub const MAX_INPUT_TOKENS: u64 = 262_144;
/// 输出 token 上限(64K)。同上,Web UI 的输入框上限更紧(4096)且不绑定。
pub const MAX_OUTPUT_TOKENS: u64 = 65_536;
/// decoder 层数上限:算子图按层展开(每层约 8 个算子),
/// 层数失控会直接吃光内存。Web UI 的自定义模型编辑器直接引用本常量
/// (`crates/web/src/editors.rs`),改这里即两边同步;真实模型离这个数还差两个数量级。
pub const MAX_DECODER_LAYERS: u64 = 1024;
/// 张量并行度上限。Web UI 的下拉只提供 1/2/4/8(不绑定本常量);给库使用者留到 1024 的余量,
/// 同时挡住 u32 量级的 tp —— 那会让每次集合通信的延迟项按跳数线性叠加,
/// 不报错地算出「TTFT ≈ 5.6×10⁸ ms」这种没有物理意义的数。
pub const MAX_TP: u32 = 1024;

/// u64::MAX 是饱和哨兵:任何真实值都不可能达到它(16 EiB 字节 / 1.8e19 MAC)。
/// ops.rs 的乘法用 saturating,这里把饱和识别成显式错误而不是「看似正常」的巨值。
const SATURATED: u64 = u64::MAX;

/// 分析请求:并行度与 batch/token 配置
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Analysis {
    pub batch_size: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub tp: u32,
    pub bits: Bits,
}

/// 相位:同名算子在 prefill 与 decode 下分别聚合
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Phase {
    Prefill,
    Decode,
}

#[derive(Debug, PartialEq, Eq, Clone)]
pub enum AnalysisError {
    InvalidConfig { field: &'static str, reason: String },
    Overflow { field: &'static str },
}

impl fmt::Display for AnalysisError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AnalysisError::InvalidConfig { field, reason } => {
                write!(f, "配置无效:字段 {field}:{reason}")
            }
            AnalysisError::Overflow { field } => {
                // 不写「超出 u64 范围」:ttft_ms / tpot_ms / per_op 三档是 f64 溢出
                write!(f, "数值溢出:字段 {field} 超出可表示范围")
            }
        }
    }
}

impl std::error::Error for AnalysisError {}

/// 同名同相位算子的聚合统计
#[derive(Debug, Clone, PartialEq)]
pub struct OpStat {
    /// 算子名,来自静态表(如 "QKV"、"up+gate")
    pub name: &'static str,
    pub phase: Phase,
    pub category: OpCategory,
    /// 该算子计时采用的矩阵乘精度。
    pub compute_bits: Bits,
    pub count: u64,
    pub macs: u64,
    /// 总流量(字节):a + w + o 全部计入,不论驻留在片上还是片外;GDN 核心另含状态读 + 写
    pub bytes: u64,
    /// 片外流量(字节):只计不在片上的张量 —— 经过片外带宽的那部分
    pub offchip_bytes: u64,
    pub ms: f64,
    pub bound: Bound,
    /// 可达吞吐(FLOP/s)= 2 × macs / exec_s;exec_s 为 0 时记 0。roofline 纵轴。
    pub attained_flops: f64,
    /// 算子强度:FLOP / **片外**字节(roofline 横轴)。片外流量为 0 时记 0。
    ///
    /// 经典 roofline 的定义就是 FLOP / DRAM 流量;驻留片上的张量不过片外带宽,
    /// 所以 `intensity × bytes ≠ 2 × macs`(分母是 `offchip_bytes`,不是 `bytes`)。
    pub intensity: f64,
}

/// 端到端报告
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    pub ttft_ms: f64,
    pub tpot_ms: f64,
    /// decode 阶段吞吐 = batch / TPOT,单位 tok/s:每个解码步给每个序列产出一个 token。
    pub decode_throughput_tps: f64,
    /// 权重占用(字节,**每卡**,已按 TP 分片)
    pub weight_bytes: u64,
    /// KV cache 占用(字节,**每卡**,含 batch 与 GenZ 的 ⌈Hkv/tp⌉ 分片口径)
    pub kv_bytes: u64,
    /// 单条序列在 input + output 窗口内的 KV 字节数:**整机口径,未按 TP 分片**。
    /// 它与 `kv_bytes` 不同源:TP 整除 KV 头数时 `kv_bytes == kv_bytes_per_seq × batch ÷ tp`,
    /// 不整除时按 ⌈Hkv/tp⌉·tp/Hkv 倍放大。
    pub kv_bytes_per_seq: u64,
    /// 线性注意力(GDN)层的常驻状态(字节,**每卡**,含 batch,TP 按 value 头分片):
    /// 状态矩阵(fp32)+ 卷积窗口。与上下文长度无关;纯 GQA 模型为 0。
    pub state_bytes: u64,
    /// 单条序列的常驻状态字节数:**整机口径,未按 TP 分片**。
    /// 它与 `state_bytes` 不同源:TP 整除 value 头时 `state_bytes == state_bytes_per_seq × batch ÷ tp`。
    pub state_bytes_per_seq: u64,
    /// 每卡总需求 = weight_bytes + state_bytes + kv_bytes(与 `mem_size_bytes` 比较得出 fits_in_memory)
    pub total_bytes: u64,
    /// 一个解码步(batch 1)读到的权重字节(**每卡**):稠密模型 ≈ 每卡权重减去输入词嵌入表;
    /// MoE 只读命中的 top-k 个专家,远小于常驻的 weight_bytes。
    pub active_weight_bytes: u64,
    /// 主机侧常驻权重字节(n-gram 表等):不占加速器显存,不参与 fits_in_memory
    pub host_weight_bytes: u64,
    pub mem_size_bytes: u64,
    pub fits_in_memory: bool,
    pub per_op: Vec<OpStat>,
}

impl Analysis {
    /// 配置校验:挡掉会让公式除零、产出 NaN/inf、或让 u64 规模运算溢出的输入。
    ///
    /// 三类检查:
    /// 1. 规模上下界(batch/token/tp)
    /// 2. 模型结构合法性(层数、头数、维度不能为 0 —— 0 层会算出「看似合理」的报告)
    /// 3. 系统规格合法性(带宽/算力必须为正,否则 roofline 除零)
    ///
    /// 这里的检查只管输入;算术层面的兜底在 `analyze` 返回前:报告里出现非有限值即报
    /// [`AnalysisError::Overflow`]。所以 **Ok 的报告里所有 f64 都是有限值**。
    ///
    /// **不做**的检查:GQA 整除(`H % Hkv == 0`)、投影维度一致性(`H × Dq == D`)、
    /// `num_ffi ∈ {1, 2}`。GenZ 自己也不查,加了会偏离 parity;内置模型都满足,
    /// 自定义模型违反时仍能算出一个数,只是物理上不自洽。
    ///
    /// `reason` 是给人看的文案,与 `Display` 一致使用中文;程序化判断请用 `field`。
    fn validate(&self, m: &ModelConfig, s: &NpuSpec) -> Result<(), AnalysisError> {
        let invalid = |field: &'static str, reason: &str| {
            Err(AnalysisError::InvalidConfig {
                field,
                reason: reason.to_string(),
            })
        };

        if self.batch_size < 1 {
            return invalid("batch_size", "必须 ≥ 1");
        }
        if self.batch_size > MAX_BATCH_SIZE {
            return invalid("batch_size", &format!("不得超过 {MAX_BATCH_SIZE}"));
        }
        if self.input_tokens < 1 {
            return invalid("input_tokens", "必须 ≥ 1");
        }
        if self.input_tokens > MAX_INPUT_TOKENS {
            return invalid("input_tokens", &format!("不得超过 {MAX_INPUT_TOKENS}"));
        }
        if self.output_tokens > MAX_OUTPUT_TOKENS {
            return invalid("output_tokens", &format!("不得超过 {MAX_OUTPUT_TOKENS}"));
        }
        if self.tp < 1 {
            return invalid("tp", "必须 ≥ 1");
        }
        if self.tp > MAX_TP {
            return invalid("tp", &format!("不得超过 {MAX_TP}"));
        }

        // 模型结构:任一维度为 0 都会让形状退化(0 层 → 空算子表 → 看似合理的报告)
        for (field, value) in [
            ("vocab_size", m.vocab_size),
            ("hidden_size", m.hidden_size),
            ("intermediate_size", m.intermediate_size),
            ("num_ffi", m.num_ffi),
            ("num_decoder_layers", m.num_decoder_layers),
            ("num_attention_heads", m.num_attention_heads),
            ("num_key_value_heads", m.num_key_value_heads),
            ("head_dim", m.head_dim),
        ] {
            if value < 1 {
                return invalid(field, "必须 ≥ 1");
            }
        }
        if m.num_key_value_heads > m.num_attention_heads {
            return invalid(
                "num_key_value_heads",
                "不得大于注意力头数(num_attention_heads)",
            );
        }
        if m.num_decoder_layers > MAX_DECODER_LAYERS {
            // 与其他上限一样带上数字:UI 原样显示这条 reason
            return invalid(
                "num_decoder_layers",
                &format!("不得超过 {MAX_DECODER_LAYERS}"),
            );
        }
        // MoE / 稀疏注意力 / 门控残差 / PLE:各维不能为 0(0 会让专家命中数 / 分块除零 / 投影消失)
        if let Some(moe) = &m.moe {
            for (field, value) in [
                ("moe.experts", moe.experts),
                ("moe.top_k", moe.top_k),
                ("moe.expert_dim", moe.expert_dim),
            ] {
                if value < 1 {
                    return invalid(field, "必须 ≥ 1");
                }
            }
            if moe.top_k > moe.experts {
                return invalid("moe.top_k", "不得大于专家数(moe.experts)");
            }
            if moe.dense_layers >= m.num_decoder_layers {
                return invalid(
                    "moe.dense_layers",
                    "必须小于层数(num_decoder_layers):至少留一层 MoE",
                );
            }
        }
        if let Some(sp) = &m.sparse_attn {
            if sp.budget_tokens < 1 {
                return invalid("sparse_attn.budget_tokens", "必须 ≥ 1");
            }
            if let Some(ix) = &sp.indexer {
                for (field, value) in [
                    ("indexer.heads", ix.heads),
                    ("indexer.key_heads", ix.key_heads),
                    ("indexer.dim", ix.dim),
                    ("indexer.compress", ix.compress),
                    ("indexer.share_every", ix.share_every),
                ] {
                    if value < 1 {
                        return invalid(field, "必须 ≥ 1");
                    }
                }
                // 跨层共享 top-k 只支持纯全注意力模型(`ModelConfig::indexer_layers` 对混合模型按每层一个算)
                if m.hybrid.is_some() && (ix.share_every > 1 || ix.skip_offset > 0) {
                    return invalid(
                        "indexer.share_every",
                        "跨层共享 top-k(share_every > 1 或 skip_offset > 0)不能用于混合注意力模型",
                    );
                }
            }
        }
        // MLA:各维不能为 0(0 会让降维 / 升维投影消失、KV 归零);RoPE 维可以是 0(NoPE,GLM-5.3-Flash)。
        // 可以与混合注意力同时设置(GLM-5.3-Flash:全注意力层是 MLA、线性层是 KDA)
        if let Some(ml) = &m.mla {
            for (field, value) in [
                ("mla.q_rank", ml.q_rank),
                ("mla.kv_rank", ml.kv_rank),
                ("mla.qk_nope_dim", ml.qk_nope_dim),
                ("mla.v_dim", ml.v_dim),
            ] {
                if value < 1 {
                    return invalid(field, "必须 ≥ 1");
                }
            }
        }
        if let Some(r) = &m.residual {
            for (field, value) in [("residual.branches", r.branches), ("residual.rank", r.rank)] {
                if value < 1 {
                    return invalid(field, "必须 ≥ 1");
                }
            }
        }
        if let Some(h) = &m.mhc {
            if h.streams < 1 {
                return invalid("mhc.streams", "必须 ≥ 1");
            }
            // 两种残差没有同时出现的模型;都设的话每层会多出一套没有意义的混合器
            if m.residual.is_some() {
                return invalid("mhc", "不能与门控残差(residual)同时设置");
            }
        }
        if let Some(p) = &m.ple {
            if p.layer >= m.num_decoder_layers {
                return invalid("ple.layer", "必须小于层数(num_decoder_layers)");
            }
            for (field, value) in [
                ("ple.key_cols", p.key_cols),
                ("ple.value_cols", p.value_cols),
            ] {
                if value < 1 {
                    return invalid(field, "必须 ≥ 1");
                }
            }
        }
        // 混合注意力:层排布与线性层参数同样不能为 0(0 会让层型判定 / 分块除零 / 状态归零)
        if let Some(h) = &m.hybrid {
            if h.full_attention_interval < 1 {
                return invalid("full_attention_interval", "必须 ≥ 1");
            }
            let l = &h.linear;
            for (field, value) in [
                ("linear.key_heads", l.key_heads),
                ("linear.key_dim", l.key_dim),
                ("linear.value_heads", l.value_heads),
                ("linear.value_dim", l.value_dim),
                ("linear.conv_kernel", l.conv_kernel),
                ("linear.state_elem_bytes", l.state_elem_bytes),
            ] {
                if value < 1 {
                    return invalid(field, "必须 ≥ 1");
                }
            }
        }
        // MLA 的分组低秩输出:有低秩维时至少 1 组,且 tp 不能超过组数(每组 H/G 个头,再分就分不开)
        if let Some(ml) = &m.mla {
            if ml.out_rank > 0 {
                if ml.out_groups < 1 {
                    return invalid("mla.out_groups", "必须 ≥ 1(mla.out_rank > 0 时)");
                }
                if (self.tp as u64) > ml.out_groups {
                    return invalid(
                        "tp",
                        "不得超过输出投影的分组数(mla.out_groups),否则一组头跨不了卡",
                    );
                }
            }
        }
        // CSA2:须配没有 KV 升维的 MLA 与 indexer;层表须在范围内、KV 源层是 indexer 层的子集;
        // 候选池要么不开、要么不小于预算(比预算还小的候选池没有意义)
        if let Some(c) = m.csa2() {
            if !m.mla.as_ref().is_some_and(|ml| !ml.kv_up) {
                return invalid(
                    "sparse_attn.csa2",
                    "须配没有 KV 升维投影的 MLA(mla.kv_up = false)",
                );
            }
            if m.sparse_attn
                .as_ref()
                .and_then(|s| s.indexer.as_ref())
                .is_none()
            {
                return invalid("sparse_attn.csa2", "须配 indexer(sparse_attn.indexer)");
            }
            for (field, value) in [
                ("sparse_attn.csa2.compress", c.compress),
                ("sparse_attn.csa2.decoder_compress", c.decoder_compress),
            ] {
                if value < 1 {
                    return invalid(field, "必须 ≥ 1");
                }
            }
            if c.swa_only_layers >= m.num_decoder_layers {
                return invalid(
                    "sparse_attn.csa2.swa_only_layers",
                    "必须小于层数(num_decoder_layers)",
                );
            }
            if m.ced.is_none() && c.decoder_compress != c.compress {
                return invalid(
                    "sparse_attn.csa2.decoder_compress",
                    "没有 CED(ced)时必须等于 compress",
                );
            }
            if c.index_layers.is_empty() || c.kv_layers.is_empty() {
                return invalid(
                    "sparse_attn.csa2.kv_layers",
                    "kv_layers 与 index_layers 都不能为空",
                );
            }
            if c.index_layers
                .iter()
                .any(|&l| l >= m.num_decoder_layers || !m.is_full_attention_layer(l))
            {
                return invalid(
                    "sparse_attn.csa2.index_layers",
                    "每个层号都必须是全注意力层的层号(小于 num_decoder_layers)",
                );
            }
            if c.kv_layers.iter().any(|l| !c.index_layers.contains(l)) {
                return invalid(
                    "sparse_attn.csa2.kv_layers",
                    "必须是 index_layers 的子集(生成压缩 KV 的层自己也要打分)",
                );
            }
            if c.candidates != 0
                && c.candidates < m.sparse_attn.as_ref().map_or(0, |s| s.budget_tokens)
            {
                return invalid(
                    "sparse_attn.csa2.candidates",
                    "候选池为 0(全量打分)或不小于预算(sparse_attn.budget_tokens)",
                );
            }
        }
        // CED:解码器至少 1 层、至多少于总层数(全是解码器就不是编码器-解码器了);重放 token 数 ≥ 1
        if let Some(c) = &m.ced {
            if c.decoder_layers < 1 {
                return invalid("ced.decoder_layers", "必须 ≥ 1");
            }
            if c.decoder_layers >= m.num_decoder_layers {
                return invalid(
                    "ced.decoder_layers",
                    "必须小于层数(num_decoder_layers):至少留一层编码器",
                );
            }
            if c.replay_tokens < 1 {
                return invalid("ced.replay_tokens", "必须 ≥ 1");
            }
        }
        // Engram:层号在范围内、表元素数与两个维 ≥ 1
        if let Some(e) = &m.engram {
            if e.layers.is_empty() || e.layers.iter().any(|&l| l >= m.num_decoder_layers) {
                return invalid(
                    "engram.layers",
                    "不能为空,且每个层号都必须小于层数(num_decoder_layers)",
                );
            }
            for (field, value) in [
                ("engram.table_elems", e.table_elems),
                ("engram.cols", e.cols),
                ("engram.wkv_out", e.wkv_out),
            ] {
                if value < 1 {
                    return invalid(field, "必须 ≥ 1");
                }
            }
        }

        // 系统规格:带宽/算力为 0 会让 roofline 除零(产出 inf),效率因子为 0 同理
        for (field, value) in [
            ("flops_tflops", s.flops_tflops),
            ("mem_size_gb", s.mem_size_gb),
            ("mem_bw_gib", s.mem_bw_gib),
            ("icn_bw_gib", s.icn_bw_gib),
            ("onchip_bw_gib", s.onchip_bw_gib),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return invalid(field, "必须是正的有限数");
            }
        }
        for (field, value) in [
            ("eff_compute", s.eff_compute),
            ("eff_mem", s.eff_mem),
            ("eff_comm", s.eff_comm),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return invalid(field, "必须是正的有限数");
            }
        }
        if !s.icn_latency_us.is_finite() || s.icn_latency_us < 0.0 {
            return invalid("icn_latency_us", "必须是非负的有限数");
        }
        Ok(())
    }
}

/// (name, phase) 聚合累加器:分别累计 compute/memory/comm 时间,
/// 聚合 bound 由累计值按 GenZ 比值规则重导出
struct Acc {
    name: &'static str,
    phase: Phase,
    category: OpCategory,
    compute_bits: Bits,
    count: u64,
    macs: u64,
    bytes: u64,
    offchip_bytes: u64,
    ms: f64,
    compute_s: f64,
    memory_s: f64,
    comm_s: f64,
}

/// 饱和值 → 显式溢出错误(避免把 u64::MAX 当成真实结果继续算下去)
fn unsaturated(val: u64, field: &'static str) -> Result<u64, AnalysisError> {
    if val == SATURATED {
        Err(AnalysisError::Overflow { field })
    } else {
        Ok(val)
    }
}

/// 逐算子计时(含 Sync 集合通信),单次扫描累加进 (name, phase) 聚合表与总时延。
/// `fmt` 是三个张量角色实际使用的格式(模型钉死的 checkpoint 格式 + 所选精度),见 [`Formats`]。
fn accumulate(
    ops: &[Op],
    phase: Phase,
    sys: &NpuSpec,
    a: &Analysis,
    fmt: &Formats,
    total_s: &mut f64,
    acc: &mut HashMap<(&'static str, Phase), Acc>,
) -> Result<(), AnalysisError> {
    for op in ops {
        // 集合通信时间只有 Sync 算子有,其余算子传 0
        let comm_s = match op {
            Op::Sync { .. } => comm::sync_time_s(op, sys, a.bits, a.batch_size),
            _ => 0.0,
        };
        let c = roofline::cost_with(op, sys, fmt, a.batch_size, comm_s);
        *total_s += c.exec_s;
        let entry = acc.entry((op.name(), phase)).or_insert_with(|| Acc {
            name: op.name(),
            phase,
            category: op.category(),
            compute_bits: op.compute_format(fmt).bits,
            count: 0,
            macs: 0,
            bytes: 0,
            offchip_bytes: 0,
            ms: 0.0,
            compute_s: 0.0,
            memory_s: 0.0,
            comm_s: 0.0,
        });
        entry.count += 1;
        entry.macs = entry
            .macs
            .checked_add(unsaturated(op.macs(a.batch_size), "macs")?)
            .ok_or(AnalysisError::Overflow { field: "macs" })?;
        entry.bytes = entry
            .bytes
            .checked_add(unsaturated(
                op.total_bytes_with(a.batch_size, fmt),
                "bytes",
            )?)
            .ok_or(AnalysisError::Overflow { field: "bytes" })?;
        entry.offchip_bytes = entry
            .offchip_bytes
            .checked_add(unsaturated(
                op.offchip_bytes_with(a.batch_size, fmt),
                "offchip_bytes",
            )?)
            .ok_or(AnalysisError::Overflow {
                field: "offchip_bytes",
            })?;
        entry.ms += c.exec_s * 1000.0;
        entry.compute_s += c.compute_s;
        entry.memory_s += c.memory_s;
        entry.comm_s += c.comm_s;
    }
    Ok(())
}

/// 权重元素数按角色分摊:(GEMM 等稠密权重,路由专家)—— 两类各按自己的格式换算字节,再相加。
/// `read = true` 用本次调用实际读到的(`weight_read_elems(1)`:路由专家只算命中的),否则是常驻的全部权重。
fn weight_elems_split<'a>(ops: impl Iterator<Item = &'a Op>, read: bool) -> (u64, u64) {
    ops.fold((0u64, 0u64), |(dense, experts), op| {
        let elems = if read {
            op.weight_read_elems(1)
        } else {
            op.weight_elems()
        };
        match op {
            Op::Experts { .. } => (dense, experts.saturating_add(elems)),
            _ => (dense.saturating_add(elems), experts),
        }
    })
}

pub fn analyze(m: &ModelConfig, s: &NpuSpec, a: &Analysis) -> Result<Report, AnalysisError> {
    a.validate(m, s)?;

    // GenZ 语义:decode 的 KV 窗口至少覆盖 1 个 token(output_gen_tokens >= 1)。
    // `out` 同时用于算子生成与下面的 KV 闭式公式 —— 两者必须同源,
    // 否则 output_tokens=0 时逐算子聚合与闭式值会差一个 token 的 KV。
    let out = a.output_tokens.max(1);
    let prefill = prefill_ops(m, a.input_tokens, a.tp);
    let decode = decode_ops(m, a.input_tokens, out, a.tp);
    // 三个张量角色实际使用的格式:所选精度 + 模型钉死的 checkpoint 格式(路由专家 / KV)
    let fmt = m.formats(a.bits);

    let mut ttft_s = 0.0;
    let mut tpot_s = 0.0;
    let mut acc: HashMap<(&'static str, Phase), Acc> = HashMap::new();
    accumulate(&prefill, Phase::Prefill, s, a, &fmt, &mut ttft_s, &mut acc)?;
    accumulate(&decode, Phase::Decode, s, a, &fmt, &mut tpot_s, &mut acc)?;

    // 权重只在 prefill 统计一遍(decode 的 GEMM 权重与 prefill 相同);路由专家按自己的格式换算字节
    let (dense_elems, expert_elems) = weight_elems_split(prefill.iter(), false);
    let weight_bytes = unsaturated(
        fmt.dense
            .mem_bytes(dense_elems)
            .checked_add(fmt.experts.mem_bytes(expert_elems))
            .ok_or(AnalysisError::Overflow {
                field: "weight_bytes",
            })?,
        "weight_bytes",
    )?
    .checked_add(m.engram_table_bytes_per_card(a.tp))
    .ok_or(AnalysisError::Overflow {
        field: "weight_bytes",
    })?;

    // KV cache 大小按闭式算(ModelConfig::kv_elems_per_card,唯一真源:每卡 ⌈Hkv/tp⌉ 个头、
    // indexer 压缩键复制、CSA2 按压缩比摊),**不**用 decode 算子的 w 张量求和 —— 稀疏注意力下算子只读
    // 预算内的 token,缓存却存着整个上下文。纯 GQA / 混合模型(无稀疏注意力)下两者逐位相等
    // (model.rs 的 kv_elems_per_token_matches_operator_sum / qwen4_kv_and_state_closed_forms 交叉验证)。
    let kv_bytes = unsaturated(
        m.kv_bytes_per_card(a.input_tokens, out, a.tp, a.bits)
            .checked_mul(a.batch_size)
            .ok_or(AnalysisError::Overflow { field: "kv_bytes" })?,
        "kv_bytes",
    )?;
    let kv_bytes_per_seq = unsaturated(
        m.kv_bytes_per_card(a.input_tokens, out, 1, a.bits),
        "kv_bytes_per_seq",
    )?;

    // 常驻状态:逐算子聚合(decode 的每个 GDN core 带一层的状态矩阵 + 卷积窗口,已按 TP 分片)
    // 与闭式(ModelConfig::state_bytes_per_seq,整机口径)同源,tp=1、batch=1 时相等;
    // 滑动窗口环形缓存(CSA2)没有对应的算子,按闭式 × batch 另加(潜向量每卡整份复制)。
    let state_bytes = sum_checked(
        decode.iter().map(|op| op.state_bytes(a.batch_size, a.bits)),
        "state_bytes",
    )?
    .checked_add(
        fmt.kv
            .mem_bytes(m.window_state_elems())
            .checked_mul(a.batch_size)
            .ok_or(AnalysisError::Overflow {
                field: "state_bytes",
            })?,
    )
    .ok_or(AnalysisError::Overflow {
        field: "state_bytes",
    })?;
    let state_bytes_per_seq = unsaturated(m.state_bytes_per_seq(a.bits), "state_bytes_per_seq")?;

    let total_bytes = weight_bytes
        .checked_add(state_bytes)
        .and_then(|v| v.checked_add(kv_bytes))
        .ok_or(AnalysisError::Overflow {
            field: "total_bytes",
        })?;
    // 一个解码步读到的权重(每卡):MoE 只读命中的专家,稠密模型 ≈ 每卡权重 − 输入词嵌入表
    let (active_dense, active_experts) = weight_elems_split(decode.iter(), true);
    let active_weight_bytes = unsaturated(
        fmt.dense
            .mem_bytes(active_dense)
            .checked_add(fmt.experts.mem_bytes(active_experts))
            .ok_or(AnalysisError::Overflow {
                field: "active_weight_bytes",
            })?,
        "active_weight_bytes",
    )?;
    let host_weight_bytes = unsaturated(m.host_weight_bytes(a.bits), "host_weight_bytes")?;
    // 四舍五入而不是截断:非整数 GiB 的自定义系统(如 79.5)不该平白少算半字节。
    // 超出 u64 时按溢出报错,而不是 `as u64` 饱和到 u64::MAX ——
    // 那正好是 unsaturated 的饱和哨兵,却没人检查它,fits_in_memory 会恒真。
    let mem_size_f = mem_gb_to_bytes(s.mem_size_gb).round();
    if !(mem_size_f.is_finite() && mem_size_f >= 0.0 && mem_size_f <= u64::MAX as f64) {
        return Err(AnalysisError::Overflow {
            field: "mem_size_gb",
        });
    }
    let mem_size_bytes = mem_size_f as u64;
    // GenZ 口径:prefill_ops/decode_ops 已按 tp 分片生成算子,weight/kv 字节即每卡需求,
    // 直接与单卡容量比较
    let fits_in_memory = total_bytes <= mem_size_bytes;

    let mut per_op: Vec<OpStat> = acc
        .into_values()
        .map(|e| {
            // 屋顶线的横轴:只认经过片外带宽的流量(见 OpStat::intensity)
            let intensity = if e.offchip_bytes > 0 {
                (e.macs as f64 * 2.0) / e.offchip_bytes as f64
            } else {
                0.0
            };
            let attained_flops = if e.ms > 0.0 {
                (e.macs as f64 * 2.0) / (e.ms / 1000.0)
            } else {
                0.0
            };
            OpStat {
                name: e.name,
                phase: e.phase,
                category: e.category,
                compute_bits: e.compute_bits,
                count: e.count,
                macs: e.macs,
                bytes: e.bytes,
                offchip_bytes: e.offchip_bytes,
                ms: e.ms,
                bound: roofline::derive_bound(e.compute_s, e.memory_s, e.comm_s),
                intensity,
                attained_flops,
            }
        })
        .collect();
    // ms 降序:对 UI 消费者更友好(最耗时算子排最前)。
    // 聚合来源是 HashMap(随机种子),并列项若无 tiebreaker 会在每次运行时换序 ——
    // UI 表格的行会随机跳动,故补上 phase/name 作为确定性 tiebreaker。
    per_op.sort_by(|x, y| {
        y.ms.total_cmp(&x.ms)
            .then_with(|| x.phase.cmp(&y.phase))
            .then_with(|| x.name.cmp(y.name))
    });

    // 吞吐(GenZ 口径):batch / decode 步时长(秒)= tok/s(每步每序列一个 token)。
    // prefill 侧不单列:batch / TTFT 是「序列/秒」,叫吞吐会误导,需要的调用方自己除。
    // 与 ttft_ms/tpot_ms 的换算因子 ×1000 相互抵消,直接用 bs/秒 即可。
    // 相位时长为 0 / 非有限时取 0,避免 inf 传播到 UI 与图表。
    let bs = a.batch_size as f64;
    let per_second = |secs: f64| -> f64 {
        if secs.is_finite() && secs > 0.0 {
            bs / secs
        } else {
            0.0
        }
    };
    // 输出侧兜底:validate 只能穷举输入下界,追不完 —— flops_tflops = 1e-307 这种正规数
    // 就能让 compute_s 溢出成 inf(吞吐另有守卫会归 0,但相位时长与 per_op 不会)。
    // 约定:Ok 的报告里所有 f64 都是有限值。
    // 检查做在**换算后的报告**上,而不是换算前的秒上:秒 → 毫秒的 ×1000 本身也会溢出
    // (eff_compute = 1e-307 时 ttft_s ≈ 3.5e302 有限,ttft_ms 却是 inf —— 曾从这个缝里漏出 Ok)。
    let report = Report {
        ttft_ms: ttft_s * 1000.0,
        tpot_ms: tpot_s * 1000.0,
        decode_throughput_tps: per_second(tpot_s),
        weight_bytes,
        kv_bytes,
        kv_bytes_per_seq,
        state_bytes,
        state_bytes_per_seq,
        total_bytes,
        active_weight_bytes,
        host_weight_bytes,
        mem_size_bytes,
        fits_in_memory,
        per_op,
    };
    let overflow = |field: &'static str| -> Result<Report, AnalysisError> {
        Err(AnalysisError::Overflow { field })
    };
    if !report.ttft_ms.is_finite() {
        return overflow("ttft_ms");
    }
    if !report.tpot_ms.is_finite() {
        return overflow("tpot_ms");
    }
    if !report.decode_throughput_tps.is_finite() {
        return overflow("decode_throughput_tps");
    }
    if report
        .per_op
        .iter()
        .any(|o| !o.ms.is_finite() || !o.intensity.is_finite() || !o.attained_flops.is_finite())
    {
        return overflow("per_op");
    }
    Ok(report)
}

/// checked 累加:溢出即报错(裸 `.sum()` 在 release 下会静默回绕)
fn sum_checked(
    mut iter: impl Iterator<Item = u64>,
    field: &'static str,
) -> Result<u64, AnalysisError> {
    iter.try_fold(0u64, |acc, v| {
        acc.checked_add(unsaturated(v, field)?)
            .ok_or(AnalysisError::Overflow { field })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::models;
    use crate::npu::systems;
    fn base() -> Analysis {
        Analysis {
            batch_size: 1,
            input_tokens: 8,
            output_tokens: 8,
            tp: 1,
            bits: Bits::Bf16,
        }
    }

    fn h100() -> NpuSpec {
        systems::get("H100_GPU").unwrap()
    }

    fn llama8b() -> &'static ModelConfig {
        models::get("meta-llama/Llama-3.1-8B").unwrap()
    }

    #[test]
    fn llama8b_memory_report() {
        let r = analyze(
            llama8b(),
            &h100(),
            &Analysis {
                batch_size: 1,
                input_tokens: 2048,
                output_tokens: 256,
                tp: 1,
                bits: Bits::Bf16,
            },
        )
        .unwrap();
        // python3: 8,029,995,008 params × 2B = 16,059,990,016
        assert_eq!(r.weight_bytes, 16_059_990_016);
        // python3: 2·32·8·128·(2048+256)·2 = 301,989,888
        assert_eq!(r.kv_bytes_per_seq, 301_989_888);
        assert_eq!(r.kv_bytes, 301_989_888); // 单序列
        assert_eq!(r.total_bytes, r.weight_bytes + r.kv_bytes);
        assert_eq!(r.mem_size_bytes, (80.0 * 1024.0 * 1_048_576.0) as u64);
        assert!(r.fits_in_memory);
        // 粗检防回归(python3 金标准:ttft≈35.48ms, tpot≈4.19ms)
        assert!((1.0..200.0).contains(&r.ttft_ms), "ttft={}", r.ttft_ms);
        assert!((0.5..100.0).contains(&r.tpot_ms), "tpot={}", r.tpot_ms);
        assert!((r.decode_throughput_tps - 1000.0 / r.tpot_ms).abs() < 1e-9);
    }

    #[test]
    fn tp8_shards_memory() {
        let r = analyze(
            llama8b(),
            &h100(),
            &Analysis {
                batch_size: 1,
                input_tokens: 2048,
                output_tokens: 256,
                tp: 8,
                bits: Bits::Bf16,
            },
        )
        .unwrap();
        // 算子序列已按 tp 分片:weight_bytes 即每卡需求 = 全量/8(python3: 16,059,990,016/8)
        assert_eq!(r.weight_bytes, 2_007_498_752);
        // kv 同样分片:2·32·1·128·2304 元素 × 2B = 37,748,736 字节
        assert_eq!(r.kv_bytes, 37_748_736);
        // kv_bytes_per_seq 是「单序列、整机」口径,不随 TP 分片:与 tp=1 时同一个值
        assert_eq!(r.kv_bytes_per_seq, 301_989_888);
        // Hkv=8 被 TP 8 整除时,每卡 KV == 单序列整机值 × batch ÷ tp
        assert_eq!(r.kv_bytes as u128, r.kv_bytes_per_seq as u128 / 8);
        assert!((r.total_bytes as f64) < r.mem_size_bytes as f64);
        assert!(r.fits_in_memory);
        // "MHA AR" 只在 tp>1 时出现
        assert!(r.per_op.iter().any(|o| o.name == "MHA AR"));
    }

    #[test]
    fn oom_detected() {
        let r = analyze(
            llama8b(),
            &systems::get("A100_40GB_GPU").unwrap(),
            &Analysis {
                batch_size: 32,
                input_tokens: 8192,
                output_tokens: 1024,
                tp: 1,
                bits: Bits::Bf16,
            },
        )
        .unwrap();
        // python3: weight=16,059,990,016; kv=32·2·32·8·128·9216·2 = 38,654,705,664
        // total = 54,714,695,680 > 40GiB = 42,949,672,960
        assert_eq!(r.total_bytes, 54_714_695_680);
        assert!(!r.fits_in_memory);
    }

    /// 回归守卫:TP 不整除 KV 头数时,每卡 KV 头数按 **ceil** 取(GenZ 的
    /// `max(ceil(Hkv/tp), 1)`)。Qwen2.5-7B(Hkv=4)配 TP 8:每卡 1 个头,是均分值的 2 倍。
    /// 内置 parity fixture 里 TP 都整除 Hkv,这一条是 ceil 口径目前唯一的自动化用例。
    #[test]
    fn kv_heads_shard_up_when_tp_does_not_divide() {
        let m = models::get("Qwen/Qwen2.5-7B").unwrap();
        let r = analyze(
            m,
            &h100(),
            &Analysis {
                batch_size: 64,
                input_tokens: 8192,
                output_tokens: 1024,
                tp: 8,
                bits: Bits::Bf16,
            },
        )
        .unwrap();
        // 闭式:2(K+V) × 28 层 × ⌈4/8⌉=1 个头 × Dq 128 × ctx 9216 × 2 B × batch 64
        assert_eq!(r.kv_bytes, 8_455_716_864);
        // 对照:未分片的每序列值 → 「× batch ÷ tp」的均分估计只有真实值的一半
        let even_split = r.kv_bytes_per_seq as f64 * 64.0 / 8.0;
        assert!(
            (r.kv_bytes as f64 - 2.0 * even_split).abs() < 1.0,
            "{} vs even={even_split}",
            r.kv_bytes
        );
    }

    #[test]
    fn invalid_configs() {
        let bad_kv = ModelConfig {
            name: "bad",
            vocab_size: 8,
            hidden_size: 8,
            intermediate_size: 8,
            num_ffi: 2,
            num_decoder_layers: 1,
            num_attention_heads: 4,
            num_key_value_heads: 8, // > heads
            head_dim: 8,
            mla: None,
            hybrid: None,
            moe: None,
            sparse_attn: None,
            residual: None,
            mhc: None,
            ple: None,
            host_weight_elems: 0,
            ced: None,
            engram: None,
        };
        assert!(matches!(
            analyze(&bad_kv, &h100(), &base()),
            Err(AnalysisError::InvalidConfig {
                field: "num_key_value_heads",
                ..
            })
        ));
        let mut t0 = base();
        t0.tp = 0;
        assert!(matches!(
            analyze(llama8b(), &h100(), &t0),
            Err(AnalysisError::InvalidConfig { field: "tp", .. })
        ));
        let mut b0 = base();
        b0.batch_size = 0;
        assert!(matches!(
            analyze(llama8b(), &h100(), &b0),
            Err(AnalysisError::InvalidConfig {
                field: "batch_size",
                ..
            })
        ));
        let mut i0 = base();
        i0.input_tokens = 0;
        assert!(matches!(
            analyze(llama8b(), &h100(), &i0),
            Err(AnalysisError::InvalidConfig {
                field: "input_tokens",
                ..
            })
        ));
    }

    #[test]
    fn per_op_aggregation() {
        let r = analyze(
            llama8b(),
            &h100(),
            &Analysis {
                batch_size: 1,
                input_tokens: 2048,
                output_tokens: 256,
                tp: 1,
                bits: Bits::Bf16,
            },
        )
        .unwrap();
        // Fix 8:同名算子按相位拆分,不合并
        let qkv_pre = r
            .per_op
            .iter()
            .find(|o| o.name == "QKV" && o.phase == Phase::Prefill)
            .unwrap();
        let qkv_dec = r
            .per_op
            .iter()
            .find(|o| o.name == "QKV" && o.phase == Phase::Decode)
            .unwrap();
        assert_eq!(qkv_pre.count, 32);
        assert_eq!(qkv_dec.count, 32);
        let up_pre = r
            .per_op
            .iter()
            .find(|o| o.name == "up+gate" && o.phase == Phase::Prefill)
            .unwrap();
        let up_dec = r
            .per_op
            .iter()
            .find(|o| o.name == "up+gate" && o.phase == Phase::Decode)
            .unwrap();
        assert_eq!(up_pre.count, 32);
        assert_eq!(up_dec.count, 32);
        let qkv = qkv_pre; // 下方自洽检查针对单相位条目
                           // tp=1 不应有任何 Sync 聚合项
        assert!(!r.per_op.iter().any(|o| o.name == "MHA AR"));
        // intensity 与 attained 自洽。强度按**片外**流量算:prefill QKV 全片外,
        // 所以 offchip_bytes == bytes(驻留片上的算子见 intensity_uses_offchip_traffic)
        assert_eq!(qkv.offchip_bytes, qkv.bytes);
        assert!((qkv.intensity - qkv.macs as f64 * 2.0 / qkv.offchip_bytes as f64).abs() < 1e-9);
        assert!(
            (qkv.attained_flops - qkv.macs as f64 * 2.0 / (qkv.ms / 1000.0)).abs()
                < qkv.attained_flops * 1e-12
        );
    }

    /// 回归:roofline 横轴(算子强度)曾用**总流量**做分母。驻留片上的张量不过片外带宽,
    /// 却被计入分母 —— prefill Logit/Attend 的点因此浮在片外屋顶斜线的上方(2.28×)。
    /// 强度必须按片外流量算,点才落在屋顶之下。
    #[test]
    fn intensity_uses_offchip_traffic() {
        let r = analyze(
            llama8b(),
            &h100(),
            &Analysis {
                batch_size: 1,
                input_tokens: 2048,
                output_tokens: 256,
                tp: 2, // 带上纯通信算子
                bits: Bits::Bf16,
            },
        )
        .unwrap();
        let find = |name: &str, phase: Phase| {
            r.per_op
                .iter()
                .find(|o| o.name == name && o.phase == phase)
                .unwrap()
        };
        // prefill Logit:分数矩阵输出在片上 → 片外流量 < 总流量
        let logit = find("Logit", Phase::Prefill);
        assert!(
            logit.offchip_bytes < logit.bytes,
            "offchip={} total={}",
            logit.offchip_bytes,
            logit.bytes
        );
        assert!(
            (logit.intensity - logit.macs as f64 * 2.0 / logit.offchip_bytes as f64).abs() < 1e-9
        );
        // prefill QKV 全片外:两种口径一致
        let qkv = find("QKV", Phase::Prefill);
        assert_eq!(qkv.offchip_bytes, qkv.bytes);
        // decode GEMV:a、o 在片上,只有权重出芯片
        let qkv_dec = find("QKV", Phase::Decode);
        assert!(qkv_dec.offchip_bytes < qkv_dec.bytes);
        // 片外流量为 0 的条目(纯通信算子)强度记 0,不得除零
        let comm = find("MHA AR", Phase::Prefill);
        assert_eq!(comm.offchip_bytes, 0);
        assert_eq!(comm.intensity, 0.0);
    }

    /// 收官 parity:Llama-3.2-1B,in=128,out=16,tp=1,b=1,H100 bf16。
    /// python3 逐算子独立核算(/tmp/dbg.py,独立公式实现):
    /// ttft = Σ max(compute, memory) over [emb, ×16{QKV,Logit,Attend,OutProj,up+gate,down}, head]
    /// = 0.8891513799530222 ms
    /// tpot = Σ ... over ×16{QKV,Logit Pre(128),Logit Suf(16),Attend Pre,Attend Suf,OutProj,up+gate,down} + head
    /// = 0.6783851377325119 ms
    #[test]
    fn hand_computed_small_case() {
        let m = models::get("meta-llama/Llama-3.2-1B").unwrap();
        let r = analyze(
            m,
            &h100(),
            &Analysis {
                batch_size: 1,
                input_tokens: 128,
                output_tokens: 16,
                tp: 1,
                bits: Bits::Bf16,
            },
        )
        .unwrap();
        let ttft = 0.889_151_379_953_022_2;
        let tpot = 0.678_385_137_732_511_9;
        assert!(
            (r.ttft_ms - ttft).abs() < ttft * 1e-9,
            "ttft {} vs {}",
            r.ttft_ms,
            ttft
        );
        assert!(
            (r.tpot_ms - tpot).abs() < tpot * 1e-9,
            "tpot {} vs {}",
            r.tpot_ms,
            tpot
        );
        // python3: params=1,498,415,104 → weight_bytes=2,996,830,208
        assert_eq!(r.weight_bytes, 2_996_830_208);
        // python3: kv_per_seq = 2·16·8·64·(128+16)·2 = 4,718,592
        assert_eq!(r.kv_bytes_per_seq, 4_718_592);
        // python3 聚合抽查:QKV count=32, macs=12,985,565,184, bytes=423,788,544
        // 逐相位拆分后,金标准总量 = prefill + decode 两相位之和
        let qkv_total: (u64, u64, u64) = r
            .per_op
            .iter()
            .filter(|o| o.name == "QKV")
            .map(|o| (o.count, o.macs, o.bytes))
            .fold((0, 0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
        assert_eq!(qkv_total, (32, 12_985_565_184, 423_788_544));
    }

    /// 回归:int4 的访存量曾被截断为 0 —— 权重/KV/总量全部归零,
    /// 且 memory_s=0 让整个模型退化成「无访存的纯计算」。
    #[test]
    fn int4_memory_is_not_truncated_to_zero() {
        let r = analyze(
            llama8b(),
            &h100(),
            &Analysis {
                batch_size: 1,
                input_tokens: 2048,
                output_tokens: 256,
                tp: 1,
                bits: Bits::Int4,
            },
        )
        .unwrap();
        // 8,029,995,008 参数 × 0.5 B = 4,014,997,504
        assert_eq!(r.weight_bytes, 4_014_997_504);
        // 2·32·8·128·2304 元素 × 0.5 B = 75,497,472
        assert_eq!(r.kv_bytes_per_seq, 75_497_472);
        assert_eq!(r.total_bytes, 4_014_997_504 + 75_497_472);
        // 访存不再是 0 ⇒ decode 不可能塌缩到微秒级
        assert!(r.tpot_ms > 0.5, "tpot={}", r.tpot_ms);
        assert!(r.per_op.iter().all(|o| o.bytes > 0 || o.count == 0));
    }

    /// int2 是 0.25 B/元素:字节数必须是 bf16 的 1/8,不能是 0。
    #[test]
    fn int2_memory_scales_down() {
        let bf16 = analyze(
            llama8b(),
            &h100(),
            &Analysis {
                batch_size: 1,
                input_tokens: 2048,
                output_tokens: 256,
                tp: 1,
                bits: Bits::Bf16,
            },
        )
        .unwrap();
        let int2 = analyze(
            llama8b(),
            &h100(),
            &Analysis {
                batch_size: 1,
                input_tokens: 2048,
                output_tokens: 256,
                tp: 1,
                bits: Bits::Int2,
            },
        )
        .unwrap();
        assert_eq!(int2.weight_bytes, bf16.weight_bytes / 8);
        assert_eq!(int2.kv_bytes_per_seq, bf16.kv_bytes_per_seq / 8);
    }

    /// 回归:output_tokens=0 时,逐算子聚合的 KV 与闭式公式曾差一个 token。
    #[test]
    fn zero_output_tokens_keeps_kv_formula_in_sync() {
        let r = analyze(
            llama8b(),
            &h100(),
            &Analysis {
                batch_size: 1,
                input_tokens: 2048,
                output_tokens: 0,
                tp: 1,
                bits: Bits::Bf16,
            },
        )
        .unwrap();
        // decode 的 KV 窗口至少覆盖 1 个 token ⇒ 闭式值含 output=1
        let expect = 2u64 * 32 * 8 * 128 * (2048 + 1) * 2;
        assert_eq!(r.kv_bytes_per_seq, expect);
        // 闭式值与逐算子聚合(batch=1 时两者应相等)
        assert_eq!(r.kv_bytes, r.kv_bytes_per_seq);
    }

    /// 回归:退化配置必须报错,而不是产出一份「看似合理」的报告。
    #[test]
    fn degenerate_configs_are_rejected() {
        let mut m = *llama8b();
        m.num_decoder_layers = 0;
        assert!(matches!(
            analyze(&m, &h100(), &base()),
            Err(AnalysisError::InvalidConfig {
                field: "num_decoder_layers",
                ..
            })
        ));

        let mut m = *llama8b();
        m.hidden_size = 0;
        assert!(matches!(
            analyze(&m, &h100(), &base()),
            Err(AnalysisError::InvalidConfig {
                field: "hidden_size",
                ..
            })
        ));

        // 算力为 0 ⇒ roofline 除零 ⇒ 必须拒绝
        let mut sys = h100();
        sys.flops_tflops = 0.0;
        assert!(matches!(
            analyze(llama8b(), &sys, &base()),
            Err(AnalysisError::InvalidConfig {
                field: "flops_tflops",
                ..
            })
        ));

        // 带宽为 0 ⇒ 同理
        let mut sys = h100();
        sys.mem_bw_gib = 0.0;
        assert!(matches!(
            analyze(llama8b(), &sys, &base()),
            Err(AnalysisError::InvalidConfig {
                field: "mem_bw_gib",
                ..
            })
        ));

        // 规模越界
        let mut a = base();
        a.batch_size = MAX_BATCH_SIZE + 1;
        assert!(matches!(
            analyze(llama8b(), &h100(), &a),
            Err(AnalysisError::InvalidConfig {
                field: "batch_size",
                ..
            })
        ));
        let mut a = base();
        a.input_tokens = MAX_INPUT_TOKENS + 1;
        assert!(matches!(
            analyze(llama8b(), &h100(), &a),
            Err(AnalysisError::InvalidConfig {
                field: "input_tokens",
                ..
            })
        ));

        // 层数失控会吃光内存(算子图按层展开)→ 必须拒绝
        let mut m = *llama8b();
        m.num_decoder_layers = MAX_DECODER_LAYERS + 1;
        assert!(matches!(
            analyze(&m, &h100(), &base()),
            Err(AnalysisError::InvalidConfig {
                field: "num_decoder_layers",
                ..
            })
        ));
    }

    /// 回归:`validate` 只检查了 tp >= 1,没有上限 —— tp = u32::MAX 会不报错地算出
    /// TTFT ≈ 5.6×10⁸ ms(每次集合通信的延迟项按跳数线性叠加)。
    /// batch / token / 层数都有上限,tp 不该是例外。
    #[test]
    fn tp_above_maximum_is_rejected() {
        let mut a = base();
        a.tp = MAX_TP + 1;
        assert!(matches!(
            analyze(llama8b(), &h100(), &a),
            Err(AnalysisError::InvalidConfig { field: "tp", .. })
        ));
        // 上限本身可用
        a.tp = MAX_TP;
        assert!(analyze(llama8b(), &h100(), &a).is_ok());
    }

    /// 错误文案面向的是中文界面(`Display` 本身就是中文),reason 不该留英文。
    /// 尽量遍历 validate 的每一条拒绝路径;新增分支时顺手加一行。
    #[test]
    fn invalid_config_reasons_are_in_chinese() {
        let mut tp0 = base();
        tp0.tp = 0;
        let mut tp_max = base();
        tp_max.tp = MAX_TP + 1;
        let mut b0 = base();
        b0.batch_size = 0;
        let mut b_max = base();
        b_max.batch_size = MAX_BATCH_SIZE + 1;
        let mut i0 = base();
        i0.input_tokens = 0;
        let mut i_max = base();
        i_max.input_tokens = MAX_INPUT_TOKENS + 1;
        let mut o_max = base();
        o_max.output_tokens = MAX_OUTPUT_TOKENS + 1;
        let mut lay = *llama8b();
        lay.num_decoder_layers = 0;
        let mut lay_max = *llama8b();
        lay_max.num_decoder_layers = MAX_DECODER_LAYERS + 1;
        let mut dim0 = *llama8b();
        dim0.head_dim = 0;
        let mut sys = h100();
        sys.flops_tflops = 0.0;
        let mut mem0 = h100();
        mem0.mem_size_gb = 0.0;
        let mut onchip0 = h100();
        onchip0.onchip_bw_gib = 0.0;
        let mut eff = h100();
        eff.eff_mem = f64::NAN;
        let mut eff_c = h100();
        eff_c.eff_compute = f64::INFINITY;
        let mut eff_comm = h100();
        eff_comm.eff_comm = -1.0;
        let mut lat = h100();
        lat.icn_latency_us = -1.0;
        let mut kv = *llama8b();
        kv.num_key_value_heads = kv.num_attention_heads + 1;
        let cases = [
            analyze(llama8b(), &h100(), &tp0),
            analyze(llama8b(), &h100(), &tp_max),
            analyze(llama8b(), &h100(), &b0),
            analyze(llama8b(), &h100(), &b_max),
            analyze(llama8b(), &h100(), &i0),
            analyze(llama8b(), &h100(), &i_max),
            analyze(llama8b(), &h100(), &o_max),
            analyze(&lay, &h100(), &base()),
            analyze(&lay_max, &h100(), &base()),
            analyze(&dim0, &h100(), &base()),
            analyze(llama8b(), &sys, &base()),
            analyze(llama8b(), &mem0, &base()),
            analyze(llama8b(), &onchip0, &base()),
            analyze(llama8b(), &eff, &base()),
            analyze(llama8b(), &eff_c, &base()),
            analyze(llama8b(), &eff_comm, &base()),
            analyze(llama8b(), &lat, &base()),
            analyze(&kv, &h100(), &base()),
        ];
        for r in cases {
            match r {
                Err(AnalysisError::InvalidConfig { field, reason }) => {
                    let has_cjk = reason
                        .chars()
                        .any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c));
                    assert!(has_cjk, "字段 {field} 的 reason 应为中文:{reason}");
                }
                other => panic!("应为 InvalidConfig,得到 {:?}", other.map(|r| r.ttft_ms)),
            }
        }
    }

    /// 回归:规模爆炸时必须报溢出错误,而不是静默回绕成一个假数。
    ///
    /// 规模越界的输入由 validate 直接拒绝(见 degenerate_configs_are_rejected);
    /// 这里用一个**通过校验但算术溢出**的模型走 Overflow 分支。
    #[test]
    fn absurd_model_reports_overflow_not_wraparound() {
        let mut m = *llama8b();
        m.hidden_size = 131_072;
        m.intermediate_size = 1_000_000;
        m.vocab_size = 1_000_000;
        m.num_decoder_layers = 1024;
        m.num_attention_heads = 1024;
        m.num_key_value_heads = 1024;
        m.head_dim = 512;
        let a = Analysis {
            batch_size: MAX_BATCH_SIZE,
            input_tokens: MAX_INPUT_TOKENS,
            output_tokens: MAX_OUTPUT_TOKENS,
            tp: 1,
            bits: Bits::Bf16,
        };
        let err = analyze(&m, &h100(), &a);
        assert!(
            matches!(err, Err(AnalysisError::Overflow { .. })),
            "expected overflow, got {:?}",
            err.map(|r| r.ttft_ms)
        );
    }

    /// 输出侧兜底:`validate` 只能穷举输入下界,追不完。
    ///
    /// 回归:`flops_tflops = 1e-307` 是正规数(不是次正规),能通过校验,却让 compute_s
    /// 溢出成 inf —— analyze 照样返回 Ok,报告里 ttft_ms / tpot_ms 是 inf。
    /// 约定改为:**Ok 的报告里所有 f64 都有限**,否则报 Overflow。
    #[test]
    fn tiny_but_positive_specs_do_not_yield_infinite_report() {
        let a = Analysis {
            batch_size: 8,
            input_tokens: 2048,
            output_tokens: 256,
            tp: 1,
            bits: Bits::Bf16,
        };
        let mut s = h100();
        s.flops_tflops = 1e-307;
        let err = analyze(llama8b(), &s, &a).unwrap_err();
        assert_eq!(err, AnalysisError::Overflow { field: "ttft_ms" });

        // 只有 decode 溢出的场景:prefill 的 GEMM 行数是 batch·seq,decode 是 batch,
        // decode 的 MACs 小三个数量级 —— 取一个恰好在两者之间的算力。
        // (反方向「flops 极大」不会产生 inf:换算先溢出成 inf,耗时归 0。)
        s.flops_tflops = 1e-308;
        let err = analyze(llama8b(), &s, &a).unwrap_err();
        assert!(
            matches!(
                err,
                AnalysisError::Overflow {
                    field: "ttft_ms" | "tpot_ms"
                }
            ),
            "{err:?}"
        );
    }

    /// 回归:有限性检查曾做在换算前的**秒**上,`×1000` 这一步的溢出没人管 ——
    /// `eff_compute = 1e-307` 或 `flops_tflops = 1e-303` 时 ttft_s 有限、ttft_ms = inf,
    /// analyze 照样返回 Ok(上面那条测试只测了 1e-307 / 1e-308 两档,恰好错过这条缝)。
    #[test]
    fn ms_conversion_overflow_is_caught_after_the_fact() {
        let a = Analysis {
            batch_size: 8,
            input_tokens: 2048,
            output_tokens: 256,
            tp: 1,
            bits: Bits::Bf16,
        };
        let mut s = h100();
        s.eff_compute = 1e-307;
        let err = analyze(llama8b(), &s, &a).unwrap_err();
        assert_eq!(err, AnalysisError::Overflow { field: "ttft_ms" });

        let mut s = h100();
        s.flops_tflops = 1e-303;
        let err = analyze(llama8b(), &s, &a).unwrap_err();
        assert_eq!(err, AnalysisError::Overflow { field: "ttft_ms" });

        // 刚好不溢出的档位仍是 Ok,且报告里每个 f64 都有限
        let mut s = h100();
        s.flops_tflops = 1e-302;
        let r = analyze(llama8b(), &s, &a).unwrap();
        assert!(r.ttft_ms.is_finite());
        assert!(r.tpot_ms.is_finite());
        assert!(r.decode_throughput_tps.is_finite());
    }

    /// mem_size_bytes 四舍五入,且超出 u64 时报错而不是饱和
    /// (`as u64` 饱和到 u64::MAX —— 那正好是饱和哨兵,fits_in_memory 会恒真)。
    #[test]
    fn mem_size_bytes_rounds_and_reports_overflow() {
        let a = Analysis {
            batch_size: 1,
            input_tokens: 2048,
            output_tokens: 256,
            tp: 1,
            bits: Bits::Bf16,
        };
        let mut s = h100();
        s.mem_size_gb = 79.5;
        let r = analyze(llama8b(), &s, &a).unwrap();
        assert_eq!(
            r.mem_size_bytes,
            (79.5f64 * 1024.0 * 1_048_576.0).round() as u64
        );
        s.mem_size_gb = 1e11;
        assert_eq!(
            analyze(llama8b(), &s, &a).unwrap_err(),
            AnalysisError::Overflow {
                field: "mem_size_gb"
            }
        );
    }

    /// 聚合来源是 HashMap(随机种子):并列项若无 tiebreaker,UI 表格行序会随机跳动。
    #[test]
    fn per_op_order_is_deterministic() {
        let a = Analysis {
            batch_size: 1,
            input_tokens: 2048,
            output_tokens: 256,
            tp: 1,
            bits: Bits::Bf16,
        };
        let first: Vec<(&str, Phase)> = analyze(llama8b(), &h100(), &a)
            .unwrap()
            .per_op
            .iter()
            .map(|o| (o.name, o.phase))
            .collect();
        for _ in 0..8 {
            let again: Vec<(&str, Phase)> = analyze(llama8b(), &h100(), &a)
                .unwrap()
                .per_op
                .iter()
                .map(|o| (o.name, o.phase))
                .collect();
            assert_eq!(first, again);
        }
    }

    /// int4 的金标准:与**真实 GenZ 实测输出**逐位对齐。
    ///
    /// GenZ 侧(A100_80GB_GPU,tp=1,in=2048,out=256,int4,system_eff=1):
    ///   Latency           = 28.116893275897436 ms
    ///   Total Weights (MB)= 3578.5   (MiB,tied-embedding 口径,不含 lm_head)
    ///   KV Cache (MB)     = 72.0
    /// Rust 侧计入未 tie 的 lm_head(ceil(V/tp)·D·0.5B = 250.5 MiB),故权重口径
    /// 换算为 3578.5 + 250.5 = 3829.0 MiB 后比较。
    ///
    /// 这组断言的价值:bf16/fp8 的金标准**测不出** sub-byte 精度下的截断 bug
    /// (那两档的每元素字节数是整数),int4 才是能暴露问题的档位。
    #[test]
    fn int4_matches_live_genz_output() {
        let r = analyze(
            llama8b(),
            &systems::get("A100_80GB_GPU").unwrap(),
            &Analysis {
                batch_size: 1,
                input_tokens: 2048,
                output_tokens: 256,
                tp: 1,
                bits: Bits::Int4,
            },
        )
        .unwrap();
        const MIB: f64 = 1_048_576.0;
        // 延迟:15 位有效数字全等(差 7e-15 ms,纯浮点末位差)
        assert!(
            (r.ttft_ms - 28.116_893_275_897_436).abs() < 1e-12,
            "ttft {} vs 28.116893275897436",
            r.ttft_ms
        );
        // 权重:GenZ 3578.5 MiB + Rust 侧的 lm_head 250.5 MiB
        let lm_head_mib = (128_256.0 * 4096.0 * 0.5) / MIB;
        assert!((lm_head_mib - 250.5).abs() < 1e-9);
        assert!(
            (r.weight_bytes as f64 / MIB - (3578.5 + lm_head_mib)).abs() < 1e-6,
            "weight {} MiB",
            r.weight_bytes as f64 / MIB
        );
        // KV cache:GenZ 72.0 MiB(每卡、每序列口径)
        assert!(
            (r.kv_bytes_per_seq as f64 / MIB - 72.0).abs() < 1e-9,
            "kv {} MiB",
            r.kv_bytes_per_seq as f64 / MIB
        );
    }

    /// 算子类别由 analyzer 标注,展示层不再按名字猜。
    #[test]
    fn per_op_carries_structured_category() {
        let r = analyze(
            llama8b(),
            &h100(),
            &Analysis {
                batch_size: 1,
                input_tokens: 2048,
                output_tokens: 256,
                tp: 8,
                bits: Bits::Bf16,
            },
        )
        .unwrap();
        let cat = |name: &str| {
            r.per_op
                .iter()
                .find(|o| o.name == name)
                .map(|o| o.category)
                .unwrap()
        };
        assert_eq!(cat("QKV"), OpCategory::QKVO);
        assert_eq!(cat("OutProj"), OpCategory::QKVO);
        assert_eq!(cat("Logit"), OpCategory::Attention);
        assert_eq!(cat("Attend"), OpCategory::Attention);
        assert_eq!(cat("up+gate"), OpCategory::FFN);
        assert_eq!(cat("down"), OpCategory::FFN);
        assert_eq!(cat("Embedding"), OpCategory::Embedding);
        assert_eq!(cat("Head"), OpCategory::Embedding);
        assert_eq!(cat("MHA AR"), OpCategory::Comm);
    }

    fn qwen38() -> &'static ModelConfig {
        models::get("Qwen/Qwen3.8-27B").unwrap()
    }

    fn hybrid_case(tp: u32, batch: u64, input: u64, output: u64) -> Report {
        analyze(
            qwen38(),
            &h100(),
            &Analysis {
                batch_size: batch,
                input_tokens: input,
                output_tokens: output,
                tp,
                bits: Bits::Bf16,
            },
        )
        .unwrap()
    }

    /// prefill GDN 核心(ALL_OFF)每层的片外流量:状态 ⌈S/64⌉ 次读 + 写,
    /// 激活(q/k/v/z + 输出门 + 卷积窗口)与输出全走片外,bf16。
    fn core_prefill_offchip_per_layer(tokens: u64) -> u64 {
        let act = tokens * (10_240 + 48 * 128) + 3 * 10_240 + tokens * 48 * 128;
        tokens.div_ceil(64) * 6_291_456 + act * 2
    }

    /// 混合注意力模型的显存三段:权重 + 状态(每序列固定)+ KV(只算全注意力层)。
    #[test]
    fn hybrid_memory_report_has_state_segment() {
        let r = hybrid_case(1, 4, 2048, 256);
        // 26,893,352,960 参数 × 2 B
        assert_eq!(r.weight_bytes, 53_786_705_920);
        // 每序列状态:48 层 × 48 头 × 128 × 128 × 4 B + 卷积窗口 48 × 3 × 10,240 × 2 B
        assert_eq!(r.state_bytes_per_seq, 153_944_064);
        assert_eq!(r.state_bytes, 4 * 153_944_064);
        // KV:64 KiB / token × 2304 × 4 序列(全算 64 层会是 4 倍)
        assert_eq!(r.kv_bytes_per_seq, 65_536 * 2304);
        assert_eq!(r.kv_bytes, 65_536 * 2304 * 4);
        assert_eq!(r.total_bytes, r.weight_bytes + r.state_bytes + r.kv_bytes);
        assert!(r.fits_in_memory);
        // 纯 GQA 模型没有状态段
        let dense = analyze(llama8b(), &h100(), &base()).unwrap();
        assert_eq!(dense.state_bytes, 0);
        assert_eq!(dense.state_bytes_per_seq, 0);
    }

    /// TP 按 value 头分片状态、按 KV 头分片 KV:TP 2 下两者都减半,每序列口径不变。
    #[test]
    fn hybrid_tp_shards_state_and_kv() {
        let (r1, r2) = (hybrid_case(1, 8, 2048, 256), hybrid_case(2, 8, 2048, 256));
        assert_eq!(r2.state_bytes * 2, r1.state_bytes);
        assert_eq!(r2.kv_bytes * 2, r1.kv_bytes);
        assert_eq!(r2.state_bytes_per_seq, r1.state_bytes_per_seq);
        assert_eq!(r2.kv_bytes_per_seq, r1.kv_bytes_per_seq);
        // 投影按列 / 行分片:TP 2 下 Hk'=8、Hv'=24、H'=12、Hkv'=2 都整除
        assert_eq!(r2.weight_bytes * 2, r1.weight_bytes);
        assert!(r2.per_op.iter().any(|o| o.name == "MHA AR"));
    }

    /// 混合模型的长上下文优势:256K 上下文单卡放得下(KV 只算 16 层 = 16 GiB);
    /// 按 64 层全算的 GQA 近似需要 64 GiB,会误报 OOM。
    #[test]
    fn hybrid_long_context_fits_single_card() {
        let ctx = 262_144u64;
        let r = hybrid_case(1, 1, ctx - 1024, 1024);
        assert_eq!(r.kv_bytes, 65_536 * ctx);
        assert_eq!(r.kv_bytes >> 30, 16);
        assert!(
            r.fits_in_memory,
            "{} vs {}",
            r.total_bytes, r.mem_size_bytes
        );
        // 对照:同形状的 GQA 近似(把 hybrid 去掉)在同样的上下文下放不下
        let mut dense = *qwen38();
        dense.hybrid = None;
        let r2 = analyze(
            &dense,
            &h100(),
            &Analysis {
                batch_size: 1,
                input_tokens: ctx - 1024,
                output_tokens: 1024,
                tp: 1,
                bits: Bits::Bf16,
            },
        )
        .unwrap();
        assert_eq!(r2.kv_bytes, 4 * r.kv_bytes);
        assert!(!r2.fits_in_memory);
    }

    /// TPOT 随上下文的增长只来自 16 个全注意力层读 KV;48 个 GDN 层的状态流量与上下文无关。
    #[test]
    fn hybrid_tpot_grows_slowly_with_context() {
        let short = hybrid_case(1, 1, 256, 64);
        let long = hybrid_case(1, 1, 131_072, 1024);
        assert!(long.tpot_ms > short.tpot_ms);
        // 上下文长 400 倍,TPOT 不到 1.5 倍
        assert!(
            long.tpot_ms < 1.5 * short.tpot_ms,
            "tpot {} → {}",
            short.tpot_ms,
            long.tpot_ms
        );
        // decode 的 GDN 核心:状态读 + 写全走片外(激活在片上),访存受限
        let core = long
            .per_op
            .iter()
            .find(|o| o.name == "GDN core" && o.phase == Phase::Decode)
            .unwrap();
        assert_eq!(core.count, 48);
        assert_eq!(core.category, OpCategory::Attention);
        assert_eq!(core.offchip_bytes, 48 * 6_291_456);
        assert_eq!(core.bound, Bound::Memory);
        // prefill 的 GDN 核心:2K 上下文 32 块,状态读写 + 激活全走片外
        let pre = hybrid_case(1, 1, 2048, 256);
        let core_pre = pre
            .per_op
            .iter()
            .find(|o| o.name == "GDN core" && o.phase == Phase::Prefill)
            .unwrap();
        assert_eq!(
            core_pre.offchip_bytes,
            48 * core_prefill_offchip_per_layer(2048)
        );
        // 三个 GDN 算子的类别:in / out 是投影(QKVO),core 是 Attention
        let cat = |name: &str| pre.per_op.iter().find(|o| o.name == name).unwrap().category;
        assert_eq!(cat("GDN in"), OpCategory::QKVO);
        assert_eq!(cat("GDN out"), OpCategory::QKVO);
        assert_eq!(cat("GDN core"), OpCategory::Attention);
        // 粗检防回归(H100 bf16、2K 输入:TTFT 约 15–120 ms,TPOT 约 10–40 ms)
        assert!((15.0..120.0).contains(&pre.ttft_ms), "ttft={}", pre.ttft_ms);
        assert!((10.0..40.0).contains(&pre.tpot_ms), "tpot={}", pre.tpot_ms);
        assert!((pre.decode_throughput_tps - 1000.0 / pre.tpot_ms).abs() < 1e-9);
    }

    /// 混合字段为 0 的自定义模型必须被拒绝(层排布 / 头数 / 维度 / 核宽 / 状态字节数)。
    #[test]
    fn invalid_hybrid_fields_are_rejected() {
        let base_hybrid = *qwen38();
        let mut cases = Vec::new();
        let mut m = base_hybrid;
        m.hybrid.as_mut().unwrap().full_attention_interval = 0;
        cases.push(("full_attention_interval", m));
        type Setter = fn(&mut crate::model::LinearAttn);
        let setters: [(&str, Setter); 6] = [
            ("linear.key_heads", |l| l.key_heads = 0),
            ("linear.key_dim", |l| l.key_dim = 0),
            ("linear.value_heads", |l| l.value_heads = 0),
            ("linear.value_dim", |l| l.value_dim = 0),
            ("linear.conv_kernel", |l| l.conv_kernel = 0),
            ("linear.state_elem_bytes", |l| l.state_elem_bytes = 0),
        ];
        for (field, set) in setters {
            let mut m = base_hybrid;
            set(&mut m.hybrid.as_mut().unwrap().linear);
            cases.push((field, m));
        }
        for (field, m) in cases {
            match analyze(&m, &h100(), &base()) {
                Err(AnalysisError::InvalidConfig {
                    field: f, reason, ..
                }) => {
                    assert_eq!(f, field);
                    assert!(
                        reason
                            .chars()
                            .any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c)),
                        "{reason}"
                    );
                }
                other => panic!("字段 {field} 应被拒绝,得到 {:?}", other.map(|r| r.ttft_ms)),
            }
        }
        // interval 大于层数(没有全注意力层)在物理上合法(纯线性注意力模型),不拒绝
        let mut m = base_hybrid;
        m.hybrid.as_mut().unwrap().full_attention_interval = 128;
        let r = analyze(&m, &h100(), &base()).unwrap();
        assert_eq!(r.kv_bytes, 0);
        assert_eq!(r.state_bytes_per_seq, 64 * (3_145_728 + 61_440));
    }

    fn qwen4() -> &'static ModelConfig {
        models::get("Qwen/Qwen4-35B-A3B").unwrap()
    }

    fn moe_case(tp: u32, batch: u64, input: u64, output: u64) -> Report {
        analyze(
            qwen4(),
            &h100(),
            &Analysis {
                batch_size: batch,
                input_tokens: input,
                output_tokens: output,
                tp,
                bits: Bits::Bf16,
            },
        )
        .unwrap()
    }

    /// MoE 的显存与「激活权重」:全部专家常驻(35.03 B 参数),每个解码步只读命中的 8 个专家。
    #[test]
    fn qwen4_memory_report_and_active_weights() {
        let r = moe_case(1, 4, 2048, 256);
        assert_eq!(r.weight_bytes, 35_033_268_224 * 2);
        assert_eq!(r.state_bytes_per_seq, 64_389_120);
        assert_eq!(r.state_bytes, 4 * 64_389_120);
        assert_eq!(r.kv_bytes_per_seq, 24_330_240 * 2);
        assert_eq!(r.kv_bytes, 4 * 24_330_240 * 2);
        assert_eq!(r.total_bytes, r.weight_bytes + r.state_bytes + r.kv_bytes);
        // 65.3 GiB 权重 + 状态 / KV:单卡 H100 放得下
        assert!(
            r.fits_in_memory,
            "{} vs {}",
            r.total_bytes, r.mem_size_bytes
        );
        // n-gram 表在主机内存(bf16 40.96 GB),不参与显存判定
        assert_eq!(r.host_weight_bytes, 40_960_917_504);
        // 激活权重 = 每卡权重 − 输入词嵌入表 − 全部专家 + 每层命中的 8 个专家
        let (embed, experts_all, experts_active) = (
            248_320 * 2048,
            40 * 256 * 3 * 512 * 2048,
            40 * 8 * 3 * 512 * 2048,
        );
        assert_eq!(
            r.active_weight_bytes,
            (35_033_268_224 - embed - experts_all + experts_active) * 2
        );
        // 约每 token 3.3 B 参数(官方「3B 激活」)
        assert!(
            (r.active_weight_bytes / 2 > 3_200_000_000)
                && (r.active_weight_bytes / 2 < 3_400_000_000)
        );
        // 稠密 / 混合模型:激活权重 = 每卡权重 − 输入词嵌入表(decode 不查输入词嵌入);主机内存 0
        let r38 = hybrid_case(1, 1, 2048, 256);
        assert_eq!(
            r38.active_weight_bytes,
            r38.weight_bytes - 248_320 * 5120 * 2
        );
        assert_eq!(r38.host_weight_bytes, 0);
    }

    /// TP 下专家中间维 / 共享专家 / 残差宽度 / KV 头 / 状态都分片,路由 / indexer / PLE 投影复制。
    #[test]
    fn qwen4_tp_sharding() {
        let (r1, r8) = (moe_case(1, 1, 2048, 256), moe_case(8, 1, 2048, 256));
        assert_eq!(r1.weight_bytes, 70_066_536_448);
        assert_eq!(r8.weight_bytes, 4_435_263_488 * 2);
        // KV 头 ⌈2/8⌉ = 1:每卡 KV ≈ 整机口径的一半(不是 1/8);indexer 压缩键复制不分片
        assert_eq!(r1.kv_bytes, 10 * (2 * 2 * 256 * 2304 + 128 * 576) * 2);
        // tp8:每卡 KV 头 ⌈2/8⌉ = 1 → 2·1·256 = 512 列
        assert_eq!(r8.kv_bytes, 10 * (512 * 2304 + 128 * 576) * 2);
        assert_eq!(r8.kv_bytes_per_seq, r1.kv_bytes_per_seq);
        // 状态按 value 头分片(32 → 4):精确 1/8
        assert_eq!(r8.state_bytes * 8, r1.state_bytes);
        // 激活权重:专家分片后远小于单卡;复制的小投影让它略高于 1/8
        assert!(r8.active_weight_bytes * 8 > r1.active_weight_bytes);
        assert!(r8.active_weight_bytes * 7 < r1.active_weight_bytes);
        assert!(r8.per_op.iter().any(|o| o.name == "MHA AR"));
    }

    /// 稀疏注意力:KV 缓存随上下文增长,但 decode 只读预算内的 2048 个 token(indexer 读全部压缩键)。
    #[test]
    fn qwen4_sparse_attention_caps_decode_reads() {
        let (short, long) = (moe_case(1, 1, 2048, 1024), moe_case(1, 1, 261_120, 1024));
        // 缓存:256K 上下文 ≈ 5.4 GB
        assert!(long.kv_bytes > 5_000_000_000, "{}", long.kv_bytes);
        // TPOT 只涨不到 25%(稠密注意力的 Qwen3.8-27B 同场景涨 33%)
        assert!(
            long.tpot_ms < 1.25 * short.tpot_ms,
            "tpot {} → {}",
            short.tpot_ms,
            long.tpot_ms
        );
        let (d_short, d_long) = (
            hybrid_case(1, 1, 2048, 1024),
            hybrid_case(1, 1, 261_120, 1024),
        );
        assert!(
            long.tpot_ms / short.tpot_ms < d_long.tpot_ms / d_short.tpot_ms,
            "稀疏注意力的 TPOT 涨幅应小于稠密注意力"
        );
        fn find<'a>(r: &'a Report, name: &str) -> &'a OpStat {
            r.per_op
                .iter()
                .find(|o| o.name == name && o.phase == Phase::Decode)
                .unwrap()
        }
        // Attend 两段合计:10 层 × 2 头 × 2048 token × 256 × 2 B
        assert_eq!(
            find(&long, "Attend Pre").offchip_bytes + find(&long, "Attend Suf").offchip_bytes,
            10 * 2 * 2048 * 256 * 2
        );
        // Indexer Pre:10 层 × ⌈261120/4⌉ 块 × 128 × 2 B(全上下文的压缩键)
        assert_eq!(
            find(&long, "Indexer Pre").offchip_bytes,
            10 * 65_280 * 128 * 2
        );
        // 较短的上下文也用满同一预算
        assert_eq!(
            find(&short, "Attend Pre").offchip_bytes + find(&short, "Attend Suf").offchip_bytes,
            10 * 2 * 2048 * 256 * 2
        );
    }

    /// decode 的专家流量随 batch 上升(命中的专家数 8 → 222),但吞吐仍远高于稠密模型。
    #[test]
    fn qwen4_expert_traffic_grows_with_batch() {
        let (b1, b64) = (moe_case(1, 1, 2048, 256), moe_case(1, 64, 2048, 256));
        let experts = |r: &Report| {
            r.per_op
                .iter()
                .find(|o| o.name == "experts" && o.phase == Phase::Decode)
                .unwrap()
                .offchip_bytes
        };
        assert_eq!(experts(&b1), 40 * 8 * 3 * 512 * 2048 * 2);
        assert_eq!(experts(&b64), 40 * 222 * 3 * 512 * 2048 * 2);
        assert!(b64.tpot_ms > b1.tpot_ms);
        // 吞吐仍随 batch 明显上升,但命中的专家越来越多(8 → 222 / 256),decode 流量逼近
        // 「全部专家」—— 这是 MoE 解码吞吐饱和的来源,吞吐倍数远低于 batch 倍数
        let gain = b64.decode_throughput_tps / b1.decode_throughput_tps;
        assert!((3.0..12.0).contains(&gain), "batch 64 的吞吐倍数 {gain}");
        // prefill 的专家权重全读(每层 256 个);全片外,另加每个专家读入 / 写出的激活
        let pre = b1
            .per_op
            .iter()
            .find(|o| o.name == "experts" && o.phase == Phase::Prefill)
            .unwrap();
        assert_eq!(
            pre.offchip_bytes,
            40 * (256 * 3 * 512 * 2048 + 2 * 2048 * 8 * 2048) * 2
        );
        // 粗检防回归(H100 bf16、batch 1:TTFT 约 30–80 ms,TPOT 约 1–5 ms)
        assert!((30.0..80.0).contains(&b1.ttft_ms), "ttft={}", b1.ttft_ms);
        assert!((1.0..5.0).contains(&b1.tpot_ms), "tpot={}", b1.tpot_ms);
    }

    /// 新算子的类别:router / experts / 共享专家是 FFN,门控残差是 Residual,indexer 是 Attention,PLE 是 Embedding。
    #[test]
    fn qwen4_per_op_categories() {
        let r = moe_case(1, 1, 2048, 256);
        let cat = |name: &str| r.per_op.iter().find(|o| o.name == name).unwrap().category;
        assert_eq!(cat("router"), OpCategory::FFN);
        assert_eq!(cat("experts"), OpCategory::FFN);
        assert_eq!(cat("up+gate"), OpCategory::FFN);
        assert_eq!(cat("HC attn mix"), OpCategory::Residual);
        assert_eq!(cat("HC mlp mix"), OpCategory::Residual);
        assert_eq!(cat("HC top mix"), OpCategory::Residual);
        assert_eq!(cat("Indexer Pre"), OpCategory::Attention);
        assert_eq!(cat("PLE proj"), OpCategory::Embedding);
        assert_eq!(OpCategory::Residual.label(), "Residual");
    }

    /// MoE / 稀疏注意力 / 门控残差 / PLE 字段为 0 或越界的自定义模型必须被拒绝。
    #[test]
    fn invalid_moe_and_sparse_fields_are_rejected() {
        let proto = *qwen4();
        let mut cases: Vec<(&str, ModelConfig)> = Vec::new();
        let mut m = proto;
        m.moe.as_mut().unwrap().experts = 0;
        cases.push(("moe.experts", m));
        let mut m = proto;
        m.moe.as_mut().unwrap().top_k = 0;
        cases.push(("moe.top_k", m));
        let mut m = proto;
        m.moe.as_mut().unwrap().top_k = 257;
        cases.push(("moe.top_k", m));
        let mut m = proto;
        m.moe.as_mut().unwrap().expert_dim = 0;
        cases.push(("moe.expert_dim", m));
        let mut m = proto;
        m.sparse_attn.as_mut().unwrap().budget_tokens = 0;
        cases.push(("sparse_attn.budget_tokens", m));
        let mut m = proto;
        m.sparse_attn
            .as_mut()
            .unwrap()
            .indexer
            .as_mut()
            .unwrap()
            .compress = 0;
        cases.push(("indexer.compress", m));
        let mut m = proto;
        m.residual.as_mut().unwrap().rank = 0;
        cases.push(("residual.rank", m));
        let mut m = proto;
        m.ple.as_mut().unwrap().layer = m.num_decoder_layers;
        cases.push(("ple.layer", m));
        let mut m = proto;
        m.ple.as_mut().unwrap().key_cols = 0;
        cases.push(("ple.key_cols", m));
        for (field, m) in cases {
            match analyze(&m, &h100(), &base()) {
                Err(AnalysisError::InvalidConfig {
                    field: f, reason, ..
                }) => {
                    assert_eq!(f, field);
                    assert!(
                        reason
                            .chars()
                            .any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c)),
                        "{reason}"
                    );
                }
                other => panic!("字段 {field} 应被拒绝,得到 {:?}", other.map(|r| r.ttft_ms)),
            }
        }
        // 没有共享专家(0)合法
        let mut m = proto;
        m.moe.as_mut().unwrap().shared_expert_dim = 0;
        let r = analyze(&m, &h100(), &base()).unwrap();
        assert!(!r.per_op.iter().any(|o| o.name == "up+gate"));
        // 没有 indexer 的稀疏注意力也合法
        let mut m = proto;
        m.sparse_attn.as_mut().unwrap().indexer = None;
        let r = analyze(&m, &h100(), &base()).unwrap();
        assert!(!r.per_op.iter().any(|o| o.name == "Indexer Pre"));
    }

    fn glm53() -> &'static ModelConfig {
        models::get("zai-org/GLM-5.3").unwrap()
    }

    /// GLM-5.3 在 8×GH200(H200 级 144 GiB)上的报告。
    fn glm_case(tp: u32, bits: Bits, batch: u64, input: u64, output: u64) -> Report {
        analyze(
            glm53(),
            &systems::get("GH200_GPU").unwrap(),
            &Analysis {
                batch_size: batch,
                input_tokens: input,
                output_tokens: output,
                tp,
                bits,
            },
        )
        .unwrap()
    }

    /// 官方推荐部署的等价物(8×H200 级的 GH200 · FP8 · TP8 · 8K 输入 + 1K 输出):
    /// 每卡权重 87.8 GiB;KV(潜在向量)每卡整份复制、不随 tp 缩小;没有线性注意力状态与主机内存。
    #[test]
    fn glm53_report_on_eight_gh200() {
        let r = glm_case(8, Bits::Fp8, 1, 8192, 1024);
        assert!(
            r.fits_in_memory,
            "{} vs {}",
            r.total_bytes, r.mem_size_bytes
        );
        assert_eq!(r.weight_bytes, 94_297_718_784);
        assert_eq!(r.kv_bytes_per_seq, 47_616 * 9216);
        assert_eq!(r.kv_bytes, r.kv_bytes_per_seq);
        assert_eq!(r.active_weight_bytes, 6_412_959_744);
        assert_eq!((r.state_bytes, r.host_weight_bytes), (0, 0));
        assert_eq!(r.total_bytes, r.weight_bytes + r.kv_bytes);
        // batch 4:KV × 4,权重不变
        assert_eq!(
            glm_case(8, Bits::Fp8, 4, 8192, 1024).kv_bytes,
            4 * r.kv_bytes
        );
        // TP 1:692 GiB 权重,单卡放不下;bf16 在 TP8 下也要 175.6 GiB,144 GiB 的卡同样放不下,
        // 256 GiB 的 MI325X 放得下
        assert!(!glm_case(1, Bits::Fp8, 1, 8192, 1024).fits_in_memory);
        let bf16 = glm_case(8, Bits::Bf16, 1, 8192, 1024);
        assert!(!bf16.fits_in_memory);
        assert_eq!(bf16.weight_bytes, 2 * r.weight_bytes);
        assert!(
            analyze(
                glm53(),
                &systems::get("MI325X").unwrap(),
                &Analysis {
                    batch_size: 1,
                    input_tokens: 8192,
                    output_tokens: 1024,
                    tp: 8,
                    bits: Bits::Bf16,
                },
            )
            .unwrap()
            .fits_in_memory
        );
    }

    /// MLA 的算子统计:Attend 在片上复用潜在向量(片外流量 0、强度 0),潜在向量只在 Logit 里读;
    /// `Indexer q` 是 QKVO 投影、只在 21 层出现;256K 上下文下 TPOT 几乎不涨(稀疏注意力)。
    #[test]
    fn glm53_mla_ops_and_long_context() {
        let (short, long) = (
            glm_case(8, Bits::Fp8, 1, 8192, 1024),
            glm_case(8, Bits::Fp8, 1, 262_144, 1024),
        );
        fn find<'a>(r: &'a Report, name: &str) -> &'a OpStat {
            r.per_op
                .iter()
                .find(|o| o.name == name && o.phase == Phase::Decode)
                .unwrap()
        }
        // Logit Pre:78 层 × 1820 个被选 token × 576 × 1 B(fp8);与 TP 分掉的头数无关
        let logit = find(&short, "Logit Pre");
        assert_eq!(logit.count, 78);
        assert_eq!(logit.offchip_bytes, 78 * 1820 * 576);
        // Attend Pre:78 层、全在片上;每卡 8 个头的 MACs 仍在
        let attend = find(&short, "Attend Pre");
        assert_eq!((attend.count, attend.offchip_bytes), (78, 0));
        assert_eq!(attend.intensity, 0.0);
        assert_eq!(attend.macs, 78 * 8 * 1820 * 512);
        // Indexer Pre:21 层对全部 8192 个键打分(不压缩);Indexer q 是 QKVO 投影
        let indexer = find(&short, "Indexer Pre");
        assert_eq!(indexer.offchip_bytes, 21 * 8192 * 128);
        assert_eq!(indexer.category, OpCategory::Attention);
        let idx_q = find(&short, "Indexer q");
        assert_eq!((idx_q.count, idx_q.category), (21, OpCategory::QKVO));
        for name in ["QKV down", "Q up", "KV up", "router", "experts"] {
            assert!(
                short.per_op.iter().any(|o| o.name == name),
                "缺少算子 {name}"
            );
        }
        assert!(!short
            .per_op
            .iter()
            .any(|o| o.name == "QKV" || o.name == "GDN core"));
        // 256K 上下文:KV ≈ 11.7 GiB/序列(每卡复制,仍然放得下),TPOT 涨幅 < 25%
        assert_eq!(long.kv_bytes_per_seq, 47_616 * 263_168);
        assert!(long.fits_in_memory);
        assert!(long.ttft_ms > short.ttft_ms);
        assert!(
            long.tpot_ms < 1.25 * short.tpot_ms,
            "tpot {} → {}",
            short.tpot_ms,
            long.tpot_ms
        );
    }

    /// MLA / 跨层共享 indexer / 稠密首层的非法字段必须被拒绝(文案是中文)。
    #[test]
    fn invalid_mla_and_layout_fields_are_rejected() {
        let proto = *glm53();
        let mut cases: Vec<(&str, ModelConfig)> = Vec::new();
        let mut m = proto;
        m.mla.as_mut().unwrap().q_rank = 0;
        cases.push(("mla.q_rank", m));
        let mut m = proto;
        m.mla.as_mut().unwrap().kv_rank = 0;
        cases.push(("mla.kv_rank", m));
        let mut m = proto;
        m.mla.as_mut().unwrap().v_dim = 0;
        cases.push(("mla.v_dim", m));
        let mut m = proto;
        m.moe.as_mut().unwrap().dense_layers = 78;
        cases.push(("moe.dense_layers", m));
        let mut m = proto;
        m.sparse_attn
            .as_mut()
            .unwrap()
            .indexer
            .as_mut()
            .unwrap()
            .share_every = 0;
        cases.push(("indexer.share_every", m));
        let mut m = proto;
        m.mla.as_mut().unwrap().qk_nope_dim = 0;
        cases.push(("mla.qk_nope_dim", m));
        // mHC 与门控残差互斥
        let mut m = *qwen4();
        m.mhc = Some(crate::model::ManifoldHyperConnections { streams: 4 });
        cases.push(("mhc", m));
        let mut m = proto;
        m.mhc = Some(crate::model::ManifoldHyperConnections { streams: 0 });
        cases.push(("mhc.streams", m));
        // 跨层共享 top-k 不能用于混合模型
        let mut m = *qwen4();
        m.sparse_attn
            .as_mut()
            .unwrap()
            .indexer
            .as_mut()
            .unwrap()
            .share_every = 4;
        cases.push(("indexer.share_every", m));
        for (field, m) in cases {
            match analyze(&m, &h100(), &base()) {
                Err(AnalysisError::InvalidConfig {
                    field: f, reason, ..
                }) => {
                    assert_eq!(f, field);
                    assert!(
                        reason
                            .chars()
                            .any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c)),
                        "{reason}"
                    );
                }
                other => panic!("字段 {field} 应被拒绝,得到 {:?}", other.map(|r| r.ttft_ms)),
            }
        }
        // 合法变体:全部层都是 MoE(多出 3 层 × (MoE − 稠密) 的参数)、没有 indexer 的 MLA
        let mut m = proto;
        m.moe.as_mut().unwrap().dense_layers = 0;
        assert_eq!(
            m.total_params(),
            743_375_831_040 + 3 * (9_702_998_016 - 226_492_416)
        );
        let r = analyze(&m, &h100(), &base()).unwrap();
        assert_eq!(r.weight_bytes, 2 * m.total_params());
        let mut m = proto;
        m.sparse_attn.as_mut().unwrap().indexer = None;
        assert_eq!(m.kv_elems_per_token(), 78 * 576);
        let r = analyze(&m, &h100(), &base()).unwrap();
        assert!(!r.per_op.iter().any(|o| o.name.starts_with("Indexer")));
        // 合法变体:NoPE(RoPE 维 = 0,KV 只剩潜在向量),以及 MLA 放进混合排布
        // (GLM-5.3 的 MLA 套 Qwen3.8 的 3 : 1 排布,先关掉 indexer 的跨层共享)
        let mut m = proto;
        m.mla.as_mut().unwrap().qk_rope_dim = 0;
        assert_eq!(m.kv_elems_per_token(), 78 * 512 + 21 * 128);
        let ops = prefill_ops(&m, 8, 1);
        let logits: Vec<u64> = ops
            .iter()
            .filter(|o| o.name() == "Logit")
            .map(|o| match o {
                Op::Attn { d, kv_dim, .. } => {
                    assert_eq!(d, kv_dim);
                    *d
                }
                _ => panic!("expected Attn"),
            })
            .collect();
        assert_eq!(logits, vec![512; 78]);
        let mut m = proto;
        {
            let ix = m.sparse_attn.as_mut().unwrap().indexer.as_mut().unwrap();
            ix.share_every = 1;
            ix.skip_offset = 0;
        }
        m.hybrid = models::get("Qwen/Qwen3.8-27B").unwrap().hybrid;
        // 78 层按每 4 层一个全注意力层排:19 个 MLA 层、59 个线性层
        assert_eq!(
            (m.full_attention_layers(), m.linear_attention_layers()),
            (19, 59)
        );
        let r = analyze(&m, &h100(), &base()).unwrap();
        let count = |name: &str| {
            r.per_op
                .iter()
                .filter(|o| o.name == name && o.phase == Phase::Prefill)
                .map(|o| o.count)
                .sum::<u64>()
        };
        // 19 个全注意力层是 MLA + indexer,59 个线性层是 GDN
        for (name, n) in [
            ("Q up", 19),
            ("Logit", 19),
            ("Indexer", 19),
            ("GDN in", 59),
            ("GDN core", 59),
        ] {
            assert_eq!(count(name), n, "{name}");
        }
        assert_eq!(count("GDN gate"), 0);
    }

    /// 自定义 MLA 模型算术溢出时报 Overflow,而不是回绕成「看似正常」的报告。
    #[test]
    fn absurd_mla_model_reports_overflow_not_wraparound() {
        let mut m = *glm53();
        m.hidden_size = u64::MAX;
        assert!(matches!(
            analyze(&m, &h100(), &base()),
            Err(AnalysisError::Overflow { .. })
        ));
    }

    fn glm53flash() -> &'static ModelConfig {
        models::get("zai-org/GLM-5.3-Flash").unwrap()
    }

    /// GLM-5.3-Flash 在 8×H100 上的报告(预设「GLM-5.3-Flash 8卡」的等价物)。
    fn flash_case(tp: u32, bits: Bits, batch: u64, input: u64, output: u64) -> Report {
        analyze(
            glm53flash(),
            &systems::get("H100_GPU").unwrap(),
            &Analysis {
                batch_size: batch,
                input_tokens: input,
                output_tokens: output,
                tp,
                bits,
            },
        )
        .unwrap()
    }

    /// 官方 cookbook 的 8 卡部署形态(8×H100 · FP8 · TP 8 · 8K 输入 + 1K 输出):每卡权重 36.7 GiB;
    /// KV(潜在向量 + 键池)每卡整份复制、不随 tp 缩小;KDA 状态按 value 头分片(fp32 矩阵不随精度变);
    /// 没有主机内存。
    #[test]
    fn glm53flash_report_on_eight_h100() {
        let r = flash_case(8, Bits::Fp8, 1, 8192, 1024);
        assert!(
            r.fits_in_memory,
            "{} vs {}",
            r.total_bytes, r.mem_size_bytes
        );
        assert_eq!(r.weight_bytes, 39_423_508_480);
        assert_eq!(r.kv_bytes_per_seq, 8448 * 9216);
        assert_eq!(r.kv_bytes, r.kv_bytes_per_seq);
        // 整机口径的状态:fp32 状态矩阵 142,606,336 B + 卷积窗口(按模型精度:fp8 下 2,506,752 B)
        assert_eq!(r.state_bytes_per_seq, 142_606_336 + 2_506_752);
        // 每卡:34 层 × 8 头 × 128 × 128 × 4 B(fp32 状态)+ 卷积窗口(fp8:34 × 3 × 3072 B)
        assert_eq!(r.state_bytes, 17_825_792 + 313_344);
        assert_eq!(r.active_weight_bytes, 2_350_448_640);
        assert_eq!(r.host_weight_bytes, 0);
        assert_eq!(r.total_bytes, r.weight_bytes + r.kv_bytes + r.state_bytes);
        // batch 4:KV 与状态都 × 4,权重不变
        let r4 = flash_case(8, Bits::Fp8, 4, 8192, 1024);
        assert_eq!(
            (r4.kv_bytes, r4.state_bytes),
            (4 * r.kv_bytes, 4 * r.state_bytes)
        );
        // TP 4:每卡 73.2 GiB 权重,80 GiB 的 H100 还放得下;TP 2 放不下
        assert!(flash_case(4, Bits::Fp8, 1, 8192, 1024).fits_in_memory);
        assert!(!flash_case(2, Bits::Fp8, 1, 8192, 1024).fits_in_memory);
        // bf16 在 TP 8 下每卡 73.4 GiB 权重 + 翻倍的 KV 与卷积窗口(状态矩阵仍是 fp32),刚好放得下
        let bf16 = flash_case(8, Bits::Bf16, 1, 8192, 1024);
        assert!(bf16.fits_in_memory);
        assert_eq!(bf16.weight_bytes, 2 * r.weight_bytes);
        assert_eq!(bf16.kv_bytes, 2 * r.kv_bytes);
        assert_eq!(bf16.state_bytes, 17_825_792 + 2 * 313_344);
        assert_eq!(bf16.active_weight_bytes, 2 * r.active_weight_bytes);
        assert_eq!(bf16.state_bytes_per_seq, 147_619_840);
    }

    /// 混合排布里的 MLA / KDA 算子统计:`Logit Pre` 读 11 层 × 2048 个被选 token × 512 维潜在向量(NoPE);
    /// `Attend` 在片上复用;`Indexer Pre` 对全部 ⌈8192/4⌉ 个键池打分、每池读 4 × 256 个缓存元素;
    /// `GDN core` 每步把 34 层的状态读 + 写一遍;256K 上下文下 TPOT 涨幅很小(稀疏 + 线性注意力)。
    #[test]
    fn glm53flash_hybrid_ops_and_long_context() {
        let (short, long) = (
            flash_case(8, Bits::Fp8, 1, 8192, 1024),
            flash_case(8, Bits::Fp8, 1, 262_144, 1024),
        );
        fn find<'a>(r: &'a Report, name: &str) -> &'a OpStat {
            r.per_op
                .iter()
                .find(|o| o.name == name && o.phase == Phase::Decode)
                .unwrap_or_else(|| panic!("缺少 decode 算子 {name}"))
        }
        // Logit Pre:11 层 × 1820 个被选 token × 512 × 1 B(fp8);与 TP 分掉的头数无关
        let logit = find(&short, "Logit Pre");
        assert_eq!(logit.count, 11);
        assert_eq!(logit.offchip_bytes, 11 * 1820 * 512);
        // Attend Pre:11 层、全在片上;每卡 8 个头的 MACs 仍在
        let attend = find(&short, "Attend Pre");
        assert_eq!((attend.count, attend.offchip_bytes), (11, 0));
        assert_eq!(attend.intensity, 0.0);
        assert_eq!(attend.macs, 11 * 8 * 1820 * 512);
        // Indexer Pre:11 层对全部 8192 个 token 的键池打分(每池 1024 个缓存元素 = 4 × (键 + 池化门))
        let indexer = find(&short, "Indexer Pre");
        assert_eq!(
            (indexer.count, indexer.offchip_bytes),
            (11, 11 * 8192 * 256)
        );
        assert_eq!(indexer.macs, 11 * 32 * 2048 * 128);
        assert_eq!(indexer.category, OpCategory::Attention);
        // KDA 核心:34 层,每步状态读 + 写(8 头 × 128 × 128 × 4 B × 2),激活与输出在片上
        let core = find(&short, "GDN core");
        assert_eq!(core.count, 34);
        assert_eq!(core.offchip_bytes, 34 * 8 * 128 * 128 * 4 * 2);
        // mHC:两个块前投影,类别 Residual
        for name in ["HC attn", "HC ffn"] {
            let hc = find(&short, name);
            assert_eq!((hc.count, hc.category), (45, OpCategory::Residual));
        }
        for name in [
            "GDN in",
            "GDN gate",
            "GDN out",
            "QKV down",
            "Q up",
            "KV up",
            "Indexer q",
            "router",
            "experts",
        ] {
            assert!(
                short.per_op.iter().any(|o| o.name == name),
                "缺少算子 {name}"
            );
        }
        assert!(!short.per_op.iter().any(|o| o.name == "QKV"));
        // 256K 上下文:KV ≈ 2.07 GiB/序列(fp8,每卡复制,仍然放得下);TTFT 变长,TPOT 涨幅 < 40%
        // (注意力读被预算封顶,只有 indexer 的键池读随上下文线性涨)
        assert_eq!(long.kv_bytes_per_seq, 8448 * 263_168);
        assert!(long.fits_in_memory);
        assert!(long.ttft_ms > short.ttft_ms);
        assert!(
            long.tpot_ms < 1.4 * short.tpot_ms,
            "tpot {} → {}",
            short.tpot_ms,
            long.tpot_ms
        );
        // KDA 的状态与上下文无关:每步流量不变
        assert_eq!(find(&long, "GDN core").offchip_bytes, core.offchip_bytes);
        // 没有 mHC 的模型(GLM-5.3、Qwen4)不会出现这两个算子
        for r in [
            glm_case(8, Bits::Fp8, 1, 8192, 1024),
            moe_case(1, 1, 2048, 256),
        ] {
            assert!(!r
                .per_op
                .iter()
                .any(|o| matches!(o.name, "HC attn" | "HC ffn")));
        }
    }

    fn dsv41() -> &'static ModelConfig {
        models::get("deepseek-ai/DeepSeek-V4.1-Flash").unwrap()
    }

    /// DeepSeek-V4.1-Flash 在 8×H100 上的报告(预设「DS-V4.1 8卡」):每卡权重 35.29 GiB
    /// (路由专家按钉死的 MXFP4:288.78 GB ÷ 8;其余按 fp8);KV 按 FP4 + 缩放 890 B/token、每卡整份复制;
    /// 滑动窗口环形缓存 1.41 MiB / 序列;Engram 表在主机(FP8 + 缩放,不随所选精度变)。
    #[test]
    fn dsv41_report_on_eight_h100() {
        let r = v41_case(8, Bits::Fp8, 1, 8192, 1024);
        assert!(r.fits_in_memory);
        // 专家 543.58B × 17/32 ÷ 8 = 36,097,228,800 B;其余 1,791,033,344 元素 × 1 B
        assert_eq!(r.weight_bytes, 37_888_262_144);
        assert_eq!(r.kv_bytes_per_seq, 8_202_240);
        assert_eq!(r.kv_bytes, r.kv_bytes_per_seq);
        assert_eq!(r.state_bytes_per_seq, 40 * 128 * 512 * 9 / 16);
        assert_eq!(r.state_bytes, r.state_bytes_per_seq);
        // 每卡每步读 2.12 GiB:命中的 6/8 个专家(MXFP4)+ 复制部分整份 + 分片部分 1/8
        assert_eq!(r.active_weight_bytes, 2_272_313_344);
        assert_eq!(r.host_weight_bytes, 202_758_032_400);
        assert_eq!(r.total_bytes, r.weight_bytes + r.kv_bytes + r.state_bytes);
        // 时延(8×H100 · fp8 · TP 8 · 8K / 1K):TTFT 32.31 ms、TPOT 2.198 ms、455 tok/s
        assert!((r.ttft_ms - 32.314).abs() < 0.001, "{}", r.ttft_ms);
        assert!((r.tpot_ms - 2.19814).abs() < 0.00001, "{}", r.tpot_ms);
        assert!((r.decode_throughput_tps - 454.93).abs() < 0.01);
        // batch 4:KV 与窗口状态 × 4,权重不变
        let r4 = v41_case(8, Bits::Fp8, 4, 8192, 1024);
        assert_eq!(
            (r4.kv_bytes, r4.state_bytes),
            (4 * r.kv_bytes, 4 * r.state_bytes)
        );
        assert_eq!(r4.weight_bytes, r.weight_bytes);
        // TP 4:每卡 69.8 GiB 权重,80 GiB 的 H100 还放得下;TP 2 放不下
        assert!(v41_case(4, Bits::Fp8, 1, 8192, 1024).fits_in_memory);
        assert!(!v41_case(2, Bits::Fp8, 1, 8192, 1024).fits_in_memory);
        // bf16:只有非专家、非 KV 的部分翻倍(专家与 KV 钉死),主机表不变
        let bf16 = v41_case(8, Bits::Bf16, 1, 8192, 1024);
        assert_eq!(bf16.weight_bytes, r.weight_bytes + 1_791_033_344);
        assert_eq!(bf16.kv_bytes, r.kv_bytes);
        assert_eq!(bf16.state_bytes, r.state_bytes);
        assert_eq!(
            bf16.active_weight_bytes,
            r.active_weight_bytes + 1_708_294_144
        );
        assert_eq!(bf16.host_weight_bytes, r.host_weight_bytes);
        assert_eq!(bf16.state_bytes_per_seq, r.state_bytes_per_seq);
        assert!(bf16.tpot_ms > r.tpot_ms);
    }

    /// 预设场景:8K 输入 + 1K 输出与 32K 输入 + 1K 输出,8×H100 · fp8 · TP 8 · batch 1。
    fn v41_case(tp: u32, bits: Bits, batch: u64, input: u64, output: u64) -> Report {
        analyze(
            dsv41(),
            &systems::get("H100_GPU").unwrap(),
            &Analysis {
                batch_size: batch,
                input_tokens: input,
                output_tokens: output,
                tp,
                bits,
            },
        )
        .unwrap()
    }

    /// 算子统计:`experts` 的字节按 MXFP4(17/32 B/元素)、算力按 fp4;`Logit Pre` 读 38 层 × 512 个压缩条目 × 512 元素
    /// (FP4 + 1/16 缩放);`Indexer Pre` 对全部可见压缩位置打分(第 20 层起封顶在候选池);prefill 里解码器层只处理
    /// 128 个 token 但第 20 层的压缩器处理全部;32K 上下文 TPOT 几乎不涨。
    #[test]
    fn dsv41_ops_pinned_formats_and_long_context() {
        let (short, long) = (
            v41_case(8, Bits::Fp8, 1, 8192, 1024),
            v41_case(8, Bits::Fp8, 1, 32_768, 1024),
        );
        fn find<'a>(r: &'a Report, phase: Phase, name: &str) -> &'a OpStat {
            r.per_op
                .iter()
                .find(|o| o.name == name && o.phase == phase)
                .unwrap_or_else(|| panic!("缺少 {phase:?} 算子 {name}"))
        }
        // 路由专家:每层命中 6 个专家、每卡读 6/8 个(2304/8 = 288 维)→ 字节 17/32 B/元素
        let experts = find(&short, Phase::Decode, "experts");
        assert_eq!(experts.count, 40);
        assert_eq!(experts.macs, 40 * 6 * 3 * 288 * 5120);
        assert_eq!(experts.offchip_bytes, 564_019_200);
        // 每步读到的专家元素数 = MACs(n = 1 的 GEMM:元素数 = MACs),字节 = 元素 × 17/32
        assert_eq!(experts.offchip_bytes * 32, experts.macs * 17);
        // Logit Pre:40 层里 38 层读 455 个压缩条目 × 512 元素 × 9/16 B(第 0 / 1 层的窗口全在输出段,n = 0);Attend 复用
        let logit = find(&short, Phase::Decode, "Logit Pre");
        assert_eq!(logit.count, 40);
        assert_eq!(logit.offchip_bytes, 38 * 455 * 512 * 9 / 16);
        assert_eq!(find(&short, Phase::Decode, "Attend Pre").offchip_bytes, 0);
        // Indexer Pre:3 个编码器 Full 层对 ⌈8192/2⌉ 个位置、第 20 层 8192、4 个 Reindex 层 8192(候选池封顶 16,384 之内)
        let indexer = find(&short, Phase::Decode, "Indexer Pre");
        assert_eq!(indexer.count, 8);
        assert_eq!(indexer.macs, (3 * 4096 + 5 * 8192) * 32 * 128);
        assert_eq!(indexer.offchip_bytes, (3 * 4096 + 5 * 8192) * 128 * 9 / 16);
        // 32K:Full 层对 16,384 / 32,768 个位置打分,Reindex 层封顶 16,384 → MACs 只涨到约 2.5 倍
        let indexer_long = find(&long, Phase::Decode, "Indexer Pre");
        assert_eq!(
            indexer_long.macs,
            (3 * 16_384 + 32_768 + 4 * 15_888) * 32 * 128
        );
        assert!(indexer_long.macs < 3 * indexer.macs && indexer_long.macs > 2 * indexer.macs);
        // KV 32K + 1K:28.68 MiB;TPOT 几乎不涨(权重读量不变,注意力被预算封顶)
        assert_eq!(
            long.kv_bytes_per_seq,
            ((16_384 + 512) * 3 + 32_768 + 1024) * 356
        );
        assert!(
            (long.tpot_ms - short.tpot_ms).abs() < 0.01,
            "{}",
            long.tpot_ms
        );
        assert!(long.ttft_ms > 3.0 * short.ttft_ms);
        // prefill:解码器层(第 20 层起)的 QKV down 只处理 128 个 token → 40 层里 20 层 × 8192 + 20 层 × 128 个 token
        let down = find(&short, Phase::Prefill, "QKV down");
        assert_eq!(down.count, 40);
        assert_eq!(
            down.macs,
            20 * 1792 * 5120 * 8192
                + 3 * 32 * 5120 * 8192
                + 20 * 1792 * 5120 * 128
                + 5 * 32 * 5120 * 128
        );
        // 第 20 层的压缩器处理全部 8192 个 token(编码器三个源层也是)
        let compress = find(&short, Phase::Prefill, "Compress");
        assert_eq!(compress.count, 4);
        assert_eq!(compress.macs, 3 * 1024 * 5120 * 8192 + 512 * 5120 * 8192);
        // Engram wkv 每卡复制(两个模块 × 8192 token × 25,600 × 6144),Engram AR 每个 6144 × 8192 元素
        let engram = find(&short, Phase::Prefill, "Engram wkv");
        assert_eq!(engram.count, 2);
        assert_eq!(engram.macs, 2 * 8192 * 25_600 * 6144);
        assert_eq!(engram.category, OpCategory::FFN);
        let ar = find(&short, Phase::Prefill, "Engram AR");
        assert_eq!((ar.count, ar.category), (2, OpCategory::Comm));
        // 没有 KV up / 稠密 OutProj;分组低秩输出的两个算子都在
        for name in [
            "OutProj a",
            "OutProj b",
            "Indexer k",
            "Indexer q",
            "HC attn",
            "Compress",
        ] {
            assert!(
                short.per_op.iter().any(|o| o.name == name),
                "缺少算子 {name}"
            );
        }
        assert!(!short
            .per_op
            .iter()
            .any(|o| matches!(o.name, "KV up" | "OutProj")));
    }

    /// CSA2 / CED / Engram / 分组输出的非法字段被拒绝,文案是中文。
    #[test]
    fn invalid_csa2_ced_and_engram_fields_are_rejected() {
        let base = Analysis {
            batch_size: 1,
            input_tokens: 2048,
            output_tokens: 256,
            tp: 8,
            bits: Bits::Fp8,
        };
        let field_of = |m: &ModelConfig| match analyze(m, &h100(), &base) {
            Err(AnalysisError::InvalidConfig { field, reason }) => {
                assert!(
                    reason
                        .chars()
                        .any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c)),
                    "文案应是中文:{reason}"
                );
                field
            }
            other => panic!("expected InvalidConfig, got {other:?}"),
        };
        // CSA2 须配没有 KV 升维的 MLA
        let mut m = *dsv41();
        m.mla.as_mut().unwrap().kv_up = true;
        assert_eq!(field_of(&m), "sparse_attn.csa2");
        // KV 源层必须是 indexer 层的子集
        let mut m = *dsv41();
        m.sparse_attn
            .as_mut()
            .unwrap()
            .csa2
            .as_mut()
            .unwrap()
            .kv_layers = &[3];
        assert_eq!(field_of(&m), "sparse_attn.csa2.kv_layers");
        // indexer 层号越界
        let mut m = *dsv41();
        m.sparse_attn
            .as_mut()
            .unwrap()
            .csa2
            .as_mut()
            .unwrap()
            .index_layers = &[2, 40];
        assert_eq!(field_of(&m), "sparse_attn.csa2.index_layers");
        // 候选池不能小于预算
        let mut m = *dsv41();
        m.sparse_attn
            .as_mut()
            .unwrap()
            .csa2
            .as_mut()
            .unwrap()
            .candidates = 100;
        assert_eq!(field_of(&m), "sparse_attn.csa2.candidates");
        // tp 不能超过输出投影的分组数
        let mut a = base;
        a.tp = 16;
        assert!(matches!(
            analyze(dsv41(), &h100(), &a),
            Err(AnalysisError::InvalidConfig { field: "tp", .. })
        ));
        // CED:解码器层须少于总层数、重放 token 数 ≥ 1
        let mut m = *dsv41();
        m.ced.as_mut().unwrap().replay_tokens = 0;
        assert_eq!(field_of(&m), "ced.replay_tokens");
        let mut m = *dsv41();
        m.ced.as_mut().unwrap().decoder_layers = 40;
        assert_eq!(field_of(&m), "ced.decoder_layers");
        // 没有 CED 时解码器压缩比必须等于编码器压缩比
        let mut m = *dsv41();
        m.ced = None;
        assert_eq!(field_of(&m), "sparse_attn.csa2.decoder_compress");
        m.sparse_attn
            .as_mut()
            .unwrap()
            .csa2
            .as_mut()
            .unwrap()
            .decoder_compress = 2;
        assert!(analyze(&m, &h100(), &base).is_ok());
        // Engram:层号越界
        let mut m = *dsv41();
        m.engram.as_mut().unwrap().layers = &[1, 40];
        assert_eq!(field_of(&m), "engram.layers");
        // 去掉 CSA2 后仍是合法的普通 MLA 模型(KV 升维仍关着、输出仍分组)
        let mut m = *dsv41();
        let sp = m.sparse_attn.as_mut().unwrap();
        sp.csa2 = None;
        sp.window = 0;
        assert!(analyze(&m, &h100(), &base).is_ok());
    }
}
