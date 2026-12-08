use crate::ops::{AttnKind, Collective, Op, OpCategory, Residency};
use crate::units::{mem_bytes, Bits, Format, Formats};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelConfig {
    pub name: &'static str,
    pub vocab_size: u64,
    pub hidden_size: u64,
    /// 稠密 FFN 的中间维。MoE 模型里不参与计算(只作占位,须 ≥ 1),
    /// 共享专家的中间维用 [`MoeConfig::shared_expert_dim`]。
    pub intermediate_size: u64,
    pub num_ffi: u64,
    pub num_decoder_layers: u64,
    pub num_attention_heads: u64,
    pub num_key_value_heads: u64,
    pub head_dim: u64,
    /// 多头潜在注意力(MLA):Q 与 KV 先降到低秩潜在向量,KV cache 只存潜在向量;
    /// `None` = GQA(内置表里 GLM-5.3 / GLM-5.3-Flash / DeepSeek-V4.1-Flash 是 MLA)。
    ///
    /// MLA 按权重吸收形态计(见 [`MlaAttn`]):`num_key_value_heads` 与 `head_dim` 不参与算子形状
    /// (潜在向量全头共享),只作展示。
    pub mla: Option<MlaAttn>,
    /// 混合注意力(线性注意力 + 全注意力)的层排布与线性层参数;
    /// `None` = 纯全注意力(GQA)模型 —— 内置表里除 Qwen3.8-27B / Qwen4-35B-A3B / GLM-5.3-Flash 外都是。
    /// 全注意力层是 GQA(`mla = None`)或 MLA(`mla = Some`,GLM-5.3-Flash)。
    pub hybrid: Option<HybridAttn>,
    /// MoE FFN:每层一组路由专家 + 可选共享专家;`None` = 稠密 FFN(intermediate_size)。
    pub moe: Option<MoeConfig>,
    /// 稀疏注意力:全注意力层的每个查询只看 indexer 选出的预算内条目(可选:再加一段滑动窗口),
    /// indexer 给压缩位置打分(`None` = 稠密注意力)。
    pub sparse_attn: Option<SparseAttn>,
    /// 门控残差(hyper-connections):注意力块与 MLP 块各一个低秩混合器,模型级再一个。
    pub residual: Option<GatedResidual>,
    /// 流形约束超连接(mHC):每 token 有若干条残差流,注意力块与 MLP 块各一个投影给出混合系数;
    /// `None` = 普通残差(内置表里 GLM-5.3-Flash 与 DeepSeek-V4.1-Flash 是 mHC),与 `residual` 互斥。
    pub mhc: Option<ManifoldHyperConnections>,
    /// 第 `layer` 层的 n-gram 嵌入投影(PLE)。n-gram 表本身只查表:不计 MACs、不占加速器显存,
    /// 以 [`ModelConfig::host_weight_elems`] 计入主机内存。
    pub ple: Option<PleConfig>,
    /// 主机侧常驻权重元素数(n-gram 表等,按所选精度换算):不计入参数量与每卡显存。
    pub host_weight_elems: u64,
    /// 因果编码器-解码器(CED;DeepSeek-V4.1-Flash):prefill 只跑前 `decoder_layers` 层(编码器),
    /// 解码器层的全局 KV 由编码器末层隐状态投影而来,prefill 时只重放最后 `replay_tokens` 个 token。
    /// `None` = 普通排布。
    pub ced: Option<CausalEncoderDecoder>,
    /// n-gram 条件记忆(Engram;DeepSeek-V4.1-Flash):若干层各一个每卡复制的 `wkv` 投影,
    /// 哈希表在主机内存或常驻加速器。
    pub engram: Option<EngramConfig>,
}

/// 混合注意力模型(依据 Qwen3.8 的 `config.json`,`model_type = qwen3_5`;
/// GLM-5.3-Flash 的 `model_type = glm5_next` 是同一种 3 : 1 排布,全注意力层换成 MLA)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HybridAttn {
    /// 每 `full_attention_interval` 层的最后一层是全注意力:层 i(从 0 起)满足
    /// (i + 1) % interval == 0,其余层是线性注意力。
    pub full_attention_interval: u64,
    /// GQA 全注意力层的 Q 投影输出两份(查询 + 输出门)
    pub attn_output_gate: bool,
    pub linear: LinearAttn,
}

/// 线性注意力层(Gated DeltaNet 或 Kimi Delta Attention)的参数。
///
/// 两者的 delta 规则状态相同(每头 Dk × Dv,卷积核宽相同),只有门控的参数化不同:
/// GDN 的遗忘门 a 与 β 的 b 是每头标量、输出门 z 是整份投影;KDA 的遗忘门与输出门都走低秩(见 `gate_rank`)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinearAttn {
    pub key_heads: u64,
    pub key_dim: u64,
    pub value_heads: u64,
    pub value_dim: u64,
    /// 因果卷积核宽(q、k、v 共用一个卷积;卷积状态保留前 kernel − 1 个 token)
    pub conv_kernel: u64,
    /// 状态矩阵每个元素的字节数(官方 `mamba_ssm_dtype = float32` → 4),不随模型精度缩放
    pub state_elem_bytes: u64,
    /// 门控投影的低秩维(KDA:`f_a` / `g_a [r, D]` 吃隐状态,`f_b` / `g_b [Hv·Dv, r]` 把它升回逐通道;
    /// GLM-5.3-Flash 的 r = 128)。0 = GDN:输出门 z 是整份投影 [Hv·Dv, D],遗忘门 a 与 β 的 b 是每头标量。
    pub gate_rank: u64,
}

impl LinearAttn {
    /// 卷积通道数 = 2·Hk·Dk + Hv·Dv(q 与 k 各 Hk·Dk,v 为 Hv·Dv)。
    pub fn conv_channels(&self) -> u64 {
        self.conv_channels_with(self.key_heads, self.value_heads)
    }

    /// 每卡卷积通道数(`hk` / `hv` 是传入的头数)。
    fn conv_channels_with(&self, hk: u64, hv: u64) -> u64 {
        hk.saturating_mul(self.key_dim)
            .saturating_mul(2)
            .saturating_add(hv.saturating_mul(self.value_dim))
    }

    /// `GDN in` 投影的列数 = q、k、v + β 的 b + 输出门(GDN:整份 z;KDA:低秩的 `f_a` 与 `g_a`);
    /// `hk` / `hv` 是传入的头数(整机或每卡),低秩部分不分片。
    fn in_cols(&self, hk: u64, hv: u64) -> u64 {
        let (output_gate, beta) = if self.gate_rank > 0 {
            // KDA:没有整份输出门,β 每头一个 + 两个低秩降维投影(各 r 列)
            (0, hv.saturating_add(self.gate_rank.saturating_mul(2)))
        } else {
            // GDN:输出门 z 与 v 同宽,遗忘门 a 与 β 的 b 各每头一个
            (hv.saturating_mul(self.value_dim), hv.saturating_mul(2))
        };
        self.conv_channels_with(hk, hv)
            .saturating_add(output_gate)
            .saturating_add(beta)
    }

    /// KDA 低秩门的升维投影列数(`GDN gate`:`f_b` 与 `g_b` 同输入同 k,合成一个 GEMM);GDN 为 0。
    fn gate_up_cols(&self, hv: u64) -> u64 {
        if self.gate_rank > 0 {
            hv.saturating_mul(self.value_dim).saturating_mul(2)
        } else {
            0
        }
    }

    /// 单层单序列的状态矩阵字节数 = Hv · Dk · Dv · state_elem_bytes。
    pub fn state_matrix_bytes(&self) -> u64 {
        self.value_heads
            .saturating_mul(self.key_dim)
            .saturating_mul(self.value_dim)
            .saturating_mul(self.state_elem_bytes)
    }
}

/// 多头潜在注意力(MLA;DeepSeek-V3 / GLM-5.3 / GLM-5.3-Flash / DeepSeek-V4.1-Flash)。依据 `config.json` 与 safetensors:
/// `q_a_proj [q_rank, D]` → `q_b_proj [H·(nope + rope), q_rank]`,
/// `kv_a_proj_with_mqa [kv_rank + rope, D]` → `kv_b_proj [H·(nope + v), kv_rank]`。
///
/// 两个相位都按**权重吸收形态**计 —— 与 DSA 内核一致(SGLang 的 `flashmla_sparse` prefill、
/// `flashmla_kv` decode 都直接吃压缩 KV,不先把潜在向量展开成每头的 K / V):`KV up` 每查询每头
/// 既把 q 的非位置维投到潜在空间(nope × kv_rank),又把聚合后的潜在向量投回值维(v × kv_rank);
/// 注意力核心的 d 是 `kv_rank (+ rope)` 而不是头维,每个被选 token 只读一份潜在向量。
///
/// DeepSeek-V4.1-Flash 是没有 `kv_b` 的变体(见 [`Self::kv_up`]):键与值都是 KV 秩维的潜向量,
/// 输出投影是分组低秩的两段(见 [`Self::out_rank`] / [`Self::out_groups`])。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MlaAttn {
    /// Q 的低秩维(`q_lora_rank`)
    pub q_rank: u64,
    /// KV 的低秩维(`kv_lora_rank`)
    pub kv_rank: u64,
    /// 每头查询 / 键里不走 RoPE 的维数(`qk_nope_head_dim`)
    pub qk_nope_dim: u64,
    /// 每头共享的 RoPE 维数(`qk_rope_head_dim`)。有 KV 升维时(`kv_up`)RoPE 键与潜在向量并排存进 KV cache;
    /// 0 = NoPE(GLM-5.3-Flash 的 `mla_use_nope`);没有 KV 升维时(DeepSeek-V4.1-Flash)RoPE 作用在潜向量的
    /// 最后 `qk_rope_dim` 维上,KV cache 里不另存。
    pub qk_rope_dim: u64,
    /// 每头的值维(`v_head_dim`);没有 KV 升维时 = KV 秩(输出就是聚合后的潜向量),只作展示
    pub v_dim: u64,
    /// 是否有 KV 升维投影 `kv_b`(列数 = H·(nope + v),`KV up` 算子)。`false` = 键与值都是 KV 秩维的潜向量
    /// (RoPE 在潜向量末尾),没有 `KV up`,`Logit` 与 `Attend` 的 d 都是 KV 秩(DeepSeek-V4.1-Flash)。
    pub kv_up: bool,
    /// 输出投影的低秩维(0 = 稠密 `o_proj [D, H·v]`)。> 0 时是分组块对角的两段:
    /// `wo_a [G·r, H·Dq/G]`(每组 H/G 个头各投到 r 维)+ `wo_b [D, G·r]`(DeepSeek-V4.1-Flash:r = 1024、G = 8)。
    pub out_rank: u64,
    /// 输出投影的分组数 `o_groups`(`out_rank > 0` 时须 ≥ 1;每组 H/G 个头共享一份 `wo_a`)
    pub out_groups: u64,
}

impl MlaAttn {
    /// 每个 token 每层缓存的 KV 元素数 = 潜在向量 + RoPE 键(GLM-5.3:512 + 64 = 576;NoPE:只有潜在向量;
    /// 没有 KV 升维:RoPE 在潜向量里,也只有潜在向量)。
    pub fn cache_elems_per_token(&self) -> u64 {
        self.kv_rank.saturating_add(self.rope_side_elems())
    }

    /// KV cache 里与潜在向量并排存的 RoPE 键元素数(NoPE 或 RoPE 在潜向量里时为 0)。
    fn rope_side_elems(&self) -> u64 {
        if self.kv_up {
            self.qk_rope_dim
        } else {
            0
        }
    }

    /// `QKV down`(q_a_proj + kv_a_proj_with_mqa)的列数 = Q 秩 + KV 秩 + RoPE 维。
    pub fn down_cols(&self) -> u64 {
        self.q_rank.saturating_add(self.cache_elems_per_token())
    }

    /// `Q up`(q_b_proj)的列数 = 每头(nope + rope)。
    pub fn q_cols(&self, heads: u64) -> u64 {
        heads.saturating_mul(self.qk_nope_dim.saturating_add(self.qk_rope_dim))
    }

    /// `KV up`(kv_b_proj)的列数 = 每头(nope + v);没有 KV 升维时为 0。
    pub fn kv_cols(&self, heads: u64) -> u64 {
        if self.kv_up {
            heads.saturating_mul(self.qk_nope_dim.saturating_add(self.v_dim))
        } else {
            0
        }
    }

    /// 注意力核心(`Logit`)的内积维数:有 KV 升维 = KV 秩 + RoPE 维;没有 = KV 秩(RoPE 在潜向量里)。
    pub fn logit_dim(&self) -> u64 {
        self.cache_elems_per_token()
    }

    /// 输出投影的输入维:稠密 = 每卡头数 × v;分组低秩 = 每组的输入 = 全部头 × (nope + rope) ÷ 分组数
    /// (与 tp 无关:每组 H/G 个头;`heads` 传整机头数)。
    pub fn out_in(&self, heads: u64) -> u64 {
        if self.out_rank > 0 {
            self.q_cols(heads) / self.out_groups.max(1)
        } else {
            heads.saturating_mul(self.v_dim)
        }
    }

    /// 一层的注意力权重元素数(不含 indexer 与压缩器;整机 TP = 1,`heads` 是全部头数)。
    pub fn layer_elems(&self, heads: u64, d: u64) -> u64 {
        let out = if self.out_rank > 0 {
            // wo_a:G 组 × 每组输入 × r;wo_b:D × (G × r)
            self.out_groups
                .saturating_mul(self.out_in(heads))
                .saturating_mul(self.out_rank)
                .saturating_add(
                    d.saturating_mul(self.out_groups)
                        .saturating_mul(self.out_rank),
                )
        } else {
            d.saturating_mul(heads).saturating_mul(self.v_dim)
        };
        self.down_cols()
            .saturating_mul(d)
            .saturating_add(self.q_cols(heads).saturating_mul(self.q_rank))
            .saturating_add(self.kv_cols(heads).saturating_mul(self.kv_rank))
            .saturating_add(out)
    }

    /// 每卡组数 = ⌈G / tp⌉(`out_rank > 0` 时;`tp` 整除 G 时每卡恰好 tp 分之一的组,每组头数不变)。
    pub fn local_groups(&self, tp: u64) -> u64 {
        self.out_groups.max(1).div_ceil(tp.max(1))
    }

    /// 分组低秩输出 `wo_a` / `wo_b` 的公共维(每卡)= 每卡组数 × 低秩维;稠密输出时为 0。
    pub fn out_cols(&self, tp: u64) -> u64 {
        if self.out_rank > 0 {
            self.local_groups(tp).saturating_mul(self.out_rank)
        } else {
            0
        }
    }
}

/// MoE FFN(Qwen4-35B-A3B:256 专家、top-8、专家中间维 512、共享专家 512;
/// GLM-5.3:256 专家、top-8、专家中间维 2048、共享专家 2048、前 3 层稠密;
/// DeepSeek-V4.1-Flash:384 专家、top-6、中间维 2304、共享专家 2304,路由专家钉在 MXFP4)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeConfig {
    pub experts: u64,
    pub top_k: u64,
    pub expert_dim: u64,
    /// 共享专家的中间维(每 token 都过;0 = 没有共享专家)
    pub shared_expert_dim: u64,
    /// 路由 Gemm 是否多一列:共享专家门 `shared_expert_gate [1, D]`(Qwen4 有,GLM-5.3 没有)
    pub shared_expert_gate: bool,
    /// 前 k 层是稠密 FFN(走 `intermediate_size`;`first_k_dense_replace`),其余层才是 MoE;
    /// 0 = 全部层都是 MoE
    pub dense_layers: u64,
    /// 路由专家钉死的 checkpoint 格式(QAT 训练出来的 MXFP4 等):字节与算力折算都按它,**不随所选精度变**;
    /// `None` = 跟随所选精度。
    pub expert_format: Option<Format>,
}

/// 稀疏注意力(Qwen4 的 QSA、GLM-5.3 的 DSA:预算 2048 token,lightning indexer 选 token;
/// DeepSeek-V4.1-Flash 的 CSA2:512 个压缩条目 + 128 的滑动窗口)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparseAttn {
    /// 每个查询最多关注的 token 数(块数 × 块大小;CSA2 下是压缩条目数)
    pub budget_tokens: u64,
    pub indexer: Option<Indexer>,
    /// 滑动窗口:每个查询总看最近 `window` 个 token 的**本层** KV(环形缓存 —— 按状态计,不随上下文增长,
    /// 不进 KV);0 = 没有滑动窗口分支。
    pub window: u64,
    /// 压缩稀疏注意力 2(CSA2):压缩 KV 与 indexer 键只在少数层生成、跨层共享;`None` = 每层各自的 KV。
    pub csa2: Option<Csa2>,
}

/// 压缩稀疏注意力 2(DeepSeek-V4.1-Flash)。每 `compress` 个 token 压成一条 KV 潜向量,
/// 只有 `kv_layers`(Full 模式)生成压缩 KV 与 indexer 键,其余层读最近一个源的缓存;
/// `index_layers`(Full + Reindex)自己打分选 top-k,其余层(Reuse)复用最近一次的选择。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Csa2 {
    /// 开头 N 层只有滑动窗口、没有压缩 KV(压缩比 0;DeepSeek-V4.1-Flash 的第 0 / 1 层)
    pub swa_only_layers: u64,
    /// 编码器层(没有 CED 时:全部层)的压缩比(每个压缩条目代表的 token 数)
    pub compress: u64,
    /// 解码器层的压缩比(DeepSeek-V4.1-Flash:编码器 2、解码器 1);没有 CED 时必须等于 `compress`
    pub decoder_compress: u64,
    /// 生成压缩 KV 与 indexer 键的层(Full 模式),须是 `index_layers` 的子集
    pub kv_layers: &'static [u64],
    /// 自带 indexer 的层(Full + Reindex),其余全注意力层复用最近一次的 top-k
    pub index_layers: &'static [u64],
    /// Reindex 层的候选池大小(位置数;分层 indexer:后面的层只在前面选出的候选块里打分);0 = 全量打分
    pub candidates: u64,
    /// 压缩 KV 钉死的 checkpoint 格式(QAT 的 FP4);`None` = 跟随所选精度
    pub kv_format: Option<Format>,
}

/// 给上下文 token 打分的 indexer:MQA(heads 个查询头共享 key_heads 个键头),
/// 键按 `compress` 个 token 一块压缩(不压缩时 compress = 1)。
///
/// 还可以**跨层共享** top-k(GLM-5.3 的 DSA):只有部分层自己打分选 top-k(`share_every` /
/// `skip_offset`),其余全注意力层复用最近一次的选择 —— 键缓存与 indexer 算子只存在于自带 indexer 的层。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Indexer {
    pub heads: u64,
    pub key_heads: u64,
    pub dim: u64,
    pub compress: u64,
    /// 每 N 层重新选一次 top-k(`index_topk_freq`);1 = 每个全注意力层都自带 indexer(Qwen4 / GLM-5.3-Flash)
    pub share_every: u64,
    /// 开头 N 层各自选 top-k(`index_skip_topk_offset`:它们前面没有可复用的选择)
    pub skip_offset: u64,
    /// 键池压缩(GLM-5.3-Flash 的 `index_kpool`):每个 token 入缓存时记下键与池化门分数各 dim 维
    /// (参考实现另存的 1 个有效位不计),打分前每 `compress` 个 token 一池做 softmax 加权平均。
    /// `false`(Qwen4)= 只缓存压缩后的键(每 token 摊 dim ÷ compress 个元素)。
    pub kpool: bool,
    /// indexer 键缓存钉死的 checkpoint 格式(DeepSeek-V4.1-Flash:MXFP4);只用于 KV 容量的闭式
    /// (打分时的读入按 KV 格式计,两者只差缩放块大小);`None` = 跟随所选精度。
    pub key_format: Option<Format>,
}

impl Indexer {
    /// 顶层投影的列数 = (查询头 + 键头) × dim,并入 QKV 投影。
    pub fn proj_cols(&self) -> u64 {
        self.heads
            .saturating_add(self.key_heads)
            .saturating_mul(self.dim)
    }

    /// 每个上下文 token 的键缓存元素数:键池 = 键 + 池化门(2·dim,压缩在打分时做;
    /// 参考实现另存的 1 个有效位不计);否则 = dim ÷ compress(整除;非整除时向下取整,
    /// 窗口求和用 [`Indexer::cache_elems_in`] 另行取整)。
    fn cache_elems_per_token(&self) -> u64 {
        if self.kpool {
            self.dim.saturating_mul(2)
        } else {
            self.dim / self.compress.max(1)
        }
    }

    /// 窗口 `tokens` 内的键缓存元素数:键池 = ⌈tokens / compress⌉ 个池 × 池大小 × 2·dim(尾池按整池计);
    /// 否则 = ⌈tokens / compress⌉ × dim。
    fn cache_elems_in(&self, tokens: u64) -> u64 {
        let pools = tokens.div_ceil(self.compress.max(1));
        if self.kpool {
            pools
                .saturating_mul(self.compress.max(1))
                .saturating_mul(self.cache_elems_per_token())
        } else {
            pools.saturating_mul(self.dim)
        }
    }

    /// `Indexer` 算子每打分一个键读入的缓存元素数:键池 = 池大小 × 2·dim(这一池逐 token 的键与池化门);
    /// 否则 = dim(缓存的就是被评分的键)。
    fn key_cache_elems(&self) -> u64 {
        if self.kpool {
            self.compress
                .max(1)
                .saturating_mul(self.cache_elems_per_token())
        } else {
            self.dim
        }
    }

    /// 层 `layer`(从 0 起)是否自带 indexer(自己选 top-k):开头 `skip_offset` 层各带一个,
    /// 之后每 `share_every` 层的最后一层一个 —— `(layer + 1 − skip_offset) % share_every == 0`。
    /// GLM-5.3(3 / 4):第 0、1、2、6、10、…、74 层,与官方 `indexer_types` 的 `FFFsssFsss…` 一致。
    pub fn selects_topk(&self, layer: u64) -> bool {
        if layer < self.skip_offset {
            return true;
        }
        (layer + 1 - self.skip_offset).is_multiple_of(self.share_every.max(1))
    }

    /// MLA 模型里并入 `QKV down` 的列数(k = 隐维):键投影(key_heads × dim)+ 各查询头的聚合权重
    /// (`indexer.wk` 与 `indexer.weights_proj`);键池压缩再加一份池化门投影(key_heads × dim)。
    fn kv_side_cols(&self) -> u64 {
        let key = self.key_heads.saturating_mul(self.dim);
        key.saturating_add(self.heads)
            .saturating_add(if self.kpool { key } else { 0 })
    }

    /// MLA 模型里 `Indexer q` 的列数:查询投影吃的是 Q 的低秩 latent(k = Q 秩)。
    fn q_side_cols(&self) -> u64 {
        self.heads.saturating_mul(self.dim)
    }
}

/// 门控残差(hyper-connections):`branches` 条残差流,经秩 `rank` 的低秩混合器合成块的输入。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GatedResidual {
    pub branches: u64,
    pub rank: u64,
}

impl GatedResidual {
    /// 混合器的输入宽度 = 分支数 × 隐维。
    pub fn width(&self, d: u64) -> u64 {
        self.branches.saturating_mul(d)
    }

    /// 一个混合器的权重元素数 = down(rank × width)+ up(width × rank)。
    pub fn mixer_elems(&self, d: u64) -> u64 {
        self.rank.saturating_mul(self.width(d)).saturating_mul(2)
    }
}

/// 流形约束超连接(mHC;GLM-5.3-Flash 的 `hc_mult`,DeepSeek-V4 同款)。
///
/// 依据 transformers `DeepseekV4HyperConnection`:每 token 有 `streams` 条残差流;注意力块与 MLP 块之前,
/// 把拼接后的残差流(streams × D)过无权 RMSNorm 与一个投影,输出 pre(streams)/ post(streams)/
/// comb(streams²)三组系数 —— 列数 = streams·(streams + 2)。pre 把流坍缩成块的输入,post 把块输出扩回
/// streams 条,comb(Sinkhorn 投影成双随机矩阵)与原残差流相加。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ManifoldHyperConnections {
    /// 残差流条数(`hc_mult`)
    pub streams: u64,
}

impl ManifoldHyperConnections {
    /// 一个块前投影的输出列数 = pre + post + comb = streams·(streams + 2)。
    pub fn out_cols(&self) -> u64 {
        self.streams.saturating_mul(self.streams.saturating_add(2))
    }

    /// 一个块前投影的输入宽度 = streams × 隐维(残差流不分片,TP 下每卡整份)。
    pub fn in_cols(&self, d: u64) -> u64 {
        self.streams.saturating_mul(d)
    }

    /// 一个块前投影的权重元素数 = out_cols × in_cols(base 与 scale 三个小向量不计)。
    pub fn block_elems(&self, d: u64) -> u64 {
        self.out_cols().saturating_mul(self.in_cols(d))
    }
}

/// n-gram 嵌入投影(PLE,只在 `layer` 层):key / value 两个稠密投影,n-gram 表本身只查表。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PleConfig {
    pub layer: u64,
    pub key_cols: u64,
    pub value_cols: u64,
}

/// 因果编码器-解码器(CED;DeepSeek-V4.1-Flash)。前 `num_decoder_layers − decoder_layers` 层是编码器,
/// 后 `decoder_layers` 层是解码器:解码器的全局 KV 由编码器末层隐状态投影而来(CSA2 的 `kv_layers`
/// 里落在解码器的层处理全部提示 token),prefill 时解码器层只重放最后 `replay_tokens` 个 token
/// (Decoder SWA Bounded Replay:给前几个解码步准备滑动窗口 KV)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CausalEncoderDecoder {
    /// 解码器层数(编码器 = 总层数 − 它)
    pub decoder_layers: u64,
    /// prefill 时解码器层处理的 token 数(SWA 窗口大小;论文的 n_win)
    pub replay_tokens: u64,
}

/// n-gram 条件记忆(Engram;DeepSeek-V4.1-Flash 第 1 / 14 层)。每个 token 用 n-gram 哈希查 `cols` 个元素
/// (阶数 × 头数 × 头维),经每卡复制的 `wkv [wkv_out, cols]` 写回残差流;哈希表只查表 ——
/// 不计 MACs,在主机时不占加速器显存(vLLM / SGLang 的 `cpu_offload`、论文的 RDMA 预取)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngramConfig {
    /// 带 Engram 的层(块之前写入)
    pub layers: &'static [u64],
    /// 全部哈希表的元素数(整机;按 `table_format` 换算字节)
    pub table_elems: u64,
    /// 哈希表的格式(FP8 + E8M0 缩放),不随所选精度变
    pub table_format: Format,
    /// `true` = 表在主机内存(不计参数量与每卡显存);`false` = 常驻加速器(TP 按行分片)
    pub on_host: bool,
    /// 每个 token 查到的元素数(阶数 × 头数 × 头维:3 × 8 × 256 = 6,144)
    pub cols: u64,
    /// `wkv` 的输出列数((残差流数 + 1) × D:每条流一份键 + 一份共享值 = 25,600)
    pub wkv_out: u64,
}

/// GDN prefill 的分块大小 C(FLA / vLLM 内核的常用值;见 README「建模假设」)。
pub const GDN_CHUNK: u64 = 64;

pub mod models {
    use super::{
        CausalEncoderDecoder, Csa2, EngramConfig, GatedResidual, HybridAttn, Indexer, LinearAttn,
        ManifoldHyperConnections, MlaAttn, ModelConfig, MoeConfig, PleConfig, SparseAttn,
    };
    use crate::units::{Bits, Format};

    /// 静态模型表(name, V, D, Df, fi, L, H, Hkv, Dq)
    static MODELS: &[ModelConfig] = &[
        cfg(
            "meta-llama/Llama-3.1-8B",
            128256,
            4096,
            14336,
            2,
            32,
            32,
            8,
            128,
        ),
        cfg(
            "meta-llama/Llama-3.1-70B",
            128256,
            8192,
            28672,
            2,
            80,
            64,
            8,
            128,
        ),
        cfg(
            "meta-llama/Llama-3.1-405B",
            128256,
            16384,
            53248,
            2,
            126,
            128,
            8,
            128,
        ),
        cfg(
            "meta-llama/Llama-3.2-1B",
            128256,
            2048,
            8192,
            2,
            16,
            32,
            8,
            64,
        ),
        cfg(
            "meta-llama/Llama-3.2-3B",
            128256,
            3072,
            8192,
            2,
            28,
            24,
            8,
            128,
        ),
        cfg(
            "meta-llama/Llama-2-7B",
            32000,
            4096,
            11008,
            2,
            32,
            32,
            32,
            128,
        ),
        cfg(
            "mistralai/Mistral-7B",
            32000,
            4096,
            14336,
            2,
            32,
            32,
            8,
            128,
        ),
        cfg("Qwen/Qwen2.5-7B", 152064, 3584, 18944, 2, 28, 28, 4, 128),
        cfg("Qwen/Qwen2.5-14B", 152064, 5120, 13824, 2, 48, 40, 8, 128),
        // 官方 config.json:hidden 5120、**40 个头**(head_dim 未写,5120 / 40 = 128)、8 个 KV 头、
        // 中间维 27648、64 层。曾经误写成 64 个头(参数量多算 2.01B、TTFT 偏高 2–27%),
        // 2026-12-08 与 GenZ 目录交叉验证时发现 —— GenZ parity 矩阵不含这个模型,没测出来。
        cfg("Qwen/Qwen2.5-32B", 152064, 5120, 27648, 2, 64, 40, 8, 128),
        // 混合注意力:64 层 = 48 × Gated DeltaNet + 16 × 带输出门的全注意力(每 4 层一个)。
        // 官方 config.json:hidden 5120、Df 17408、H 24 / Hkv 4 / Dq 256、V 248320、
        // full_attention_interval 4、attn_output_gate、linear 16 键头 × 128 / 48 值头 × 128、
        // conv_kernel 4、状态 fp32。文本模型 26.9 B 参数;视觉塔与 MTP 草稿头不计。
        ModelConfig {
            hybrid: Some(HybridAttn {
                full_attention_interval: 4,
                attn_output_gate: true,
                linear: LinearAttn {
                    key_heads: 16,
                    key_dim: 128,
                    value_heads: 48,
                    value_dim: 128,
                    conv_kernel: 4,
                    state_elem_bytes: 4,
                    gate_rank: 0,
                },
            }),
            ..cfg("Qwen/Qwen3.8-27B", 248_320, 5120, 17_408, 2, 64, 24, 4, 256)
        },
        // Qwen4-35B-A3B(model_type qwen4_moe):40 层 = 30 GDN + 10 稀疏注意力(每 4 层一个);
        // MoE 256 专家 top-8 + 1 共享(中间维 512);QSA 预算 2048 token、indexer 4 查询头 /
        // 1 键头 × 128、压缩比 4;门控残差 4 分支 × 秩 256;第 1 层 PLE(key 8192 / value 2048)。
        // 形状依据 safetensors:experts.gate_up_proj [256,1024,2048]、down_proj [256,2048,512]、
        // q_proj [8192,2048](带输出门)、index_qk_proj [640,2048]、hc mix [256,8192]。
        // 官方口径:35B 总 / 3B 激活,另加 20B n-gram 嵌入(主机内存)与 2B MTP(不计)。
        ModelConfig {
            hybrid: Some(HybridAttn {
                full_attention_interval: 4,
                attn_output_gate: true,
                linear: LinearAttn {
                    key_heads: 16,
                    key_dim: 128,
                    value_heads: 32,
                    value_dim: 128,
                    conv_kernel: 4,
                    state_elem_bytes: 4,
                    gate_rank: 0,
                },
            }),
            moe: Some(MoeConfig {
                experts: 256,
                top_k: 8,
                expert_dim: 512,
                shared_expert_dim: 512,
                shared_expert_gate: true,
                dense_layers: 0,
                expert_format: None,
            }),
            sparse_attn: Some(SparseAttn {
                budget_tokens: 2048,
                indexer: Some(Indexer {
                    heads: 4,
                    key_heads: 1,
                    dim: 128,
                    compress: 4,
                    share_every: 1,
                    skip_offset: 0,
                    kpool: false,
                    key_format: None,
                }),
                window: 0,
                csa2: None,
            }),
            residual: Some(GatedResidual {
                branches: 4,
                rank: 256,
            }),
            ple: Some(PleConfig {
                layer: 1,
                key_cols: 8192,
                value_cols: 2048,
            }),
            // 128 片 × 1,250,028 行 × 128 列
            host_weight_elems: 20_480_458_752,
            ..cfg("Qwen/Qwen4-35B-A3B", 248_320, 2048, 512, 2, 40, 16, 2, 256)
        },
        // GLM-5.3(model_type glm_moe_dsa):78 层全是 MLA + DSA;前 3 层稠密 FFN(12288),后 75 层 MoE
        // (256 专家 top-8 + 1 共享,中间维 2048);MLA:H 64、Q 秩 2048、KV 秩 512 + 64 RoPE、
        // nope 192 / v 256;DSA:预算 2048 token,indexer 32 头 × 128(不压缩),每 4 层选一次 top-k
        // (开头 3 层各选一次)→ 21 层自带 indexer,其余 57 层复用。
        // 形状依据 safetensors:q_a_proj [2048,6144]、q_b_proj [16384,2048]、
        // kv_a_proj_with_mqa [576,6144]、kv_b_proj [28672,512]、o_proj [6144,16384]、
        // indexer.wq_b [4096,2048] / wk [128,6144] / weights_proj [32,6144]、
        // mlp.gate [256,6144](没有 shared_expert_gate)。
        // 官方口径:744B 总 / 40B 激活;MTP 层(约 9.95B)不计。
        ModelConfig {
            mla: Some(MlaAttn {
                q_rank: 2048,
                kv_rank: 512,
                qk_nope_dim: 192,
                qk_rope_dim: 64,
                v_dim: 256,
                kv_up: true,
                out_rank: 0,
                out_groups: 0,
            }),
            moe: Some(MoeConfig {
                experts: 256,
                top_k: 8,
                expert_dim: 2048,
                shared_expert_dim: 2048,
                shared_expert_gate: false,
                dense_layers: 3,
                expert_format: None,
            }),
            sparse_attn: Some(SparseAttn {
                budget_tokens: 2048,
                indexer: Some(Indexer {
                    heads: 32,
                    key_heads: 1,
                    dim: 128,
                    compress: 1,
                    share_every: 4,
                    skip_offset: 3,
                    kpool: false,
                    key_format: None,
                }),
                window: 0,
                csa2: None,
            }),
            // 潜在向量全头共享,相当于单 KV 头;Dq 取 qk_head_dim = 192 + 64(只作展示)
            ..cfg("zai-org/GLM-5.3", 154_880, 6144, 12_288, 2, 78, 64, 1, 256)
        },
        // GLM-5.3-Flash(model_type glm5_next):45 层 = 34 KDA(Kimi Delta Attention)+ 11 MLA + DSA
        // (每 4 层一个:第 3、7、…、43 层,各自带 indexer);KDA:64 键头 × 128 / 64 值头 × 128、卷积核 4、
        // 门控低秩 128(f_a / g_a [128,4096]、f_b / g_b [8192,128])、状态 fp32;MLA:H 64、Q 秩 1536、
        // KV 秩 512、nope 256 / rope 0(NoPE,`mla_use_nope`)/ v 256;DSA:预算 2048 token,indexer 32 头 × 128,
        // 键池压缩 4(`index_kpool`,每个稀疏层都自带);前 3 层稠密 FFN(12288),后 42 层 MoE
        // (288 专家 top-8 + 1 共享,中间维 2048);mHC:4 条残差流,每块一个投影 hc_{attn,ffn}_fn [24,16384]。
        // 形状依据 safetensors:q/k/v_proj [8192,4096]、b_proj [64,4096]、o_proj [4096,8192];
        // q_a_proj [1536,4096]、q_b_proj [16384,1536]、kv_a_proj_with_mqa [512,4096]、kv_b_proj [32768,512]、
        // o_proj [4096,16384];indexer.wq_b [4096,1536] / wk [128,4096] / index_kpool_compress_gate [128,4096] /
        // weights_proj [32,4096];mlp.gate [288,4096](没有 shared_expert_gate)。
        // 官方口径:320B 总(含 MTP 草稿层约 7.43B)/ 18B 激活;视觉塔(约 0.56B)与 MTP 层不计。
        ModelConfig {
            hybrid: Some(HybridAttn {
                full_attention_interval: 4,
                attn_output_gate: false,
                linear: LinearAttn {
                    key_heads: 64,
                    key_dim: 128,
                    value_heads: 64,
                    value_dim: 128,
                    conv_kernel: 4,
                    state_elem_bytes: 4,
                    gate_rank: 128,
                },
            }),
            mla: Some(MlaAttn {
                q_rank: 1536,
                kv_rank: 512,
                qk_nope_dim: 256,
                qk_rope_dim: 0,
                v_dim: 256,
                kv_up: true,
                out_rank: 0,
                out_groups: 0,
            }),
            moe: Some(MoeConfig {
                experts: 288,
                top_k: 8,
                expert_dim: 2048,
                shared_expert_dim: 2048,
                shared_expert_gate: false,
                dense_layers: 3,
                expert_format: None,
            }),
            sparse_attn: Some(SparseAttn {
                budget_tokens: 2048,
                indexer: Some(Indexer {
                    heads: 32,
                    key_heads: 1,
                    dim: 128,
                    compress: 4,
                    share_every: 1,
                    skip_offset: 0,
                    kpool: true,
                    key_format: None,
                }),
                window: 0,
                csa2: None,
            }),
            mhc: Some(ManifoldHyperConnections { streams: 4 }),
            // 潜在向量全头共享,相当于单 KV 头;Dq 取 qk_head_dim = 256(只作展示)
            ..cfg(
                "zai-org/GLM-5.3-Flash",
                154_880,
                4096,
                12_288,
                2,
                45,
                64,
                64,
                256,
            )
        },
        // DeepSeek-V4.1-Flash(model_type deepseek_v41):40 层 = 20 编码器 + 20 解码器(CED),全部 MLA + CSA2 + MoE。
        // MLA:64 头 × 512(nope 448 + rope 64)、Q 秩 1280、KV 秩 512,没有 kv_b(键与值都是潜向量,RoPE 在末 64 维),
        // 输出投影分组低秩(8 组 × 1024:wo_a [8192, 4096] 块对角 + wo_b [5120, 8192]);
        // CSA2:压缩 KV 与 indexer 键只在第 2 / 8 / 14 / 20 层生成(编码器压缩比 2、解码器 1)、跨层共享,
        // indexer 32 头 × 128 在第 2 / 8 / 14 / 20 / 24 / 28 / 32 / 36 层(解码器的后四个只在 2048 块 × 8 的候选池里打分),
        // 每个查询看 512 个压缩条目 + 128 的滑动窗口;KV 钉在 FP4(+ 每 16 个元素一个缩放)→ 890 B/token;
        // MoE:384 专家 top-6 + 1 共享(中间维 2304),路由专家钉在 MXFP4;mHC 4 条残差流(hc_fn [24, 20480]);
        // Engram 第 1 / 14 层(表 196.6B 元素放主机内存,wkv [25600, 6144] 每卡复制)。
        // 形状依据 safetensors:wq_a [1280,5120]、wq_b [32768,1280]、wkv [512,5120]、wo_a [8192,4096]、wo_b [5120,8192];
        // compressor wkv / wgate [512,5120];indexer wk [128,512]、wq_b [4096,1280]、weights_proj [32,5120];
        // experts N.{w1,w3} I8 [2304,2560](FP4 打包)+ scale E8M0 [2304,160]、w2 I8 [5120,1152];ffn.gate [384,5120];
        // hc_{attn,ffn}_fn [24,20480](F32);engram.wkv [25600,6144]、embed.weight [384M,256](FP8)+ scale [rows, 8]。
        // 官方口径:552B backbone + 196B Engram,8B 激活(prefill)/ 16B 激活(decode);DSpark 草稿头(约 14B)与视觉塔不计。
        ModelConfig {
            mla: Some(MlaAttn {
                q_rank: 1280,
                kv_rank: 512,
                qk_nope_dim: 448,
                qk_rope_dim: 64,
                v_dim: 512,
                kv_up: false,
                out_rank: 1024,
                out_groups: 8,
            }),
            moe: Some(MoeConfig {
                experts: 384,
                top_k: 6,
                expert_dim: 2304,
                shared_expert_dim: 2304,
                shared_expert_gate: false,
                dense_layers: 0,
                expert_format: Some(Format::mx(Bits::Fp4)),
            }),
            sparse_attn: Some(SparseAttn {
                budget_tokens: 512,
                window: 128,
                indexer: Some(Indexer {
                    heads: 32,
                    key_heads: 1,
                    dim: 128,
                    compress: 1,
                    share_every: 1,
                    skip_offset: 0,
                    kpool: false,
                    key_format: Some(Format::mx(Bits::Fp4)),
                }),
                csa2: Some(Csa2 {
                    swa_only_layers: 2,
                    compress: 2,
                    decoder_compress: 1,
                    kv_layers: &[2, 8, 14, 20],
                    index_layers: &[2, 8, 14, 20, 24, 28, 32, 36],
                    candidates: 2048 * 8,
                    // 主 KV:E2M1 + 每 16 通道一个 E4M3 缩放(论文 §2.4.4,仿 NVFP4 但没有第二级缩放)
                    kv_format: Some(Format {
                        bits: Bits::Fp4,
                        scale_block: 16,
                    }),
                }),
            }),
            mhc: Some(ManifoldHyperConnections { streams: 4 }),
            ced: Some(CausalEncoderDecoder {
                decoder_layers: 20,
                replay_tokens: 128,
            }),
            engram: Some(EngramConfig {
                layers: &[1, 14],
                // 两张表 384,006,168 + 384,016,682 行 × 256 列
                table_elems: 196_613_849_600,
                table_format: Format::mx(Bits::Fp8),
                on_host: true,
                cols: 3 * 8 * 256,
                wkv_out: 5 * 5120,
            }),
            // 潜在向量全头共享,相当于单 KV 头;Dq 取 head_dim = 512(只作展示)
            ..cfg(
                "deepseek-ai/DeepSeek-V4.1-Flash",
                129_280,
                5120,
                2304,
                2,
                40,
                64,
                1,
                512,
            )
        },
    ];

    #[allow(clippy::too_many_arguments)]
    const fn cfg(
        name: &'static str,
        vocab_size: u64,
        hidden_size: u64,
        intermediate_size: u64,
        num_ffi: u64,
        num_decoder_layers: u64,
        num_attention_heads: u64,
        num_key_value_heads: u64,
        head_dim: u64,
    ) -> ModelConfig {
        ModelConfig {
            name,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_ffi,
            num_decoder_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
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
        }
    }

    pub fn get(name: &str) -> Option<&'static ModelConfig> {
        MODELS.iter().find(|m| m.name == name)
    }

    pub fn all() -> impl Iterator<Item = &'static ModelConfig> {
        MODELS.iter()
    }
}

impl ModelConfig {
    /// 加速器上的参数量(不含主机侧的 n-gram 表)
    /// = 词嵌入 × 2 + Σ_全注意力层(注意力投影 + 输出投影)+ Σ_自带 indexer 的层 indexer 投影
    /// + Σ_线性层(in_proj_qkv/z/a/b + out_proj;KDA 另加低秩门 f_a / g_a / f_b / g_b)
    /// + Σ_层 FFN(前 `dense_layers` 层稠密,其余 MoE)
    /// + Σ_层 门控残差混合器 × 2 + 模型级混合器 + Σ_层 mHC 块前投影 × 2 + PLE 投影。
    pub fn total_params(&self) -> u64 {
        // 全部 saturating:裸乘在 release 下会静默回绕,产出「看似合理」的错误参数量。
        let d = self.hidden_size;
        let embed = self.vocab_size.saturating_mul(d);
        // 全注意力层的注意力权重(不含 FFN;MLA 的 indexer 投影只有自带 indexer 的层有,另计):
        // GQA = Q 投影(带输出门时翻倍)+ K/V 投影 + indexer 投影 + 输出投影;MLA = 降维 / 升维投影 + 输出投影
        let attn_layer = match &self.mla {
            Some(m) => m.layer_elems(self.num_attention_heads, d),
            None => self.qkv_cols().saturating_mul(d).saturating_add(
                d.saturating_mul(self.num_attention_heads)
                    .saturating_mul(self.head_dim),
            ),
        };
        let mut total = embed
            .saturating_add(self.full_attention_layers().saturating_mul(attn_layer))
            .saturating_add(self.indexer_elems_total());
        if let Some(l) = self.hybrid.as_ref().map(|h| &h.linear) {
            // 线性层:GDN in(q、k、v、输出门 z、每头标量 a 与 b;KDA 另加低秩降维 f_a / g_a)
            // + KDA 的低秩升维 f_b / g_b + out_proj
            let gdn_layer = l
                .in_cols(l.key_heads, l.value_heads)
                .saturating_mul(d)
                .saturating_add(l.gate_up_cols(l.value_heads).saturating_mul(l.gate_rank))
                .saturating_add(d.saturating_mul(l.value_heads).saturating_mul(l.value_dim));
            total = total.saturating_add(self.linear_attention_layers().saturating_mul(gdn_layer));
        }
        // 每层恰有一个 FFN:前 dense_layers 层稠密,其余 MoE
        total = total.saturating_add(self.ffn_elems_total());
        if let Some(r) = &self.residual {
            // 每层注意力块 + MLP 块各一个混合器,模型级再一个
            let per_layer = r.mixer_elems(d).saturating_mul(2);
            total = total
                .saturating_add(self.num_decoder_layers.saturating_mul(per_layer))
                .saturating_add(r.mixer_elems(d));
        }
        if let Some(h) = &self.mhc {
            // 每层注意力块与 MLP 块各一个块前投影;模型级没有可学习的汇合头(参考实现取平均)
            total = total.saturating_add(
                self.num_decoder_layers
                    .saturating_mul(h.block_elems(d))
                    .saturating_mul(2),
            );
        }
        if let Some(p) = &self.ple {
            total = total.saturating_add(p.key_cols.saturating_add(p.value_cols).saturating_mul(d));
        }
        if let Some(e) = &self.engram {
            // 每个带 Engram 的层一个 wkv 投影;哈希表常驻加速器时也算参数(在主机时不算,同 Qwen4 的 n-gram 表)
            total = total.saturating_add(
                (e.layers.len() as u64)
                    .saturating_mul(e.wkv_out)
                    .saturating_mul(e.cols),
            );
            if !e.on_host {
                total = total.saturating_add(e.table_elems);
            }
        }
        total.saturating_add(embed)
    }

    /// 全部自带 indexer 的层多出的投影权重(CSA2:压缩器 + 键投影 + 查询投影 + 头权重,按层表逐层累加;
    /// 其余 MLA 模型:`indexer_layers × mla_indexer_elems`)。
    fn indexer_elems_total(&self) -> u64 {
        if let Some(c) = self.csa2() {
            let d = self.hidden_size;
            let Some(ix) = self.sparse_attn.as_ref().and_then(|s| s.indexer.as_ref()) else {
                return 0;
            };
            let kv_rank = self.mla.as_ref().map_or(0, |m| m.kv_rank);
            let compressors = c
                .kv_layers
                .iter()
                .map(|&l| {
                    self.compress_cols(l)
                        .saturating_mul(d)
                        .saturating_add(ix.dim.saturating_mul(kv_rank))
                })
                .fold(0u64, u64::saturating_add);
            let queries = (c.index_layers.len() as u64).saturating_mul(
                ix.q_side_cols()
                    .saturating_mul(self.mla.as_ref().map_or(0, |m| m.q_rank))
                    .saturating_add(ix.heads.saturating_mul(d)),
            );
            return compressors.saturating_add(queries);
        }
        self.indexer_layers()
            .saturating_mul(self.mla_indexer_elems())
    }

    /// CSA2 层 `layer` 的压缩器输出列数 = KV 秩 ×(1 + 压缩比 > 1 时的池化门 `wgate`);不是 KV 源层时为 0。
    pub fn compress_cols(&self, layer: u64) -> u64 {
        if !self.is_kv_source(layer) {
            return 0;
        }
        let kv_rank = self.mla.as_ref().map_or(0, |m| m.kv_rank);
        if self.compress_ratio(layer) > 1 {
            kv_rank.saturating_mul(2)
        } else {
            kv_rank
        }
    }

    /// GQA 全注意力层的 QKV 投影列数(整机):Q(带输出门时翻倍)+ K/V + indexer 投影(吃隐状态的模型)。
    fn qkv_cols(&self) -> u64 {
        self.num_attention_heads
            .saturating_mul(self.head_dim)
            // 带输出门时 Q 投影输出两份(查询 + 门)
            .saturating_mul(1 + u64::from(self.attn_output_gate()))
            .saturating_add(
                self.num_key_value_heads
                    .saturating_mul(2)
                    .saturating_mul(self.head_dim),
            )
            .saturating_add(self.indexer_cols())
    }

    /// 全部层的 FFN 权重元素数:前 `dense_layers` 层稠密,其余层 MoE(没有 MoE 时全部稠密)。
    fn ffn_elems_total(&self) -> u64 {
        self.dense_ffn_layers()
            .saturating_mul(self.dense_ffn_elems())
            .saturating_add(self.moe_ffn_layers().saturating_mul(self.moe_ffn_elems()))
    }

    /// 一个稠密 FFN 块的权重元素数 = fi·Df·D + D·Df。
    fn dense_ffn_elems(&self) -> u64 {
        let d = self.hidden_size;
        self.num_ffi
            .saturating_mul(self.intermediate_size)
            .saturating_mul(d)
            .saturating_add(d.saturating_mul(self.intermediate_size))
    }

    /// 一个 MoE 块的权重元素数 = E·3·Dm·D(全部专家常驻)+(E + 共享专家门)·D(路由)+ 3·Dms·D(共享专家);
    /// 没有 MoE 时为 0。
    fn moe_ffn_elems(&self) -> u64 {
        let Some(m) = &self.moe else {
            return 0;
        };
        let d = self.hidden_size;
        let router_cols = m.experts.saturating_add(u64::from(m.shared_expert_gate));
        m.experts
            .saturating_mul(3)
            .saturating_mul(m.expert_dim)
            .saturating_mul(d)
            .saturating_add(router_cols.saturating_mul(d))
            .saturating_add(m.shared_expert_dim.saturating_mul(3).saturating_mul(d))
    }

    /// 稠密 FFN 的层数:MoE 模型为前 `dense_layers` 层,其余模型为全部层。
    pub fn dense_ffn_layers(&self) -> u64 {
        match &self.moe {
            Some(m) => m.dense_layers.min(self.num_decoder_layers),
            None => self.num_decoder_layers,
        }
    }

    /// MoE FFN 的层数(没有 MoE 时为 0)。
    pub fn moe_ffn_layers(&self) -> u64 {
        self.num_decoder_layers
            .saturating_sub(self.dense_ffn_layers())
    }

    /// 层 `layer`(从 0 起)的 FFN 是否为稠密(走 `intermediate_size`)。
    pub fn is_dense_ffn_layer(&self, layer: u64) -> bool {
        layer < self.dense_ffn_layers()
    }

    /// 自带 indexer 的层每层多出的投影权重:MLA 的 indexer 查询投影吃 Q 的低秩 latent(k = Q 秩),
    /// 键投影与头权重吃隐状态(k = D)—— 算子上分属 `Indexer q` 与 `QKV down`。
    /// 非 MLA 模型的 indexer 投影已并入 QKV 列数,这里为 0。
    fn mla_indexer_elems(&self) -> u64 {
        match (
            &self.mla,
            self.sparse_attn.as_ref().and_then(|s| s.indexer.as_ref()),
        ) {
            (Some(m), Some(ix)) => ix
                .q_side_cols()
                .saturating_mul(m.q_rank)
                .saturating_add(ix.kv_side_cols().saturating_mul(self.hidden_size)),
            _ => 0,
        }
    }

    /// 层 `layer`(从 0 起)是否自带 indexer(自己选 top-k);其余全注意力层复用最近一次的选择。
    /// CSA2 看 `index_layers` 层表(DeepSeek-V4.1-Flash:第 2 / 8 / 14 / 20 / 24 / 28 / 32 / 36 层)。
    pub fn has_indexer(&self, layer: u64) -> bool {
        if let Some(c) = self.csa2() {
            return self.is_full_attention_layer(layer) && c.index_layers.contains(&layer);
        }
        self.is_full_attention_layer(layer)
            && self
                .sparse_attn
                .as_ref()
                .and_then(|s| s.indexer.as_ref())
                .is_some_and(|i| i.selects_topk(layer))
    }

    /// 自带 indexer 的层数(= 打分的层;CSA2 下键缓存只在其中的 KV 源层)。
    ///
    /// 混合模型不做跨层共享(`share_every = 1`、`skip_offset = 0`,`validate` 把关):每个全注意力层一个。
    /// 其余模型是闭式:开头 `skip_offset` 层各一个,第 `skip_offset` 层起每 `share_every` 层一个
    /// (与逐层 [`Self::has_indexer`] 的计数一致,单测交叉验证)。CSA2 是 `index_layers` 的长度。
    pub fn indexer_layers(&self) -> u64 {
        let Some(ix) = self.sparse_attn.as_ref().and_then(|s| s.indexer.as_ref()) else {
            return 0;
        };
        if let Some(c) = self.csa2() {
            return c.index_layers.len() as u64;
        }
        if self.hybrid.is_some() {
            return self.full_attention_layers();
        }
        let layers = self.num_decoder_layers;
        let lead = layers.min(ix.skip_offset);
        let rest = if layers > ix.skip_offset {
            (layers - ix.skip_offset) / ix.share_every.max(1)
        } else {
            0
        };
        lead.saturating_add(rest)
    }

    /// CSA2(压缩 KV 与 indexer 键跨层共享)配置。
    pub fn csa2(&self) -> Option<&Csa2> {
        self.sparse_attn.as_ref().and_then(|s| s.csa2.as_ref())
    }

    /// 层 `layer` 是否解码器层(CED):`layer ≥ 层数 − decoder_layers`。
    pub fn is_decoder_layer(&self, layer: u64) -> bool {
        self.ced
            .is_some_and(|c| layer >= self.num_decoder_layers.saturating_sub(c.decoder_layers))
    }

    /// prefill 时层 `layer` 处理的 token 数:CED 的解码器层只重放最后 `replay_tokens` 个 token。
    pub fn prefill_layer_tokens(&self, layer: u64, seq_len: u64) -> u64 {
        if let Some(c) = self.ced.filter(|_| self.is_decoder_layer(layer)) {
            seq_len.min(c.replay_tokens.max(1))
        } else {
            seq_len
        }
    }

    /// 层 `layer` 的压缩比(每个压缩条目代表的 token 数):CSA2 按纯滑动窗口层 / 编码器 / 解码器取
    /// (0 = 只有滑动窗口);没有 CSA2 时为 indexer 的键压缩比(Qwen4 是 4,其余为 1)。
    pub fn compress_ratio(&self, layer: u64) -> u64 {
        match self.csa2() {
            Some(c) => {
                if layer < c.swa_only_layers {
                    0
                } else if self.is_decoder_layer(layer) {
                    c.decoder_compress
                } else {
                    c.compress
                }
            }
            None => self
                .sparse_attn
                .as_ref()
                .and_then(|s| s.indexer.as_ref())
                .map_or(1, |i| i.compress),
        }
    }

    /// 层 `layer` 是否生成压缩 KV 与 indexer 键(CSA2 的 Full 模式)。
    pub fn is_kv_source(&self, layer: u64) -> bool {
        self.csa2().is_some_and(|c| c.kv_layers.contains(&layer))
    }

    /// 层 `layer` 的 indexer 是否只在候选池里打分(Reindex 模式且配置了候选池)。
    pub fn indexer_uses_candidates(&self, layer: u64) -> bool {
        self.has_indexer(layer)
            && !self.is_kv_source(layer)
            && self.csa2().is_some_and(|c| c.candidates > 0)
    }

    /// indexer 顶层投影的列数(没有 indexer 时为 0)。
    fn indexer_cols(&self) -> u64 {
        self.sparse_attn
            .as_ref()
            .and_then(|s| s.indexer.as_ref())
            .map(|i| i.proj_cols())
            .unwrap_or(0)
    }

    /// 全注意力层的 Q 投影是否带输出门(只有混合模型可能为 true)。
    pub fn attn_output_gate(&self) -> bool {
        self.hybrid.is_some_and(|h| h.attn_output_gate)
    }

    /// 层 `layer`(从 0 起)是否为全注意力层。纯 GQA 模型恒为 true。
    pub fn is_full_attention_layer(&self, layer: u64) -> bool {
        match &self.hybrid {
            None => true,
            Some(h) => layer
                .saturating_add(1)
                .is_multiple_of(h.full_attention_interval.max(1)),
        }
    }

    /// 全注意力层数(持有 KV cache 的层)。纯 GQA 模型 = 全部层。
    pub fn full_attention_layers(&self) -> u64 {
        match &self.hybrid {
            None => self.num_decoder_layers,
            Some(h) => self.num_decoder_layers / h.full_attention_interval.max(1),
        }
    }

    /// 线性注意力层数(持有固定大小状态的层)。纯 GQA 模型为 0。
    pub fn linear_attention_layers(&self) -> u64 {
        self.num_decoder_layers
            .saturating_sub(self.full_attention_layers())
    }

    /// 单序列、单 token 的 KV cache 元素数(**只有全注意力层**,未按 TP 分片):
    /// 每层 K + V(GQA)或潜在向量 + RoPE 键(MLA),加上 indexer 的键缓存
    /// (键池:键 + 池化门;否则 dim ÷ compress 按 token 摊;只算自带 indexer 的层)。
    /// CSA2:压缩 KV 与 indexer 键只在 KV 源层、按压缩比摊到每个 token
    /// (DeepSeek-V4.1-Flash:3 × (512 + 128) ÷ 2 + 1 × (512 + 128) ÷ 1 = 1,600)。
    /// UI 的「每序列 KV」与增长曲线用它;显存本身按 [`Self::kv_elems_per_seq`] 的窗口求和。
    pub fn kv_elems_per_token(&self) -> u64 {
        self.kv_main_elems_per_token()
            .saturating_add(self.indexer_cache_elems_per_token())
    }

    /// 主 KV(不含 indexer 键)每 token 的元素数。
    fn kv_main_elems_per_token(&self) -> u64 {
        if self.csa2().is_some() {
            return self.kv_layers_sum(|this, ratio| this.kv_elems_per_layer() / ratio.max(1));
        }
        self.kv_elems_per_layer()
            .saturating_mul(self.full_attention_layers())
    }

    /// indexer 键缓存每 token 的元素数(只算自带 indexer 的层;CSA2 只算其中的 KV 源层,按各自的压缩比摊)。
    fn indexer_cache_elems_per_token(&self) -> u64 {
        let Some(ix) = self.sparse_attn.as_ref().and_then(|s| s.indexer.as_ref()) else {
            return 0;
        };
        if self.csa2().is_some() {
            return self.kv_layers_sum(|_, ratio| ix.dim / ratio.max(1));
        }
        self.indexer_layers()
            .saturating_mul(ix.cache_elems_per_token())
    }

    /// CSA2:对每个 KV 源层按其压缩比求 `f(ratio)` 之和。
    fn kv_layers_sum(&self, f: impl Fn(&Self, u64) -> u64) -> u64 {
        let Some(c) = self.csa2() else {
            return 0;
        };
        c.kv_layers
            .iter()
            .map(|&l| f(self, self.compress_ratio(l)))
            .fold(0u64, u64::saturating_add)
    }

    /// 三个张量角色实际使用的格式:dense = 所选精度;路由专家与 KV 取模型钉死的 checkpoint 格式(没有则也是所选精度)。
    pub fn formats(&self, bits: Bits) -> Formats {
        Formats {
            dense: Format::plain(bits),
            experts: self
                .moe
                .as_ref()
                .and_then(|m| m.expert_format)
                .unwrap_or(Format::plain(bits)),
            kv: self
                .csa2()
                .and_then(|c| c.kv_format)
                .unwrap_or(Format::plain(bits)),
        }
    }

    /// indexer 键缓存的格式(钉死的 checkpoint 格式,否则所选精度)。
    fn key_format(&self, bits: Bits) -> Format {
        self.sparse_attn
            .as_ref()
            .and_then(|s| s.indexer.as_ref())
            .and_then(|i| i.key_format)
            .unwrap_or(Format::plain(bits))
    }

    /// 全注意力层每层每 token 的 KV 元素数(整机):GQA = 2·Hkv·Dq;MLA = 潜在向量 + RoPE 键。
    fn kv_elems_per_layer(&self) -> u64 {
        match &self.mla {
            Some(m) => m.cache_elems_per_token(),
            None => 2u64
                .saturating_mul(self.num_key_value_heads)
                .saturating_mul(self.head_dim),
        }
    }

    /// 单序列 KV cache 元素数(**整机口径**),按 decode 的两个窗口(input / output)求和:
    /// Σ_全注意力层 每层 KV × (input + output) + Σ_自带 indexer 的层 indexer 键 × (⌈input/c⌉ + ⌈output/c⌉);
    /// CSA2:Σ_KV 源层 (⌈input/r⌉ + ⌈output/r⌉) × (每层 KV + indexer 键)(r 是该层的压缩比,尾组按整组计)。
    ///
    /// 这是 KV 口径的唯一真源:稀疏注意力下算子只读预算内的 token,但缓存仍存整个上下文,
    /// 所以缓存大小不能从算子的读流量推 —— 窗口在预算内时它与逐算子求和逐位相等
    /// (MLA 的 Attend 复用 Logit 读入的潜在向量、不重复计,所以 MLA 在任意 tp 下都相等;单测交叉验证)。
    /// CSA2 的缓存跨层共享、算子按层读,两者没有相等关系(单测只交叉验证状态与权重)。
    pub fn kv_elems_per_seq(&self, input: u64, output: u64) -> u64 {
        self.kv_elems_per_card(input, output, 1)
    }

    /// 每卡 KV cache 元素数:GQA 的 KV 头按 ⌈Hkv/tp⌉ 分片;MLA 的潜在向量全头共享,
    /// TP 下每卡**整份复制**(各卡只持有自己那部分头,但每个头都要读整份潜在向量)—— 不随 tp 缩小。
    /// indexer 键(单头)复制不分片,只算自带 indexer 的层(CSA2:只算 KV 源层)。
    pub fn kv_elems_per_card(&self, input: u64, output: u64, tp: u32) -> u64 {
        if self.csa2().is_some() {
            let ix_dim = self
                .sparse_attn
                .as_ref()
                .and_then(|s| s.indexer.as_ref())
                .map_or(0, |i| i.dim);
            let entries = self
                .csa2_entries(input)
                .saturating_add(self.csa2_entries(output));
            return entries.saturating_mul(self.kv_elems_per_layer().saturating_add(ix_dim));
        }
        let per_layer = match &self.mla {
            Some(m) => m.cache_elems_per_token(),
            None => self
                .num_key_value_heads
                .div_ceil(tp.max(1) as u64)
                .max(1)
                .saturating_mul(2)
                .saturating_mul(self.head_dim),
        };
        let mut total = self
            .full_attention_layers()
            .saturating_mul(per_layer.saturating_mul(input.saturating_add(output)));
        if let Some(i) = self.sparse_attn.as_ref().and_then(|s| s.indexer.as_ref()) {
            total = total.saturating_add(
                self.indexer_layers().saturating_mul(
                    i.cache_elems_in(input)
                        .saturating_add(i.cache_elems_in(output)),
                ),
            );
        }
        total
    }

    /// CSA2:窗口 `tokens` 内的压缩条目数(每个 KV 源层各一份)= Σ_KV 源层 ⌈tokens ÷ 压缩比⌉。
    fn csa2_entries(&self, tokens: u64) -> u64 {
        self.kv_layers_sum(|_, ratio| tokens.div_ceil(ratio.max(1)))
    }

    /// 每 token 的 KV cache 字节数(未按 TP 分片;主 KV 与 indexer 键各按自己的格式)。
    ///
    /// sub-byte 精度下每元素字节数小于 1,用有理数换算而非浮点截断。
    pub fn kv_bytes_per_token(&self, bits: Bits) -> f64 {
        let f = self.formats(bits);
        if f.is_uniform() {
            let (num, den) = f.kv.bytes_ratio();
            return self.kv_elems_per_token() as f64 * num as f64 / den as f64;
        }
        self.kv_main_elems_per_token() as f64 * f.kv.bytes_per_elem()
            + self.indexer_cache_elems_per_token() as f64 * self.key_format(bits).bytes_per_elem()
    }

    /// 每卡 KV cache 字节数(batch 1;[`Self::kv_elems_per_card`] 的字节版,主 KV 与 indexer 键各按自己的格式)。
    pub fn kv_bytes_per_card(&self, input: u64, output: u64, tp: u32, bits: Bits) -> u64 {
        let f = self.formats(bits);
        if f.is_uniform() {
            return mem_bytes(self.kv_elems_per_card(input, output, tp), bits);
        }
        if self.csa2().is_some() {
            let ix_dim = self
                .sparse_attn
                .as_ref()
                .and_then(|s| s.indexer.as_ref())
                .map_or(0, |i| i.dim);
            let entries = self
                .csa2_entries(input)
                .saturating_add(self.csa2_entries(output));
            return f
                .kv
                .mem_bytes(entries.saturating_mul(self.kv_elems_per_layer()))
                .saturating_add(
                    self.key_format(bits)
                        .mem_bytes(entries.saturating_mul(ix_dim)),
                );
        }
        // 钉死了 KV 格式但不是 CSA2:主 KV 按 kv 格式、indexer 键按键格式
        let ix_elems = self
            .sparse_attn
            .as_ref()
            .and_then(|s| s.indexer.as_ref())
            .map_or(0, |i| {
                self.indexer_layers().saturating_mul(
                    i.cache_elems_in(input)
                        .saturating_add(i.cache_elems_in(output)),
                )
            });
        let per_layer = match &self.mla {
            Some(m) => m.cache_elems_per_token(),
            None => self
                .num_key_value_heads
                .div_ceil(tp.max(1) as u64)
                .max(1)
                .saturating_mul(2)
                .saturating_mul(self.head_dim),
        };
        f.kv.mem_bytes(
            self.full_attention_layers()
                .saturating_mul(per_layer)
                .saturating_mul(input.saturating_add(output)),
        )
        .saturating_add(self.key_format(bits).mem_bytes(ix_elems))
    }

    /// 滑动窗口环形缓存的元素数 / 序列:每个全注意力层 `window` 个 token 的本层 KV(MLA 潜在向量 / GQA K + V)。
    /// 与上下文长度无关,按状态计;没有滑动窗口时为 0。
    pub fn window_state_elems(&self) -> u64 {
        let window = self.sparse_attn.as_ref().map_or(0, |s| s.window);
        window
            .saturating_mul(self.full_attention_layers())
            .saturating_mul(self.kv_elems_per_layer())
    }

    /// 单序列的常驻状态字节(**整机口径,未按 TP 分片**,与上下文长度无关):
    /// Σ_线性层 [状态矩阵(fp32)+ 卷积窗口(前 kernel − 1 个 token,按模型精度)],
    /// 再加全部全注意力层的滑动窗口环形缓存(按 KV 格式;MLA 的潜向量每卡整份复制)。
    /// 纯 GQA 模型(没有线性层也没有滑动窗口)为 0。
    pub fn state_bytes_per_seq(&self, bits: Bits) -> u64 {
        let linear = self.hybrid.as_ref().map_or(0, |h| {
            let l = &h.linear;
            let conv = mem_bytes(
                l.conv_kernel
                    .saturating_sub(1)
                    .saturating_mul(l.conv_channels()),
                bits,
            );
            self.linear_attention_layers()
                .saturating_mul(l.state_matrix_bytes().saturating_add(conv))
        });
        linear.saturating_add(self.formats(bits).kv.mem_bytes(self.window_state_elems()))
    }

    /// 主机侧常驻权重字节(n-gram 表按模型精度;Engram 哈希表按它钉死的 FP8 + 缩放格式)。
    pub fn host_weight_bytes(&self, bits: Bits) -> u64 {
        let engram = self.engram.as_ref().map_or(0, |e| {
            u64::from(e.on_host).saturating_mul(e.table_format.mem_bytes(e.table_elems))
        });
        mem_bytes(self.host_weight_elems, bits).saturating_add(engram)
    }

    /// 常驻加速器的 Engram 哈希表字节(**每卡**,TP 按行分片);表在主机时为 0。
    pub fn engram_table_bytes_per_card(&self, tp: u32) -> u64 {
        self.engram.as_ref().map_or(0, |e| {
            u64::from(!e.on_host).saturating_mul(
                e.table_format
                    .mem_bytes(e.table_elems.div_ceil(tp.max(1) as u64)),
            )
        })
    }
}

/// prefill 算子序列(GenZ attention/ffn/embedding.py,TP=tp、sp=1)。
/// 顺序:emb GEMM, [emb AR], ×L{[HC attn mix | HC attn], 注意力部分, [AR], [HC mlp mix | HC ffn], FFN, [AR]},
/// [HC top mix], head GEMM, [head AG]
///
/// 注意力部分按层型:GQA 全注意力层是 QKV(+ 门), [Indexer], Logit, Attend, OutProj;
/// MLA 层是 QKV down, Q up, KV up, [Indexer q, Indexer], Logit, Attend(复用潜在向量), OutProj;
/// 混合模型的线性注意力层是 GDN in, [GDN gate](KDA 的低秩门升维), GDN core, GDN out
/// (GDN 没有 GenZ parity,公式见 README)。
/// FFN 按层:稠密层(MoE 模型的前 `dense_layers` 层)是 up+gate / down;
/// MoE 层是 router / experts / 共享专家的 up+gate / down。
///
/// # Panics
///
/// `tp` 为 0 时 panic(分片要按 tp 取整除)。[`analyze`](crate::analyze) 会先校验 tp,
/// 直接调用本函数的库使用者需自行保证 `tp >= 1`。
/// debug 下的维度守卫:八个字段与 MLA / 混合注意力 / MoE / 稀疏注意力 / 残差 / PLE 的各字段必须都 ≥ 1。
///
/// `h` / `v` 的分片没有 `.max(1)` 兜底 —— H=0 或 V=0 会静默产出退化算子图
/// (注意力被整体抹掉),既不 panic 也不报错。[`analyze`](crate::analyze) 会先校验,
/// 直接调用 [`prefill_ops`] / [`decode_ops`] 的库使用者靠这个断言发现问题。
/// (早先的断言只查 hkv / df,而那两个字段本就带 `.max(1)`。)
fn debug_assert_dims(m: &ModelConfig) {
    debug_assert!(
        m.vocab_size >= 1
            && m.hidden_size >= 1
            && m.intermediate_size >= 1
            && m.num_ffi >= 1
            && m.num_decoder_layers >= 1
            && m.num_attention_heads >= 1
            && m.num_key_value_heads >= 1
            && m.head_dim >= 1,
        "all model dimensions must be >= 1: {:?}",
        m
    );
    if let Some(h) = &m.hybrid {
        let l = &h.linear;
        debug_assert!(
            h.full_attention_interval >= 1
                && l.key_heads >= 1
                && l.key_dim >= 1
                && l.value_heads >= 1
                && l.value_dim >= 1
                && l.conv_kernel >= 1
                && l.state_elem_bytes >= 1,
            "all hybrid-attention dimensions must be >= 1: {:?}",
            h
        );
    }
    if let Some(moe) = &m.moe {
        debug_assert!(
            moe.experts >= 1 && moe.top_k >= 1 && moe.expert_dim >= 1,
            "MoE dimensions must be >= 1: {:?}",
            moe
        );
    }
    if let Some(sp) = &m.sparse_attn {
        debug_assert!(sp.budget_tokens >= 1, "sparse-attn budget must be >= 1");
        if let Some(i) = &sp.indexer {
            debug_assert!(
                i.heads >= 1
                    && i.key_heads >= 1
                    && i.dim >= 1
                    && i.compress >= 1
                    && i.share_every >= 1,
                "indexer dimensions must be >= 1: {:?}",
                i
            );
        }
    }
    if let Some(ml) = &m.mla {
        // RoPE 维可以是 0(NoPE),由 validate 放行;其余各维为 0 会让降维 / 升维投影消失
        debug_assert!(
            ml.q_rank >= 1 && ml.kv_rank >= 1 && ml.qk_nope_dim >= 1 && ml.v_dim >= 1,
            "MLA dimensions must be >= 1: {:?}",
            ml
        );
    }
    if let Some(r) = &m.residual {
        debug_assert!(
            r.branches >= 1 && r.rank >= 1,
            "gated-residual dimensions must be >= 1: {:?}",
            r
        );
    }
    if let Some(h) = &m.mhc {
        debug_assert!(h.streams >= 1, "mHC streams must be >= 1: {:?}", h);
    }
    if let Some(c) = m.csa2() {
        debug_assert!(
            c.compress >= 1 && c.decoder_compress >= 1,
            "CSA2 compress ratios must be >= 1: {:?}",
            c
        );
    }
    if let Some(c) = &m.ced {
        debug_assert!(
            c.decoder_layers >= 1 && c.replay_tokens >= 1,
            "CED dimensions must be >= 1: {:?}",
            c
        );
    }
    if let Some(e) = &m.engram {
        debug_assert!(
            !e.layers.is_empty() && e.table_elems >= 1 && e.cols >= 1 && e.wkv_out >= 1,
            "engram dimensions must be >= 1: {:?}",
            e
        );
    }
}

/// 每卡分片后的层内形状(TP 头数按 ⌈/tp⌉ 分片,GQA 的 Hkv 与线性层的 Hk/Hv 至少留 1 个头)。
enum LayerShape {
    /// GQA 全注意力层:H'、Hkv'、Dq 与 QKV 投影(名称与列数;带输出门时 Q 列翻倍,含 indexer 投影)
    Attn {
        h: u64,
        hkv: u64,
        dq: u64,
        qkv_name: &'static str,
        qkv_cols: u64,
    },
    /// MLA 潜在注意力层(TP 分片后):按头分片的是 `Q up` / `KV up` / `OutProj`,
    /// 降维投影与 KV cache(潜在向量)每卡复制
    Mla(MlaShape),
    /// 线性注意力层(TP 分片后)
    Gdn(GdnShape),
}

#[derive(Clone, Copy)]
struct MlaShape {
    /// 每卡头数 H′
    h: u64,
    q_rank: u64,
    kv_rank: u64,
    /// `Logit` 的内积维(有 KV 升维 = KV 秩 + RoPE;没有 = KV 秩)
    logit_dim: u64,
    /// 稠密输出投影的输入维 = H′·v(分组低秩时不用)
    v_dim: u64,
    /// `Q up` 的列数 = H′·(nope + rope)
    q_up_cols: u64,
    /// `KV up` 的列数 = H′·(nope + v);没有 KV 升维时为 0(不生成算子)
    kv_up_cols: u64,
    /// `QKV down` 的列数 = Q 秩 + KV 秩 + RoPE 维(+ 自带 indexer 时:头权重 `weights_proj`),k = D,每卡复制
    down_cols: u64,
    /// 本层是否自带 indexer(其余层复用最近一次的 top-k,没有 indexer 算子)
    indexer: bool,
    /// 分组低秩输出:`OutProj a` 每卡 G′ 个(各 m = 低秩维 r、k = 每组输入),`OutProj b`(m = D、k = G′·r);0 = 稠密 `OutProj`
    out_rank: u64,
    out_groups_local: u64,
    out_in: u64,
    /// CSA2:本层压缩器的输出列数(0 = 不是 KV 源层,没有 `Compress` / `Indexer k`)
    compress_cols: u64,
    /// CSA2:本层压缩比(0 = 只有滑动窗口)
    ratio: u64,
    /// CSA2:本层 indexer 只在候选池里打分(Reindex)
    candidates: bool,
}

#[derive(Clone, Copy)]
struct GdnShape {
    hv: u64,
    dk: u64,
    dv: u64,
    /// `GDN in` 的列数:q、k、v + 输出门 / β(Qwen 式 GDN:2·Hk·Dk + 2·Hv·Dv + 2·Hv;
    /// KDA:2·Hk·Dk + Hv·Dv + Hv + 2·门控秩)
    in_cols: u64,
    conv_channels: u64,
    conv_kernel: u64,
    state_elem_bytes: u64,
    /// KDA 低秩门的升维投影 `GDN gate`(Gemm m = 2·Hv·Dv,k = 门控秩);GDN 为 0,不生成算子
    gate_rank: u64,
    gate_up_cols: u64,
}

/// MoE 块(TP 分片后):专家中间维与共享专家中间维按 ⌈/tp⌉ 分片,专家数不分片。
struct FfnShape {
    experts: u64,
    top_k: u64,
    expert_dim: u64,
    shared_dim: u64,
    /// 路由 Gemm 是否多一列(共享专家门)
    shared_gate: bool,
}

/// 两个相位共用的分片前导:校验 tp、维度守卫、逐层形状与 FFN / 词表 / 残差的分片。
struct Shards {
    tp: u64,
    d: u64,
    df: u64,
    v: u64,
    layers: Vec<LayerShape>,
    /// `Some` = MoE 块;`None` = 稠密 FFN(用 df)
    ffn: Option<FfnShape>,
    /// MoE 模型里走稠密 FFN 的前几层(`first_k_dense_replace`);没有 MoE 时为 0
    dense_layers: u64,
    /// 稀疏注意力:预算与 indexer(不分片)
    sparse: Option<SparseAttn>,
    /// 门控残差:(秩,分片后的宽度 = 分支数 × D′);宽度按 D 分片,秩复制
    residual: Option<(u64, u64)>,
    /// mHC:(块前投影的输出列数,输入宽度 = 流数 × D);残差流不分片,每卡复制
    mhc: Option<(u64, u64)>,
    /// PLE:(层号,投影列数)
    ple: Option<(u64, u64)>,
    /// 滑动窗口 token 数(0 = 没有):每个查询总看最近这么多个 token 的本层 KV
    window: u64,
    /// CSA2(压缩 KV 跨层共享):indexer 的打分位置按本层压缩比折算
    csa2: bool,
    /// CSA2:Reindex 层 indexer 的候选池(0 = 全量打分)
    candidates: u64,
    /// Engram:(带 Engram 的层表,每 token 查到的元素数,`wkv` 输出列数),每卡复制
    engram: Option<(&'static [u64], u64, u64)>,
}

/// 缺少逐位置分数时，按两段候选数分摊预算。前缀份额四舍五入，后缀取剩余名额。
fn split_budget(prefix: u64, suffix: u64, budget: u64) -> (u64, u64) {
    let total = u128::from(prefix) + u128::from(suffix);
    if total <= u128::from(budget) {
        return (prefix, suffix);
    }
    let selected_prefix = ((u128::from(budget) * u128::from(prefix) + total / 2) / total) as u64;
    (selected_prefix, budget - selected_prefix)
}

impl Shards {
    fn new(m: &ModelConfig, tp: u32) -> Self {
        assert!(tp >= 1, "tp must be >= 1, got {tp}");
        debug_assert_dims(m);
        let tp = tp as u64;
        let (h, hkv, dq) = (
            m.num_attention_heads.div_ceil(tp),
            m.num_key_value_heads.div_ceil(tp).max(1),
            m.head_dim,
        );
        let gate = m.attn_output_gate();
        let qkv_cols = h
            .saturating_mul(dq)
            .saturating_mul(1 + u64::from(gate))
            .saturating_add(hkv.saturating_mul(2).saturating_mul(dq))
            .saturating_add(m.indexer_cols());
        let gdn = m.hybrid.as_ref().map(|hy| {
            let l = &hy.linear;
            let (hk, hv) = (
                l.key_heads.div_ceil(tp).max(1),
                l.value_heads.div_ceil(tp).max(1),
            );
            GdnShape {
                hv,
                dk: l.key_dim,
                dv: l.value_dim,
                in_cols: l.in_cols(hk, hv),
                conv_channels: l.conv_channels_with(hk, hv),
                conv_kernel: l.conv_kernel,
                state_elem_bytes: l.state_elem_bytes,
                gate_rank: l.gate_rank,
                gate_up_cols: l.gate_up_cols(hv),
            }
        });
        // MLA:升维 / 输出投影按头分片,降维投影每卡复制;自带 indexer 的层降维投影多出键投影与头权重
        let ix = m.sparse_attn.as_ref().and_then(|s| s.indexer.as_ref());
        let idx_cols = ix.map_or(0, |i| i.kv_side_cols());
        let csa2 = m.csa2().is_some();
        let mla = m.mla.as_ref().map(|ma| MlaShape {
            h,
            q_rank: ma.q_rank,
            kv_rank: ma.kv_rank,
            logit_dim: ma.logit_dim(),
            v_dim: ma.v_dim,
            q_up_cols: ma.q_cols(h),
            kv_up_cols: ma.kv_cols(h),
            down_cols: ma.down_cols(),
            indexer: false,
            out_rank: ma.out_rank,
            out_groups_local: ma.local_groups(tp),
            out_in: ma.out_in(m.num_attention_heads),
            compress_cols: 0,
            ratio: 0,
            candidates: false,
        });
        let layers = (0..m.num_decoder_layers)
            .map(
                |layer| match (&gdn, &mla, m.is_full_attention_layer(layer)) {
                    (Some(g), _, false) => LayerShape::Gdn(*g),
                    (_, Some(ma), true) => LayerShape::Mla(MlaShape {
                        // CSA2 的 indexer 查询吃 Q 的低秩 latent,只有头权重 `weights_proj`(heads 列)并入降维投影;
                        // 键投影 `wk` 吃的是压缩潜向量,单列成 `Indexer k`。其余 MLA 模型沿用键投影 + 头权重
                        down_cols: ma.down_cols.saturating_add(if m.has_indexer(layer) {
                            if csa2 {
                                ix.map_or(0, |i| i.heads)
                            } else {
                                idx_cols
                            }
                        } else {
                            0
                        }),
                        indexer: m.has_indexer(layer),
                        compress_cols: m.compress_cols(layer),
                        ratio: m.compress_ratio(layer),
                        candidates: m.indexer_uses_candidates(layer),
                        ..*ma
                    }),
                    _ => LayerShape::Attn {
                        h,
                        hkv,
                        dq,
                        qkv_name: if gate { "QKV+gate" } else { "QKV" },
                        qkv_cols,
                    },
                },
            )
            .collect();
        Self {
            tp,
            d: m.hidden_size,
            df: m.intermediate_size.div_ceil(tp).max(1),
            v: m.vocab_size.div_ceil(tp),
            layers,
            ffn: m.moe.as_ref().map(|moe| FfnShape {
                experts: moe.experts,
                top_k: moe.top_k.min(moe.experts),
                expert_dim: moe.expert_dim.div_ceil(tp).max(1),
                shared_dim: moe.shared_expert_dim.div_ceil(tp),
                shared_gate: moe.shared_expert_gate,
            }),
            dense_layers: m.dense_ffn_layers(),
            sparse: m.sparse_attn,
            residual: m.residual.map(|r| {
                (
                    r.rank,
                    r.branches.saturating_mul(m.hidden_size.div_ceil(tp).max(1)),
                )
            }),
            mhc: m.mhc.map(|h| (h.out_cols(), h.in_cols(m.hidden_size))),
            ple: m
                .ple
                .map(|p| (p.layer, p.key_cols.saturating_add(p.value_cols))),
            window: m.sparse_attn.as_ref().map_or(0, |s| s.window),
            csa2,
            candidates: m.csa2().map_or(0, |c| c.candidates),
            engram: m.engram.as_ref().map(|e| (e.layers, e.cols, e.wkv_out)),
        }
    }

    /// 本层的注意力输出投影的输入维度(OutProj 的 k):GQA 是 H'·Dq,MLA 是 H'·值维(分组低秩时是每组的输入),GDN 是 Hv'·Dv。
    fn attn_in(&self, layer: &LayerShape) -> u64 {
        match layer {
            LayerShape::Attn { h, dq, .. } => h.saturating_mul(*dq),
            LayerShape::Mla(g) => {
                if g.out_rank > 0 {
                    g.out_in
                } else {
                    g.h.saturating_mul(g.v_dim)
                }
            }
            LayerShape::Gdn(g) => g.hv.saturating_mul(g.dv),
        }
    }

    /// 稀疏注意力的窗口封顶:没有稀疏注意力时原样返回。
    fn cap(&self, window: u64) -> u64 {
        match &self.sparse {
            Some(sp) => window.min(sp.budget_tokens.max(1)),
            None => window,
        }
    }

    fn selected_keys(&self, prefix: u64, suffix: u64) -> (u64, u64) {
        match self.sparse {
            Some(sp) => split_budget(prefix, suffix, sp.budget_tokens),
            None => (prefix, suffix),
        }
    }

    /// CSA2 先分配压缩条目的共享预算，再加上各段的本地滑窗。比率为零的层只有滑窗。
    fn csa2_keys(&self, ratio: u64, (input, output): (u64, u64), window: (u64, u64)) -> (u64, u64) {
        if ratio == 0 {
            return window;
        }
        let (prefix, suffix) = self.selected_keys(input.div_ceil(ratio), output.div_ceil(ratio));
        (
            window.0.saturating_add(prefix),
            window.1.saturating_add(suffix),
        )
    }

    /// 滑动窗口在 decode 的输入 / 输出两个窗口里的条目数:窗口是最近 `window` 个 token,
    /// 输出段不足时由输入段补齐 → (min(in, max(window − out, 0)), min(out, window))。
    fn window_split(&self, input: u64, output: u64) -> (u64, u64) {
        if self.window == 0 {
            return (0, 0);
        }
        (
            input.min(self.window.saturating_sub(output)),
            output.min(self.window),
        )
    }
}

/// mHC 的一个块前投影:从拼接后的残差流算出 pre / post / comb 系数(一个 GEMM,每卡复制)。
fn push_hc_mhc(
    ops: &mut Vec<Op>,
    name: &'static str,
    out_cols: u64,
    in_cols: u64,
    n: u64,
    res: Residency,
) {
    ops.push(Op::Gemm {
        name,
        m: out_cols,
        n,
        k: in_cols,
        res,
        cat: OpCategory::Residual,
    });
}

/// 门控残差的一个低秩混合器:down(rank × width)+ up(width × rank),两个 GEMM 同名聚合。
fn push_hc(ops: &mut Vec<Op>, name: &'static str, rank: u64, width: u64, n: u64, res: Residency) {
    for (m, k) in [(rank, width), (width, rank)] {
        ops.push(Op::Gemm {
            name,
            m,
            n,
            k,
            res,
            cat: OpCategory::Residual,
        });
    }
}

/// FFN 块:稠密是 up+gate / down;MoE 是 router / experts / 共享专家的 up+gate / down。
/// MoE 模型的前 `dense_layers` 层仍是稠密 FFN(GLM-5.3 的 `first_k_dense_replace`)。
fn push_ffn(ops: &mut Vec<Op>, sh: &Shards, fi: u64, n: u64, res: Residency, layer: usize) {
    let moe = layer as u64 >= sh.dense_layers;
    match sh.ffn.as_ref().filter(|_| moe) {
        Some(f) => {
            // 路由(+ 共享专家门:m = E + 1,`shared_expert_gate [1, D]`;没有共享专家门的模型 m = E)
            ops.push(Op::Gemm {
                name: "router",
                m: f.experts.saturating_add(u64::from(f.shared_gate)),
                n,
                k: sh.d,
                res,
                cat: OpCategory::FFN,
            });
            ops.push(Op::Experts {
                name: "experts",
                experts: f.experts,
                top_k: f.top_k,
                dim: f.expert_dim,
                d: sh.d,
                n,
                res,
            });
            if f.shared_dim > 0 {
                ops.push(Op::Gemm {
                    name: "up+gate",
                    m: f.shared_dim.saturating_mul(fi),
                    n,
                    k: sh.d,
                    res,
                    cat: OpCategory::FFN,
                });
                ops.push(Op::Gemm {
                    name: "down",
                    m: sh.d,
                    n,
                    k: f.shared_dim,
                    res,
                    cat: OpCategory::FFN,
                });
            }
        }
        None => {
            ops.push(Op::Gemm {
                name: "up+gate",
                m: sh.df.saturating_mul(fi),
                n,
                k: sh.d,
                res,
                cat: OpCategory::FFN,
            });
            ops.push(Op::Gemm {
                name: "down",
                m: sh.d,
                n,
                k: sh.df,
                res,
                cat: OpCategory::FFN,
            });
        }
    }
}

/// 注意力块之后的部分:[MHA AR] → [HC mlp mix] → FFN → [FFN AR](两个相位共用,只有 n / res 不同)。
/// `layer` 只用来区分稠密 FFN 的前几层与 MoE 层。
fn push_block_tail(ops: &mut Vec<Op>, sh: &Shards, fi: u64, n: u64, res: Residency, layer: usize) {
    if sh.tp > 1 {
        ops.push(Op::Sync {
            name: "MHA AR",
            coll: Collective::AllReduce,
            elems: n.saturating_mul(sh.d),
            nodes: sh.tp as u32,
        });
    }
    if let Some((rank, width)) = sh.residual {
        push_hc(ops, "HC mlp mix", rank, width, n, res);
    }
    if let Some((out_cols, in_cols)) = sh.mhc {
        push_hc_mhc(ops, "HC ffn", out_cols, in_cols, n, res);
    }
    push_ffn(ops, sh, fi, n, res, layer);
    if sh.tp > 1 {
        ops.push(Op::Sync {
            name: "FFN AR",
            coll: Collective::AllReduce,
            elems: n.saturating_mul(sh.d),
            nodes: sh.tp as u32,
        });
    }
}

/// 层首:PLE 投影(只在 `ple.layer` 层)、Engram(只在 `engram.layers` 层,块之前写回残差流)
/// 与注意力块的残差混合器。
fn push_block_head(ops: &mut Vec<Op>, sh: &Shards, layer: usize, n: u64, res: Residency) {
    if let Some((ple_layer, cols)) = sh.ple {
        if ple_layer == layer as u64 {
            ops.push(Op::Gemm {
                name: "PLE proj",
                m: cols,
                n,
                k: sh.d,
                res,
                cat: OpCategory::Embedding,
            });
        }
    }
    if let Some((engram_layers, cols, wkv_out)) = sh.engram {
        if engram_layers.contains(&(layer as u64)) {
            // 哈希表按行跨卡分片:各卡查出自己那部分行后 all-reduce 成整份(参考实现;SGLang 可改读对端分片)
            if sh.tp > 1 {
                ops.push(Op::Sync {
                    name: "Engram AR",
                    coll: Collective::AllReduce,
                    elems: n.saturating_mul(cols),
                    nodes: sh.tp as u32,
                });
            }
            ops.push(Op::Gemm {
                name: "Engram wkv",
                m: wkv_out,
                n,
                k: cols,
                res,
                cat: OpCategory::FFN,
            });
        }
    }
    if let Some((rank, width)) = sh.residual {
        push_hc(ops, "HC attn mix", rank, width, n, res);
    }
    if let Some((out_cols, in_cols)) = sh.mhc {
        push_hc_mhc(ops, "HC attn", out_cols, in_cols, n, res);
    }
}

/// 自带 indexer 的层:indexer 对每个窗口的**全部** token / 压缩块打分(不受预算限制)。
///
/// 查询投影只有 MLA 模型单列成 `Indexer q` —— 它吃的是 Q 的低秩 latent(与 indexer 注意力一样每卡复制,
/// 不能并进按头分片的 `Q up`);非 MLA 模型的 indexer 投影已并入 QKV。
/// 复用 top-k 的层(`LayerShape::Mla { indexer: false }`)、线性层与没有 indexer 的模型什么都不加。
/// 输入长度与可选的解码后缀共同决定打分位置;`gemm_res` 给投影,`attn_res` 给打分算子。
fn push_indexer(
    ops: &mut Vec<Op>,
    sh: &Shards,
    layer: &LayerShape,
    m: u64,
    gemm_res: Residency,
    attn_res: Residency,
    (input, output): (u64, Option<u64>),
) {
    let Some(ix) = sh.sparse.as_ref().and_then(|sp| sp.indexer.as_ref()) else {
        return;
    };
    let (own, q_rank) = match layer {
        LayerShape::Attn { .. } => (true, None),
        LayerShape::Mla(g) => (g.indexer, Some(g.q_rank)),
        LayerShape::Gdn(_) => return,
    };
    if !own {
        return;
    }
    if let Some(rank) = q_rank {
        ops.push(Op::Gemm {
            name: "Indexer q",
            m: ix.q_side_cols(),
            n: m,
            k: rank,
            res: gemm_res,
            cat: OpCategory::QKVO,
        });
    }
    let (ratio, candidates) = match layer {
        LayerShape::Mla(g) if sh.csa2 => (g.ratio, g.candidates),
        _ => (ix.compress, false),
    };
    if ratio == 0 {
        return;
    }
    let prefix = input.div_ceil(ratio);
    let suffix = output.unwrap_or(0).div_ceil(ratio);
    let (prefix, suffix) = if candidates {
        split_budget(prefix, suffix, sh.candidates)
    } else {
        (prefix, suffix)
    };
    let first = if output.is_some() {
        "Indexer Pre"
    } else {
        "Indexer"
    };
    for (name, n) in [(first, prefix), ("Indexer Suf", suffix)] {
        if n == 0 {
            continue;
        }
        ops.push(Op::Attn {
            name,
            kind: AttnKind::Logit,
            h: ix.heads,
            m,
            n,
            d: ix.dim,
            hkv: ix.key_heads,
            kv_dim: ix.key_cache_elems(),
            res: attn_res,
        });
    }
}

/// CSA2 的 KV 源层(Full 模式):压缩器把隐状态压成压缩 KV(`Compress`,处理 `tokens` 个 token —— 解码器层也是
/// 全部提示 token,全局 KV 由编码器输出投影而来),indexer 键从压缩潜向量投影(`Indexer k`,每个压缩条目一次)。
fn push_compress(ops: &mut Vec<Op>, sh: &Shards, g: &MlaShape, tokens: u64, res: Residency) {
    if g.compress_cols == 0 {
        return;
    }
    let Some(ix) = sh.sparse.as_ref().and_then(|sp| sp.indexer.as_ref()) else {
        return;
    };
    ops.push(Op::Gemm {
        name: "Compress",
        m: g.compress_cols,
        n: tokens,
        k: sh.d,
        res,
        cat: OpCategory::QKVO,
    });
    ops.push(Op::Gemm {
        name: "Indexer k",
        m: ix.dim,
        n: tokens.div_ceil(g.ratio.max(1)),
        k: g.kv_rank,
        res,
        cat: OpCategory::QKVO,
    });
}

/// 一层的注意力投影与输出投影(两个相位共用):GQA 全注意力层 QKV(+ 门)→ OutProj,
/// MLA 层 QKV down → Q up → KV up → OutProj,GDN 层 GDN in → GDN core → GDN out。
/// 中间的注意力算子由调用方按相位插入
///(`core` 回调拿到投影之间的位置)。
fn push_attention(
    ops: &mut Vec<Op>,
    sh: &Shards,
    layer: &LayerShape,
    n: u64,
    res: Residency,
    core: &mut impl FnMut(&LayerShape, &mut Vec<Op>),
) {
    match layer {
        LayerShape::Attn {
            qkv_name, qkv_cols, ..
        } => {
            ops.push(Op::Gemm {
                name: qkv_name,
                m: *qkv_cols,
                n,
                k: sh.d,
                res,
                cat: OpCategory::QKVO,
            });
            core(layer, ops);
            ops.push(Op::Gemm {
                name: "OutProj",
                m: sh.d,
                n,
                k: sh.attn_in(layer),
                res,
                cat: OpCategory::QKVO,
            });
        }
        LayerShape::Mla(g) => {
            // 降维投影同输入、TP 下同是每卡复制 → 合成一个 GEMM;两个升维投影的 k 不同(Q 秩 / KV 秩),各自单列
            // (没有 KV 升维的模型 `kv_up_cols = 0`,不生成 `KV up`)
            for (name, cols, k) in [
                ("QKV down", g.down_cols, sh.d),
                ("Q up", g.q_up_cols, g.q_rank),
                ("KV up", g.kv_up_cols, g.kv_rank),
            ] {
                if cols == 0 {
                    continue;
                }
                ops.push(Op::Gemm {
                    name,
                    m: cols,
                    n,
                    k,
                    res,
                    cat: OpCategory::QKVO,
                });
            }
            core(layer, ops);
            if g.out_rank > 0 {
                // 分组低秩:`wo_a` 是组间块对角(每组 H/G 个头 × 头维 → r),按组各推一个同名 GEMM —— MACs、权重、
                // 激活读量三项都精确;`wo_b` 行并行(k = 每卡组数 × r),输出即 MHA AR 的输入
                for _ in 0..g.out_groups_local {
                    ops.push(Op::Gemm {
                        name: "OutProj a",
                        m: g.out_rank,
                        n,
                        k: g.out_in,
                        res,
                        cat: OpCategory::QKVO,
                    });
                }
                ops.push(Op::Gemm {
                    name: "OutProj b",
                    m: sh.d,
                    n,
                    k: g.out_groups_local.saturating_mul(g.out_rank),
                    res,
                    cat: OpCategory::QKVO,
                });
            } else {
                ops.push(Op::Gemm {
                    name: "OutProj",
                    m: sh.d,
                    n,
                    k: sh.attn_in(layer),
                    res,
                    cat: OpCategory::QKVO,
                });
            }
        }
        LayerShape::Gdn(g) => {
            ops.push(Op::Gemm {
                name: "GDN in",
                m: g.in_cols,
                n,
                k: sh.d,
                res,
                cat: OpCategory::QKVO,
            });
            // KDA:遗忘门与输出门的低秩升维(`f_b` / `g_b`,k = 门控秩);GDN 没有这一步
            if g.gate_up_cols > 0 {
                ops.push(Op::Gemm {
                    name: "GDN gate",
                    m: g.gate_up_cols,
                    n,
                    k: g.gate_rank,
                    res,
                    cat: OpCategory::QKVO,
                });
            }
            core(layer, ops);
            ops.push(Op::Gemm {
                name: "GDN out",
                m: sh.d,
                n,
                k: sh.attn_in(layer),
                res,
                cat: OpCategory::QKVO,
            });
        }
    }
}

pub fn prefill_ops(m: &ModelConfig, seq_len: u64, tp: u32) -> Vec<Op> {
    let sh = Shards::new(m, tp);
    let (tp, s, d, v) = (sh.tp, seq_len, sh.d, sh.v);
    let fi = m.num_ffi;

    let mut ops = Vec::new();
    ops.push(Op::Gemm {
        name: "Embedding",
        m: d,
        n: s,
        k: v,
        res: Residency::ALL_OFF,
        cat: OpCategory::Embedding,
    });
    if tp > 1 {
        ops.push(Op::Sync {
            name: "Emb AR",
            coll: Collective::AllReduce,
            elems: s.saturating_mul(d),
            nodes: tp as u32,
        });
    }
    for (i, layer) in sh.layers.iter().enumerate() {
        // CED:解码器层在 prefill 里只重放最后 `replay_tokens` 个 token(编码器层与没有 CED 的模型处理全部 s 个)
        let n_layer = m.prefill_layer_tokens(i as u64, s);
        push_block_head(&mut ops, &sh, i, n_layer, Residency::ALL_OFF);
        let attn_n = sh.cap(s);
        let mut core = |layer: &LayerShape, ops: &mut Vec<Op>| {
            // CSA2 的 KV 源层:压缩器与 indexer 键处理**全部** s 个 token(解码器的全局 KV 由编码器输出投影而来)
            if let LayerShape::Mla(g) = layer {
                push_compress(ops, &sh, g, s, Residency::ALL_OFF);
            }
            // indexer 对全部 token / 压缩位置打分(不受预算限制;Reindex 层封顶在候选池);只有自带 indexer 的层有
            push_indexer(
                ops,
                &sh,
                layer,
                n_layer,
                Residency::ALL_OFF,
                Residency::PREFILL_LOGIT,
                (s, None),
            );
            match layer {
                LayerShape::Attn { h, hkv, dq, .. } => {
                    ops.push(Op::Attn {
                        name: "Logit",
                        kind: AttnKind::Logit,
                        h: *h,
                        m: n_layer,
                        n: attn_n,
                        d: *dq,
                        hkv: *hkv,
                        kv_dim: *dq,
                        res: Residency::PREFILL_LOGIT,
                    });
                    ops.push(Op::Attn {
                        name: "Attend",
                        kind: AttnKind::Attend,
                        h: *h,
                        m: n_layer,
                        n: attn_n,
                        d: *dq,
                        hkv: *hkv,
                        kv_dim: *dq,
                        res: Residency::PREFILL_ATTEND,
                    });
                }
                // MLA(吸收形态):分数 = q̂·c_kv + q_rope·k_rope(d = KV 秩 + RoPE 维),
                // 输出在潜在空间里聚合(d = KV 秩),复用 Logit 刚读入的潜在向量。
                // CSA2:每个查询读 min(层 token 数, 窗口) 个窗口条目 + 预算内的压缩条目
                LayerShape::Mla(g) => {
                    let n_keys = if sh.csa2 {
                        sh.csa2_keys(g.ratio, (s, 0), (n_layer.min(sh.window), 0)).0
                    } else {
                        attn_n
                    };
                    ops.push(Op::Attn {
                        name: "Logit",
                        kind: AttnKind::Logit,
                        h: g.h,
                        m: n_layer,
                        n: n_keys,
                        d: g.logit_dim,
                        hkv: 1,
                        kv_dim: g.logit_dim,
                        res: Residency::PREFILL_LOGIT,
                    });
                    ops.push(Op::Attn {
                        name: "Attend",
                        kind: AttnKind::Attend,
                        h: g.h,
                        m: n_layer,
                        n: n_keys,
                        d: g.kv_rank,
                        hkv: 1,
                        kv_dim: g.kv_rank,
                        res: Residency::PREFILL_ATTEND_KV_ONCHIP,
                    });
                }
                LayerShape::Gdn(g) => {
                    // 分块处理整段序列:每块读写一次状态
                    ops.push(Op::Gdn {
                        name: "GDN core",
                        hv: g.hv,
                        dk: g.dk,
                        dv: g.dv,
                        m: n_layer,
                        chunk: GDN_CHUNK,
                        conv_channels: g.conv_channels,
                        conv_kernel: g.conv_kernel,
                        state_elem_bytes: g.state_elem_bytes,
                        res: Residency::ALL_OFF,
                    });
                }
            }
        };
        push_attention(&mut ops, &sh, layer, n_layer, Residency::ALL_OFF, &mut core);
        push_block_tail(&mut ops, &sh, fi, n_layer, Residency::ALL_OFF, i);
    }
    let final_tokens = m.prefill_layer_tokens(m.num_decoder_layers.saturating_sub(1), s);
    if let Some((rank, width)) = sh.residual {
        push_hc(
            &mut ops,
            "HC top mix",
            rank,
            width,
            final_tokens,
            Residency::ALL_OFF,
        );
    }
    ops.push(Op::Gemm {
        name: "Head",
        m: v,
        n: final_tokens,
        k: d,
        res: Residency::ALL_OFF,
        cat: OpCategory::Embedding,
    });
    if tp > 1 {
        ops.push(Op::Sync {
            name: "Head AG",
            coll: Collective::AllGather,
            elems: final_tokens.saturating_mul(m.vocab_size),
            nodes: tp as u32,
        });
    }
    ops
}

/// decode 算子序列(每 token)。顺序:×L{[HC attn mix | HC attn], 注意力部分, [AR], [HC mlp mix | HC ffn], FFN, [AR]},
/// [HC top mix], head GEMM, [head AG]
///
/// 注意力部分按层型:GQA 全注意力层是 QKV(+ 门), [Indexer Pre/Suf], Logit Pre(n=in), Logit Suf(n=out),
/// Attend Pre, Attend Suf, OutProj;MLA 层把 QKV 换成 QKV down / Q up / KV up(自带 indexer 的层多一个
/// `Indexer q`),Logit 的 d = KV 秩 + RoPE 维、Attend 的 d = KV 秩并复用潜在向量;
/// 稀疏注意力下窗口按预算封顶,indexer 对全部 token / 压缩块打分;
/// 线性注意力层是 GDN in, [GDN gate](KDA), GDN core(单步,状态读写一次), GDN out。
///
/// # Panics
///
/// `tp` 为 0 时 panic(分片要按 tp 取整除)。[`analyze`](crate::analyze) 会先校验 tp,
/// 直接调用本函数的库使用者需自行保证 `tp >= 1`。
pub fn decode_ops(m: &ModelConfig, input_len: u64, output_len: u64, tp: u32) -> Vec<Op> {
    let sh = Shards::new(m, tp);
    let (tp, d, v) = (sh.tp, sh.d, sh.v);
    let fi = m.num_ffi;
    let res = Residency::DECODE;

    let mut ops = Vec::new();
    // 滑动窗口在输入 / 输出两个窗口里的条目数(CSA2;没有窗口时都是 0)
    let (win_pre, win_suf) = sh.window_split(input_len, output_len);
    let selected = sh.selected_keys(input_len, output_len);
    for (i, layer) in sh.layers.iter().enumerate() {
        push_block_head(&mut ops, &sh, i, 1, res);
        let mut core = |layer: &LayerShape, ops: &mut Vec<Op>| {
            // CSA2 的 KV 源层:压缩器每步都跑(比 2 的池化实际隔步出一条,这里按每步计),indexer 键随之更新
            if let LayerShape::Mla(g) = layer {
                push_compress(ops, &sh, g, 1, res);
            }
            push_indexer(ops, &sh, layer, 1, res, res, (input_len, Some(output_len)));
            match layer {
                LayerShape::Attn { h, hkv, dq, .. } => {
                    for (name, kind, n) in [
                        ("Logit Pre", AttnKind::Logit, selected.0),
                        ("Logit Suf", AttnKind::Logit, selected.1),
                        ("Attend Pre", AttnKind::Attend, selected.0),
                        ("Attend Suf", AttnKind::Attend, selected.1),
                    ] {
                        ops.push(Op::Attn {
                            name,
                            kind,
                            h: *h,
                            m: 1,
                            n,
                            d: *dq,
                            hkv: *hkv,
                            kv_dim: *dq,
                            res,
                        });
                    }
                }
                // MLA(吸收形态):Logit 读潜在向量(d = KV 秩 + RoPE 维),Attend 在潜在空间里聚合并复用它。
                // CSA2:每个窗口读 窗口条目 + 预算内的压缩条目
                LayerShape::Mla(g) => {
                    let (n_pre, n_suf) = if sh.csa2 {
                        sh.csa2_keys(g.ratio, (input_len, output_len), (win_pre, win_suf))
                    } else {
                        selected
                    };
                    for (name, kind, n, d, r) in [
                        ("Logit Pre", AttnKind::Logit, n_pre, g.logit_dim, res),
                        ("Logit Suf", AttnKind::Logit, n_suf, g.logit_dim, res),
                        (
                            "Attend Pre",
                            AttnKind::Attend,
                            n_pre,
                            g.kv_rank,
                            Residency::DECODE_KV_ONCHIP,
                        ),
                        (
                            "Attend Suf",
                            AttnKind::Attend,
                            n_suf,
                            g.kv_rank,
                            Residency::DECODE_KV_ONCHIP,
                        ),
                    ] {
                        ops.push(Op::Attn {
                            name,
                            kind,
                            h: g.h,
                            m: 1,
                            n,
                            d,
                            hkv: 1,
                            kv_dim: d,
                            res: r,
                        });
                    }
                }
                LayerShape::Gdn(g) => {
                    ops.push(Op::Gdn {
                        name: "GDN core",
                        hv: g.hv,
                        dk: g.dk,
                        dv: g.dv,
                        m: 1,
                        chunk: GDN_CHUNK,
                        conv_channels: g.conv_channels,
                        conv_kernel: g.conv_kernel,
                        state_elem_bytes: g.state_elem_bytes,
                        res,
                    });
                }
            }
        };
        push_attention(&mut ops, &sh, layer, 1, res, &mut core);
        push_block_tail(&mut ops, &sh, fi, 1, res, i);
    }
    if let Some((rank, width)) = sh.residual {
        push_hc(&mut ops, "HC top mix", rank, width, 1, res);
    }
    ops.push(Op::Gemm {
        name: "Head",
        m: v,
        n: 1,
        k: d,
        res,
        cat: OpCategory::Embedding,
    });
    if tp > 1 {
        ops.push(Op::Sync {
            name: "Head AG",
            coll: Collective::AllGather,
            elems: m.vocab_size,
            nodes: tp as u32,
        });
    }
    ops
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::{Collective, Op};

    #[test]
    fn llama31_8b_param_count() {
        let m = models::get("meta-llama/Llama-3.1-8B").unwrap();
        assert_eq!(m.total_params(), 8_029_995_008);
        assert_eq!(m.kv_bytes_per_token(Bits::Bf16), 131_072.0);
    }

    #[test]
    fn llama31_70b_param_count() {
        let m = models::get("meta-llama/Llama-3.1-70B").unwrap();
        // 8192·128256 + 80·[(64+16)·128·8192 + 8192·64·128
        //   + 2·28672·8192 + 8192·28672] + 8192·128256
        // = 70,552,387,584(表达式的精确求值)
        assert_eq!(m.total_params(), 70_552_387_584);
    }

    #[test]
    fn prefill_op_count() {
        let m = models::get("meta-llama/Llama-3.1-8B").unwrap();
        // tp=1: emb GEMM + L·6(无 AR)+ head GEMM
        assert_eq!(prefill_ops(m, 2048, 1).len(), 1 + 32 * 6 + 1);
        // tp=8: emb GEMM+AR + L·8(每层 2 个 AR)+ head GEMM+AG
        assert_eq!(prefill_ops(m, 2048, 8).len(), 1 + 1 + 32 * 8 + 1 + 1);
    }

    #[test]
    fn prefill_qkv_shape() {
        let m = models::get("meta-llama/Llama-3.1-8B").unwrap();
        // tp=1: m=(H+2·Hkv)·Dq=(32+16)·128=6144
        let ops1 = prefill_ops(m, 8, 1);
        let Op::Gemm { m: mm, k, .. } = ops1.iter().find(|o| o.name() == "QKV").unwrap() else {
            panic!("expected QKV Gemm");
        };
        assert_eq!((*mm, *k), (6144, 4096));
        // tp=8: H'=4, Hkv'=1 → m=(4+2)·128=768
        let ops8 = prefill_ops(m, 8, 8);
        let Op::Gemm { m: mm8, k: k8, .. } = ops8.iter().find(|o| o.name() == "QKV").unwrap()
        else {
            panic!("expected QKV Gemm");
        };
        assert_eq!((*mm8, *k8), (768, 4096));
    }

    #[test]
    fn prefill_ffn_shape() {
        let m = models::get("meta-llama/Llama-3.1-8B").unwrap();
        // tp=1: up m=Df·fi=28672, down k=14336
        let ops1 = prefill_ops(m, 8, 1);
        let Op::Gemm { m: up1, .. } = ops1.iter().find(|o| o.name() == "up+gate").unwrap() else {
            panic!("expected up Gemm");
        };
        let Op::Gemm { k: down_k1, .. } = ops1.iter().find(|o| o.name() == "down").unwrap() else {
            panic!("expected down Gemm");
        };
        assert_eq!((*up1, *down_k1), (28_672, 14_336));
        // tp=8: Df'=⌈14336/8⌉=1792, up m=2·1792=3584, down k=1792
        let ops8 = prefill_ops(m, 8, 8);
        let Op::Gemm { m: up8, .. } = ops8.iter().find(|o| o.name() == "up+gate").unwrap() else {
            panic!("expected up Gemm");
        };
        let Op::Gemm { k: down_k8, .. } = ops8.iter().find(|o| o.name() == "down").unwrap() else {
            panic!("expected down Gemm");
        };
        assert_eq!((*up8, *down_k8), (3_584, 1_792));
    }

    #[test]
    fn prefill_head_ag() {
        let m = models::get("meta-llama/Llama-3.1-8B").unwrap();
        // tp=1:无任何 Sync
        assert!(prefill_ops(m, 2048, 1)
            .iter()
            .all(|op| !matches!(op, Op::Sync { .. })));
        // tp=8:最后一个 Sync 是 head AG,elems=S·V(未分片 V)
        let ops = prefill_ops(m, 2048, 8);
        let last = ops.last().unwrap();
        let Op::Sync {
            coll: Collective::AllGather,
            elems,
            nodes,
            ..
        } = last
        else {
            panic!(
                "expected head AllGather, got {:?}",
                ops.last().map(|o| o.name())
            );
        };
        assert_eq!(*elems, 2048 * 128_256);
        assert_eq!(*nodes, 8);
    }

    #[test]
    fn decode_kv_windows() {
        let m = models::get("meta-llama/Llama-3.1-8B").unwrap();
        let ops = decode_ops(m, 2048, 256, 1);
        // 层首 QKV n=1;全部 DECODE
        let Op::Gemm { n, res, .. } = ops.iter().find(|o| o.name() == "QKV").unwrap() else {
            panic!("expected QKV Gemm");
        };
        assert_eq!(*n, 1);
        assert!(matches!(
            res,
            crate::ops::Residency {
                a_on: true,
                w_on: false,
                o_on: true
            }
        ));
        // Logit Pre n=in 在 Logit Suf n=out 之前
        let (i_pre, _) = ops
            .iter()
            .enumerate()
            .find(|(_, o)| o.name() == "Logit Pre")
            .unwrap();
        let (i_suf, _) = ops
            .iter()
            .enumerate()
            .find(|(_, o)| o.name() == "Logit Suf")
            .unwrap();
        assert!(i_pre < i_suf);
        let Op::Attn { n, .. } = &ops[i_pre] else {
            panic!("expected Logit Pre");
        };
        assert_eq!(*n, 2048);
        let Op::Attn { n, .. } = &ops[i_suf] else {
            panic!("expected Logit Suf");
        };
        assert_eq!(*n, 256);
        // OutProj 与 FFN 的 n=1
        for name in ["OutProj", "up+gate", "down"] {
            let Op::Gemm { n, res, .. } = ops.iter().find(|o| o.name() == name).unwrap() else {
                panic!("expected Gemm {name}");
            };
            assert_eq!(*n, 1, "op {name}");
            assert!(matches!(
                res,
                crate::ops::Residency {
                    a_on: true,
                    w_on: false,
                    o_on: true
                }
            ));
        }
    }

    #[test]
    fn decode_no_embedding() {
        let m = models::get("meta-llama/Llama-3.1-8B").unwrap();
        let ops = decode_ops(m, 2048, 256, 1);
        // 首算子是 QKV GEMM,不是 embedding
        assert_eq!(ops[0].name(), "QKV");
        // 序列长度 = L·8(tp=1 无 AR)+ head GEMM
        assert_eq!(ops.len(), 32 * 8 + 1);
        // head GEMM m=V=128256, n=1
        let Op::Gemm { m: hm, n, k, .. } = ops.last().unwrap() else {
            panic!("expected head Gemm");
        };
        assert_eq!((*hm, *n, *k), (128_256, 1, 4096));
    }

    #[test]
    fn weights_sum_matches_total_params() {
        let m = models::get("meta-llama/Llama-3.1-8B").unwrap();
        let sum: u64 = prefill_ops(m, 8, 1)
            .iter()
            .map(|op| op.weight_elems())
            .sum();
        assert_eq!(sum, m.total_params());
    }

    /// KV 元素数公式是闭式值与逐算子聚合的共同真源,两者必须一致。
    #[test]
    fn kv_elems_per_token_matches_operator_sum() {
        let m = models::get("meta-llama/Llama-3.1-8B").unwrap();
        let (input, output) = (2048u64, 256u64);
        // 逐算子聚合:decode 的 Attn 算子各贡献 K 与 V
        let per_op: u64 = decode_ops(m, input, output, 1)
            .iter()
            .map(|op| op.kv_elems(1))
            .sum();
        // 闭式:按 decode 的两个窗口求和(没有 indexer 时 = 每 token 元素数 × 上下文长度)
        let closed = m.kv_elems_per_seq(input, output);
        assert_eq!(per_op, closed);
        assert_eq!(closed, m.kv_elems_per_token() * (input + output));
        // 每卡口径在 tp=1 时与整机口径相同
        assert_eq!(m.kv_elems_per_card(input, output, 1), closed);
        // 与 README 表格一致:8B 在 bf16 下 128 KiB/token
        assert_eq!(m.kv_bytes_per_token(Bits::Bf16), 131_072.0);
    }

    /// 参数量与形状计算全程 saturating:裸乘在 release 下会静默回绕。
    #[test]
    fn absurd_model_does_not_wrap_around() {
        let mut m = *models::get("meta-llama/Llama-3.1-8B").unwrap();
        m.num_attention_heads = u64::MAX;
        m.num_key_value_heads = u64::MAX;
        m.head_dim = u64::MAX;
        m.hidden_size = u64::MAX;
        m.intermediate_size = u64::MAX;
        m.vocab_size = u64::MAX;
        // 层数保持小:算子图按层展开,层数失控会吃光内存
        // (层数上限由 analyze::validate 把关)
        m.num_decoder_layers = 4;
        // 饱和到 u64::MAX,而不是回绕成一个小数
        assert_eq!(m.total_params(), u64::MAX);
        assert_eq!(m.kv_elems_per_token(), u64::MAX);
        // 算子图仍能构造出来(形状同样饱和)
        let ops = prefill_ops(&m, 8, 1);
        assert!(!ops.is_empty());
        let Op::Gemm { m: qkv_m, .. } = ops.iter().find(|o| o.name() == "QKV").unwrap() else {
            panic!("expected QKV")
        };
        assert_eq!(*qkv_m, u64::MAX);
    }

    #[test]
    fn kv_sum_formula() {
        let m = models::get("meta-llama/Llama-3.1-8B").unwrap();
        let sum: u64 = decode_ops(m, 2048, 256, 1)
            .iter()
            .map(|op| op.kv_elems(1))
            .sum();
        assert_eq!(sum, 2 * 32 * 8 * 128 * (2048 + 256));
    }

    /// `tp = 0` 是前置条件违例:公开函数要给出点名的 panic 信息并写进文档,
    /// 而不是从 div_ceil 里冒出一句「divisor of zero」。
    /// (`analyze` 自己会先校验 tp,所以 App 不受影响;这是给库使用者的。)
    #[test]
    #[should_panic(expected = "tp must be >= 1")]
    fn prefill_ops_rejects_zero_tp() {
        let m = models::get("meta-llama/Llama-3.1-8B").unwrap();
        let _ = prefill_ops(m, 8, 0);
    }

    #[test]
    #[should_panic(expected = "tp must be >= 1")]
    fn decode_ops_rejects_zero_tp() {
        let m = models::get("meta-llama/Llama-3.1-8B").unwrap();
        let _ = decode_ops(m, 8, 8, 0);
    }

    fn qwen38() -> &'static ModelConfig {
        models::get("Qwen/Qwen3.8-27B").unwrap()
    }

    /// 参数量按层型分别累加(官方 config:safetensors 的 in_proj_qkv/z/a/b、out_proj、
    /// 带输出门的 q_proj):2·248320·5120 + 16·372,244,480 + 48·383,221,760 = 26,893,352,960。
    #[test]
    fn qwen38_param_count_kv_and_state() {
        let m = qwen38();
        assert!(m.hybrid.is_some());
        assert_eq!(m.total_params(), 26_893_352_960);
        // KV 只算 16 个全注意力层:2 × 16 × 4 × 256 × 2 B = 64 KiB / token(全算 64 层是 256 KiB)
        assert_eq!(m.kv_elems_per_token(), 2 * 16 * 4 * 256);
        assert_eq!(m.kv_bytes_per_token(Bits::Bf16), 65_536.0);
        // 每序列常驻状态:48 层 × 48 头 × 128 × 128 × 4 B(fp32)+ 卷积窗口 48 × 3 × 10,240 × 2 B
        assert_eq!(m.state_bytes_per_seq(Bits::Bf16), 150_994_944 + 2_949_120);
        // 纯 GQA 模型没有状态
        assert_eq!(
            models::get("meta-llama/Llama-3.1-8B")
                .unwrap()
                .state_bytes_per_seq(Bits::Bf16),
            0
        );
    }

    /// 层排布:层 i(从 0 起)是全注意力 ⇔ (i+1) % 4 == 0,与官方 layer_types 一致。
    #[test]
    fn qwen38_layer_layout() {
        let m = qwen38();
        let full: Vec<u64> = (0..64).filter(|&i| m.is_full_attention_layer(i)).collect();
        assert_eq!(
            full,
            [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63]
        );
        assert_eq!(m.full_attention_layers(), 16);
        assert_eq!(m.linear_attention_layers(), 48);
        // 纯 GQA 模型:每层都是全注意力
        let gqa = models::get("meta-llama/Llama-3.1-8B").unwrap();
        assert!((0..32).all(|i| gqa.is_full_attention_layer(i)));
        assert_eq!(gqa.linear_attention_layers(), 0);
    }

    /// 算子序列:16 个全注意力层各 6 个算子、48 个线性层各 5 个(GDN in / core / out + FFN)。
    #[test]
    fn qwen38_op_sequence() {
        let m = qwen38();
        let pre = prefill_ops(m, 2048, 1);
        assert_eq!(pre.len(), 1 + 16 * 6 + 48 * 5 + 1);
        let count = |ops: &[Op], name: &str| ops.iter().filter(|o| o.name() == name).count();
        for (name, n) in [
            ("QKV+gate", 16),
            ("Logit", 16),
            ("Attend", 16),
            ("OutProj", 16),
            ("GDN in", 48),
            ("GDN core", 48),
            ("GDN out", 48),
            ("up+gate", 64),
            ("down", 64),
            ("Embedding", 1),
            ("Head", 1),
        ] {
            assert_eq!(count(&pre, name), n, "prefill {name}");
        }
        // 不带门的 QKV 不出现
        assert_eq!(count(&pre, "QKV"), 0);
        let dec = decode_ops(m, 2048, 256, 1);
        assert_eq!(dec.len(), 16 * 8 + 48 * 5 + 1);
        assert_eq!(count(&dec, "Logit Pre"), 16);
        assert_eq!(count(&dec, "GDN core"), 48);
        // 层内顺序:第 0 层(线性)GDN in → core → out → up+gate → down;
        // 第 3 层(全注意力)QKV+gate → Logit → Attend → OutProj
        let names: Vec<&str> = pre.iter().map(|o| o.name()).collect();
        assert_eq!(
            &names[1..6],
            &["GDN in", "GDN core", "GDN out", "up+gate", "down"]
        );
        assert_eq!(
            &names[1 + 3 * 5..1 + 3 * 5 + 6],
            &["QKV+gate", "Logit", "Attend", "OutProj", "up+gate", "down"]
        );
        // tp=8:每层多 2 个 AR + 首尾各 1 个
        assert_eq!(prefill_ops(m, 2048, 8).len(), pre.len() + 64 * 2 + 2);
    }

    /// 投影形状:`GDN in` m = 2·16·128 + 2·48·128 + 2·48 = 16,480;`QKV+gate` m = 2·24·256 + 2·4·256 = 14,336。
    #[test]
    fn qwen38_projection_shapes_shard_by_heads() {
        let m = qwen38();
        let shape = |ops: &[Op], name: &str| {
            let Op::Gemm { m, k, .. } = ops.iter().find(|o| o.name() == name).unwrap() else {
                panic!("expected Gemm {name}");
            };
            (*m, *k)
        };
        let (pre1, pre8) = (prefill_ops(m, 8, 1), prefill_ops(m, 8, 8));
        assert_eq!(shape(&pre1, "GDN in"), (16_480, 5120));
        assert_eq!(shape(&pre1, "GDN out"), (5120, 6144));
        assert_eq!(shape(&pre1, "QKV+gate"), (14_336, 5120));
        // tp=8:Hk'=2、Hv'=6、H'=3、Hkv'=1
        assert_eq!(
            shape(&pre8, "GDN in"),
            (2 * 2 * 128 + 2 * 6 * 128 + 2 * 6, 5120)
        );
        assert_eq!(shape(&pre8, "GDN out"), (5120, 6 * 128));
        assert_eq!(shape(&pre8, "QKV+gate"), (2 * 3 * 256 + 2 * 256, 5120));
        let core = |ops: &[Op]| {
            let Op::Gdn { hv, m, chunk, .. } = ops.iter().find(|o| o.name() == "GDN core").unwrap()
            else {
                panic!("expected Gdn");
            };
            (*hv, *m, *chunk)
        };
        assert_eq!(core(&pre1), (48, 8, GDN_CHUNK));
        assert_eq!(core(&pre8), (6, 8, GDN_CHUNK));
        assert_eq!(core(&decode_ops(m, 8, 8, 1)), (48, 1, GDN_CHUNK));
    }

    /// 三个闭式公式都必须等于逐算子聚合:权重、KV(只算全注意力层)、状态(只算线性层)。
    #[test]
    fn qwen38_closed_forms_match_operator_sums() {
        let m = qwen38();
        let (input, output) = (2048u64, 256u64);
        let pre = prefill_ops(m, input, 1);
        let dec = decode_ops(m, input, output, 1);
        let weights: u64 = pre.iter().map(|op| op.weight_elems()).sum();
        assert_eq!(weights, m.total_params());
        let kv: u64 = dec.iter().map(|op| op.kv_elems(1)).sum();
        assert_eq!(kv, m.kv_elems_per_seq(input, output));
        assert_eq!(kv, m.kv_elems_per_token() * (input + output));
        let state: u64 = dec.iter().map(|op| op.state_bytes(1, Bits::Bf16)).sum();
        assert_eq!(state, m.state_bytes_per_seq(Bits::Bf16));
        // TP 2:Hkv'=2、Hv'=24 → 每卡 KV 精确减半;状态矩阵减半,卷积通道数不整除
        // (⌈16/2⌉·128·2 + ⌈48/2⌉·128 = 10,240,恰好也整除)→ 同样减半
        let dec2 = decode_ops(m, input, output, 2);
        let kv2: u64 = dec2.iter().map(|op| op.kv_elems(1)).sum();
        let state2: u64 = dec2.iter().map(|op| op.state_bytes(1, Bits::Bf16)).sum();
        assert_eq!(kv2 * 2, kv);
        assert_eq!(state2 * 2, state);
    }

    /// 自定义混合模型也必须 saturate,不回绕。
    #[test]
    fn absurd_hybrid_model_does_not_wrap_around() {
        let mut m = *qwen38();
        m.hidden_size = u64::MAX;
        m.num_decoder_layers = 4;
        m.hybrid.as_mut().unwrap().linear.value_heads = u64::MAX;
        assert_eq!(m.total_params(), u64::MAX);
        assert_eq!(m.state_bytes_per_seq(Bits::Bf16), u64::MAX);
        // 算子图仍能构造出来,形状同样饱和
        let ops = prefill_ops(&m, 8, 1);
        let Op::Gemm { m: gdn_in, .. } = ops.iter().find(|o| o.name() == "GDN in").unwrap() else {
            panic!("expected GDN in");
        };
        assert_eq!(*gdn_in, u64::MAX);
        let Op::Gdn { hv, .. } = ops.iter().find(|o| o.name() == "GDN core").unwrap() else {
            panic!("expected GDN core");
        };
        assert_eq!(*hv, u64::MAX);
    }

    fn qwen4() -> &'static ModelConfig {
        models::get("Qwen/Qwen4-35B-A3B").unwrap()
    }

    /// 参数量按张量形状逐项累加(专家 32.21B + 词嵌入/头 1.02B + GDN 25.28B + …)
    /// = 35,033,268,224,与 safetensors 全部张量之和 35,038,710,016 相差 0.016%
    /// (差的是门控残差的 block_inject / 归一化、PLE 的卷积与归一化 —— 不计)。
    /// 官方口径「35B 总 / 3B 激活,另加 20B n-gram 嵌入」:n-gram 表走主机内存,不进参数量。
    #[test]
    fn qwen4_param_count_and_host_table() {
        let m = qwen4();
        assert!(
            m.moe.is_some() && m.sparse_attn.is_some() && m.residual.is_some() && m.ple.is_some()
        );
        assert_eq!(
            m.total_params(),
            2 * 248_320 * 2048
                + 10 * ((2 * 16 * 256 + 2 * 2 * 256 + 640) * 2048
                    + 2048 * 4096
                    + (256 * 3 * 512 + 257 + 3 * 512) * 2048)
                + 30 * ((8192 + 4096 + 64) * 2048
                    + 2048 * 4096
                    + (256 * 3 * 512 + 257 + 3 * 512) * 2048)
                + 40 * 2 * 2 * 256 * 8192
                + 2 * 256 * 8192
                + (8192 + 2048) * 2048
        );
        assert_eq!(m.total_params(), 35_033_268_224);
        let all_tensors = 35_038_710_016u64;
        assert!(all_tensors - m.total_params() < all_tensors / 5000);
        // 常驻权重(逐算子)= 参数量
        let weights: u64 = prefill_ops(m, 8, 1)
            .iter()
            .map(|op| op.weight_elems())
            .sum();
        assert_eq!(weights, m.total_params());
        // TP 8:每卡权重 = 总量 / 8,再加两处「不是 1/8」的部分:
        //  ① 路由(E + 1 列)、indexer 投影(640 列)与 PLE 投影在每卡**复制**(每卡一份,不分片);
        //  ② Hkv = 2 被 TP 8 分片时按 GenZ 口径留 ⌈2/8⌉ = 1 个头(每层多 384 列 × 2048)。
        let weights8: u64 = prefill_ops(m, 8, 8)
            .iter()
            .map(|op| op.weight_elems())
            .sum();
        let replicated = (257 * 2048) * 40 + (640 * 2048) * 10 + (10_240 * 2048);
        let hkv_clamp = 384 * 2048 * 10;
        assert_eq!(
            weights8,
            (m.total_params() - replicated) / 8 + replicated + hkv_clamp
        );
        assert_eq!(weights8, 4_435_263_488);
        assert!(
            weights8 * 8 > m.total_params(),
            "复制部分让每卡之和略高于总量"
        );
        // n-gram 表:主机内存(bf16 = 40.96 GB),不进参数量
        assert_eq!(m.host_weight_elems, 20_480_458_752);
        assert_eq!(m.host_weight_bytes(Bits::Bf16), 40_960_917_504);
        assert_eq!(m.host_weight_bytes(Bits::Int4), 10_240_229_376);
        assert_eq!(
            models::get("Qwen/Qwen3.8-27B")
                .unwrap()
                .host_weight_bytes(Bits::Bf16),
            0
        );
    }

    /// KV 只算 10 个全注意力层,每层 K + V + indexer 压缩键:10 × (1024 + 32) = 10,560 元素/token。
    #[test]
    fn qwen4_kv_and_state_closed_forms() {
        let m = qwen4();
        assert_eq!(m.kv_elems_per_token(), 10 * (2 * 2 * 256 + 128 / 4));
        assert_eq!(m.kv_bytes_per_token(Bits::Bf16), 21_120.0);
        let (input, output) = (2048u64, 256u64);
        // 窗口求和:⌈in/4⌉ + ⌈out/c⌉ 个压缩键 × 128
        assert_eq!(
            m.kv_elems_per_seq(input, output),
            10 * (2 * 2 * 256 * 2304 + 128 * (512 + 64))
        );
        assert_eq!(m.kv_elems_per_seq(input, output), 24_330_240);
        // 每卡:KV 头 ⌈2/2⌉ = 1,indexer 键复制不分片
        assert_eq!(
            m.kv_elems_per_card(input, output, 2),
            10 * (512 * 2304 + 128 * 576)
        );
        // 输入和输出合计 2048 时，读取的 KV 与容量相等。
        let (input, output) = (1792, 256);
        let dec = decode_ops(m, input, output, 1);
        let kv: u64 = dec.iter().map(|op| op.kv_elems(1)).sum();
        assert_eq!(kv, m.kv_elems_per_seq(input, output));
        let dec2 = decode_ops(m, input, output, 2);
        let kv2: u64 = dec2.iter().map(|op| op.kv_elems(1)).sum();
        assert_eq!(kv2, m.kv_elems_per_card(input, output, 2));
        // 状态:30 个线性层 × (32 头 × 128 × 128 × 4 B + 卷积窗口 8192 × 3 × 2 B)
        assert_eq!(m.state_bytes_per_seq(Bits::Bf16), 30 * (2_097_152 + 49_152));
        let state: u64 = dec.iter().map(|op| op.state_bytes(1, Bits::Bf16)).sum();
        assert_eq!(state, m.state_bytes_per_seq(Bits::Bf16));
    }

    /// 算子序列:每层 = [HC attn mix ×2] + 注意力 + [HC mlp mix ×2] + router + experts + 共享专家。
    #[test]
    fn qwen4_op_sequence() {
        let m = qwen4();
        let pre = prefill_ops(m, 2048, 1);
        let dec = decode_ops(m, 2048, 256, 1);
        // GDN 层 11 个、稀疏注意力层 13 个(prefill)/ 16 个(decode),加首尾与 PLE
        assert_eq!(pre.len(), 30 * 11 + 10 * 13 + 1 + 4);
        assert_eq!(dec.len(), 30 * 11 + 10 * 16 + 1 + 3);
        let count = |ops: &[Op], name: &str| ops.iter().filter(|o| o.name() == name).count();
        for (name, n) in [
            ("Embedding", 1),
            ("Head", 1),
            ("PLE proj", 1),
            ("HC attn mix", 80),
            ("HC mlp mix", 80),
            ("HC top mix", 2),
            ("GDN in", 30),
            ("GDN core", 30),
            ("GDN out", 30),
            ("QKV+gate", 10),
            ("Indexer", 10),
            ("Logit", 10),
            ("Attend", 10),
            ("OutProj", 10),
            ("router", 40),
            ("experts", 40),
            ("up+gate", 40),
            ("down", 40),
        ] {
            assert_eq!(count(&pre, name), n, "prefill {name}");
        }
        assert_eq!(count(&dec, "Indexer Pre"), 10);
        assert_eq!(count(&dec, "Indexer Suf"), 10);
        assert_eq!(count(&dec, "Logit Pre"), 10);
        assert_eq!(count(&dec, "experts"), 40);
        assert_eq!(count(&dec, "PLE proj"), 1);
        // 层内顺序(第 0 层,GDN):HC attn mix ↓ ↑ → GDN in → GDN core → GDN out
        //   → HC mlp mix ↓ ↑ → router → experts → up+gate → down
        let names: Vec<&str> = pre.iter().map(|o| o.name()).collect();
        assert_eq!(
            &names[1..12],
            &[
                "HC attn mix",
                "HC attn mix",
                "GDN in",
                "GDN core",
                "GDN out",
                "HC mlp mix",
                "HC mlp mix",
                "router",
                "experts",
                "up+gate",
                "down",
            ]
        );
        // 第 1 层以 PLE 投影开头
        let Op::Gemm {
            m: ple_m,
            k: ple_k,
            cat,
            ..
        } = pre.iter().find(|o| o.name() == "PLE proj").unwrap()
        else {
            panic!("expected PLE proj");
        };
        assert_eq!((*ple_m, *ple_k), (10_240, 2048));
        assert_eq!(*cat, OpCategory::Embedding);
        assert_eq!(names.iter().position(|n| *n == "PLE proj"), Some(12));
        // 第 3 层(稀疏注意力):QKV+gate → Indexer → Logit → Attend → OutProj
        let i = names.iter().position(|n| *n == "QKV+gate").unwrap();
        assert_eq!(
            &names[i..i + 5],
            &["QKV+gate", "Indexer", "Logit", "Attend", "OutProj"]
        );
        assert_eq!(pre.last().unwrap().name(), "Head");
    }

    /// 稀疏注意力:Logit / Attend 的窗口按预算封顶,indexer 对全部压缩块打分;无稀疏注意力的模型不变。
    #[test]
    fn qwen4_sparse_budget_caps_attention_windows() {
        let m = qwen4();
        let pre = prefill_ops(m, 32_768, 1);
        let n_of = |ops: &[Op], name: &str| {
            let Op::Attn { n, .. } = ops.iter().find(|o| o.name() == name).unwrap() else {
                panic!("expected Attn {name}");
            };
            *n
        };
        assert_eq!(n_of(&pre, "Logit"), 2048);
        assert_eq!(n_of(&pre, "Attend"), 2048);
        assert_eq!(n_of(&pre, "Indexer"), 32_768 / 4);
        // 短序列(预算内)不封顶
        assert_eq!(n_of(&prefill_ops(m, 1000, 1), "Logit"), 1000);
        assert_eq!(n_of(&prefill_ops(m, 1001, 1), "Indexer"), 251);
        let dec = decode_ops(m, 131_072, 4096, 1);
        assert_eq!(n_of(&dec, "Logit Pre"), 1986);
        assert_eq!(n_of(&dec, "Attend Suf"), 62);
        assert_eq!(n_of(&dec, "Indexer Pre"), 131_072 / 4);
        assert_eq!(n_of(&dec, "Indexer Suf"), 4096 / 4);
        // 对照:Qwen3.8(无稀疏注意力)窗口仍是整个上下文
        let q38 = models::get("Qwen/Qwen3.8-27B").unwrap();
        let dec38 = decode_ops(q38, 131_072, 4096, 1);
        assert_eq!(n_of(&dec38, "Logit Pre"), 131_072);
    }

    /// 形状与 TP 分片:专家中间维 / 共享专家中间维 / 残差宽度按 ⌈/tp⌉,专家数与 indexer 不分片。
    #[test]
    fn qwen4_shapes_shard_by_tp() {
        let m = qwen4();
        let gemm = |ops: &[Op], name: &str| {
            let Op::Gemm { m, k, cat, .. } = ops.iter().find(|o| o.name() == name).unwrap() else {
                panic!("expected Gemm {name}");
            };
            (*m, *k, *cat)
        };
        let (pre1, pre8) = (prefill_ops(m, 8, 1), prefill_ops(m, 8, 8));
        assert_eq!(
            gemm(&pre1, "QKV+gate"),
            (2 * 16 * 256 + 2 * 2 * 256 + 640, 2048, OpCategory::QKVO)
        );
        // H' = 2、Hkv' = ⌈2/8⌉ = 1、indexer 投影 640 列复制
        assert_eq!(
            gemm(&pre8, "QKV+gate"),
            (1024 + 512 + 640, 2048, OpCategory::QKVO)
        );
        assert_eq!(gemm(&pre1, "router"), (257, 2048, OpCategory::FFN));
        assert_eq!(gemm(&pre1, "up+gate"), (2 * 512, 2048, OpCategory::FFN));
        assert_eq!(gemm(&pre8, "up+gate"), (2 * 64, 2048, OpCategory::FFN));
        assert_eq!(gemm(&pre1, "down"), (2048, 512, OpCategory::FFN));
        // 门控残差:down(rank × 宽度)与 up(宽度 × rank)同名,类别 Residual
        let hc: Vec<(u64, u64)> = pre1
            .iter()
            .filter(|o| o.name() == "HC attn mix")
            .take(2)
            .map(|o| match o {
                Op::Gemm { m, k, cat, .. } => {
                    assert_eq!(*cat, OpCategory::Residual);
                    (*m, *k)
                }
                _ => panic!("expected Gemm"),
            })
            .collect();
        assert_eq!(hc, [(256, 8192), (8192, 256)]);
        assert_eq!(hc.iter().map(|(m, k)| m * k).sum::<u64>(), 2 * 256 * 8192);
        let hc8: Vec<(u64, u64)> = pre8
            .iter()
            .filter(|o| o.name() == "HC mlp mix")
            .take(2)
            .map(|o| match o {
                Op::Gemm { m, k, .. } => (*m, *k),
                _ => panic!("expected Gemm"),
            })
            .collect();
        assert_eq!(hc8, [(256, 1024), (1024, 256)]);
        let experts = |ops: &[Op]| {
            let Op::Experts {
                experts,
                top_k,
                dim,
                d,
                n,
                ..
            } = ops.iter().find(|o| o.name() == "experts").unwrap()
            else {
                panic!("expected Experts");
            };
            (*experts, *top_k, *dim, *d, *n)
        };
        assert_eq!(experts(&pre1), (256, 8, 512, 2048, 8));
        assert_eq!(experts(&pre8), (256, 8, 64, 2048, 8));
        assert_eq!(experts(&decode_ops(m, 8, 8, 1)), (256, 8, 512, 2048, 1));
        let indexer = |ops: &[Op]| {
            let Op::Attn {
                h, d, hkv, kind, ..
            } = ops.iter().find(|o| o.name() == "Indexer").unwrap()
            else {
                panic!("expected Attn");
            };
            (*h, *d, *hkv, matches!(kind, AttnKind::Logit))
        };
        assert_eq!(indexer(&pre8), (4, 128, 1, true));
    }

    /// decode 的专家流量:batch 1 读 8 个专家,batch 32 读 163 个,prefill 读全部 256 个。
    #[test]
    fn qwen4_expert_traffic_scales_with_batch() {
        let m = qwen4();
        let dec = decode_ops(m, 2048, 256, 1);
        let e = dec.iter().find(|o| o.name() == "experts").unwrap();
        let per_expert = 3 * 512 * 2048u64;
        assert_eq!(e.weight_elems(), 256 * per_expert);
        assert_eq!(e.tensors(1).w, 8 * per_expert);
        assert_eq!(e.tensors(32).w, 163 * per_expert);
        assert_eq!(e.tensors(1024).w, 256 * per_expert);
        // prefill(2048 token):全部专家各读一遍
        let pre = prefill_ops(m, 2048, 1);
        let e_pre = pre.iter().find(|o| o.name() == "experts").unwrap();
        assert_eq!(e_pre.tensors(1).w, 256 * per_expert);
        assert_eq!(e_pre.macs(1), 2048 * 8 * per_expert);
    }

    fn glm53() -> &'static ModelConfig {
        models::get("zai-org/GLM-5.3").unwrap()
    }

    /// 参数量按张量形状逐项累加 = 743,375,831,040(官方「744B」):注意力 165,019,648/层
    /// = q_a + kv_a(2624·6144)+ q_b(16384·2048)+ kv_b(28672·512)+ o(6144·16384),
    /// indexer 9,371,648/层 × 21,稠密 FFN × 3,MoE × 75,词嵌入 + lm_head。
    /// checkpoint 全部张量(含归一化与约 9.95B 的 MTP 层)减去它,剩下的正是不建模的 MTP 层。
    #[test]
    fn glm53_param_count_matches_checkpoint() {
        let m = glm53();
        assert!(m.mla.is_some() && m.moe.is_some() && m.sparse_attn.is_some());
        assert!(m.hybrid.is_none() && m.residual.is_none() && m.ple.is_none());
        assert_eq!(
            m.total_params(),
            2 * 154_880 * 6144
                + 78 * ((2048 + 576) * 6144 + 16_384 * 2048 + 28_672 * 512 + 6144 * 16_384)
                + 21 * (4096 * 2048 + (128 + 32) * 6144)
                + 3 * 3 * 12_288 * 6144
                + 75 * ((256 * 3 * 2048 + 256 + 3 * 2048) * 6144)
        );
        assert_eq!(m.total_params(), 743_375_831_040);
        assert_eq!(753_329_940_480 - m.total_params(), 9_954_109_440);
        // 常驻权重(逐算子)= 参数量
        let weights: u64 = prefill_ops(m, 8, 1)
            .iter()
            .map(|op| op.weight_elems())
            .sum();
        assert_eq!(weights, m.total_params());
        // TP 8:QKV down / 路由 / Indexer q 每卡复制,其余按 1/8
        let weights8: u64 = prefill_ops(m, 8, 8)
            .iter()
            .map(|op| op.weight_elems())
            .sum();
        let replicated = 78 * 2624 * 6144 + 21 * 160 * 6144 + 75 * 256 * 6144 + 21 * 4096 * 2048;
        assert_eq!(replicated, 1_572_274_176);
        assert_eq!(weights8, replicated + (m.total_params() - replicated) / 8);
        assert_eq!(weights8, 94_297_718_784);
    }

    /// 每个解码步(batch 1)读到的权重 = 40,297,758,720 ≈ 官方「40B 激活」:
    /// 注意力 + indexer + lm_head + 稠密层 + 每层 8 个路由专家 + 共享专家 + 路由。
    #[test]
    fn glm53_active_weights_match_40b() {
        let m = glm53();
        let active: u64 = decode_ops(m, 2048, 256, 1)
            .iter()
            .map(|op| op.weight_read_elems(1))
            .sum();
        assert_eq!(
            active,
            154_880 * 6144
                + 78 * 165_019_648
                + 21 * 9_371_648
                + 3 * 3 * 12_288 * 6144
                + 75 * ((8 + 1) * 3 * 2048 + 256) * 6144
        );
        assert_eq!(active, 40_297_758_720);
        // TP 8:复制部分整份读、其余读 1/8 → 每卡 6.41B,少于整机的 1/6、多于 1/8
        let active8: u64 = decode_ops(m, 2048, 256, 8)
            .iter()
            .map(|op| op.weight_read_elems(1))
            .sum();
        assert_eq!(active8, 6_412_959_744);
        assert!(active8 * 8 > active && active8 * 6 < active);
    }

    /// KV cache 只存潜在向量:每层 576(512 + 64 RoPE)+ 21 个 indexer 层各 128 = 47,616 元素/token
    /// (93 KiB bf16)。TP 下每卡整份复制 —— 与 GQA 不同,KV 不随 tp 缩小。
    #[test]
    fn glm53_kv_is_the_latent_and_replicated_under_tp() {
        let m = glm53();
        assert_eq!(m.kv_elems_per_token(), 78 * 576 + 21 * 128);
        assert_eq!(m.kv_bytes_per_token(Bits::Bf16), 95_232.0);
        let (input, output) = (2048u64, 256u64);
        assert_eq!(m.kv_elems_per_seq(input, output), 47_616 * 2304);
        for tp in [1u32, 2, 8] {
            assert_eq!(
                m.kv_elems_per_card(input, output, tp),
                m.kv_elems_per_seq(input, output),
                "tp {tp}"
            );
        }
        // 预算内的窗口:闭式 = 逐算子求和,任意 tp 都成立(Attend 复用 Logit 读入的潜在向量,不重复计)
        let (input, output) = (1792, 256);
        for tp in [1u32, 8] {
            let kv: u64 = decode_ops(m, input, output, tp)
                .iter()
                .map(|op| op.kv_elems(1))
                .sum();
            assert_eq!(kv, m.kv_elems_per_card(input, output, tp), "tp {tp}");
        }
        // 对照:GQA 模型的 KV 随 tp 缩小
        let llama = models::get("meta-llama/Llama-3.1-8B").unwrap();
        assert_eq!(
            llama.kv_elems_per_card(input, output, 8) * 8,
            llama.kv_elems_per_seq(input, output)
        );
        // 超出预算的长上下文:缓存仍存整个上下文,算子只读预算内的 token(8K 输入 → 2048)
        let (long_in, long_out) = (8192u64, 1024u64);
        assert_eq!(m.kv_elems_per_seq(long_in, long_out), 47_616 * 9216);
        let read: u64 = decode_ops(m, long_in, long_out, 8)
            .iter()
            .map(|op| op.kv_elems(1))
            .sum();
        assert_eq!(read, 78 * 576 * 2048 + 21 * 128 * (8192 + 1024));
    }

    /// 层排布:indexer 在第 0、1、2、6、10、…、74 层(21 层),其余 57 层复用最近一次的 top-k;
    /// FFN 前 3 层稠密、后 75 层 MoE。现有模型的排布不变。
    #[test]
    fn glm53_indexer_and_dense_ffn_layout() {
        let m = glm53();
        let own: Vec<u64> = (0..78).filter(|&l| m.has_indexer(l)).collect();
        assert_eq!(
            own,
            [0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62, 66, 70, 74]
        );
        assert_eq!(m.indexer_layers(), 21);
        assert_eq!(m.full_attention_layers(), 78);
        assert_eq!((m.dense_ffn_layers(), m.moe_ffn_layers()), (3, 75));
        assert!(
            (0..3).all(|l| m.is_dense_ffn_layer(l)) && (3..78).all(|l| !m.is_dense_ffn_layer(l))
        );
        // Qwen4:10 个全注意力层都自带 indexer、全部层都是 MoE;Llama 没有 indexer、全部稠密
        let q4 = qwen4();
        assert_eq!(q4.indexer_layers(), 10);
        assert!((0..40).all(|l| q4.has_indexer(l) == q4.is_full_attention_layer(l)));
        assert_eq!((q4.dense_ffn_layers(), q4.moe_ffn_layers()), (0, 40));
        let llama = models::get("meta-llama/Llama-3.1-8B").unwrap();
        assert_eq!(llama.indexer_layers(), 0);
        assert!(!llama.has_indexer(0));
        assert_eq!((llama.dense_ffn_layers(), llama.moe_ffn_layers()), (32, 0));
    }

    /// 算子序列:每层 QKV down → Q up → KV up → [Indexer q → Indexer] → Logit → Attend → OutProj → FFN;
    /// FFN 前 3 层稠密(up+gate / down),后 75 层 router / experts / 共享专家。
    #[test]
    fn glm53_op_sequence() {
        let m = glm53();
        let pre = prefill_ops(m, 8192, 1);
        let dec = decode_ops(m, 8192, 1024, 1);
        // 稠密层 ×3 与 MoE 层 ×75 各 10 个,75 层里自带 indexer 的 18 层各多 2 个,加首尾
        assert_eq!(pre.len(), 78 * 10 + 18 * 2 + 1 + 1);
        // decode:每层多 3 个(Logit / Attend 各拆 Pre / Suf),indexer 层再多 2 个
        assert_eq!(dec.len(), 3 * 13 + 57 * 12 + 18 * 15 + 1);
        let count = |ops: &[Op], name: &str| ops.iter().filter(|o| o.name() == name).count();
        for (name, n) in [
            ("Embedding", 1),
            ("Head", 1),
            ("QKV down", 78),
            ("Q up", 78),
            ("KV up", 78),
            ("Indexer q", 21),
            ("Indexer", 21),
            ("Logit", 78),
            ("Attend", 78),
            ("OutProj", 78),
            ("router", 75),
            ("experts", 75),
            ("up+gate", 78),
            ("down", 78),
        ] {
            assert_eq!(count(&pre, name), n, "prefill {name}");
        }
        // GQA 的 QKV、混合模型的 GDN 与线性层都不出现
        for name in ["QKV", "QKV+gate", "GDN in", "HC attn mix"] {
            assert_eq!(count(&pre, name), 0, "{name}");
        }
        for (name, n) in [
            ("Indexer q", 21),
            ("Indexer Pre", 21),
            ("Indexer Suf", 21),
            ("Logit Pre", 78),
            ("Logit Suf", 78),
            ("Attend Pre", 78),
            ("Attend Suf", 78),
            ("experts", 75),
            ("QKV down", 78),
        ] {
            assert_eq!(count(&dec, name), n, "decode {name}");
        }
        let names: Vec<&str> = pre.iter().map(|o| o.name()).collect();
        // 第 0 层:稠密 FFN + 自带 indexer
        assert_eq!(
            &names[1..11],
            &[
                "QKV down",
                "Q up",
                "KV up",
                "Indexer q",
                "Indexer",
                "Logit",
                "Attend",
                "OutProj",
                "up+gate",
                "down",
            ]
        );
        // 第 3 层:MoE,复用第 2 层的 top-k(没有 indexer 算子)
        assert_eq!(
            &names[31..41],
            &[
                "QKV down", "Q up", "KV up", "Logit", "Attend", "OutProj", "router", "experts",
                "up+gate", "down",
            ]
        );
        // 第 6 层:MoE + 自带 indexer
        assert_eq!(
            &names[61..73],
            &[
                "QKV down",
                "Q up",
                "KV up",
                "Indexer q",
                "Indexer",
                "Logit",
                "Attend",
                "OutProj",
                "router",
                "experts",
                "up+gate",
                "down",
            ]
        );
        assert_eq!(pre.last().unwrap().name(), "Head");
        // tp=8:每层多 2 个 AR;prefill 首尾各 1 个(emb AR / head AG),decode 只有 head AG
        assert_eq!(prefill_ops(m, 8192, 8).len(), pre.len() + 78 * 2 + 2);
        assert_eq!(decode_ops(m, 8192, 1024, 8).len(), dec.len() + 78 * 2 + 1);
    }

    /// 形状与 TP 分片:按头分片的只有 Q up / KV up / OutProj;QKV down(含 indexer 的键投影与头权重)、
    /// Indexer q、路由与 indexer 注意力每卡复制;注意力的 d 是 KV 秩(+ RoPE 维),hkv = 1。
    #[test]
    fn glm53_shapes_shard_by_heads() {
        let m = glm53();
        let gemm = |ops: &[Op], name: &str| {
            let Op::Gemm { m, k, cat, .. } = ops.iter().find(|o| o.name() == name).unwrap() else {
                panic!("expected Gemm {name}");
            };
            (*m, *k, *cat)
        };
        let (pre1, pre8) = (prefill_ops(m, 8192, 1), prefill_ops(m, 8192, 8));
        // 自带 indexer 的第 0 层:QKV down = Q 秩 2048 + KV 秩 + RoPE 576 + 键投影 128 + 头权重 32
        assert_eq!(gemm(&pre1, "QKV down"), (2784, 6144, OpCategory::QKVO));
        assert_eq!(gemm(&pre8, "QKV down"), (2784, 6144, OpCategory::QKVO));
        assert_eq!(gemm(&pre1, "Q up"), (16_384, 2048, OpCategory::QKVO));
        assert_eq!(gemm(&pre8, "Q up"), (2048, 2048, OpCategory::QKVO));
        assert_eq!(gemm(&pre1, "KV up"), (28_672, 512, OpCategory::QKVO));
        assert_eq!(gemm(&pre8, "KV up"), (3584, 512, OpCategory::QKVO));
        assert_eq!(gemm(&pre1, "OutProj"), (6144, 16_384, OpCategory::QKVO));
        assert_eq!(gemm(&pre8, "OutProj"), (6144, 2048, OpCategory::QKVO));
        assert_eq!(gemm(&pre1, "Indexer q"), (4096, 2048, OpCategory::QKVO));
        assert_eq!(gemm(&pre8, "Indexer q"), (4096, 2048, OpCategory::QKVO));
        // 逐层的 QKV down:第 0–2 层与第 6 层带 indexer 的 160 列,复用 top-k 的第 3–5 层不带
        let cols = |ops: &[Op], name: &str| -> Vec<u64> {
            ops.iter()
                .filter(|o| o.name() == name)
                .map(|o| match o {
                    Op::Gemm { m, .. } => *m,
                    _ => panic!("expected Gemm {name}"),
                })
                .collect()
        };
        assert_eq!(
            &cols(&pre1, "QKV down")[..7],
            &[2784, 2784, 2784, 2624, 2624, 2624, 2784]
        );
        // FFN:前 3 层稠密(2 × 12288),之后是共享专家(2 × 2048);TP 8 分别是 2 × 1536 / 2 × 256
        assert_eq!(
            &cols(&pre1, "up+gate")[..5],
            &[24_576, 24_576, 24_576, 4096, 4096]
        );
        assert_eq!(&cols(&pre8, "up+gate")[..5], &[3072, 3072, 3072, 512, 512]);
        // 路由:GLM 没有 shared_expert_gate → m = E(每卡复制)
        assert_eq!(gemm(&pre1, "router"), (256, 6144, OpCategory::FFN));
        assert_eq!(gemm(&pre8, "router"), (256, 6144, OpCategory::FFN));
        let experts = |ops: &[Op]| {
            let Op::Experts {
                experts,
                top_k,
                dim,
                d,
                n,
                ..
            } = ops.iter().find(|o| o.name() == "experts").unwrap()
            else {
                panic!("expected Experts");
            };
            (*experts, *top_k, *dim, *d, *n)
        };
        assert_eq!(experts(&pre1), (256, 8, 2048, 6144, 8192));
        assert_eq!(experts(&pre8), (256, 8, 256, 6144, 8192));
        assert_eq!(experts(&decode_ops(m, 8, 8, 1)), (256, 8, 2048, 6144, 1));
        // 注意力核心:Logit 的 d = 512 + 64、Attend 的 d = 512,hkv = 1;TP 8 只有头数变
        let attn = |ops: &[Op], name: &str| {
            let Op::Attn {
                h, m, n, d, hkv, ..
            } = ops.iter().find(|o| o.name() == name).unwrap()
            else {
                panic!("expected Attn {name}");
            };
            (*h, *m, *n, *d, *hkv)
        };
        assert_eq!(attn(&pre1, "Logit"), (64, 8192, 2048, 576, 1));
        assert_eq!(attn(&pre8, "Logit"), (8, 8192, 2048, 576, 1));
        assert_eq!(attn(&pre1, "Attend"), (64, 8192, 2048, 512, 1));
        assert_eq!(attn(&pre8, "Attend"), (8, 8192, 2048, 512, 1));
        // indexer:32 头 × 128,不压缩,每卡复制
        assert_eq!(attn(&pre1, "Indexer"), (32, 8192, 8192, 128, 1));
        assert_eq!(attn(&pre8, "Indexer"), (32, 8192, 8192, 128, 1));
    }

    /// 稀疏注意力(DSA):32K 上下文下 Logit / Attend 只读预算内的 2048 个 token,
    /// indexer 仍对全部 token 打分。
    #[test]
    fn glm53_sparse_budget_caps_attention() {
        let m = glm53();
        let n_of = |ops: &[Op], name: &str| {
            let Op::Attn { n, .. } = ops.iter().find(|o| o.name() == name).unwrap() else {
                panic!("expected Attn {name}");
            };
            *n
        };
        let pre = prefill_ops(m, 32_768, 1);
        assert_eq!(n_of(&pre, "Logit"), 2048);
        assert_eq!(n_of(&pre, "Attend"), 2048);
        assert_eq!(n_of(&pre, "Indexer"), 32_768);
        let dec = decode_ops(m, 32_768, 1024, 1);
        assert_eq!(n_of(&dec, "Logit Pre"), 1986);
        assert_eq!(n_of(&dec, "Attend Suf"), 62);
        assert_eq!(n_of(&dec, "Indexer Pre"), 32_768);
        assert_eq!(n_of(&dec, "Indexer Suf"), 1024);
    }

    #[test]
    fn sparse_decode_uses_one_budget_for_each_query() {
        for model in [qwen4(), glm53(), glm53flash()] {
            for (input, output) in [(1, 0), (127, 33), (2047, 1), (8192, 2048), (2048, 8192)] {
                let ops = decode_ops(model, input, output, 1);
                for (pre, suf) in [("Logit Pre", "Logit Suf"), ("Attend Pre", "Attend Suf")] {
                    let keys = |name: &str| match ops.iter().find(|op| op.name() == name).unwrap() {
                        Op::Attn { n, .. } => *n,
                        _ => unreachable!(),
                    };
                    assert!(keys(pre) <= input && keys(suf) <= output);
                    assert_eq!(keys(pre) + keys(suf), (input + output).min(2048));
                }
            }
        }
    }

    /// MLA 的 Attend 复用 Logit 刚读入的潜在向量:decode 下片外流量为 0,prefill 下只有输出出片外;
    /// 潜在向量只在 Logit 里读一次。
    #[test]
    fn glm53_attend_reuses_the_latent() {
        let m = glm53();
        let dec = decode_ops(m, 8192, 1024, 1);
        for op in dec.iter().filter(|o| o.name().starts_with("Attend")) {
            assert_eq!(op.offchip_bytes(4, Bits::Bf16), 0, "{:?}", op.name());
            assert_eq!(op.kv_elems(4), 0);
        }
        let logit_pre = dec.iter().find(|o| o.name() == "Logit Pre").unwrap();
        // 每步每个被选 token 读一份 576 维潜在向量(与 TP 分掉的头数无关)
        assert_eq!(logit_pre.offchip_bytes(4, Bits::Bf16), 4 * 1820 * 576 * 2);
        assert_eq!(
            decode_ops(m, 8192, 1024, 8)
                .iter()
                .find(|o| o.name() == "Logit Pre")
                .unwrap()
                .offchip_bytes(4, Bits::Bf16),
            4 * 1820 * 576 * 2
        );
        let pre = prefill_ops(m, 2048, 1);
        let attend = pre.iter().find(|o| o.name() == "Attend").unwrap();
        let t = attend.tensors(1);
        assert_eq!(attend.offchip_bytes(1, Bits::Bf16), t.o_bytes(Bits::Bf16));
        assert!(attend.offchip_bytes(1, Bits::Bf16) < t.total_bytes(Bits::Bf16) / 2);
    }

    /// 自定义 MLA 模型也必须 saturate,不回绕。
    #[test]
    fn absurd_mla_model_does_not_wrap_around() {
        let mut m = *glm53();
        m.hidden_size = u64::MAX;
        assert_eq!(m.total_params(), u64::MAX);
        // 算子图仍能构造出来:降维投影的 k(隐维)饱和、权重元素数饱和,升维投影(只依赖 Q 秩)照常
        let ops = prefill_ops(&m, 8, 1);
        let down = ops.iter().find(|o| o.name() == "QKV down").unwrap();
        let Op::Gemm { m: cols, k, .. } = down else {
            panic!("expected QKV down");
        };
        assert_eq!((*cols, *k), (2784, u64::MAX));
        assert_eq!(down.weight_elems(), u64::MAX);
        let Op::Gemm { m: q_up, .. } = ops.iter().find(|o| o.name() == "Q up").unwrap() else {
            panic!("expected Q up");
        };
        assert_eq!(*q_up, 16_384);
    }

    fn glm53flash() -> &'static ModelConfig {
        models::get("zai-org/GLM-5.3-Flash").unwrap()
    }

    /// 参数量按张量形状逐项累加 = 313,322,766,336(只算矩阵):
    /// KDA 137,625,600/层 = (3·8192 + f_a 128 + g_a 128 + b 64)·4096 + 2·8192·128(f_b + g_b)+ 4096·8192,× 34;
    /// MLA 117,440,512 × 11;indexer 7,471,104 = wq_b(4096·1536)+ (wk + 池化门 + 头权重)·4096,× 11;
    /// 稠密 FFN × 3;MoE 7,274,102,784 × 42;mHC 786,432/层(两个块前投影)× 45;词嵌入 + lm_head。
    /// checkpoint 文本模型(313,345,551,166)减去它 = 22,784,830,即 FP8 块 _scale 18,739,200、
    /// 卷积核 3,342,336、归一化 / 小向量 / 路由偏置 703,294 三项之和(< 0.01%);
    /// 再加 MTP 草稿层 7,433,042,464(本身是一个 DSA + MoE 层 + eh_proj)= 官方「320B」。
    #[test]
    fn glm53flash_param_count_matches_checkpoint() {
        let m = glm53flash();
        assert!(
            m.hybrid.is_some()
                && m.mla.is_some()
                && m.moe.is_some()
                && m.sparse_attn.is_some()
                && m.mhc.is_some()
        );
        assert!(m.residual.is_none() && m.ple.is_none());
        let kda = (3 * 8192 + 128 + 128 + 64) * 4096 + 2 * 8192 * 128 + 4096 * 8192;
        let mla = (1536 + 512) * 4096 + 16_384 * 1536 + 32_768 * 512 + 4096 * 16_384;
        let indexer = 4096 * 1536 + (128 + 128 + 32) * 4096;
        let moe = (288 * 3 * 2048 + 288 + 3 * 2048) * 4096;
        assert_eq!(
            (kda, mla, indexer, moe),
            (137_625_600, 117_440_512, 7_471_104, 7_274_102_784)
        );
        assert_eq!(
            m.total_params(),
            2 * 154_880 * 4096
                + 34 * kda
                + 11 * mla
                + 11 * indexer
                + 3 * 3 * 12_288 * 4096
                + 42 * moe
                + 45 * 2 * 24 * 16_384
        );
        assert_eq!(m.total_params(), 313_322_766_336);
        assert_eq!(313_345_551_166u64 - m.total_params(), 22_784_830);
        assert_eq!(18_739_200 + 3_342_336 + 703_294, 22_784_830);
        assert_eq!(313_345_551_166u64 + 7_433_042_464, 320_778_593_630);
        // 常驻权重(逐算子)= 参数量
        let weights: u64 = prefill_ops(m, 8, 1)
            .iter()
            .map(|op| op.weight_elems())
            .sum();
        assert_eq!(weights, m.total_params());
        // TP 8:QKV down(含 indexer 键侧三份投影)、Indexer q、路由、GDN in 里的 f_a / g_a、
        // 两个 mHC 投影每卡复制,其余(头数 64/8、专家中间维 2048/8 都整除)按 1/8
        let replicated = 11 * 2336 * 4096
            + 11 * 4096 * 1536
            + 42 * 288 * 4096
            + 34 * 2 * 128 * 4096
            + 90 * 24 * 16_384;
        assert_eq!(replicated, 295_043_072);
        let weights8: u64 = prefill_ops(m, 8, 8)
            .iter()
            .map(|op| op.weight_elems())
            .sum();
        assert_eq!(weights8, replicated + (m.total_params() - replicated) / 8);
        assert_eq!(weights8, 39_423_508_480);
    }

    /// 每个解码步(batch 1)读到的权重 = 16,738,287,616 ≈ 官方「18B 激活」:
    /// 34 个 KDA 层 + 11 个 MLA 层(含 indexer)+ 3 个稠密层 + 42 层 × (8 个路由专家 + 共享专家 + 路由)
    /// + 90 个 mHC 投影 + lm_head。
    #[test]
    fn glm53flash_active_weights_match_18b() {
        let m = glm53flash();
        let active: u64 = decode_ops(m, 2048, 256, 1)
            .iter()
            .map(|op| op.weight_read_elems(1))
            .sum();
        assert_eq!(
            active,
            154_880 * 4096
                + 34 * 137_625_600
                + 11 * (117_440_512 + 7_471_104)
                + 3 * 3 * 12_288 * 4096
                + 42 * ((8 + 1) * 3 * 2048 + 288) * 4096
                + 90 * 393_216
        );
        assert_eq!(active, 16_738_287_616);
        // TP 8:复制部分整份读、其余读 1/8
        let active8: u64 = decode_ops(m, 2048, 256, 8)
            .iter()
            .map(|op| op.weight_read_elems(1))
            .sum();
        assert_eq!(active8, 2_350_448_640);
        assert!(active8 * 8 > active && active8 * 7 < active);
    }

    /// KV cache = 11 个稀疏注意力层的 512 维 latent(NoPE:没有 RoPE 键)+ 键池 indexer 的
    /// 键 + 池化门(每 token 256 个元素)= 8,448 元素/token(16.5 KiB bf16,GLM-5.3 是 93 KiB);
    /// TP 下每卡整份复制。KDA 状态 140.8 MiB / 序列(34 层 × fp32 状态矩阵 + 卷积窗口)。
    #[test]
    fn glm53flash_kv_is_the_latent_plus_key_pool_and_state_is_kda() {
        let m = glm53flash();
        assert_eq!(m.mla.unwrap().qk_rope_dim, 0);
        assert_eq!(m.kv_elems_per_token(), 11 * (512 + 2 * 128));
        assert_eq!(m.kv_bytes_per_token(Bits::Bf16), 16_896.0);
        assert_eq!(m.kv_bytes_per_token(Bits::Fp8), 8_448.0);
        let (input, output) = (8192u64, 1024u64);
        assert_eq!(m.kv_elems_per_seq(input, output), 8448 * 9216);
        // 预算内的窗口:池数按 ⌈tokens/4⌉ 计、尾池按整池读;整除时逐算子求和 = 每 token 元素数 × token 数
        // (8K 输入超出 2048 的预算,算子只读预算内的 token,所以用 2K 窗口对照)
        let (short_in, short_out) = (1792u64, 256u64);
        assert_eq!(m.kv_elems_per_seq(short_in, short_out), 8448 * 2048);
        for tp in [1u32, 2, 8] {
            let kv: u64 = decode_ops(m, short_in, short_out, tp)
                .iter()
                .map(|op| op.kv_elems(1))
                .sum();
            assert_eq!(kv, m.kv_elems_per_card(short_in, short_out, tp), "tp {tp}");
            assert_eq!(kv, m.kv_elems_per_seq(short_in, short_out), "tp {tp}");
            // TP 下每卡整份复制(潜在向量与键池都不分片)
            assert_eq!(
                m.kv_elems_per_card(input, output, tp),
                m.kv_elems_per_seq(input, output),
                "tp {tp}"
            );
        }
        // 窗口长度不是 4 的倍数:缓存按整池读(多读 ≤ 3 个 token 的行)
        assert_eq!(
            m.kv_elems_per_seq(2048, 254),
            11 * (512 * 2302 + (512 + 64) * 4 * 256)
        );
        // 超出预算的长上下文:缓存仍存整个上下文,注意力只读预算内的 2048 个 token,
        // indexer 照样读全部池(每池 4 个 token 的键 + 池化门)
        let (long_in, long_out) = (32_768u64, 1024u64);
        assert_eq!(m.kv_elems_per_seq(long_in, long_out), 8448 * 33_792);
        let read: u64 = decode_ops(m, long_in, long_out, 8)
            .iter()
            .map(|op| op.kv_elems(1))
            .sum();
        assert_eq!(read, 11 * 512 * 2048 + 11 * 256 * 33_792);
        // 状态:34 个 KDA 层 × (64 头 × 128 × 128 × 4 B + 卷积窗口 3 × 24,576 × 2 B)
        assert_eq!(
            m.state_bytes_per_seq(Bits::Bf16),
            34 * (4_194_304 + 147_456)
        );
        assert_eq!(m.state_bytes_per_seq(Bits::Bf16), 147_619_840);
        let state: u64 = decode_ops(m, input, output, 1)
            .iter()
            .map(|op| op.state_bytes(1, Bits::Bf16))
            .sum();
        assert_eq!(state, m.state_bytes_per_seq(Bits::Bf16));
        // TP 8:状态按 value 头分片(64/8)
        let state8: u64 = decode_ops(m, input, output, 8)
            .iter()
            .map(|op| op.state_bytes(1, Bits::Bf16))
            .sum();
        assert_eq!(state8 * 8, state);
    }

    /// 层排布:全注意力(MLA + DSA)= 第 3、7、…、43 层(11 层,都自带 indexer),其余 34 层是 KDA;
    /// FFN 前 3 层稠密、后 42 层 MoE。
    #[test]
    fn glm53flash_layer_layout() {
        let m = glm53flash();
        let full: Vec<u64> = (0..45).filter(|&l| m.is_full_attention_layer(l)).collect();
        assert_eq!(full, [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43]);
        assert_eq!(
            (m.full_attention_layers(), m.linear_attention_layers()),
            (11, 34)
        );
        assert_eq!(m.indexer_layers(), 11);
        assert!((0..45).all(|l| m.has_indexer(l) == m.is_full_attention_layer(l)));
        assert_eq!((m.dense_ffn_layers(), m.moe_ffn_layers()), (3, 42));
        assert!(
            (0..3).all(|l| m.is_dense_ffn_layer(l)) && (3..45).all(|l| !m.is_dense_ffn_layer(l))
        );
        // 最后一层(44)是线性层:45 = 11 × 4 + 1
        assert!(!m.is_full_attention_layer(44));
        // 对照:GLM-5.3 的 78 层全是 MLA,排布不变
        assert_eq!(glm53().full_attention_layers(), 78);
    }

    /// 算子序列:KDA 层 HC attn → GDN in → GDN gate → GDN core → GDN out → HC ffn → FFN;
    /// MLA 层 HC attn → QKV down → Q up → KV up → Indexer q → Indexer → Logit → Attend → OutProj → HC ffn → MoE。
    #[test]
    fn glm53flash_op_sequence() {
        let m = glm53flash();
        let pre = prefill_ops(m, 8192, 1);
        let dec = decode_ops(m, 8192, 1024, 1);
        // 稠密 KDA 层 8 个、MoE KDA 层 10 个、MLA 层 14 个,加首尾
        assert_eq!(pre.len(), 3 * 8 + 31 * 10 + 11 * 14 + 2);
        // decode:KDA 层同 prefill,MLA 层 17 个(注意力四个、indexer 两个各拆 Pre / Suf)
        assert_eq!(dec.len(), 3 * 8 + 31 * 10 + 11 * 17 + 1);
        let count = |ops: &[Op], name: &str| ops.iter().filter(|o| o.name() == name).count();
        for (name, n) in [
            ("Embedding", 1),
            ("Head", 1),
            ("HC attn", 45),
            ("HC ffn", 45),
            ("GDN in", 34),
            ("GDN gate", 34),
            ("GDN core", 34),
            ("GDN out", 34),
            ("QKV down", 11),
            ("Q up", 11),
            ("KV up", 11),
            ("Indexer q", 11),
            ("Indexer", 11),
            ("Logit", 11),
            ("Attend", 11),
            ("OutProj", 11),
            ("router", 42),
            ("experts", 42),
            ("up+gate", 45),
            ("down", 45),
        ] {
            assert_eq!(count(&pre, name), n, "prefill {name}");
        }
        // GQA 的 QKV、Qwen 式门控残差与 PLE 都不出现
        for name in ["QKV", "QKV+gate", "HC attn mix", "HC top mix", "PLE proj"] {
            assert_eq!(count(&pre, name), 0, "{name}");
        }
        for (name, n) in [
            ("Indexer Pre", 11),
            ("Indexer Suf", 11),
            ("Logit Pre", 11),
            ("Logit Suf", 11),
            ("Attend Pre", 11),
            ("Attend Suf", 11),
            ("GDN gate", 34),
            ("HC ffn", 45),
        ] {
            assert_eq!(count(&dec, name), n, "decode {name}");
        }
        let names: Vec<&str> = pre.iter().map(|o| o.name()).collect();
        // 第 0 层(KDA + 稠密 FFN)
        assert_eq!(
            &names[1..9],
            &["HC attn", "GDN in", "GDN gate", "GDN core", "GDN out", "HC ffn", "up+gate", "down"]
        );
        // 第 3 层(MLA + DSA + MoE)
        let i = names.iter().position(|n| *n == "QKV down").unwrap();
        assert_eq!(
            &names[i - 1..i + 13],
            &[
                "HC attn",
                "QKV down",
                "Q up",
                "KV up",
                "Indexer q",
                "Indexer",
                "Logit",
                "Attend",
                "OutProj",
                "HC ffn",
                "router",
                "experts",
                "up+gate",
                "down"
            ]
        );
        assert_eq!(pre.last().unwrap().name(), "Head");
        // tp=8:每层多 2 个 AR;prefill 首尾各 1 个(emb AR / head AG),decode 只有 head AG
        assert_eq!(prefill_ops(m, 8192, 8).len(), pre.len() + 45 * 2 + 2);
        assert_eq!(decode_ops(m, 8192, 1024, 8).len(), dec.len() + 45 * 2 + 1);
    }

    /// 形状与 TP 分片:KDA 的三个投影与低秩门升维按头分片(f_a / g_a 复制);MLA 只有 Q up / KV up / OutProj
    /// 按头分片;NoPE 下 Logit 与 Attend 的 d 同为 KV 秩 512;indexer 每 4 个 token 一个键、每键读 1024 个
    /// 缓存元素(4 × (键 128 + 池化门 128));mHC 投影每卡复制。
    #[test]
    fn glm53flash_shapes_shard_by_heads() {
        let m = glm53flash();
        let gemm = |ops: &[Op], name: &str| {
            let Op::Gemm { m, k, cat, .. } = ops.iter().find(|o| o.name() == name).unwrap() else {
                panic!("expected Gemm {name}");
            };
            (*m, *k, *cat)
        };
        let (pre1, pre8) = (prefill_ops(m, 8192, 1), prefill_ops(m, 8192, 8));
        // KDA:GDN in = 3·8192 + 128 + 128 + 64;GDN gate = 2·8192 × 128;GDN out = 4096 × 8192
        assert_eq!(gemm(&pre1, "GDN in"), (24_896, 4096, OpCategory::QKVO));
        assert_eq!(gemm(&pre8, "GDN in"), (3336, 4096, OpCategory::QKVO));
        assert_eq!(gemm(&pre1, "GDN gate"), (16_384, 128, OpCategory::QKVO));
        assert_eq!(gemm(&pre8, "GDN gate"), (2_048, 128, OpCategory::QKVO));
        assert_eq!(gemm(&pre1, "GDN out"), (4096, 8192, OpCategory::QKVO));
        assert_eq!(gemm(&pre8, "GDN out"), (4096, 1024, OpCategory::QKVO));
        // MLA:QKV down = Q 秩 1536 + KV 秩 512(NoPE)+ 键投影 128 + 池化门 128 + 头权重 32,每卡复制
        assert_eq!(gemm(&pre1, "QKV down"), (2336, 4096, OpCategory::QKVO));
        assert_eq!(gemm(&pre8, "QKV down"), (2336, 4096, OpCategory::QKVO));
        assert_eq!(gemm(&pre1, "Q up"), (16_384, 1536, OpCategory::QKVO));
        assert_eq!(gemm(&pre8, "Q up"), (2048, 1536, OpCategory::QKVO));
        assert_eq!(gemm(&pre1, "KV up"), (32_768, 512, OpCategory::QKVO));
        assert_eq!(gemm(&pre8, "KV up"), (4096, 512, OpCategory::QKVO));
        assert_eq!(gemm(&pre1, "OutProj"), (4096, 16_384, OpCategory::QKVO));
        assert_eq!(gemm(&pre8, "OutProj"), (4096, 2048, OpCategory::QKVO));
        assert_eq!(gemm(&pre1, "Indexer q"), (4096, 1536, OpCategory::QKVO));
        assert_eq!(gemm(&pre8, "Indexer q"), (4096, 1536, OpCategory::QKVO));
        assert_eq!(gemm(&pre1, "router"), (288, 4096, OpCategory::FFN));
        // mHC:pre / post / comb 共 24 列 × 拼接后的 4 条残差流(16384),每卡复制,类别 Residual
        assert_eq!(gemm(&pre1, "HC attn"), (24, 16_384, OpCategory::Residual));
        assert_eq!(gemm(&pre8, "HC ffn"), (24, 16_384, OpCategory::Residual));
        // 11 个 MLA 层每个的 QKV down 都带 indexer 的 288 列(没有复用 top-k 的层)
        let downs: Vec<u64> = pre1
            .iter()
            .filter(|o| o.name() == "QKV down")
            .map(|o| match o {
                Op::Gemm { m, .. } => *m,
                _ => panic!("expected Gemm"),
            })
            .collect();
        assert_eq!(downs, vec![2336; 11]);
        let attn = |ops: &[Op], name: &str| {
            let Op::Attn {
                h,
                m,
                n,
                d,
                hkv,
                kv_dim,
                ..
            } = ops.iter().find(|o| o.name() == name).unwrap()
            else {
                panic!("expected Attn {name}");
            };
            (*h, *m, *n, *d, *hkv, *kv_dim)
        };
        // NoPE:Logit 与 Attend 的 d 都是 512;TP 8 只有头数变
        assert_eq!(attn(&pre1, "Logit"), (64, 8192, 2048, 512, 1, 512));
        assert_eq!(attn(&pre8, "Logit"), (8, 8192, 2048, 512, 1, 512));
        assert_eq!(attn(&pre1, "Attend"), (64, 8192, 2048, 512, 1, 512));
        assert_eq!(attn(&pre8, "Attend"), (8, 8192, 2048, 512, 1, 512));
        // indexer:对 ⌈8192/4⌉ 个键池打分,每池读 4 × (键 128 + 池化门 128)
        assert_eq!(attn(&pre1, "Indexer"), (32, 8192, 2048, 128, 1, 1024));
        assert_eq!(attn(&pre8, "Indexer"), (32, 8192, 2048, 128, 1, 1024));
        let core = |ops: &[Op]| {
            let Op::Gdn { hv, m, chunk, .. } = ops.iter().find(|o| o.name() == "GDN core").unwrap()
            else {
                panic!("expected Gdn");
            };
            (*hv, *m, *chunk)
        };
        assert_eq!(core(&pre1), (64, 8192, GDN_CHUNK));
        assert_eq!(core(&pre8), (8, 8192, GDN_CHUNK));
        assert_eq!(core(&decode_ops(m, 8, 8, 1)), (64, 1, GDN_CHUNK));
    }

    /// 稀疏注意力(DSA):32K 上下文下 Logit / Attend 只读预算内的 2048 个 token,
    /// indexer 照样对全部 ⌈ctx/4⌉ 个键池打分;窗口长度不是 4 的倍数时池数向上取整。
    #[test]
    fn glm53flash_sparse_budget_and_key_pool() {
        let m = glm53flash();
        let n_of = |ops: &[Op], name: &str| {
            let Op::Attn { n, .. } = ops.iter().find(|o| o.name() == name).unwrap() else {
                panic!("expected Attn {name}");
            };
            *n
        };
        let pre = prefill_ops(m, 32_768, 1);
        assert_eq!(n_of(&pre, "Logit"), 2048);
        assert_eq!(n_of(&pre, "Attend"), 2048);
        assert_eq!(n_of(&pre, "Indexer"), 32_768 / 4);
        // 预算内不封顶;键池数向上取整(1000 → 250,1001 → 251)
        assert_eq!(n_of(&prefill_ops(m, 1000, 1), "Logit"), 1000);
        assert_eq!(n_of(&prefill_ops(m, 1000, 1), "Indexer"), 250);
        assert_eq!(n_of(&prefill_ops(m, 1001, 1), "Indexer"), 251);
        let dec = decode_ops(m, 32_768, 1023, 1);
        assert_eq!(n_of(&dec, "Logit Pre"), 1986);
        assert_eq!(n_of(&dec, "Attend Suf"), 62);
        assert_eq!(n_of(&dec, "Indexer Pre"), 32_768 / 4);
        assert_eq!(n_of(&dec, "Indexer Suf"), 256);
        // Indexer 的 MACs 按压缩键计(32 头 × 128 维 × 池数),片外流量按逐 token 的键 + 池化门计
        let indexer = dec.iter().find(|o| o.name() == "Indexer Pre").unwrap();
        assert_eq!(indexer.macs(1), 32 * 8192 * 128);
        assert_eq!(indexer.offchip_bytes(1, Bits::Bf16), 32_768 * 256 * 2);
    }

    /// 自定义 mHC / KDA 模型也必须 saturate,不回绕。
    #[test]
    fn absurd_glm53flash_model_does_not_wrap_around() {
        let mut m = *glm53flash();
        m.hidden_size = u64::MAX;
        assert_eq!(m.total_params(), u64::MAX);
        let ops = prefill_ops(&m, 8, 1);
        let hc = ops.iter().find(|o| o.name() == "HC attn").unwrap();
        assert_eq!(hc.weight_elems(), u64::MAX);
        // KDA 的低秩门升维只依赖门控秩与头数,照常
        let gate = ops.iter().find(|o| o.name() == "GDN gate").unwrap();
        assert_eq!(gate.weight_elems(), 16_384 * 128);
    }

    /// 全部内置模型:常驻权重(逐算子,tp = 1)= 参数量;KV 闭式 = 逐算子求和(预算内的窗口)。
    /// CSA2(DeepSeek-V4.1-Flash)的缓存跨层共享、算子按层读,两者没有相等关系 —— 它的 KV 闭式与窗口状态
    /// 另有逐值单测(`dsv41_kv_is_shared_across_layers` / `dsv41_ced_replays_the_tail`)。
    #[test]
    fn every_builtin_model_closed_forms_match_operator_sums() {
        for m in models::all() {
            let weights: u64 = prefill_ops(m, 8, 1)
                .iter()
                .map(|op| op.weight_elems())
                .sum();
            assert_eq!(weights, m.total_params(), "{}", m.name);
            if m.csa2().is_some() {
                continue;
            }
            let kv: u64 = decode_ops(m, 1792, 256, 1)
                .iter()
                .map(|op| op.kv_elems(1))
                .sum();
            assert_eq!(kv, m.kv_elems_per_seq(1792, 256), "{}", m.name);
        }
    }

    /// Qwen2.5-32B 的官方 config.json:40 个头 × 128(head_dim 未显式给出)、8 个 KV 头、隐维 5120、
    /// 中间维 27648、64 层、词表 152064 —— 曾误写成 64 个头(多算 2.01B 参数),由交叉验证发现。
    #[test]
    fn qwen25_32b_matches_official_config() {
        let m = models::get("Qwen/Qwen2.5-32B").unwrap();
        assert_eq!(
            (m.hidden_size, m.num_attention_heads, m.head_dim),
            (5120, 40, 128)
        );
        assert_eq!(
            m.hidden_size,
            m.num_attention_heads * m.head_dim,
            "隐维必须恰为 头数 × head_dim"
        );
        assert_eq!(
            (
                m.num_key_value_heads,
                m.intermediate_size,
                m.num_decoder_layers,
                m.vocab_size
            ),
            (8, 27648, 64, 152_064)
        );
        // 注意力投影:q / o 各 5120 × 5120,k / v 各 5120 × 1024;FFN 3 × 5120 × 27648;词嵌入 + lm_head 各 152064 × 5120
        let layer = 2 * 5120 * 5120 + 2 * 5120 * 1024 + 3 * 5120 * 27648;
        assert_eq!(m.total_params(), 2 * 152_064 * 5120 + 64 * layer);
        assert_eq!(m.total_params(), 32_762_757_120);
        // KV / token 与头数无关:64 层 × 8 个 KV 头 × 128 × 2 × 2 B = 256 KiB
        assert_eq!(m.kv_bytes_per_token(Bits::Bf16), 262_144.0);
    }

    fn dsv41() -> &'static ModelConfig {
        models::get("deepseek-ai/DeepSeek-V4.1-Flash").unwrap()
    }

    /// 参数量按张量形状逐项累加 = 551,880,228,864(官方「552B backbone」):注意力 126,615,552/层
    /// = wq_a(1280·5120)+ wq_b(32768·1280)+ wkv(512·5120)+ wo_a(8192·4096)+ wo_b(5120·8192);
    /// 压缩器 3 ×(wkv + wgate)+ 第 20 层 wkv,各加 indexer 键投影 wk(128·512);indexer 查询投影 4096·1280 +
    /// 头权重 32·5120 × 8 层;MoE × 40;mHC × 40;Engram wkv 2 × 25600·6144;词嵌入 + lm_head。
    /// Engram 哈希表(196,613,849,600)在主机内存,不进参数量。checkpoint 文本模型(逻辑元素 748,494,684,784,
    /// 不含缩放)− 闭式 − 表 = 606,320:归一化 / 路由偏置 / sink / hc_base / q_weight,不计。
    #[test]
    fn dsv41_param_count_matches_checkpoint() {
        let m = dsv41();
        assert!(
            m.mla.is_some()
                && m.moe.is_some()
                && m.sparse_attn.is_some()
                && m.mhc.is_some()
                && m.ced.is_some()
                && m.engram.is_some()
        );
        assert!(m.hybrid.is_none() && m.residual.is_none() && m.ple.is_none());
        assert_eq!(
            m.total_params(),
            2 * 129_280 * 5120
                + 40 * 126_615_552
                + 3 * (2 * 512 * 5120 + 128 * 512)
                + (512 * 5120 + 128 * 512)
                + 8 * (4096 * 1280 + 32 * 5120)
                + 40 * ((384 * 3 * 2304 + 384 + 3 * 2304) * 5120)
                + 40 * 2 * 24 * 4 * 5120
                + 2 * 25_600 * 6144
        );
        assert_eq!(m.total_params(), 551_880_228_864);
        assert_eq!(
            748_494_684_784 - m.total_params() - m.engram.as_ref().unwrap().table_elems,
            606_320
        );
        // TP 8:wq_a / wkv / 压缩器 / wk / Indexer q / 头权重 / 路由门 / mHC / Engram wkv 每卡复制,其余按 1/8
        let weights8: u64 = prefill_ops(m, 8, 8)
            .iter()
            .map(|op| op.weight_elems())
            .sum();
        let replicated = 861_405_184;
        assert_eq!(weights8, replicated + (m.total_params() - replicated) / 8);
        assert_eq!(weights8, 69_738_758_144);
        // 表常驻加速器时进参数量(TP 按行分片,每卡 ⌈元素数 / 8⌉)
        let mut resident = *m;
        resident.engram.as_mut().unwrap().on_host = false;
        assert_eq!(resident.total_params(), 748_494_078_464);
        assert_eq!(resident.engram_table_bytes_per_card(8), 202_758_032_400 / 8);
        assert_eq!(m.engram_table_bytes_per_card(8), 0);
    }

    /// 每个解码步(batch 1)读到的权重 = 16,129,982,464 ≈ 官方「16B 激活」(含 lm_head、不含词嵌入查表);
    /// prefill 每个 token 只跑编码器 20 层:7,577,960,448 ≈ 「8B」。
    #[test]
    fn dsv41_active_weights_match_8b_and_16b() {
        let m = dsv41();
        let active: u64 = decode_ops(m, 2048, 256, 1)
            .iter()
            .map(|op| op.weight_read_elems(1))
            .sum();
        assert_eq!(active, 16_129_982_464);
        // 编码器一层(注意力 + 6 个路由专家 + 共享专家 + 路由 + mHC)+ 三个 Full 层的压缩器与 indexer 投影
        let layer = 126_615_552 + (6 * 3 * 2304 + 384 + 3 * 2304) * 5120 + 2 * 24 * 4 * 5120;
        assert_eq!(
            20 * layer + 3 * (2 * 512 * 5120 + 128 * 512 + 4096 * 1280 + 32 * 5120),
            7_577_960_448
        );
        assert_eq!(
            active,
            129_280 * 5120 + 40 * layer + 61_865_984 + 2 * 25_600 * 6144
        );
        // TP 8:复制部分整份读、其余读 1/8(专家按专家序号分片,均匀路由下每卡期望读到 6/8 个专家)
        let active8: u64 = decode_ops(m, 2048, 256, 8)
            .iter()
            .map(|op| op.weight_read_elems(1))
            .sum();
        assert_eq!(active8, 2_769_977_344);
        // 每卡读量在整机的 1/8 与 1/5 之间:复制部分(Engram wkv、路由门、wq_a / wkv、mHC、indexer 投影)占比不小
        assert!(active8 * 8 > active && active8 * 5 < active);
    }

    /// KV 只在 4 个 KV 源层:3 × (512 + 128) ÷ 2 + 1 × (512 + 128) = 1,600 元素/token;按钉死的格式
    /// (主 KV fp4 + 每 16 个元素 1 B 缩放、indexer 键 MXFP4)= 890 B/token,与论文一致,不随所选精度变。
    /// 缓存跨层共享、算子按层读:闭式与逐算子读量没有相等关系。
    #[test]
    fn dsv41_kv_is_shared_across_layers() {
        let m = dsv41();
        assert_eq!(m.kv_elems_per_token(), 3 * (512 + 128) / 2 + (512 + 128));
        assert_eq!(m.kv_elems_per_token(), 1_600);
        assert_eq!(m.kv_bytes_per_token(Bits::Fp4), 890.0);
        // 钉死的格式:选 bf16 / fp8 也是 890 B
        assert_eq!(m.kv_bytes_per_token(Bits::Bf16), 890.0);
        assert!(!m.formats(Bits::Bf16).is_uniform());
        let (input, output) = (8192u64, 1024u64);
        // 8K / 1K:3 × (4096 + 512) + 1 × (8192 + 1024) = 23,040 个条目 × 640 元素
        assert_eq!(m.kv_elems_per_seq(input, output), 23_040 * 640);
        assert_eq!(m.kv_elems_per_seq(input, output), 14_745_600);
        assert_eq!(m.kv_bytes_per_card(input, output, 8, Bits::Fp8), 8_202_240);
        assert_eq!(m.kv_bytes_per_card(input, output, 1, Bits::Fp8), 8_202_240);
        for tp in [1u32, 2, 8] {
            assert_eq!(
                m.kv_elems_per_card(input, output, tp),
                m.kv_elems_per_seq(input, output),
                "tp {tp}"
            );
        }
        // 38 层的 512 个压缩条目按 8:1 分为 455 和 57。128 个滑窗条目全部在输出段。indexer:Full 层对全部压缩位置打分、Reindex 层封顶 16,384
        let dec = decode_ops(m, input, output, 1);
        let sum_named = |name: &str| -> u64 {
            dec.iter()
                .filter(|o| o.name() == name)
                .map(|o| o.kv_elems(1))
                .sum()
        };
        assert_eq!(sum_named("Logit Pre"), 38 * 455 * 512);
        assert_eq!(sum_named("Logit Suf"), (38 * 57 + 40 * 128) * 512);
        assert_eq!(sum_named("Indexer Pre"), (3 * 4096 + 5 * 8192) * 128);
        assert_eq!(sum_named("Indexer Suf"), (3 * 512 + 5 * 1024) * 128);
        // 共享的缓存可在多层重复读取。
        let read: u64 = dec.iter().map(|o| o.kv_elems(1)).sum();
        assert!(read > m.kv_elems_per_seq(input, output));
    }

    /// 层排布:KV 源 = 第 2 / 8 / 14 / 20 层,indexer 层 = 2 / 8 / 14 / 20 / 24 / 28 / 32 / 36,
    /// 压缩比 0(第 0 / 1 层)/ 2(编码器)/ 1(解码器);Reindex 层(24 / 28 / 32 / 36)只在候选池里打分。
    #[test]
    fn dsv41_layer_layout() {
        let m = dsv41();
        let kv_layers: Vec<u64> = (0..40).filter(|&l| m.is_kv_source(l)).collect();
        let index_layers: Vec<u64> = (0..40).filter(|&l| m.has_indexer(l)).collect();
        let reindex: Vec<u64> = (0..40).filter(|&l| m.indexer_uses_candidates(l)).collect();
        assert_eq!(kv_layers, [2, 8, 14, 20]);
        assert_eq!(index_layers, [2, 8, 14, 20, 24, 28, 32, 36]);
        assert_eq!(reindex, [24, 28, 32, 36]);
        assert_eq!(m.indexer_layers(), 8);
        let ratios: Vec<u64> = (0..40).map(|l| m.compress_ratio(l)).collect();
        assert_eq!(&ratios[..2], &[0, 0]);
        assert!(ratios[2..20].iter().all(|&r| r == 2));
        assert!(ratios[20..].iter().all(|&r| r == 1));
        assert!((0..20).all(|l| !m.is_decoder_layer(l)));
        assert!((20..40).all(|l| m.is_decoder_layer(l)));
        assert!((0..40).all(|l| m.is_full_attention_layer(l) && !m.is_dense_ffn_layer(l)));
        // prefill 的层 token 数:解码器层封顶在 128(重放尾部),编码器层处理全部
        assert_eq!(m.prefill_layer_tokens(19, 8192), 8192);
        assert_eq!(m.prefill_layer_tokens(20, 8192), 128);
        assert_eq!(m.prefill_layer_tokens(39, 8192), 128);
        assert_eq!(m.prefill_layer_tokens(20, 100), 100);
        assert_eq!(m.compress_cols(2), 1024);
        assert_eq!(m.compress_cols(20), 512);
        assert_eq!(m.compress_cols(3), 0);
    }

    #[test]
    fn prefill_head_and_gather_use_the_last_layers_output() {
        for (model, input, output) in [
            (dsv41(), 32768, 128),
            (dsv41(), 65, 65),
            (glm53(), 256, 256),
        ] {
            let ops = prefill_ops(model, input, 8);
            let final_ffn = ops.iter().rfind(|op| op.name() == "down").unwrap();
            let head = ops.iter().find(|op| op.name() == "Head").unwrap();
            let gather = ops.last().unwrap();
            assert!(matches!(final_ffn, Op::Gemm { n, .. } if *n == output));
            assert!(matches!(head, Op::Gemm { n, .. } if *n == output));
            assert!(
                matches!(gather, Op::Sync { name: "Head AG", elems, .. } if *elems == output * model.vocab_size)
            );
        }
    }

    /// CED:8K 提示时第 20 层(解码器)的投影 / 注意力 / FFN 只处理 128 个 token,
    /// 但压缩器与 indexer 键处理全部 8192 个(全局 KV 由编码器输出投影而来)。
    #[test]
    fn dsv41_ced_replays_the_tail() {
        let model = dsv41();
        let pre = prefill_ops(model, 8192, 1);
        let names: Vec<&str> = pre.iter().map(|o| o.name()).collect();
        // 第 20 层是最后一个 `Compress`
        let i = names.iter().rposition(|n| *n == "Compress").unwrap();
        assert_eq!(
            &names[i - 2..i + 5],
            &[
                "QKV down",
                "Q up",
                "Compress",
                "Indexer k",
                "Indexer q",
                "Indexer",
                "Logit"
            ]
        );
        let gemm_n = |ops: &[Op], i: usize| -> (u64, u64, u64) {
            let Op::Gemm { m, n, k, .. } = ops[i] else {
                panic!("expected Gemm at {i}");
            };
            (m, n, k)
        };
        assert_eq!(gemm_n(&pre, i - 2), (1792 + 32, 128, 5120)); // 第 20 层自带 indexer:+32 列头权重
        assert_eq!(gemm_n(&pre, i - 1), (32_768, 128, 1280));
        assert_eq!(gemm_n(&pre, i), (512, 8192, 5120));
        assert_eq!(gemm_n(&pre, i + 1), (128, 8192, 512));
        assert_eq!(gemm_n(&pre, i + 2), (4096, 128, 1280));
        let Op::Attn { m, n, d, h, .. } = pre[i + 3] else {
            panic!("expected Indexer");
        };
        assert_eq!((m, n, d, h), (128, 8192, 128, 32));
        let Op::Attn {
            m, n, d, h, kv_dim, ..
        } = pre[i + 4]
        else {
            panic!("expected Logit");
        };
        // 128 个查询,各读 512 个压缩条目(预算)+ 128 个窗口条目
        assert_eq!((m, n, d, h, kv_dim), (128, 640, 512, 64, 512));
        assert_eq!(gemm_n(&pre, i + 14), (5120, 128, 8192)); // OutProj b
        assert_eq!(gemm_n(&pre, i + 18), (4608, 128, 5120)); // 共享专家 up+gate(FFN 也只处理 128 个)
                                                             // 编码器层(第 19 层)处理全部 token
        let j = names.iter().rposition(|n| *n == "QKV down").unwrap();
        assert_eq!(gemm_n(&pre, j), (1792, 128, 5120));
        assert_eq!(names.iter().filter(|n| **n == "Compress").count(), 4);
        // 128 token 的提示:解码器层处理全部,与编码器相同
        let short = prefill_ops(model, 128, 1);
        assert!(short.iter().all(|op| match op {
            Op::Gemm { n, .. } | Op::Attn { n, .. } => *n <= 256,
            _ => true,
        }));
        // 算子数:每层 HC ×2 + QKV down + Q up + Logit + Attend + OutProj a ×8 + OutProj b + FFN ×4 = 19,
        // Engram 层 +1,KV 源层 +4(Compress / Indexer k / Indexer q / Indexer),Reindex 层 +2
        assert_eq!(pre.len(), 1 + 40 * 19 + 2 + 4 * 4 + 4 * 2 + 1);
        assert_eq!(pre.len(), 788);
        // decode:Logit / Attend 各两个窗口(+4),indexer 层多 Indexer q / Pre / Suf(+3),KV 源层再 +2,Engram +1
        let dec = decode_ops(model, 2048, 256, 1);
        assert_eq!(dec.len(), 40 * 21 + 2 + 8 * 3 + 4 * 2 + 1);
        assert_eq!(dec.len(), 875);
    }

    /// 注意力窗口:每个查询读 min(上下文, 128) 个窗口条目 + 预算内的压缩条目(编码器 ⌈ctx/2⌉、解码器 ctx);
    /// indexer 对全部压缩位置打分(解码器的 Reindex 层封顶在 16,384 个候选位置)。
    #[test]
    fn dsv41_attention_windows() {
        let m = dsv41();
        let n_of = |ops: &[Op], name: &str| -> Vec<u64> {
            ops.iter()
                .filter(|o| o.name() == name)
                .map(|o| match o {
                    Op::Attn { n, .. } => *n,
                    _ => panic!("expected Attn {name}"),
                })
                .collect()
        };
        let pre = prefill_ops(m, 32_768, 1);
        // 编码器:512 + 128;解码器(重放 128 个):512 + 128;第 0 / 1 层只有 128
        let logit = n_of(&pre, "Logit");
        assert_eq!(logit.len(), 40);
        assert_eq!(&logit[..2], &[128, 128]);
        assert!(logit[2..].iter().all(|&n| n == 640));
        assert_eq!(n_of(&pre, "Attend"), logit);
        // 1K 提示:第 0 层只有 128 个窗口条目;编码器 ⌈1000/2⌉ + 128;解码器重放 128 个查询、压缩条目封顶 512
        let short = prefill_ops(m, 1000, 1);
        assert_eq!(n_of(&short, "Logit")[0], 128);
        assert_eq!(n_of(&short, "Logit")[2], 500 + 128);
        assert_eq!(n_of(&short, "Logit")[20], 512 + 128);
        // indexer:Full 层(2 / 8 / 14)对 ⌈32K/2⌉ = 16,384 个位置打分,第 20 层 32,768,Reindex 层封顶 16,384
        let ix = n_of(&pre, "Indexer");
        assert_eq!(
            ix,
            [16_384, 16_384, 16_384, 32_768, 16_384, 16_384, 16_384, 16_384]
        );
        // decode(32K 输入 + 1K 输出):窗口 128 个全在输出段 → Pre = 496, Suf = 16 + 128;第 0 / 1 层 Pre = 0
        let dec = decode_ops(m, 32_768, 1024, 1);
        let pre_n = n_of(&dec, "Logit Pre");
        let suf_n = n_of(&dec, "Logit Suf");
        assert_eq!((&pre_n[0], &pre_n[1], &pre_n[2]), (&0, &0, &496));
        assert!(pre_n[2..].iter().all(|&n| n == 496));
        assert_eq!((&suf_n[0], &suf_n[2]), (&128, &144));
        assert!(suf_n[2..].iter().all(|&n| n == 144));
        assert_eq!(n_of(&dec, "Attend Pre"), pre_n);
        assert_eq!(n_of(&dec, "Attend Suf"), suf_n);
        // 压缩位置共享 512 个名额。输出不足 128 时，滑动窗口还会读入部分前缀。
        let mid = decode_ops(m, 1000, 200, 1);
        assert_eq!(
            (&n_of(&mid, "Logit Pre")[2], &n_of(&mid, "Logit Suf")[2]),
            (&427, &213)
        );
        let early = decode_ops(m, 1000, 100, 1);
        assert_eq!(
            (&n_of(&early, "Logit Pre")[2], &n_of(&early, "Logit Suf")[2]),
            (&493, &147)
        );
        // indexer 的打分位置不受预算限制,Pre / Suf 各按压缩比折算
        let ix_pre = n_of(&dec, "Indexer Pre");
        let ix_suf = n_of(&dec, "Indexer Suf");
        assert_eq!(
            ix_pre,
            [16_384, 16_384, 16_384, 32_768, 15_888, 15_888, 15_888, 15_888]
        );
        assert_eq!(ix_suf, [512, 512, 512, 1024, 496, 496, 496, 496]);
    }

    /// 形状与 TP 分片:`QKV down`(1792,+32 头权重)、`Compress`、`Indexer k`、`Indexer q` 每卡复制;
    /// `Q up` / `OutProj a` / `OutProj b` 按头(组)分片;没有 `KV up` 与稠密 `OutProj`。
    #[test]
    fn dsv41_shapes_shard_by_tp() {
        let m = dsv41();
        let gemm = |ops: &[Op], name: &str| -> (u64, u64, OpCategory, usize) {
            let mut found = None;
            let mut count = 0;
            for o in ops.iter().filter(|o| o.name() == name) {
                let Op::Gemm { m, k, cat, .. } = o else {
                    panic!("expected Gemm {name}");
                };
                found = Some((*m, *k, *cat));
                count += 1;
            }
            let (m, k, cat) = found.unwrap_or_else(|| panic!("missing {name}"));
            (m, k, cat, count)
        };
        let (pre1, pre8) = (prefill_ops(m, 8, 1), prefill_ops(m, 8, 8));
        assert_eq!(gemm(&pre1, "QKV down").0, 1792);
        assert_eq!(gemm(&pre1, "QKV down").3, 40);
        // 第 2 层(Full)的 QKV down 多 32 列头权重
        let layer2: Vec<&Op> = pre1
            .iter()
            .skip_while(|o| o.name() != "Compress")
            .take(6)
            .collect();
        assert_eq!(
            layer2.iter().map(|o| o.name()).collect::<Vec<_>>(),
            [
                "Compress",
                "Indexer k",
                "Indexer q",
                "Indexer",
                "Logit",
                "Attend"
            ]
        );
        let down2 = pre1
            .iter()
            .take(pre1.iter().position(|o| o.name() == "Compress").unwrap())
            .rfind(|o| o.name() == "QKV down")
            .unwrap();
        let Op::Gemm { m: m2, k: k2, .. } = down2 else {
            panic!("expected Gemm");
        };
        assert_eq!((*m2, *k2), (1792 + 32, 5120));
        assert_eq!(gemm(&pre1, "Q up"), (32_768, 1280, OpCategory::QKVO, 40));
        assert_eq!(gemm(&pre8, "Q up"), (4096, 1280, OpCategory::QKVO, 40));
        // 第 2 / 8 / 14 层 wkv + wgate(1024 列),第 20 层只有 wkv(512 列)
        let compress: Vec<(u64, u64)> = pre1
            .iter()
            .filter(|o| o.name() == "Compress")
            .map(|o| match o {
                Op::Gemm { m, k, .. } => (*m, *k),
                _ => unreachable!(),
            })
            .collect();
        assert_eq!(
            compress,
            [(1024, 5120), (1024, 5120), (1024, 5120), (512, 5120)]
        );
        assert_eq!(gemm(&pre8, "Compress"), (512, 5120, OpCategory::QKVO, 4));
        assert_eq!(gemm(&pre1, "Indexer k"), (128, 512, OpCategory::QKVO, 4));
        assert_eq!(gemm(&pre1, "Indexer q"), (4096, 1280, OpCategory::QKVO, 8));
        assert_eq!(gemm(&pre8, "Indexer q"), (4096, 1280, OpCategory::QKVO, 8));
        // 分组低秩输出:TP 1 每层 8 个 `OutProj a`(各 1024 × 4096)+ `OutProj b`(5120 × 8192);TP 8 每层 1 个,k = 1024
        assert_eq!(
            gemm(&pre1, "OutProj a"),
            (1024, 4096, OpCategory::QKVO, 320)
        );
        assert_eq!(gemm(&pre8, "OutProj a"), (1024, 4096, OpCategory::QKVO, 40));
        assert_eq!(gemm(&pre1, "OutProj b"), (5120, 8192, OpCategory::QKVO, 40));
        assert_eq!(gemm(&pre8, "OutProj b"), (5120, 1024, OpCategory::QKVO, 40));
        assert!(pre1
            .iter()
            .all(|o| !matches!(o.name(), "KV up" | "OutProj")));
        let attn = |ops: &[Op], name: &str| {
            let Op::Attn {
                h,
                d,
                hkv,
                kv_dim,
                kind,
                ..
            } = ops.iter().find(|o| o.name() == name).unwrap()
            else {
                panic!("expected Attn {name}");
            };
            (*h, *d, *hkv, *kv_dim, matches!(kind, AttnKind::Logit))
        };
        assert_eq!(attn(&pre1, "Logit"), (64, 512, 1, 512, true));
        assert_eq!(attn(&pre1, "Attend"), (64, 512, 1, 512, false));
        assert_eq!(attn(&pre8, "Logit"), (8, 512, 1, 512, true));
        assert_eq!(attn(&pre1, "Indexer"), (32, 128, 1, 128, true));
        let experts = |ops: &[Op]| {
            let Op::Experts { dim, n, .. } = ops.iter().find(|o| o.name() == "experts").unwrap()
            else {
                panic!("expected Experts");
            };
            (*dim, *n)
        };
        assert_eq!(experts(&pre1), (2304, 8));
        assert_eq!(experts(&pre8), (288, 8));
        assert_eq!(gemm(&pre1, "router"), (384, 5120, OpCategory::FFN, 40));
        assert_eq!(
            gemm(&pre1, "HC attn"),
            (24, 20_480, OpCategory::Residual, 40)
        );
        // TP 8 的 AR 按层 token 数(8K 提示:编码器层 8192、第 20 层起 128 个),Engram AR 6144 元素 / token
        let pre8k = prefill_ops(m, 8192, 8);
        let ars: Vec<u64> = pre8k
            .iter()
            .filter(|o| o.name() == "MHA AR")
            .map(|o| match o {
                Op::Sync { elems, .. } => *elems,
                _ => unreachable!(),
            })
            .collect();
        assert_eq!(ars.len(), 40);
        assert!(
            ars[..20].iter().all(|&e| e == 8192 * 5120)
                && ars[20..].iter().all(|&e| e == 128 * 5120)
        );
        assert_eq!(pre8k.iter().filter(|o| o.name() == "Engram AR").count(), 2);
    }

    /// 混合精度:路由专家钉在 MXFP4(543.58B 元素 → 288.78 GB,不随所选精度变),其余按所选精度;
    /// 算力折算只有专家按 fp4(0.25×),注意力的 FP4 KV 只影响字节。
    #[test]
    fn dsv41_pinned_formats() {
        let m = dsv41();
        let f8 = m.formats(Bits::Fp8);
        assert_eq!(f8.experts, Format::mx(Bits::Fp4));
        assert_eq!(
            f8.kv,
            Format {
                bits: Bits::Fp4,
                scale_block: 16
            }
        );
        assert!(!f8.is_uniform());
        assert!(models::get("zai-org/GLM-5.3")
            .unwrap()
            .formats(Bits::Fp8)
            .is_uniform());
        let pre = prefill_ops(m, 8, 1);
        let e = pre.iter().find(|o| o.name() == "experts").unwrap();
        let per_layer = 384 * 3 * 2304 * 5120u64;
        assert_eq!(e.weight_elems(), per_layer);
        // 每卡权重字节:专家 17/32 B/元素,其余 1 B(fp8)
        let weights8 = {
            let ops = prefill_ops(m, 8, 8);
            let dense: u64 = ops
                .iter()
                .filter(|o| !matches!(o, Op::Experts { .. }))
                .map(|o| o.weight_elems())
                .sum();
            let experts: u64 = ops
                .iter()
                .filter(|o| matches!(o, Op::Experts { .. }))
                .map(|o| o.weight_elems())
                .sum();
            Format::plain(Bits::Fp8).mem_bytes(dense) + Format::mx(Bits::Fp4).mem_bytes(experts)
        };
        // 专家 543.58B / 8 = 36.10 GB;每卡合计 37.89 GB = 35.29 GiB(H100 80 GB 放得下)
        assert_eq!(
            Format::mx(Bits::Fp4).mem_bytes(40 * per_layer),
            288_777_830_400
        );
        assert_eq!(weights8, 37_888_262_144);
        // 全部张量的字节数:experts 的 w 按 17/32,a / o 按 fp8
        let t = e.tensors(1);
        assert_eq!(
            e.total_bytes_with(1, &f8),
            t.a + Format::mx(Bits::Fp4).mem_bytes(t.w) + t.o
        );
        // prefill 的 experts:全部张量都在片外(ALL_OFF)
        assert_eq!(
            e.offchip_bytes_with(1, &f8),
            t.a + Format::mx(Bits::Fp4).mem_bytes(t.w) + t.o
        );
        // decode 的 experts:a / o 在片上,只有权重出片外
        let e_dec = decode_ops(m, 8, 8, 1)
            .into_iter()
            .find(|o| o.name() == "experts")
            .unwrap();
        assert_eq!(
            e_dec.offchip_bytes_with(1, &f8),
            Format::mx(Bits::Fp4).mem_bytes(e_dec.tensors(1).w)
        );
        // Logit 的 KV 读入按 9/16 B/元素;算力仍按 fp8
        let logit = prefill_ops(m, 8, 8)
            .into_iter()
            .find(|o| o.name() == "Logit")
            .unwrap();
        let lt = logit.tensors(1);
        assert_eq!(
            logit.offchip_bytes_with(1, &f8),
            f8.kv.mem_bytes(lt.w) + f8.dense.mem_bytes(lt.a)
        );
        let sys = crate::npu::systems::get("H100_GPU").unwrap();
        let c = crate::roofline::cost_with(&logit, &sys, &f8, 1, 0.0);
        let c_uniform =
            crate::roofline::cost_with(&logit, &sys, &Formats::uniform(Bits::Fp8), 1, 0.0);
        assert!((c.compute_s - c_uniform.compute_s).abs() < c.compute_s * 1e-9);
        let ec = crate::roofline::cost_with(e, &sys, &f8, 1, 0.0);
        let ec8 = crate::roofline::cost_with(e, &sys, &Formats::uniform(Bits::Fp8), 1, 0.0);
        assert!((ec8.compute_s - 2.0 * ec.compute_s).abs() < ec.compute_s * 1e-9);
    }

    /// Engram:第 1 / 14 层各一个每卡复制的 `Engram wkv`(25,600 × 6144),查表后的行在 TP 下 all-reduce;
    /// 哈希表在主机(202.76 GB,按 FP8 + 缩放,不随所选精度变);滑动窗口环形缓存是常驻状态(1.41 MiB / 序列)。
    #[test]
    fn dsv41_engram_window_state_and_host_table() {
        let m = dsv41();
        let pre = prefill_ops(m, 8, 1);
        let wkv: Vec<_> = pre.iter().filter(|o| o.name() == "Engram wkv").collect();
        assert_eq!(wkv.len(), 2);
        for o in wkv {
            let Op::Gemm { m, n, k, cat, .. } = o else {
                panic!("expected Gemm");
            };
            assert_eq!((*m, *n, *k), (25_600, 8, 6144));
            assert_eq!(*cat, OpCategory::FFN);
        }
        // 层内位置:第 1 层以 Engram wkv 开头(Embedding 之后、HC attn 之前)
        let names: Vec<&str> = pre.iter().map(|o| o.name()).collect();
        assert_eq!(names[20], "Engram wkv");
        assert_eq!(names[21], "HC attn");
        // TP 1 没有 Engram AR;TP 8 每个 Engram 层一次,6144 元素 / token
        assert!(pre.iter().all(|o| o.name() != "Engram AR"));
        let pre8 = prefill_ops(m, 8, 8);
        let ars: Vec<u64> = pre8
            .iter()
            .filter(|o| o.name() == "Engram AR")
            .map(|o| match o {
                Op::Sync { elems, .. } => *elems,
                _ => unreachable!(),
            })
            .collect();
        assert_eq!(ars, [8 * 6144, 8 * 6144]);
        assert_eq!(
            decode_ops(m, 8, 8, 8)
                .iter()
                .filter(|o| o.name() == "Engram AR")
                .count(),
            2
        );
        // 主机表:FP8 + 每 32 个元素 1 B 缩放,不随所选精度变;Qwen4 的 n-gram 表仍按所选精度
        assert_eq!(m.host_weight_bytes(Bits::Fp8), 202_758_032_400);
        assert_eq!(m.host_weight_bytes(Bits::Bf16), 202_758_032_400);
        assert_eq!(m.host_weight_elems, 0);
        let q4 = models::get("Qwen/Qwen4-35B-A3B").unwrap();
        assert_eq!(q4.host_weight_bytes(Bits::Bf16), 40_960_917_504);
        // 滑动窗口:40 层 × 128 × 512 元素,按 KV 格式 1.41 MiB(官方 FP8 是 2.5 MiB)
        assert_eq!(m.window_state_elems(), 40 * 128 * 512);
        assert_eq!(m.state_bytes_per_seq(Bits::Fp8), 1_474_560);
        assert_eq!(m.state_bytes_per_seq(Bits::Bf16), 1_474_560);
        assert_eq!(
            models::get("zai-org/GLM-5.3").unwrap().window_state_elems(),
            0
        );
    }
}
