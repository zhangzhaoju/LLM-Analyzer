use crate::units::{mem_bytes, Bits, Format, Formats};

/// 三个操作数在芯片上的驻留情况(影响 Task 4 的 roofline 代价)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Residency {
    pub a_on: bool,
    pub w_on: bool,
    pub o_on: bool,
}

impl Residency {
    pub const ALL_OFF: Self = Self {
        a_on: false,
        w_on: false,
        o_on: false,
    };
    /// decode 阶段驻留(GEMM 与 Logit/Attend):激活、输出在片上
    pub const DECODE: Self = Self {
        a_on: true,
        w_on: false,
        o_on: true,
    };
    /// prefill Logit:仅输出(score 矩阵)在片上
    pub const PREFILL_LOGIT: Self = Self {
        a_on: false,
        w_on: false,
        o_on: true,
    };
    /// prefill Attend:仅激活(score 矩阵)在片上
    pub const PREFILL_ATTEND: Self = Self {
        a_on: true,
        w_on: false,
        o_on: false,
    };
    /// prefill Attend(MLA 吸收形态):激活在片上;w 是紧挨着的 `Logit` 刚读入的潜在向量,
    /// 留在片上直接复用 —— 每个被选 token 的 KV 每层只出一次片外
    pub const PREFILL_ATTEND_KV_ONCHIP: Self = Self {
        a_on: true,
        w_on: true,
        o_on: false,
    };
    /// decode Attend(MLA 吸收形态):激活、输出在片上,w 同上复用 `Logit` 读入的潜在向量
    pub const DECODE_KV_ONCHIP: Self = Self {
        a_on: true,
        w_on: true,
        o_on: true,
    };
}

/// Attn 的两种代数形态
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnKind {
    /// Q·Kᵀ:a=(B,h,m,d) o=(B,h,m,n)
    Logit,
    /// P·V:a=(B,h,m,n) o=(B,h,m,d)
    Attend,
}

/// 算子类别(展示侧分组用)。
///
/// 类别是算子的**静态属性**,在算子构造时标注一次(见 `analyzer::model`),
/// 而不是让展示层按算子名猜 —— 后者会在新增算子时静默掉进兜底分组。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OpCategory {
    /// embedding / lm_head 投影
    Embedding,
    /// QKV 投影与输出投影
    QKVO,
    /// 注意力(Q·Kᵀ、P·V 与线性注意力核心)
    Attention,
    /// FFN(up+gate 与 down;MoE 的 router / 专家 / 共享专家也归这里)
    FFN,
    /// 集合通信
    Comm,
    /// 残差流混合(hyper-connections):门控残差的低秩混合器、mHC 的块前投影 —— 既不是注意力也不是 FFN
    Residual,
}

impl OpCategory {
    /// 类别展示名(图例与明细表用;英文短名)
    pub fn label(self) -> &'static str {
        match self {
            OpCategory::Embedding => "Embedding",
            OpCategory::QKVO => "QKVO",
            OpCategory::Attention => "Attention",
            OpCategory::FFN => "FFN",
            OpCategory::Comm => "通信",
            OpCategory::Residual => "Residual",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Gemm {
        name: &'static str,
        m: u64,
        n: u64,
        k: u64,
        res: Residency,
        cat: OpCategory,
    },
    /// 注意力核心(Q·Kᵀ 或 P·V)。
    ///
    /// GQA:`h` / `hkv` 是查询头 / KV 头数,`d` 是头维,w = 被读的 K 或 V。
    /// MLA(权重吸收形态):`Logit` 的 d = KV 秩 + RoPE 维、`Attend` 的 d = KV 秩,`hkv = 1` ——
    /// w 是每个被选 token 的低秩潜在向量(全头共享一份),`Attend` 以 `w_on` 表示复用 `Logit` 的读入。
    /// `kv_dim` 是**每个键读入的 KV cache 元素数**,参与内积的维数 `d` 与它通常相同;
    /// 键池 indexer(GLM-5.3-Flash)的键是压缩键:打分前要读入这一池逐 token 的 键 + 池化门,
    /// 所以 `kv_dim = 2 × 池大小 × dim`,而 `d = dim`。
    Attn {
        name: &'static str,
        kind: AttnKind,
        h: u64,
        m: u64,
        n: u64,
        /// 每次内积的维数(GEMM 的 k)
        d: u64,
        hkv: u64,
        /// 每个键读入的 KV cache 元素数(通常 = d)
        kv_dim: u64,
        res: Residency,
    },
    /// 集合通信。elems 不含 batch 维。
    Sync {
        name: &'static str,
        coll: Collective,
        elems: u64,
        nodes: u32,
    },
    /// MoE 的一组路由专家(整层)。
    ///
    /// 常驻权重是**全部** E 个专家(`weight_elems`);但每个 token 只过 top-k 个,
    /// 一步之内只有被至少一个 token 命中的专家才从片外读一遍:
    /// `E_eff = E × (1 − (1 − k/E)^(batch·n))`(均匀路由假设,流量的上界)。
    /// batch·n = 1 时恰为 k 个;prefill 整段序列时 ≈ E(全部专家各读一遍)。
    Experts {
        name: &'static str,
        /// 专家数(不按 TP 分片)
        experts: u64,
        top_k: u64,
        /// 专家中间维(已按 TP 分片:Dm′ = ⌈Dm/tp⌉)
        dim: u64,
        d: u64,
        /// 每序列本次调用的 token 数:prefill 为序列长度,decode 为 1
        n: u64,
        res: Residency,
    },
    /// 线性注意力(Gated DeltaNet / Kimi Delta Attention)核心:因果卷积 + 门控 delta 规则的状态读写。
    ///
    /// 状态矩阵 S(每序列、每 value 头 Dk × Dv)**恒在片外**:每步 / 每块从 HBM 读一遍、
    /// 写一遍,按 `state_elem_bytes` 换算(官方配置 fp32 = 4),**不随模型精度缩放**。
    /// KDA 与 GDN 的状态大小、读写流量和分块矩阵乘相同(逐通道门控只多出逐元素运算),
    /// 它的低秩门升维投影是单独的 `GDN gate` GEMM,不在这里。
    /// 没有 GenZ parity(上游没有这个算子);公式与依据见 `model.rs` 与 README。
    Gdn {
        name: &'static str,
        /// 每卡 value 头数(query 头按 GQA 分组复用 key 头,不单列)
        hv: u64,
        dk: u64,
        dv: u64,
        /// 本次调用处理的 token 数:decode 为 1,prefill 为序列长度
        m: u64,
        /// prefill 分块大小 C(decode 传任意 ≥ 1 的值,块长按 min(m, C) 退化)
        chunk: u64,
        /// 卷积通道数 = 2·Hk·Dk + Hv·Dv(q、k、v 共用一个因果卷积)
        conv_channels: u64,
        conv_kernel: u64,
        /// 状态元素字节数(fp32 = 4)
        state_elem_bytes: u64,
        res: Residency,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Collective {
    AllReduce,
    AllGather,
}

/// 张量流量:a / w / o 为元素数(含 batch 维,按模型精度换算字节),
/// s 为**状态读 + 写的字节数**(含 batch 维,已按 `state_elem_bytes` 换算,恒在片外)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tensors {
    pub a: u64,
    pub w: u64,
    pub o: u64,
    pub s: u64,
}

impl Tensors {
    pub fn a_bytes(self, b: Bits) -> u64 {
        mem_bytes(self.a, b)
    }
    pub fn w_bytes(self, b: Bits) -> u64 {
        mem_bytes(self.w, b)
    }
    pub fn o_bytes(self, b: Bits) -> u64 {
        mem_bytes(self.o, b)
    }
    pub fn total_bytes(self, b: Bits) -> u64 {
        let elems = self.a.saturating_add(self.w).saturating_add(self.o);
        mem_bytes(elems, b).saturating_add(self.s)
    }
}

impl Op {
    /// MAC 数。Gemm: B·m·n·k;Attn(Logit/Attend 同式): B·h·m·n·d;Sync: 0
    ///
    /// 乘法用 saturating 而非裸乘:release 构建(wasm 发布版)裸乘会**静默回绕**,
    /// 产出完全错误的数字;饱和后由 `analyze` 的 checked 累加转成显式 Overflow 错误。
    pub fn macs(&self, batch: u64) -> u64 {
        match self {
            Op::Gemm { m, n, k, .. } => batch
                .saturating_mul(*m)
                .saturating_mul(*n)
                .saturating_mul(*k),
            Op::Attn { h, m, n, d, .. } => batch
                .saturating_mul(*h)
                .saturating_mul(*m)
                .saturating_mul(*n)
                .saturating_mul(*d),
            // GDN 核心:每 token 每头 c·(3·Dk + 2·Dv) + 3·Dk·Dv + c²/6,c = min(m, C)
            // (块内 K·Kᵀ / 三角求逆 / T·Kβ / T·U / Q·Kᵀ·U 五类矩阵乘 + 块间状态读写;
            //  decode 时 c = 1,退化为 3·Dk + 2·Dv + 3·Dk·Dv)
            // + 卷积 m·通道·核宽。块长不足 C 的尾块按 C 计(误差 < 1/C)。
            Op::Gdn {
                hv,
                dk,
                dv,
                m,
                chunk,
                conv_channels,
                conv_kernel,
                ..
            } => {
                let c = (*m).min(*chunk);
                let per_head = c
                    .saturating_mul(dk.saturating_mul(3).saturating_add(dv.saturating_mul(2)))
                    .saturating_add(dk.saturating_mul(*dv).saturating_mul(3))
                    .saturating_add(c.saturating_mul(c) / 6);
                let seq = hv
                    .saturating_mul(*m)
                    .saturating_mul(per_head)
                    .saturating_add(
                        m.saturating_mul(*conv_channels)
                            .saturating_mul(*conv_kernel),
                    );
                batch.saturating_mul(seq)
            }
            // 路由专家:每 token 只过 top-k 个,每个专家 3·Dm′·D(up+gate 与 down)
            Op::Experts {
                top_k, dim, d, n, ..
            } => batch
                .saturating_mul(*n)
                .saturating_mul(*top_k)
                .saturating_mul(3)
                .saturating_mul(*dim)
                .saturating_mul(*d),
            Op::Sync { .. } => 0,
        }
    }

    /// 张量元素数(含 batch):
    /// Gemm:   a=(B,n,k) w=(m,k)        o=(B,n,m)
    /// Logit:  a=(B,h,m,d) w=(B,hkv,n,kv_dim) o=(B,h,m,n)
    /// Attend: a=(B,h,m,n) w=(B,hkv,n,kv_dim) o=(B,h,m,d)
    /// Gdn:    a=(B,m,通道+Hv·Dv)+卷积窗口 w=0 o=(B,m,Hv·Dv) s=状态读+写(字节)
    /// Sync:   0,0,0
    pub fn tensors(&self, batch: u64) -> Tensors {
        match self {
            Op::Gemm { m, n, k, .. } => Tensors {
                a: batch.saturating_mul(*n).saturating_mul(*k),
                w: m.saturating_mul(*k),
                o: batch.saturating_mul(*n).saturating_mul(*m),
                s: 0,
            },
            Op::Attn {
                kind,
                h,
                m,
                n,
                d,
                hkv,
                kv_dim,
                ..
            } => {
                // 每个键读入 kv_dim 个缓存元素(通常就是内积维数 d)
                let w = batch
                    .saturating_mul(*hkv)
                    .saturating_mul(*n)
                    .saturating_mul(*kv_dim);
                if matches!(kind, AttnKind::Logit) {
                    Tensors {
                        a: batch
                            .saturating_mul(*h)
                            .saturating_mul(*m)
                            .saturating_mul(*d),
                        w,
                        o: batch
                            .saturating_mul(*h)
                            .saturating_mul(*m)
                            .saturating_mul(*n),
                        s: 0,
                    }
                } else {
                    Tensors {
                        a: batch
                            .saturating_mul(*h)
                            .saturating_mul(*m)
                            .saturating_mul(*n),
                        w,
                        o: batch
                            .saturating_mul(*h)
                            .saturating_mul(*m)
                            .saturating_mul(*d),
                        s: 0,
                    }
                }
            }
            Op::Gdn {
                hv,
                dk,
                dv,
                m,
                chunk,
                conv_channels,
                conv_kernel,
                state_elem_bytes,
                ..
            } => {
                // 输入:q/k/v/z 激活 + 卷积窗口(前 kernel−1 个 token 的 q/k/v)
                let window = conv_kernel.saturating_sub(1);
                let a = m
                    .saturating_mul(conv_channels.saturating_add(hv.saturating_mul(*dv)))
                    .saturating_add(window.saturating_mul(*conv_channels));
                // 状态每块读 + 写一次;decode(m=1)只有一块
                let chunks = m.div_ceil((*chunk).max(1));
                let s = batch
                    .saturating_mul(chunks)
                    .saturating_mul(*hv)
                    .saturating_mul(*dk)
                    .saturating_mul(*dv)
                    .saturating_mul(*state_elem_bytes)
                    .saturating_mul(2);
                Tensors {
                    a: batch.saturating_mul(a),
                    w: 0,
                    o: batch
                        .saturating_mul(*m)
                        .saturating_mul(*hv)
                        .saturating_mul(*dv),
                    s,
                }
            }
            Op::Experts {
                experts,
                top_k,
                dim,
                d,
                n,
                ..
            } => {
                let active = active_experts(*experts, *top_k, batch.saturating_mul(*n));
                let io = batch
                    .saturating_mul(*n)
                    .saturating_mul(*top_k)
                    .saturating_mul(*d);
                Tensors {
                    a: io,
                    w: active
                        .saturating_mul(3)
                        .saturating_mul(*dim)
                        .saturating_mul(*d),
                    o: io,
                    s: 0,
                }
            }
            Op::Sync { .. } => Tensors {
                a: 0,
                w: 0,
                o: 0,
                s: 0,
            },
        }
    }

    /// 权重元素数(不含 batch,Weights 统计用):Gemm w=(m,k);Experts 为全部专家;其余 0
    pub fn weight_elems(&self) -> u64 {
        match self {
            Op::Gemm { m, k, .. } => m.saturating_mul(*k),
            Op::Experts {
                experts, dim, d, ..
            } => experts
                .saturating_mul(3)
                .saturating_mul(*dim)
                .saturating_mul(*d),
            _ => 0,
        }
    }

    /// 本次调用实际从片外读到的**权重**元素数(含 batch):Gemm 为 m·k(每步都读整块),
    /// Experts 为命中专家的那部分(见 `active_experts`);Attn / Gdn 的 w 是 KV / 状态,不算权重。
    pub fn weight_read_elems(&self, batch: u64) -> u64 {
        match self {
            Op::Gemm { m, k, .. } => m.saturating_mul(*k),
            Op::Experts { .. } => self.tensors(batch).w,
            _ => 0,
        }
    }

    /// 本次调用从**片外**读到的 KV 元素数(含 batch,KV 统计):Attn 的 w 张量
    /// (Logit 贡献 K,Attend 贡献 V;每个键 `kv_dim` 个元素);其余 0。
    ///
    /// 驻留片上的 w(`w_on`)不计:MLA 的 `Attend` 复用 `Logit` 已读入的潜在向量
    /// (见 [`Residency::PREFILL_ATTEND_KV_ONCHIP`]),缓存里只有一份,再计一次会把 KV 统计翻倍。
    /// GQA / 混合模型的 Attn 算子 `w_on` 恒为 false,数值不变。
    pub fn kv_elems(&self, batch: u64) -> u64 {
        match self {
            Op::Attn {
                hkv,
                n,
                kv_dim,
                res: Residency { w_on: false, .. },
                ..
            } => batch
                .saturating_mul(*hkv)
                .saturating_mul(*n)
                .saturating_mul(*kv_dim),
            _ => 0,
        }
    }

    /// 常驻状态字节(含 batch):GDN 每层每序列的状态矩阵(fp32,不随精度缩放)
    /// + 卷积窗口(按模型精度);其余算子为 0。与 token 数无关 —— 调用 decode 的算子。
    pub fn state_bytes(&self, batch: u64, b: Bits) -> u64 {
        match self {
            Op::Gdn {
                hv,
                dk,
                dv,
                conv_channels,
                conv_kernel,
                state_elem_bytes,
                ..
            } => {
                let ssm = batch
                    .saturating_mul(*hv)
                    .saturating_mul(*dk)
                    .saturating_mul(*dv)
                    .saturating_mul(*state_elem_bytes);
                let conv = mem_bytes(
                    batch
                        .saturating_mul(conv_kernel.saturating_sub(1))
                        .saturating_mul(*conv_channels),
                    b,
                );
                ssm.saturating_add(conv)
            }
            _ => 0,
        }
    }

    /// 片外流量(字节,含 batch):按驻留规则,只有**不在片上**的张量才经过片外带宽;
    /// 状态流量(`Tensors::s`)恒在片外。
    ///
    /// roofline 的横轴(算子强度 = FLOP / 片外字节)用它做分母 —— 驻留片上的激活
    /// 不过片外带宽,计入分母会让算子在图上「跑赢」屋顶线。Sync 没有张量,恒为 0。
    /// 逐张量取整字节再相加,与 `roofline::tensor_time` 的计时口径一致。
    /// 全部张量都按精度 `b` 换算(三个角色同一精度的薄封装,见 [`Self::offchip_bytes_with`])。
    pub fn offchip_bytes(&self, batch: u64, b: Bits) -> u64 {
        self.offchip_bytes_with(batch, &Formats::uniform(b))
    }

    /// 片外流量,w 张量按角色取格式:路由专家(`Op::Experts`)与 KV cache(`Op::Attn`)可以钉在
    /// checkpoint 的格式上(DeepSeek-V4.1-Flash:MXFP4 专家、FP4 KV),其余跟随所选精度。
    pub fn offchip_bytes_with(&self, batch: u64, f: &Formats) -> u64 {
        let res = match self {
            Op::Gemm { res, .. }
            | Op::Attn { res, .. }
            | Op::Gdn { res, .. }
            | Op::Experts { res, .. } => *res,
            Op::Sync { .. } => return 0,
        };
        let t = self.tensors(batch);
        let wf = self.weight_format(f);
        [
            (t.a, res.a_on, f.dense),
            (t.w, res.w_on, wf),
            (t.o, res.o_on, f.dense),
        ]
        .into_iter()
        .filter(|(_, on_chip, _)| !on_chip)
        .map(|(elems, _, fmt)| fmt.mem_bytes(elems))
        .fold(t.s, u64::saturating_add)
    }

    /// 路由专家可以使用独立的矩阵乘精度。注意力按激活精度计算。
    pub(crate) fn compute_format(&self, f: &Formats) -> Format {
        match self {
            Op::Experts { .. } => f.experts,
            _ => f.dense,
        }
    }

    /// 本算子的 w 张量所用的格式:`Experts` 看 `experts`、`Attn` 看 `kv`,其余(`Gemm` 的权重、`Gdn` 的 w 为 0)看 `dense`。
    pub(crate) fn weight_format(&self, f: &Formats) -> Format {
        match self {
            Op::Experts { .. } => f.experts,
            Op::Attn { .. } => f.kv,
            _ => f.dense,
        }
    }

    /// 总流量(字节,含 batch,不论驻留;`Tensors::total_bytes` 的按角色版本)。
    /// 三个角色同一精度时与 `Tensors::total_bytes` 逐位相同(元素先相加再取整一次),
    /// 否则 a / o 按 `dense`、w 按角色格式分别取整再相加,状态流量恒按字节。
    pub fn total_bytes_with(&self, batch: u64, f: &Formats) -> u64 {
        let t = self.tensors(batch);
        if f.is_uniform() {
            return t.total_bytes(f.dense.bits);
        }
        f.dense
            .mem_bytes(t.a)
            .saturating_add(self.weight_format(f).mem_bytes(t.w))
            .saturating_add(f.dense.mem_bytes(t.o))
            .saturating_add(t.s)
    }

    pub fn name(&self) -> &'static str {
        match self {
            Op::Gemm { name, .. }
            | Op::Attn { name, .. }
            | Op::Sync { name, .. }
            | Op::Gdn { name, .. }
            | Op::Experts { name, .. } => name,
        }
    }

    /// 算子类别。Attn / Gdn 恒为 Attention、Sync 恒为 Comm —— 类别由变体本身决定,
    /// 不可能与算子名对不上。
    pub fn category(&self) -> OpCategory {
        match self {
            Op::Gemm { cat, .. } => *cat,
            Op::Attn { .. } | Op::Gdn { .. } => OpCategory::Attention,
            Op::Sync { .. } => OpCategory::Comm,
            Op::Experts { .. } => OpCategory::FFN,
        }
    }
}

/// 一步之内被至少一个 token 命中的专家数(期望值,均匀且独立的路由):
/// `E × (1 − (1 − k/E)^tokens)`。tokens = 0 → 0;tokens = 1 → k;tokens 很大 → E。
///
/// 真实路由更倾斜(少数专家承担更多 token),命中的专家只会更少 —— 所以它是流量的**上界**。
fn active_experts(experts: u64, top_k: u64, tokens: u64) -> u64 {
    if experts == 0 || tokens == 0 {
        return 0;
    }
    let k = top_k.min(experts);
    // 指数很大时 (1 − k/E)^tokens 直接下溢为 0;这里提前返回,省掉 powi 的精度 / 开销问题
    if k == experts || tokens >= 10_000 {
        return experts;
    }
    let hit = 1.0 - (1.0 - k as f64 / experts as f64).powi(tokens as i32);
    (experts as f64 * hit).round() as u64
}

#[cfg(test)]
mod tests {
    use crate::ops::*;
    use crate::units::Bits;

    #[test]
    fn gemm_tensor_algebra() {
        // QKV prefill, Llama-3.1-8B, S=2048, B=1: m=6144, n=2048, k=4096
        let op = Op::Gemm {
            name: "QKV",
            m: 6144,
            n: 2048,
            k: 4096,
            res: Residency::ALL_OFF,
            cat: OpCategory::QKVO,
        };
        let t = op.tensors(1);
        assert_eq!(op.macs(1), 51_539_607_552);
        assert_eq!(op.macs(8), 8 * 51_539_607_552); // macs 随 batch 线性缩放
        assert_eq!(op.weight_elems(), 25_165_824); // 6144*4096,不含 batch
        assert_eq!(t.w_bytes(Bits::Bf16), 50_331_648);
        assert_eq!(t.total_bytes(Bits::Bf16), 92_274_688);
    }

    #[test]
    fn attn_tensor_algebra() {
        // h=32, m=8, n=8, d=64, hkv=8, batch=2, bf16=2B
        let op = Op::Attn {
            name: "Logit",
            kind: AttnKind::Logit,
            h: 32,
            m: 8,
            n: 8,
            d: 64,
            hkv: 8,
            kv_dim: 64,
            res: Residency::PREFILL_LOGIT,
        };
        assert_eq!(op.macs(2), 262_144); // 2*32*8*8*64
                                         // K 张量 (B, Hkv, N, D) = 2*8*8*64 元素 × 2B
        assert_eq!(op.tensors(2).w_bytes(Bits::Bf16), 16_384);
        // o = score 矩阵 (B, H, M, N) = 2*32*8*8 × 2B
        assert_eq!(op.tensors(2).o_bytes(Bits::Bf16), 8_192);
        // Attend: a = score 矩阵 (B, H, M, N); o = (B, H, M, D)
        let at = Op::Attn {
            name: "Attend",
            kind: AttnKind::Attend,
            h: 32,
            m: 8,
            n: 8,
            d: 64,
            hkv: 8,
            kv_dim: 64,
            res: Residency::PREFILL_ATTEND,
        };
        assert_eq!(at.tensors(2).a_bytes(Bits::Bf16), 8_192);
        assert_eq!(at.tensors(2).o_bytes(Bits::Bf16), 65_536);
        // KV 元素数随 batch 缩放:2*8*8*64 与 8*8*64(元素数,×2B 后即 16_384/8_192 字节)
        assert_eq!(op.kv_elems(2), 8_192);
        assert_eq!(op.kv_elems(1), 4_096);
    }

    /// MLA 吸收形态(GLM-5.3 的一层,decode 一步,2048 个被选 token):`Logit` 的 d = 512 + 64、
    /// `Attend` 的 d = 512,都是 hkv = 1。潜在向量只在 `Logit` 里读一次;`Attend` 复用它:
    /// 片外流量为 0、不计 KV,但 w 张量仍计入总流量。
    #[test]
    fn mla_absorbed_attention_reads_the_latent_once() {
        let logit = Op::Attn {
            name: "Logit Pre",
            kind: AttnKind::Logit,
            h: 64,
            m: 1,
            n: 2048,
            d: 576,
            hkv: 1,
            kv_dim: 576,
            res: Residency::DECODE,
        };
        let attend = Op::Attn {
            name: "Attend Pre",
            kind: AttnKind::Attend,
            h: 64,
            m: 1,
            n: 2048,
            d: 512,
            hkv: 1,
            kv_dim: 512,
            res: Residency::DECODE_KV_ONCHIP,
        };
        // MACs:64 头 × 2048 token × (576 / 512)
        assert_eq!(logit.macs(1), 64 * 2048 * 576);
        assert_eq!(attend.macs(1), 64 * 2048 * 512);
        // w:每个被选 token 一份 576 维潜在向量(Attend 的张量形状仍是 n × 512)
        assert_eq!(logit.tensors(1).w_bytes(Bits::Bf16), 2048 * 576 * 2);
        assert_eq!(attend.tensors(1).w_bytes(Bits::Bf16), 2048 * 512 * 2);
        // decode 的 Logit:q 在片上,只有潜在向量出片外
        assert_eq!(
            logit.offchip_bytes(1, Bits::Bf16),
            logit.tensors(1).w_bytes(Bits::Bf16)
        );
        // Attend:全部在片上,不出片外
        assert_eq!(attend.offchip_bytes(1, Bits::Bf16), 0);
        // KV 统计只认片外读到的:Logit 贡献 2048 × 576,Attend 复用不重复计
        assert_eq!(logit.kv_elems(1), 2048 * 576);
        assert_eq!(attend.kv_elems(1), 0);
        // 总流量(不论驻留)仍含 Attend 的 w
        let t = attend.tensors(1);
        assert_eq!(
            t.total_bytes(Bits::Bf16),
            (64 * 2048 + 2048 * 512 + 64 * 512) * 2
        );
        // prefill 形态:Attend 只有输出出片外
        let pre = Op::Attn {
            name: "Attend",
            kind: AttnKind::Attend,
            h: 64,
            m: 8192,
            n: 2048,
            d: 512,
            hkv: 1,
            kv_dim: 512,
            res: Residency::PREFILL_ATTEND_KV_ONCHIP,
        };
        let tp = pre.tensors(1);
        assert_eq!(pre.offchip_bytes(1, Bits::Bf16), tp.o_bytes(Bits::Bf16));
        assert_eq!(pre.kv_elems(1), 0);
    }

    #[test]
    fn sync_comm_elems() {
        let op = Op::Sync {
            name: "MHA AR",
            coll: Collective::AllReduce,
            elems: 2048 * 4096,
            nodes: 8,
        };
        assert_eq!(op.macs(1), 0);
        assert_eq!(op.tensors(1).total_bytes(Bits::Bf16), 0); // Sync 无张量
    }

    /// sub-byte 精度下张量字节数不得归零(曾经的阻塞级 bug)。
    #[test]
    fn sub_byte_tensor_bytes_are_nonzero() {
        let op = Op::Gemm {
            name: "QKV",
            m: 6144,
            n: 2048,
            k: 4096,
            res: Residency::ALL_OFF,
            cat: OpCategory::QKVO,
        };
        let t = op.tensors(1);
        assert_eq!(t.w_bytes(Bits::Int4), 6144 * 4096 / 2);
        assert_eq!(t.w_bytes(Bits::Int2), 6144 * 4096 / 4);
        assert!(t.total_bytes(Bits::Int4) > 0);
    }

    /// 片外流量:按驻留规则,只有**不在片上**的张量才出芯片(权重恒在片外)。
    /// roofline 的横轴(算子强度)必须用它做分母 —— 驻留片上的激活不过片外带宽。
    #[test]
    fn offchip_bytes_follow_residency() {
        let gemm = |res: Residency| Op::Gemm {
            name: "QKV",
            m: 6144,
            n: 1,
            k: 4096,
            res,
            cat: OpCategory::QKVO,
        };
        // 全片外:片外流量 == 总流量
        assert_eq!(
            gemm(Residency::ALL_OFF).offchip_bytes(1, Bits::Bf16),
            gemm(Residency::ALL_OFF).tensors(1).total_bytes(Bits::Bf16)
        );
        // decode(a、o 在片上):只有 w 出芯片
        assert_eq!(
            gemm(Residency::DECODE).offchip_bytes(1, Bits::Bf16),
            gemm(Residency::DECODE).tensors(1).w_bytes(Bits::Bf16)
        );
        // a_on 单独生效:只剩 w + o 出芯片
        let a_on = Residency {
            a_on: true,
            w_on: false,
            o_on: false,
        };
        assert_eq!(
            gemm(a_on).offchip_bytes(1, Bits::Bf16),
            gemm(a_on).tensors(1).w_bytes(Bits::Bf16) + gemm(a_on).tensors(1).o_bytes(Bits::Bf16)
        );
        // prefill Logit:仅 o(分数矩阵)在片上 → a + w 出芯片
        let logit = Op::Attn {
            name: "Logit",
            kind: AttnKind::Logit,
            h: 32,
            m: 8,
            n: 8,
            d: 64,
            hkv: 8,
            kv_dim: 64,
            res: Residency::PREFILL_LOGIT,
        };
        let lt = logit.tensors(2);
        assert_eq!(
            logit.offchip_bytes(2, Bits::Bf16),
            lt.a_bytes(Bits::Bf16) + lt.w_bytes(Bits::Bf16)
        );
        // prefill Attend:仅 a 在片上 → w + o 出芯片
        let attend = Op::Attn {
            name: "Attend",
            kind: AttnKind::Attend,
            h: 32,
            m: 8,
            n: 8,
            d: 64,
            hkv: 8,
            kv_dim: 64,
            res: Residency::PREFILL_ATTEND,
        };
        let at = attend.tensors(2);
        assert_eq!(
            attend.offchip_bytes(2, Bits::Bf16),
            at.w_bytes(Bits::Bf16) + at.o_bytes(Bits::Bf16)
        );
        // Sync 没有张量:片外流量恒为 0
        let sync = Op::Sync {
            name: "MHA AR",
            coll: Collective::AllReduce,
            elems: 4096,
            nodes: 8,
        };
        assert_eq!(sync.offchip_bytes(4, Bits::Bf16), 0);
        // sub-byte 精度不得归零(整字节四舍五入)
        assert_eq!(
            gemm(Residency::DECODE).offchip_bytes(1, Bits::Int4),
            6144 * 4096 / 2
        );
    }

    /// 类别由变体决定,不可能与算子名对不上。
    #[test]
    fn category_is_structural() {
        let gemm = Op::Gemm {
            name: "down",
            m: 1,
            n: 1,
            k: 1,
            res: Residency::ALL_OFF,
            cat: OpCategory::FFN,
        };
        assert_eq!(gemm.category(), OpCategory::FFN);
        let attn = Op::Attn {
            name: "Attend",
            kind: AttnKind::Attend,
            h: 1,
            m: 1,
            n: 1,
            d: 1,
            hkv: 1,
            kv_dim: 1,
            res: Residency::PREFILL_ATTEND,
        };
        assert_eq!(attn.category(), OpCategory::Attention);
        let sync = Op::Sync {
            name: "MHA AR",
            coll: Collective::AllReduce,
            elems: 1,
            nodes: 2,
        };
        assert_eq!(sync.category(), OpCategory::Comm);
    }

    /// 裸乘在 release 下会静默回绕;饱和后至少不会产出「看似正常」的错误数。
    #[test]
    fn arithmetic_saturates_instead_of_wrapping() {
        let op = Op::Gemm {
            name: "QKV",
            m: u64::MAX,
            n: 2,
            k: 2,
            res: Residency::ALL_OFF,
            cat: OpCategory::QKVO,
        };
        assert_eq!(op.macs(1), u64::MAX);
        assert_eq!(op.weight_elems(), u64::MAX);
    }

    /// 钉死格式的字节:`Experts` 的 w 按 experts、`Attn` 的 w 按 kv,其余张量按 dense;
    /// 三个角色同一精度时 `total_bytes_with` / `offchip_bytes_with` 与原版逐位相同。
    #[test]
    fn bytes_with_pinned_formats() {
        let pinned = Formats {
            dense: Format::plain(Bits::Fp8),
            experts: Format::mx(Bits::Fp4),
            kv: Format {
                bits: Bits::Fp4,
                scale_block: 16,
            },
        };
        let e = Op::Experts {
            name: "experts",
            experts: 384,
            top_k: 6,
            dim: 2304,
            d: 5120,
            n: 1,
            res: Residency::DECODE,
        };
        let t = e.tensors(1);
        assert_eq!(
            e.total_bytes_with(1, &pinned),
            t.a + Format::mx(Bits::Fp4).mem_bytes(t.w) + t.o
        );
        // DECODE:a / o 在片上,只有权重出片外
        assert_eq!(
            e.offchip_bytes_with(1, &pinned),
            Format::mx(Bits::Fp4).mem_bytes(t.w)
        );
        let g = Op::Gemm {
            name: "QKV",
            m: 6144,
            n: 1,
            k: 4096,
            res: Residency::DECODE,
            cat: OpCategory::QKVO,
        };
        assert_eq!(
            g.total_bytes_with(1, &pinned),
            g.tensors(1).total_bytes(Bits::Fp8)
        );
        let a = Op::Attn {
            name: "Logit Pre",
            kind: AttnKind::Logit,
            h: 64,
            m: 1,
            n: 2048,
            d: 512,
            hkv: 1,
            kv_dim: 512,
            res: Residency::DECODE,
        };
        assert_eq!(
            a.offchip_bytes_with(1, &pinned),
            pinned.kv.mem_bytes(2048 * 512)
        );
        for bits in [Bits::Bf16, Bits::Fp8, Bits::Fp4] {
            for op in [&e, &g, &a] {
                assert_eq!(
                    op.total_bytes_with(3, &Formats::uniform(bits)),
                    op.tensors(3).total_bytes(bits)
                );
                assert_eq!(
                    op.offchip_bytes_with(3, &Formats::uniform(bits)),
                    op.offchip_bytes(3, bits)
                );
            }
        }
    }

    /// Qwen3.8-27B 的线性注意力层(TP=1):Hv=48、Dk=Dv=128、卷积通道 2·16·128 + 48·128 = 10,240、核宽 4、fp32 状态。
    fn gdn(m: u64, res: Residency) -> Op {
        Op::Gdn {
            name: "GDN core",
            hv: 48,
            dk: 128,
            dv: 128,
            m,
            chunk: 64,
            conv_channels: 10_240,
            conv_kernel: 4,
            state_elem_bytes: 4,
            res,
        }
    }

    /// GDN decode(每步 1 token):每头 MACs = 3·Dk + 2·Dv + 3·Dk·Dv = 49,792;
    /// 状态读 + 写 = 48 头 × 128 × 128 × 4 B × 2 = 6,291,456 B,恒在片外。
    #[test]
    fn gdn_decode_state_traffic_dominates() {
        let op = gdn(1, Residency::DECODE);
        // 卷积:1 token × 10,240 通道 × 核宽 4 = 40,960;48 × 49,792 + 40,960 = 2,430,976
        assert_eq!(48 * (3 * 128 + 2 * 128 + 3 * 128 * 128), 49_792 * 48);
        assert_eq!(op.macs(1), 2_430_976);
        assert_eq!(op.macs(8), 8 * 2_430_976);
        let t = op.tensors(1);
        assert_eq!(t.s, 6_291_456);
        assert_eq!(t.w, 0); // 状态不是权重
                            // 片外 = 状态 + 卷积窗口(a 在片上)+ 0 … 驻留只管 a/o,状态恒出芯片
        assert_eq!(op.offchip_bytes(1, Bits::Bf16), t.s);
        // ALL_OFF 时激活也出芯片
        let off = gdn(1, Residency::ALL_OFF);
        assert_eq!(
            off.offchip_bytes(1, Bits::Bf16),
            t.s + t.a_bytes(Bits::Bf16) + t.o_bytes(Bits::Bf16)
        );
        assert_eq!(
            off.tensors(1).total_bytes(Bits::Bf16),
            t.s + t.a_bytes(Bits::Bf16) + t.o_bytes(Bits::Bf16)
        );
        // 状态字节不随精度缩放:fp32 状态在 int4 模型里仍是 4 B/元素
        assert_eq!(op.tensors(1).s, op.offchip_bytes(1, Bits::Int4));
        assert_eq!(op.weight_elems(), 0);
        assert_eq!(op.kv_elems(1), 0);
        assert_eq!(op.category(), OpCategory::Attention);
        assert_eq!(op.name(), "GDN core");
    }

    /// GDN prefill(分块 C=64):每 token 每头 MACs = c·(3Dk + 2Dv) + 3·Dk·Dv + c²/6,
    /// c = min(S, C);状态每块读 + 写一次 → ⌈S/C⌉ 次。
    #[test]
    fn gdn_prefill_is_chunked() {
        let s = 2048u64;
        let op = gdn(s, Residency::ALL_OFF);
        let per_head = 64 * (3 * 128 + 2 * 128) + 3 * 128 * 128 + 64 * 64 / 6;
        assert_eq!(per_head, 90_794);
        assert_eq!(op.macs(1), 48 * s * per_head + s * 10_240 * 4);
        // 2048 / 64 = 32 块:状态流量是 decode 的 32 倍
        assert_eq!(op.tensors(1).s, 32 * 6_291_456);
        assert_eq!(op.tensors(3).s, 3 * 32 * 6_291_456);
        // 短序列(不足一块)只读写一次;c 退化为 S
        let short = gdn(10, Residency::ALL_OFF);
        assert_eq!(short.tensors(1).s, 6_291_456);
        let per_head_short = 10 * (3 * 128 + 2 * 128) + 3 * 128 * 128 + 10 * 10 / 6;
        assert_eq!(per_head_short, 55_568);
        assert_eq!(short.macs(1), 48 * 10 * per_head_short + 10 * 10_240 * 4);
        // 输入:q/k/v/z 激活 + 卷积窗口(核宽 − 1 个 token 的 q/k/v);输出 = Hv·Dv
        let t = op.tensors(2);
        assert_eq!(t.a, 2 * (2048 * (10_240 + 48 * 128) + 3 * 10_240));
        assert_eq!(t.o, 2 * 2048 * 48 * 128);
    }

    /// Qwen4-35B-A3B 的一层路由专家:E=256、k=8、Dm=512、D=2048。
    fn experts(n: u64, res: Residency) -> Op {
        Op::Experts {
            name: "experts",
            experts: 256,
            top_k: 8,
            dim: 512,
            d: 2048,
            n,
            res,
        }
    }

    /// 路由专家:常驻权重是全部专家,decode 一步只读命中的 k 个(均匀路由期望)。
    #[test]
    fn experts_read_only_active_experts() {
        let op = experts(1, Residency::DECODE);
        // 常驻:256 × 3 × 512 × 2048 = 805,306,368(权重统计用)
        assert_eq!(op.weight_elems(), 805_306_368);
        // batch 1:恰好 8 个专家 × 3 × 512 × 2048 = 25,165,824 MAC / 元素
        assert_eq!(op.macs(1), 25_165_824);
        let t = op.tensors(1);
        assert_eq!(t.w, 25_165_824);
        assert_eq!(t.a, 8 * 2048);
        assert_eq!(t.o, 8 * 2048);
        // decode:只有 w 出芯片(激活在片上);状态为 0
        assert_eq!(op.offchip_bytes(1, Bits::Bf16), t.w_bytes(Bits::Bf16));
        assert_eq!(t.s, 0);
        // batch 增大:命中的专家数按 E·(1 − (1 − k/E)^B) 上升,逐步逼近 E
        for (b, active) in [(2u64, 16u64), (8, 57), (32, 163), (128, 252), (256, 256)] {
            assert_eq!(op.tensors(b).w, active * 3 * 512 * 2048, "batch {b}");
            assert_eq!(
                op.macs(b),
                b * 25_165_824,
                "MACs 随 batch 线性,与命中数无关"
            );
        }
        // prefill(整段 2048 token):全部专家各读一遍,MACs = S × k × 3·Dm·D
        let pre = experts(2048, Residency::ALL_OFF);
        assert_eq!(pre.tensors(1).w, 805_306_368);
        assert_eq!(pre.macs(1), 2048 * 8 * 3 * 512 * 2048);
        // prefill 全片外:激活(读入 + 写出)也出芯片
        let tp = pre.tensors(2);
        assert_eq!(pre.offchip_bytes(2, Bits::Bf16), tp.total_bytes(Bits::Bf16));
        assert_eq!(pre.kv_elems(4), 0);
        assert_eq!(pre.state_bytes(1, Bits::Bf16), 0);
        assert_eq!(pre.category(), OpCategory::FFN);
        assert_eq!(pre.name(), "experts");
        // TP 分片中间维(Dm′ = 64):常驻权重与 MACs 都按 1/8
        let sharded = Op::Experts {
            name: "experts",
            experts: 256,
            top_k: 8,
            dim: 64,
            d: 2048,
            n: 1,
            res: Residency::DECODE,
        };
        assert_eq!(sharded.weight_elems(), 805_306_368 / 8);
        assert_eq!(sharded.macs(1), 25_165_824 / 8);
        // 饱和不回绕
        let absurd = Op::Experts {
            experts: u64::MAX,
            top_k: u64::MAX,
            dim: u64::MAX,
            d: u64::MAX,
            n: u64::MAX,
            res: Residency::DECODE,
            name: "experts",
        };
        assert_eq!(absurd.weight_elems(), u64::MAX);
        assert_eq!(absurd.macs(1), u64::MAX);
        assert_eq!(absurd.tensors(1).w, u64::MAX);
    }

    /// 常驻状态(decode 口径):状态矩阵 fp32 + 卷积窗口(按模型精度)。
    #[test]
    fn gdn_resident_state_bytes() {
        let op = gdn(1, Residency::DECODE);
        // 48 × 128 × 128 × 4 = 3,145,728;卷积窗口 3 × 10,240 × 2 B = 61,440
        assert_eq!(op.state_bytes(1, Bits::Bf16), 3_145_728 + 61_440);
        assert_eq!(op.state_bytes(4, Bits::Bf16), 4 * (3_145_728 + 61_440));
        // 卷积窗口随精度缩放,状态矩阵不缩放
        assert_eq!(op.state_bytes(1, Bits::Int4), 3_145_728 + 15_360);
        // 其他算子没有常驻状态
        assert_eq!(gdn(1, Residency::DECODE).weight_elems(), 0);
        let gemm = Op::Gemm {
            name: "QKV",
            m: 1,
            n: 1,
            k: 1,
            res: Residency::ALL_OFF,
            cat: OpCategory::QKVO,
        };
        assert_eq!(gemm.state_bytes(1, Bits::Bf16), 0);
    }
}
