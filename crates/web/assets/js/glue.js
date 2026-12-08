// ECharts 与 Leptos/WASM 的薄胶水:全局持有实例,按 id 增量更新
(function () {
// ECharts option 经 JSON 序列化,无法携带函数;"fn:NAME" 字符串在 setOption 前
// 替换为注册表中的真函数(Task 12 起用于 log 轴刻度格式化,Task 13 可复用)
const FNS = {
  // SI 前缀格式化 log 轴刻度:1e15 → "1P",3.2e8 → "320M",非整值保留 3 位
  logTick: (v) => {
    if (v <= 0 || !isFinite(v)) return String(v);
    const units = ["", "K", "M", "G", "T", "P", "E"];
    // +1e-9 防 10^15/3=4.999… 浮点误差把 1P 格式化成 1.00e+3T
    const e = Math.floor(Math.log10(v) / 3 + 1e-9);
    if (e < 0 || e >= units.length) return v.toExponential(1);
    const m = v / Math.pow(10, 3 * e);
    return (Number.isInteger(m) ? m : m.toPrecision(3)) + units[e];
  },
  // 千分位整数(Task 13:y 轴 ms / x 轴 token 数)
  commaTick: (v) => Number(v).toLocaleString("en-US"),
  // 千分位 + 最多 2 位小数,去掉尾零:88.00 → "88",0.2 → "0.2",1024 → "1,024"。
  // GiB 量程的刻度用它:整数量程不显示 ".00" 噪声,小容量(自定义系统)仍保留小数。
  numTick: (v) =>
    Number(Array.isArray(v) ? v[1] : v).toLocaleString("en-US", {
      maximumFractionDigits: 2,
    }),
  // log 轴刻度:只在 10^k 上出标签。轴上界取 1-2-5 留余量后(如 2P / 20K),
  // 末端那个非 decade 刻度会和相邻的 1P / 10K 挤在一起,读起来像两个刻度(实测)。
  // tooltip 仍用 logTick(那里要的是真实数值的可读形式)。
  logAxisTick: (v) => {
    const l = Math.log10(v);
    return Math.abs(l - Math.round(l)) < 1e-6 ? FNS.logTick(v) : "";
  },
  // 千分位 + 2 位小数(GiB 数值)。折线系列的数据是 [x, y],item 触发时可能整个数组传进来,
  // 直接 Number(数组) 会得到 NaN —— 取 y。
  comma2: (v) =>
    Number(Array.isArray(v) ? v[1] : v).toLocaleString("en-US", {
      minimumFractionDigits: 2,
      maximumFractionDigits: 2,
    }),
  // 堆叠柱 tooltip(axis trigger):各类 ms 与占柱内百分比
  brkTip: (params) => {
    if (!Array.isArray(params) || params.length === 0) return "";
    const total = params.reduce((s, p) => s + (p.value || 0), 0);
    const head = params[0].axisValueLabel || params[0].name;
    const lines = params
      .filter((p) => p.value > 0)
      .map((p) => {
        const pct = total > 0 ? ((p.value / total) * 100).toFixed(1) : "0";
        const ms = p.value.toLocaleString("en-US", { maximumFractionDigits: 2 });
        return p.marker + " " + p.seriesName + ": " + ms + " ms (" + pct + "%)";
      });
    const tot = total.toLocaleString("en-US", { maximumFractionDigits: 2 });
    return "<b>" + head + "</b><br>" + lines.join("<br>") + "<br>合计: " + tot + " ms";
  },
  // KV 增长当前工作点 tooltip(params 为单点 [ctx, GiB])
  kvCurTip: (p) => {
    const v = p && p.value;
    if (!Array.isArray(v)) return "";
    return (
      "<b>当前工作点</b><br>ctx = " +
      Number(v[0]).toLocaleString("en-US") +
      " token<br>每卡需求 " +
      Number(v[1]).toLocaleString("en-US", { maximumFractionDigits: 2 }) +
      " GiB"
    );
  },
  // 屋顶线 tooltip:数据是 [强度, 可达吞吐],按散点同样的口径给出单位
  roofTip: (p) => {
    const v = p && p.value;
    if (!Array.isArray(v)) return "";
    return (
      "<b>屋顶线</b><br>强度 " + FNS.logTick(v[0]) + " FLOP/B(片外)<br>可达 " + FNS.logTick(v[1]) + " FLOP/s"
    );
  },
  // roofline 散点 tooltip:原样输出数据项的 name(已是 HTML,含 <br/> 分行)。
  // ECharts 的字符串模板 "{b}" 会对值做 HTML 转义,<br/> 会被显示成字面文本。
  // name 全部由 Rust 侧用固定文案拼出,不含用户输入。
  nameTip: (p) => (p && p.name != null ? String(p.name) : ""),
};

// 深色主题默认值:Rust 侧 option 只写系列色,文字/轴线基色在这里统一注入。
// applyDefaults(base, o):叶子以 o 为准,o 未指定的键由 base 补齐。
// 字体与 style.css 同体系:轴刻度/数字等宽,图例与轴名走 Plex Sans(标签)。
// 文字色与字体栈必须与 style.css 的令牌同步(--text / --text-dim / --text-faint /
// --border-strong / --font-body / --font-mono):canvas 里的字 CSS 管不到。
// C_FAINT 曾漂成 #5c6675,在面板底色上只有 3.1:1,低于 12px 小字的 4.5:1。
const C_TEXT = "#e8ebf2";
const C_MUTE = "#9aa4b6";
const C_FAINT = "#7d8899";
const C_LINE = "#3a4254";
const F_SANS = '"IBM Plex Sans", -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif';
// 中文标签(轴名、图例)也走等宽栈,必须带 CJK 回退,否则落到系统默认等宽字体
const F_MONO = '"IBM Plex Mono", ui-monospace, "SF Mono", Menlo, "PingFang SC", "Microsoft YaHei", monospace';
const DARK_BASE = {
  backgroundColor: "transparent",
  // ECharts 默认 aria.label.enabled = true,会把自动生成的描述写到容器的 aria-label 上,
  // 覆盖 Rust 侧手写的可访问名称(EChart 组件的 label 属性)。关掉它,读屏器读手写的那条。
  aria: { label: { enabled: false } },
  textStyle: { color: C_MUTE, fontFamily: F_SANS },
  // 图例是标签(中英混排):走 Plex Sans,与 HTML 面板头的标签同一款字
  legend: { textStyle: { color: C_MUTE, fontFamily: F_SANS } },
  xAxis: {
    axisLabel: { color: C_MUTE, fontFamily: F_MONO },
    axisLine: { lineStyle: { color: C_LINE } },
    axisTick: { lineStyle: { color: C_LINE } },
    // 轴名是标签(「算子强度 (FLOP / 片外 Byte)」):走 Plex Sans
    nameTextStyle: { color: C_FAINT, fontFamily: F_SANS },
    splitLine: { lineStyle: { color: "#222734" } },
  },
  yAxis: {
    axisLabel: { color: C_MUTE, fontFamily: F_MONO },
    axisLine: { lineStyle: { color: C_LINE } },
    axisTick: { lineStyle: { color: C_LINE } },
    nameTextStyle: { color: C_FAINT, fontFamily: F_SANS },
    splitLine: { lineStyle: { color: "#222734" } },
  },
};

// 打印用的浅色默认值,键结构与 DARK_BASE 一致。
// 图表是 canvas:里面的文字颜色由这里注入,CSS 的 @media print 管不到 canvas 内部 ——
// 只把面板底色改成白色,得到的是白底浅字(标题在纸面上几乎看不见)。
const P_TEXT = "#111418";
const P_MUTE = "#4a5261";
const P_FAINT = "#6b7280";
const P_LINE = "#9aa3b2";
const LIGHT_BASE = {
  animation: false, // 打印快照不应截到柱子「长到一半」的动画帧
  // 打印用不透明白底:透明 canvas 在导出 PDF 时有合成风险(透明区可能被涂黑)
  backgroundColor: "#ffffff",
  textStyle: { color: P_TEXT, fontFamily: F_SANS },
  legend: { textStyle: { color: P_MUTE, fontFamily: F_SANS } },
  xAxis: {
    axisLabel: { color: P_MUTE, fontFamily: F_MONO },
    axisLine: { lineStyle: { color: P_LINE } },
    axisTick: { lineStyle: { color: P_LINE } },
    nameTextStyle: { color: P_FAINT, fontFamily: F_SANS },
    splitLine: { lineStyle: { color: "#e3e6ec" } },
  },
  yAxis: {
    axisLabel: { color: P_MUTE, fontFamily: F_MONO },
    axisLine: { lineStyle: { color: P_LINE } },
    axisTick: { lineStyle: { color: P_LINE } },
    nameTextStyle: { color: P_FAINT, fontFamily: F_SANS },
    splitLine: { lineStyle: { color: "#e3e6ec" } },
  },
};

// 叶子以 o 为准,o 未指定的键由 base 补齐。
// 数组逐项处理:多轴图的 xAxis/yAxis 是数组,不展开的话这些轴拿不到主题色。
function applyDefaults(base, o) {
  // base 的叶子是原始值而 o 是对象 / 数组时,下面的 `k in base` 会抛 TypeError
  if (base === null || typeof base !== "object") return o;
  if (Array.isArray(o)) return o.map((item) => applyDefaults(base, item));
  if (o === null || typeof o !== "object") return o;
  const r = {};
  for (const k in o) r[k] = k in base ? applyDefaults(base[k], o[k]) : o[k];
  for (const k in base) if (!(k in r)) r[k] = base[k];
  return r;
}

function withMotion(option) {
  if (REDUCED_MOTION) option.animation = false;
  return option;
}

// 主题具名色:Rust 侧写 "theme:NAME",由 hydrate 按当前主题替换。
// canvas 里的字与底色 CSS 管不到,需要跟随主题的东西(标签底色、描边)必须走这里,
// 不能在 option 里写死深色值 —— 打印时面板是白底,写死的深色会变成一块黑斑。
const THEME_COLORS = {
  // roof:屋顶线的颜色。深色画布上要偏亮才读得清,白纸上同一条线会太淡,两边各给一档
  dark: { panel: "#12151d", text: "#e8ebf2", roof: "#9aa4b6" },
  light: { panel: "#ffffff", text: "#111418", roof: "#6b7280" },
};
const themeColors = () => (printMode ? THEME_COLORS.light : THEME_COLORS.dark);

function hydrate(o, colors) {
  if (typeof o === "string") {
    if (o.startsWith("fn:")) return FNS[o.slice(3)] || o;
    if (o.startsWith("theme:")) {
      const k = o.slice(6);
      return k in colors ? colors[k] : o;
    }
  }
  if (Array.isArray(o)) return o.map((item) => hydrate(item, colors));
  if (o && typeof o === "object") {
    const r = {};
    for (const k in o) r[k] = hydrate(o[k], colors);
    return r;
  }
  return o;
}


  // 每个图表最近一次收到的**原始** option(尚未 hydrate、尚未补默认值)。
  // 换主题(打印)时按新基色重放。ECharts 拿到的永远是 hydrate 生成的新对象,
  // 这里的副本不会被 ECharts 改动。
  const LAST_RAW = new Map();
  let printMode = false;
  const themeBase = () => (printMode ? LIGHT_BASE : DARK_BASE);
  // 用户开了「减少动效」:柱子生长、气泡扩散这类 canvas 动画一并关掉
  // (style.css 的 prefers-reduced-motion 规则管不到 canvas 内部)
  const REDUCED_MOTION =
    typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches;
  // 入场动画只在首屏演一次(见 style.css 的 html:not(.booted)):从**第一张图挂载**起算,
  // 再等入场序列演完(卡片 0.45s + 最大延迟 0.18s,面板 0.5s + 0.2s)加一点余量。
  // 以前是从本脚本加载起算 700ms —— WASM 下载/编译/挂载都算在这 700ms 里,
  // 机器慢一点 booted 会赶在首屏渲染之前就加上,入场动画整段被跳过。
  const BOOT_DELAY_MS = 900;
  let bootTimer = null;
  function scheduleBoot() {
    if (bootTimer !== null) return;
    bootTimer = setTimeout(() => {
      document.documentElement.classList.add("booted");
      bootTimer = null;
    }, BOOT_DELAY_MS);
  }

  function getChart(id) {
    if (typeof echarts === "undefined") {
      console.error("rfChart: echarts 未加载(echarts.min.js 应在 glue.js 之前引入)");
      return null;
    }
    const el = document.getElementById(id);
    if (!el) return null;
    return echarts.getInstanceByDom(el);
  }

  // 容器尺寸变化 → 图表自适应。窗口 resize 之外的情形(打印布局切换、打印结束回到
  // 屏幕布局、侧栏折叠)不会触发 window 的 resize 事件,靠 ResizeObserver 兜底;
  // canvas 的尺寸由 ECharts 写死在像素上,不跟随 CSS 宽度。
  const resizeObserver =
    typeof ResizeObserver === "function"
      ? new ResizeObserver((entries) => {
          if (typeof echarts === "undefined") return;
          for (const entry of entries) {
            if (entry.contentRect.width <= 0) continue;
            const chart = echarts.getInstanceByDom(entry.target);
            if (chart) chart.resize();
          }
        })
      : null;

  // 用指定基色重放某图表当前的 option(不换数据)。返回该图表实例;无需重放时为 null。
  function replay(id, base) {
    const raw = LAST_RAW.get(id);
    if (!raw) return null;
    const chart = getChart(id);
    if (!chart) return null;
    const option = applyDefaults(base, hydrate(raw, themeColors()));
    // 重放不做动画:打印快照不该截到「长到一半」的柱子;切回深色也没必要再演一遍入场动画
    option.animation = false;
    chart.setOption(option, true);
    // 打印布局与屏幕布局宽度不同(侧栏隐藏、内容区变宽):重放时顺带贴合当前容器
    chart.resize();
    return chart;
  }

  window.rfChartInit = (id, option) => {
    if (typeof echarts === "undefined") {
      console.error("rfChart: echarts 未加载,跳过 init(" + id + ")");
      return false;
    }
    const el = document.getElementById(id);
    if (!el) {
      console.error("rfChart: 找不到元素 #" + id);
      return false;
    }
    LAST_RAW.set(id, option);
    const chart = echarts.getInstanceByDom(el) || echarts.init(el);
    if (resizeObserver) resizeObserver.observe(el);
    chart.setOption(withMotion(applyDefaults(themeBase(), hydrate(option, themeColors()))));
    scheduleBoot();
    return true;
  };

  window.rfChartUpdate = (id, option) => {
    LAST_RAW.set(id, option);
    const chart = getChart(id);
    if (chart) {
      chart.setOption(withMotion(applyDefaults(themeBase(), hydrate(option, themeColors()))), true);
      return true;
    }
    return false;
  };

  window.rfChartResize = (id) => {
    const chart = getChart(id);
    if (!chart) return false;
    chart.resize();
    return true;
  };

  window.rfChartClear = (id) => {
    // 已清空的图表不该在下次换主题时被旧 option 复活
    LAST_RAW.delete(id);
    const chart = getChart(id);
    if (chart) chart.clear();
    // 首屏就是出错态(参数无效)时没有 init 可挂,入场动画的收尾从这里起算
    scheduleBoot();
    return true;
  };

  window.rfChartDispose = (id) => {
    LAST_RAW.delete(id);
    const chart = getChart(id);
    const el = chart && chart.getDom();
    if (el && resizeObserver) resizeObserver.unobserve(el);
    if (chart) chart.dispose();
    return true;
  };

  // 打印:切浅色 / 切回深色。
  //
  // setOption 之后要立刻落帧:打印快照就发生在这些处理函数返回之后,等 rAF 就来不及了。
  //
  // 挂三个钩子,不按「模式没变就跳过」短路 —— 媒体切换与布局更新在各浏览器/各打印路径里
  // 的先后顺序并不一致,每次触发都重放一遍、顺带贴合容器,谁先拿到正确的布局谁生效:
  //   - beforeprint / afterprint:负责换色。实测 Chromium 的打印管线里,beforeprint 触发时
  //     布局还是屏幕布局,在这里 resize 是空操作;
  //   - matchMedia('print') 的 change:在快照之前触发,此时布局已是打印布局,宽度在这里贴合;
  //   - ResizeObserver:回到屏幕后的兜底。
  function setPrintMode(on) {
    printMode = on;
    for (const id of Array.from(LAST_RAW.keys())) {
      const chart = replay(id, themeBase());
      if (!chart) continue;
      const zr = chart.getZr ? chart.getZr() : null;
      if (zr && typeof zr.flush === "function") zr.flush();
    }
  }
  window.addEventListener("beforeprint", () => setPrintMode(true));
  window.addEventListener("afterprint", () => setPrintMode(false));
  if (typeof matchMedia === "function") {
    const mq = matchMedia("print");
    const onPrintMediaChange = (e) => setPrintMode(e.matches);
    if (typeof mq.addEventListener === "function") {
      mq.addEventListener("change", onPrintMediaChange);
    } else if (typeof mq.addListener === "function") {
      mq.addListener(onPrintMediaChange); // 旧 Safari
    }
  }

  // 同步回退:textarea + execCommand。返回真实结果(非安全上下文下 navigator.clipboard 不存在)。
  const execCommandCopy = (text) => {
    try {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.top = "-1000px";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      try {
        ta.select();
        return document.execCommand("copy");
      } finally {
        document.body.removeChild(ta);
      }
    } catch (e) {
      console.error("rfCopyText: execCommand 回退失败", e);
      return false;
    }
  };

  // 复制纯文本到剪贴板,**真实结果**经 done(ok) 回调给 wasm 侧。
  //
  // 优先异步 Clipboard API(安全上下文);被拒绝、失败或不可用时回退到 execCommand。
  // ok 只在确实写入了(异步 Promise 兑现,或回退返回 true)时为 true ——
  // 之前这里是「已发起即返回 true」,写入被拒时按钮照样显示「已复制」。
  //
  // done 是 wasm 侧的一次性闭包(Closure::once_into_js),只能调用一次:settled 守卫。
  window.rfCopyText = (text, done) => {
    let settled = false;
    const settle = (ok) => {
      if (settled) return;
      settled = true;
      if (typeof done === "function") done(ok);
    };
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(
          () => settle(true),
          () => settle(execCommandCopy(text)),
        );
        return;
      }
    } catch (e) {
      /* 落到回退分支 */
    }
    settle(execCommandCopy(text));
  };
})();
