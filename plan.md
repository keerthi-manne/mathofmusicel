# Auris — 给听障用户的实时环境声感知 · UPAI-Hackdays 参赛计划

> **核心定位**：浏览器打开 → 授权麦克风 → 在设备端实时分类环境声（门铃 / 电话 / 烟雾报警 / 婴儿哭 / 敲门 / 有人叫名字 / 警笛 …），高危声（烟雾报警、警笛）强制全屏告警并升级，普通声以卡片+振动提示；用户可 5 秒录制自己的门铃/名字做**个性化迁移学习**，让模型认识"我家那扇门"。
>
> **不是**语音转文字、不是助听器替代品、不是给建议的聊天机器人；它回答的是：**听障用户独处时，房间里那个他听不到的声音，是什么、有多紧急、要不要立刻行动。**
>
> 比赛：[UPAI-Hackdays](https://upai-hackdays.devpost.com/)
> 性质：开放命题、新手友好、AI 必须有意义地参与（禁止只套个 chatbot API）
> 截止：**2026-09-10 17:30 IST = 北京时间 2026-09-10 20:00**（约 24 小时冲刺）
> 调研快照：2026-09-09，项目画廊**尚未公开**，无法看竞品（见第 2 节）
>
> **部署状态**：✅ 已部署到 https://georgefifth.github.io/auris/ （GitHub Pages + Actions 自动部署）
> **代码仓库**：https://github.com/Georgefifth/auris
> **Devpost 文案**：见 DEVPOST.md

---

## 0. 当前结论

1. **截止时间约 24 小时后。** 这是一份当夜到次日傍晚的冲刺作战计划。所有范围以"端到端跑通 + 录出 3 分钟演示 + 部署可访问 URL"为唯一标准。
2. **选这个方向的理由（回应前一轮筛选）：** 用户明确否决了——印度化包装、AI 掌控力弱的领域（医疗准确性、法律建议）、"自嗨式建议"、政府物流。Auris 落在 **AI 真正成熟的能力**（音频事件分类，YAMNet/AudioSet 已工业级）+ **真实可测量的安全影响**（听障用户独处时的环境感知）+ **做检测而非给建议** + **浏览器内端侧运行**（契合 Web app 优先，零后端零 API key，部署即静态站）。
3. **"有意义的 AI"如何满足规则第 3 条**（禁止只套 chatbot API）：Auris 的 AI 是**端侧音频分类 + 个性化迁移学习 + 校准决策**，不是 LLM 套壳。具体三层：
   - **基础分类**：TensorFlow.js 加载预训练 YAMNet（521 类 AudioSet），浏览器内实时推理；
   - **个性化迁移学习**：用户录 5 秒自定义声（自家门铃、自己名字），用 YAMNet 的 embedding 做最近邻/小样本分类，让模型认识"我家那扇门"——这是现有商业产品（多为硬件）的空白；
   - **校准决策层**：每类声设独立置信阈值 + 多帧去抖 + 高危优先级覆盖（烟雾报警低置信也告警，门铃需高置信），并在不确定时明确标"不确定"而非硬猜。
4. **差异化护城河**：现有听障声感知产品几乎都是**硬件 + 通用声库**（Braci、Sonic Alert 手表）；免费/浏览器/可个性化训练是空白。多数 hackathon 项目是文本或视觉，**音频+无障碍**本身稀缺，评审眼前一亮。
5. **官方评分六项**（Innovation & Creativity / Technical Implementation / Effective Use of AI / Real-World Impact / UX / Completeness & Demo Quality）。Auris 在 **Innovation**（个性化端侧迁移学习）、**Effective Use of AI**（端侧 ML 非套壳）、**Real-World Impact**（听障安全）、**Demo Quality**（戴降噪耳机模拟听障→声→全屏告警，视觉冲击强）四项天然占优；**Technical Implementation** 靠端侧推理+迁移学习+校准状态机拿分；**UX** 靠高危全屏覆盖+振动+历史时间线。
6. **MVP 只做一条可复现链路**：开页 → 授权麦克风 → 实时分类 → 命中预设声或自定义声 → 告警卡片/全屏 → 历史记录。不堆功能。

---

## 1. 官方需求与评分

### 1.1 参赛硬性要求（来自 Overview + Rules）

- **AI/ML 必须有意义地参与**；只加个 chatbot 或 API 套壳**会被劝退**（规则第 3 条原文）；
- 1–3 人队，每人只参加一队；
- 原创作品，可用开源库/API 但须说明自有贡献；
- 提交物：项目描述 + 演示视频 + 源码仓库（可访问、含运行说明）+ 可运行原型/demo（"where applicable"）+ 部署链接（"if available"）；
- 说明 AI 用法、技术栈、团队、影响与未来扩展；
- 安全与负责任 AI：隐私、安全、公平、负责任使用；
- 评委决定终局。

### 1.2 官方评分（六项，未公布权重，按等权处理）

| 评分项 | Auris 的应对 |
|---|---|
| Innovation & Creativity | 端侧个性化迁移学习（用户录自家声），浏览器内零后端；现有产品多为硬件+通用库，这是空白 |
| Technical Implementation | TF.js + YAMNet 浏览器内实时推理；embedding 最近邻做小样本迁移；校准阈值+多帧去抖+优先级状态机；纯前端可部署静态站 |
| Effective Use of AI | AI 是核心而非装饰：实时音频分类 + 个性化训练 + 校准决策；非 LLM 套壳 |
| Real-World Impact | 听障/HoH 用户独处时的环境感知与安全告警；高危声（烟雾报警）可救命 |
| User Experience | 高危全屏红色覆盖 + 振动 + 历史时间线；普通声不打扰；置信度可视化；一键录制自定义声 |
| Completeness & Demo Quality | 端到端可演示；3 分钟视频剧情化（戴降噪耳机模拟听障→门铃→电话→烟雾报警全屏） |

> 隐私卖点（契合"负责任 AI"）：音频**不出设备**，端侧推理，不录音不上传——可作为项目核心价值观写进 Devpost。

---

## 2. 竞争格局

### 2.1 已知竞品

**项目画廊截至 2026-09-09 尚未公开**（"The hackathon managers haven't published this gallery yet"），无法看本赛具体竞品。提交后若画廊放出，需快速扫一遍并在 Devpost 描述里强调差异点（见 3.3）。

### 2.2 通用竞品（市面已有，用于差异化定位）

| 产品 | 形态 | 能力 | 与 Auris 的差异 |
|---|---|---|---|
| Braci / Bellman & Symfon | 硬件 | 通用声识别+震动表 | 硬件付费；Auris 免费+浏览器+可个性化训练 |
| Seeing AI / Be My AI | App | 偏视觉为盲人服务 | 服务盲/低视力，非听障；偏视觉 |
| Live Transcribe（Google） | App | 语音转文字 | 转语音不识别非语音环境声（门铃/报警/婴儿哭） |
| 环境声 App 类（Sound Notifications，Android 自带） | 系统 | 有限预设声 | 不可自定义训练；非 web；闭源 |

**空白**：免费 + 浏览器（任何设备开网页即用）+ **用户可 5 秒录制自家声做个性化识别**。这是 Auris 的护城河。

### 2.3 风险点

- 画廊放出后若出现同类音频无障碍项目，Auris 必须在演示里强调"**个性化迁移学习**"和"**端侧零上传隐私**"两点拉开距离；
- 评委可能不熟悉听障场景，3 分钟视频前 20 秒必须把"为什么这个有用"讲清楚（一个独居听障者听不到烟雾报警的真实风险）。

---

## 3. 产品定位与差异化

### 3.1 一句话

**Auris 让听障用户用任何设备的浏览器感知环境声：门铃、电话、烟雾报警、婴儿哭、有人叫名字——高危声全屏告警，普通声轻提示，而且你能 5 秒录下自家的门铃让它认得"我家那扇门"。音频不出设备。**

### 3.2 目标用户与解决的瓶颈

- **主用户：听障 / 重度听损 / HoH 用户**，独处或独居。痛点：听不到门铃、电话、报警器、婴儿哭、有人敲门叫名；现有方案要买硬件或装 App，且认不出"自己家"的声。
- **次用户：戴降噪耳机工作的听力正常人**（专注模式听不到环境）——同一套技术，更广人群，demo 更易共鸣。
- **不服务**：语音对话转写（已有 Live Transcribe）、助听器放大、医疗诊断。

### 3.3 差异化矩阵

| 维度 | 硬件类(Braci) | Live Transcribe | 系统 Sound Notifications | **Auris** |
|---|---|---|---|---|
| 形态 | 硬件付费 | App | 系统功能 | **浏览器网页，任何设备** |
| 识别对象 | 通用环境声 | 语音 | 有限预设声 | **环境声（含非语音）** |
| 个性化训练 | 否 | 否 | 否 | **5 秒录制自定义声** |
| 隐私 | 硬件本地 | 上云 | 本地 | **端侧零上传** |
| 高危升级 | 部分 | 无 | 部分 | **全屏覆盖+优先级** |

### 3.4 为什么是"有意义的 AI"（规则第 3 条的落点）

- 不是"调一个 chatbot API"。是**端侧音频分类模型 + 个性化迁移学习 + 校准决策**；
- 个性化迁移学习是真正的 ML 工作：取 YAMNet 倒数第二层 embedding，对用户录制做均值归一化向量，运行时用余弦相似度 + 阈值判定，多帧平滑；
- 校准决策层是"知道什么时候不确定"：每类独立阈值、高危低阈值、不确定明确标出——呼应获奖项目"calibrated confidence"模式（ClearPath AI 的核心卖点）。

---

## 4. 技术架构

### 4.1 总体链路

```
浏览器麦克风（Web Audio API，16kHz 单声道）
        │  滑窗 0.96s（YAMNet 输入要求）
        ▼
[1] YAMNet 推理（TensorFlow.js，@tensorflow-models/yamnet）
   输出：521 类 logits → softmax 概率
   取 embedding（倒数第二层，1024 维）用于自定义声
        │
        ▼
[2] 双路判定
   A. 预设声：取 AudioSet 类别映射到我们的"门铃/电话/烟雾报警/婴儿哭/敲门/警笛/狗叫/玻璃碎"等
      每类取 top-k 概率 + 独立阈值
   B. 自定义声：embedding 与用户录制的模板向量做余弦相似度 + 阈值
        │
        ▼
[3] 校准决策状态机
   - 多帧去抖：连续 N 帧（如 3 帧 ≈ 0.3s）超阈值才触发，避免闪烁
   - 冷却期：同类声触发后 5s 内不重复
   - 优先级：CRITICAL（烟雾报警/警笛/玻璃碎）> HIGH（门铃/电话/婴儿哭）> NORMAL
   - CRITICAL 低置信也告警（宁可误报不可漏报）；NORMAL 需高置信
   - 不确定（置信在阈值灰区）→ 标"不确定"而非硬猜
        │
        ▼
[4] 告警 UI
   - CRITICAL：全屏红色覆盖 + 大字 + 振动（Vibration API）+ 持续到确认
   - HIGH：顶部卡片 + 振动短
   - NORMAL：底部 toast
   - 历史时间线：时间/声类/置信度/是否自定义
        │
        ▼
[5] 个性化训练（用户主动触发）
   - 选"添加自定义声"→ 录 5s → 取多帧 embedding 平均为模板向量→ 命名
   - 存 localStorage（不录音，只存向量）→ 隐私
```

### 4.2 技术栈（最小可发布，纯前端）

| 层 | 选型 | 理由 |
|---|---|---|
| 推理 | TensorFlow.js + `@tensorflow-models/yamnet` | 浏览器内运行，零后端零 API key，部署即静态站；YAMNet 训练于 AudioSet 521 类，工业级 |
| 音频采集 | Web Audio API + `AudioContext` + `MediaStream` | 浏览器原生，无需库 |
| 前端 | 单页 HTML/JS（vanilla）或 Vite + 轻框架 | 优先 vanilla 求部署最简；若要组件化用 Vite+React（时间富余才上） |
| 个性化 | YAMNet embedding + 余弦相似度（localStorage 存向量） | 真迁移学习，非玩具；不存音频只存向量=隐私 |
| 部署 | GitHub Pages / Netlify / Vercel 静态站 | 纯前端，零成本，秒部署，URL 稳定 |
| 振动 | Vibration API | 移动端浏览器支持，无障碍加分 |
| 不需要 | 后端、数据库、API key、LLM | 全端侧，部署与演示最稳 |

### 4.3 关键合规点

- 仓库**公开 + 开源 license**（MIT），README 顶部 About 可见；
- 演示视频 ≤3 分钟（Devpost 未强制时长，但按惯例 3 分钟内），公开链接；
- 部署 URL 可访问（静态站）；
- 隐私：明确写"音频不出设备，端侧推理，不录音"——契合"负责任 AI"评分；
- 原创比赛期间新建。

### 4.4 升级路径（时间富余才做）

- 多自定义声 + 在线增量学习（新声不重训旧声）；
- Web Notifications API：标签页后台也能告警；
- PWA + 离线：Service Worker 缓存模型，断网可用；
- 可视化：实时声谱图 + 置信度条；
- 多语言告警文案；
- 接入可穿戴振动设备（Web Bluetooth）。

---

## 5. MVP 范围（24h 必做）

### 5.1 必做（P0）

1. **开页 → 授权麦克风** → 浏览器弹权限，拿到 MediaStream。
2. **YAMNet 实时推理** → 滑窗 0.96s，输出 521 类概率 + embedding。
3. **预设声映射** → 把 AudioSet 类映射到 8 个目标声（门铃/电话/烟雾报警/婴儿哭/敲门/警笛/狗叫/玻璃碎），每类独立阈值。
4. **校准决策状态机** → 多帧去抖 + 冷却 + 优先级 + 不确定标注。
5. **告警 UI** → CRITICAL 全屏红覆盖 + 振动；HIGH 顶部卡片；NORMAL toast；历史时间线。
6. **个性化训练** → 录 5s → embedding 平均 → 命名 → 存 localStorage → 运行时余弦相似度判定。
7. **确定性演示场景** → 准备可播放的声效文件（门铃/电话/烟雾报警/婴儿哭），demo 时用第二个设备外放或页面"演示模式"播放这些声让麦克风收音，稳定触发告警。
8. **部署静态站** → GitHub Pages 或 Netlify，公开 URL。
9. **录 3 分钟演示视频** → 剧情：戴降噪耳机模拟听障→工作→门铃响屏幕闪→电话→烟雾报警红色全屏→展示"我录了自家门铃"识别。
10. **README + LICENSE + Devpost 文本描述**。

### 5.2 不做（P1/P2，时间富余才做）

- PWA 离线、Service Worker 缓存模型；
- Web Notifications 后台告警；
- 实时声谱图可视化；
- 多语言、多自定义声管理 UI；
- Web Bluetooth 可穿戴振动；
- 账号/云端同步模板（违反隐私卖点，不做）。

### 5.3 确定性 demo 的核心（关键）

浏览器麦克风收音依赖环境，demo 现场不可控。**必须准备"演示模式"**：页面内置一个"播放测试声"按钮，用 `AudioContext` 在页面内播放预设声效文件（门铃/电话/烟雾报警/婴儿哭），同时把该音频路由回麦克风分析路径（或直接喂进 YAMNet 推理管线，绕过麦克风），保证 demo 100% 可复现。这是 3 分钟视频的保险栓。

---

## 6. 实施步骤与时间表（24h 冲刺，北京时间）

> 截止北京时间 9月10日 20:00。以下为约 14–18 小时实际工作（留缓冲），按桶分配。

| 时段 | 任务 | 产出 |
|---|---|---|
| T+0~1h | 骨架：Vite/vanilla 单页 + 麦克风授权 + 加载 YAMNet + 控制台打印一次分类结果 | 浏览器能开麦并打印 top-5 声类 |
| T+1~3h | 实时推理循环 + 滑窗 + 预设声映射 + 独立阈值 + 多帧去抖 + 冷却 + 优先级状态机 | 控制台稳定输出"门铃(0.92)"等事件 |
| T+3~5h | 告警 UI：CRITICAL 全屏红覆盖 + 振动；HIGH 卡片；NORMAL toast；历史时间线 | 页面对声事件有清晰视觉反馈 |
| T+5~7h | 个性化训练：录 5s → embedding 平均 → 命名 → localStorage；运行时余弦相似度判定 | 能录"我家门铃"并被识别 |
| T+7~8h | 演示模式：内置声效播放 + 绕过/回灌麦克风，保证可复现；准备 4 个声效文件 | demo 100% 可复现 |
| T+8~9h | 部署静态站（GitHub Pages/Netlify），URL 可访问 | 托管 URL |
| T+9~10h | 录 3 分钟演示视频（剧情化），上传 YouTube | 视频公开链接 |
| T+10~11h | README（功能/技术栈/运行/AI 用法/隐私说明）+ LICENSE + Devpost 文本描述 | 提交就绪 |
| T+11~12h | 自检合规清单（第 7 节）+ 提交 Devpost + 缓冲 | 提交完成 |

---

## 7. 提交清单与合规自检

### 7.1 提交物

- [ ] 部署 URL（静态站，公开可访问）
- [ ] 公开代码仓库（GitHub），含：
  - [ ] 开源 license（MIT），仓库根 + About 区可见
  - [ ] README：功能、技术栈、运行步骤、AI 用法说明、隐私说明
- [ ] 演示视频（≤3 分钟，公开链接）
- [ ] Devpost 文本描述：问题、方案、AI 用法、技术栈、影响、未来扩展

### 7.2 合规自检

- [ ] AI/ML 有意义参与（端侧分类 + 个性化迁移学习 + 校准决策，非 chatbot 套壳）
- [ ] 仓库公开 + 开源 license
- [ ] 部署 URL 可访问
- [ ] 比赛期间新建、原创
- [ ] 隐私：音频不出设备（写进 README 与 Devpost）
- [ ] 安全/负责任 AI：高危声不漏报（宁可误报）、不确定明确标注

---

## 8. 风险与降级

| 风险 | 概率 | 降级方案 |
|---|---|---|
| YAMNet 浏览器加载慢/失败 | 中 | 用 CDN 固定版本；预加载 + 进度提示；备用：用更小的 Speech Commands 模型兜底（虽只识别命令词） |
| 麦克风权限被拒/环境噪声 | 中 | 演示模式绕过麦克风直接喂声效；README 说明需 HTTPS + 授权 |
| 现场收音不稳 | 高 | 内置演示模式（第 5.3）是硬保障；视频里用演示模式录，不依赖现场 |
| 个性化迁移学习识别不准 | 中 | 多帧平均 + 调阈值；demo 用清晰录制；不确定时标"不确定"而非硬猜 |
| 全屏覆盖 API 在某些浏览器受限 | 低 | 降级为占满视口的大色块 div，不依赖 Fullscreen API |
| 时间不够 | 中 | 砍个性化训练（P0 第 6 项降为 P1），只演示预设声；保证"开麦→分类→告警→历史"链路完整可录 |
| 画廊放出后有同类竞品 | 低 | 强调"个性化迁移学习"+"端侧零上传隐私"两点差异化 |

---

## 9. 一句话电梯演讲（写进 Devpost 描述开头）

> Auris gives deaf and hard-of-hearing users environmental sound awareness in any browser. Open the page, grant the mic, and it classifies sounds on-device in real time—doorbell, phone, smoke alarm, baby crying, someone calling your name. Critical sounds trigger a full-screen alert; normal sounds get a quiet card. And you can record your own doorbell in 5 seconds so it recognizes *your* door, not a generic one. Audio never leaves the device. Where every other accessibility tool transcribes speech, this one hears the sounds that speech tools can't.
