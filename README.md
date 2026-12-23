# TTS 情绪

根据回复内容自动切换 GPT-SoVITS 的参考音频、语速与采样参数。

## 先说限制

GPT-SoVITS **没有真正的 `emotion="angry"` 参数**。它的情绪主要由 **参考音频（ref_audio_path）** 决定，语速、temperature、top_k、top_p 只能做辅助。

当前语音包只有 4 段参考音频：

```text
normal1.wav   平静
normal2.wav   平静/略轻快
asking.wav    质问、带攻击性
soft.wav      柔和、低声
```

因此本插件能做的是：

- 平静/普通 → `normal1`
- 疑问/质问 → `asking`
- 毒舌、生气 → `asking` + 更快语速 + 更高 temperature
- 温柔、亲近 → `soft` + 更慢语速 + 更低 temperature
- 难过、低落 → `soft` + 明显更慢 + 更低 temperature
- 开心 → `normal2` + 稍快语速

这不是“真正演出来”的愤怒或哭泣。想要更明显的情绪，需要补充对应的参考音频（例如生气的台词、哭腔、笑声），再在插件里加 profile。

## 工作原理

AstrBot 的 GPT-SoVITS provider 原本：

```text
build_synthesis_params(text) -> 默认参数 + text
```

插件在加载时找到 `ProviderGSVTTS`，包装它的 `build_synthesis_params`：

1. `choose_emotion` 从终轮正文判断整体情绪，记录到当前消息事件。
2. 如果回复本身没有明显情绪，再用当前用户消息补充判断（例如用户说“难过”，bot 只回“嗯”）。
3. provider 真正请求 TTS 时，包装方法按情绪替换 `ref_audio_path`、`prompt_text`，并覆盖温度参数。
4. 部分 GPT-SoVITS v2 API 会忽略 `speed_factor`，开启 `post_process_speed` 后会在合成后用 ffmpeg `atempo` 对 WAV 做真实变速，再把新路径返回给 AstrBot。
5. 同时按文本语言设置 `text_lang`，避免中文回复用日文音素朗读。
6. 后台任务在合成期间使用自己的 ContextVar，完成后恢复原值。

情绪判断使用中英/日文关键词和标点，例如：

```text
哼、少来、别碰、烦、讨厌        -> sharp
滚、闭嘴、受够、生气              -> angry
……、晚安、谢谢、喜欢、抱、陪      -> soft
难过、舍不得、对不起、寂寞        -> sad
哈哈、开心、太好了                -> happy
？、怎么、为什么、谁、哪          -> question
```

## `<speak>` 标签清洗与后台合成

当模型没有真正调用 `speak` 工具，而是在正文中手写 XML 风格的伪工具调用时（例如 `<speak>text="..." emotion="soft"</speak>`），插件会静默处理而不会将其泄漏为聊天文字：

1. 优先级为 500 的清洗钩子先处理 LLM 正文，语境录音钩子随后以优先级 400 运行。以下两种写法都能识别。
   - `<speak text="早。" emotion="soft">早。</speak>`
   - `<speak>text="早。" emotion="soft"</speak>`（参数写在标签体里的坏格式）
2. 把标签整段剥掉，取 `text`/`emotion` 作为一条语音请求；
   如果模型只写了标签、没有可见正文，会自动补一条同样的文字，避免只剩语音。
3. 连续重复的行会去掉（模型有时把同一句既写进标签、又写一遍正文）。
4. 语音改为**后台合成、单独发送**：先正常发文字，合成完再补发一条语音。
   这样文字回复不会被 TTS 卡住（GPU 上合成 1–3 秒，CPU 回退时 6–17 秒）。
5. `speak` 工具的说明里补了一句“不要手写 `<speak>` 标签，直接调用工具”，降低再次发生的概率。

即使模型以后再写出这种标签，也只会被静默转成语音，不会出现在聊天里。

## 让模型自己决定发不发语音（speak 工具）

AstrBot 原生的 TTS 是**掷骰子**：`provider_tts_settings.trigger_probability` 命中就给整条回复配音。它不看情景，也不管这句话该不该出声。

插件注册了一个 LLM 工具 `speak(text, emotion)`：

```text
speak(
  text: "要读出来的完整一段话，≤300 字",
  emotion: "neutral|soft|happy|sad|sharp|angry|question|auto"
)
```

模型在生成回复时，根据上下文自己决定要不要调用它。调用后：

1. 工具立刻返回，模型继续写正文；
2. 正文照常（带 @/引用）先发出去；
3. 插件在后台合成语音，几秒后单独补一条语音消息。

配套设置：

| 设置 | 值 | 原因 |
|---|---|---|
| 插件 `voice_tool_enable` | `true` | 注册/停用这个工具 |
| 主配置 `provider_tts_settings.trigger_probability` | **`0.0`** | 关掉自动配音，否则一条回复可能既被自动读一遍、又被工具读一遍 |

想回到“随机偶尔来一句”的老行为：把 `trigger_probability` 调回 0.2~0.5、`voice_tool_enable` 关掉即可。

> 后台语音任务在插件卸载/重载时会取消；日志关键字 `[TtsEmotion] 语音已发送` / `语音合成失败`。

## 情绪自动补语音（v1.3）

现象：`speak` 工具虽然注册了，但模型只在用户**明确要语音**（“发条语音听听”）时才调用，
平时一句都不说。查下来是工具说明的问题——原文只写了“语音怎么发、什么时候不要用”，
没有一句“什么时候该用”，模型自然按最保守的方式处理。

现在改成两层：

### 1. 给模型的决策标准（工具说明）

`speak` 的说明从“实现说明”改成“决策说明”：

```text
什么时候该主动用：情绪到位、句子短、说出来比打出来更有味道的时候——
撒娇、抱怨、生气、被逗笑、认真安慰、道晚安，或者对方明显在等你的态度。
什么时候不用：解释、教程、列点、报信息、长段落、带链接/代码/文件，
以及对方说想打字聊的时候。一条回复只调用一次，一次读完一整段。
```

工具成功排队时会要求模型保留能独立读懂的文字回复。静音、同轮已有语音归属或内容不能合成时，工具会要求模型直接回文字。

### 2. 模型没调用时，插件按情绪补一条（自动语音）

`speak` 是“模型想用才用”，靠不住；所以 `on_decorating_result` 里加了一条确定性兜底：

| 条件（按顺序判断） | 行为 |
|---|---|
| 这一轮已经有 `speak` 队列 / `<speak>` 标签 | 不重复，直接用模型的（带字幕） |
| 回复里有链接、代码块、`[图片]`、`[文件]`，或去掉 Markdown 后为空 / 超过 `auto_voice_max_chars`（默认 80） | 不读 |
| 用户明确要求文字回复或静音 | 两个语音插件共用 20 分钟静音，可用「取消静音」或「解除静音」提前恢复 |
| 用户明确要语音，例如「请发一段语音」 | 可以补发语音。群聊中明确请求、自动语音和 `speak` 共用 30 秒间隔 |
| 去掉 Markdown 后不足 4 字 | 不读（“嗯。”“好。”这种太短，不值得合成） |
| 情绪是 neutral / question | 不读（普通问答和信息型回复都在这里） |
| 同一会话距上一条自动语音不足 `auto_voice_min_interval_seconds`（默认 300 秒） | 不读 |
| 其它情绪 | 按 `auto_voice_probability` × 情绪权重掷一次 |

情绪权重：温柔 ×1.6、难过 ×1.6、开心 ×1.2、生气 ×0.9、毒舌 ×0.7；
句尾带 `！` `～` `…` 再 ×1.2。按默认 15% 基础概率算，温柔/难过类短句大约
两成会变成语音，且 5 分钟内最多一条。

> `question` 故意不算分：`use_user_context` 会让“用户问了一句”的中性回复被判成
> question，如果给 question 权重，任何普通问答都可能被念出来。

自动语音读的就是刚发出去的正文，所以**不再补字幕**（避免同一句话出现两遍）；
模型调用 `speak` 时仍然照旧发字幕。

日志关键字：

```text
[TtsEmotion] 自动语音: emotion=soft chars=9 text=……
[TtsEmotion] 语音已发送: ……
```

## 配置

| 配置项 | 默认值 | 说明 |
|---|---|---|
| `enabled` | `true` | 总开关 |
| `voice_tool_enable` | `true` | 注册 `speak` 工具，让模型按上下文决定何时发语音 |
| `auto_voice_enable` | `true` | 模型没调用时的自动补语音 |
| `auto_voice_probability` | `15` | 自动语音基础概率（%），0 = 关闭自动语音 |
| `auto_voice_max_chars` | `80` | 超过这个字数不自动读 |
| `auto_voice_min_interval_seconds` | `300` | 同一会话两条自动语音的最小间隔 |
| `use_reference_audio` | `true` | 是否切换 4 个参考音频 |
| `use_prosody` | `true` | 是否调整语速/温度/top_k/top_p |
| `use_user_context` | `true` | 回复本身很中性时，用用户消息的情绪补充判断 |
| `auto_text_language` | `true` | 中文回复自动用 `text_lang=zh`，日文用 `ja`，英文用 `en` |
| `post_process_speed` | `true` | 若所用 v2 API 会忽略 `speed_factor`，开启后用 ffmpeg `atempo` 实际变速 |

> 嫌语音太多：把 `auto_voice_probability` 调低（10 以下基本只剩“用户要语音”这一种情况），
> 或把 `auto_voice_min_interval_seconds` 调大；只想让模型自己决定就关掉 `auto_voice_enable`。

## 注意

- 只处理 `ProviderGSVTTS`（`gsv_tts_selfhost`），其他 TTS 提供商不会改动。
- 参考音频路径从 provider 的 `gsv_default_parms.ref_audio_path` 所在目录自动推导，文件名必须是 `normal1.wav`、`normal2.wav`、`asking.wav`、`soft.wav`。
- 如果参考音频缺失，会跳过对应情绪，回退到默认参数。
- 插件卸载时会恢复 provider 的原方法；如果重载后没有生效，检查日志中的 `[TtsEmotion]`。
- 想明显增强情绪，最有效的办法仍然是增加高质量的情绪参考音频，而不是只调 temperature。


## 稳定性与兼容性说明

- 先清理隐藏思考，再解析 `<speak>`，避免思考中的伪工具标签被合成为语音。
- 自动语音只处理 LLM 回复；已有语音消息、同一事件重复经过装饰器时不重复调度。
- “不要语音 / 打字”等请求也会拦截模型排队的 `speak` 和伪标签语音；关闭语音工具时，标签中的内容保留为文字。
- 关闭 `use_prosody` 后保留 provider 原来的语速；即使不切参考音频、不调采样参数，自动语言识别仍可独立生效。
- 重载插件会等待语音和字幕任务退出；FFmpeg 被取消或超时时会结束子进程并清理半成品和日志。卸载只恢复本插件持有的方法，不覆盖后来安装的其它补丁。

核心随机 TTS 与插件语音仍是两个独立入口，继续建议将核心 `trigger_probability` 设为 `0`。本次没有修改全局配置。

### 可参考的开源实现

- [GPT-SoVITS 官方 API](https://github.com/RVC-Boss/GPT-SoVITS/blob/main/api_v2.py)：参考音频、文本语言和采样参数的接口定义。官方 API 提供 `speed_factor`，本插件的后处理选项只为本地旧接口兼容保留。
- [灵犀 GPT-SoVITS 插件](https://github.com/gongzhudeng/astrbot_plugin_lingxi_gpt_sovits)：提供情绪条目、合成缓存和供其它插件调用的合成接口；适合需要完整音色管理时评估。本插件保留轻量的四段参考音频映射和后台补语音行为，未引入其代码或依赖。
- [tts_emotion_router](https://github.com/muyouzhi6/astrbot_plugin_tts_emotion_router)：按情绪路由音色与语速，但主要面向硅基流动及兼容 OpenAI 的语音接口，并非当前 GPT-SoVITS 本地接口的直接替代。
