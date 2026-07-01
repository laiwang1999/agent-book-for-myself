# 第 9 章 Multimodal：Deep Agent 的多模态输入与输出

## 导读

这一章对应 Deep Agents 官方文档中的 Multimodal inputs and outputs 页面。前一章讨论的是上下文工程：如何让 Agent 在长任务中管理信息。本章进一步处理一个更具体的问题：当上下文不再只是文本，而包含图片、音频、视频、PDF、PPT 或工具生成的媒体文件时，Deep Agent 应该如何接收、读取、返回和压缩这些内容？

Deep Agents 支持多模态工作流，但前提是所选模型本身支持对应的 multimodal inputs、tool results 或 outputs。框架可以把图片、文档和媒体作为标准 content blocks 传递，也可以让 `read_file` 工具读取非文本文件，还可以让 custom tool 返回图片等多模态结果。但内置 context compression 主要面向文本，因此多媒体任务必须更谨慎地设计文件存储、引用、subagent 隔离和摘要策略。

本章会把官方页面整理为一个多模态工程章节：先说明多模态能力的边界，再讲用户输入、内置 `read_file`、custom tool outputs 和 context compression 的限制，最后给出多媒体重型任务的设计建议。

## 9.1 本章要解决的问题

多模态 Agent 看起来只是“把图片发给模型”，但生产系统中会遇到更多问题：

- 用户上传的图片、PDF 或视频应该直接放进消息，还是先存到 backend？
- Agent 读取非文本文件时，返回的是文本、文件引用，还是 content blocks？
- 工具生成截图、图表或音频时，应该如何返回给模型？
- 多媒体内容很大时，是否会被自动 offload？
- summarization 后，旧图片和视频还会留在上下文里吗？
- 如果模型只支持图片，不支持视频或 PDF，系统如何降级？
- 长任务里反复传 base64 图片，会不会把上下文和成本推爆？

这些问题说明，多模态不是一个 UI 功能，而是上下文、存储、模型能力和成本共同决定的系统能力。

## 9.2 多模态能力的前提：模型必须支持

Deep Agents 支持 multimodal workflows 的前提是：你使用的 Large Language Model 支持相应的 multimodal inputs、tool results 或 multimodal outputs。

框架层可以传递标准 content blocks，但是否能理解这些 blocks，取决于模型和 provider。例如：

- 有的模型支持图片输入，但不支持视频；
- 有的模型支持 PDF，但对 PPT 支持有限；
- 有的 provider 对 base64、URL、MIME type 有不同要求；
- 有的模型可以读取 tool result 中的图片，有的只能处理用户消息里的图片。

因此，多模态设计的第一步不是写代码，而是确认模型能力矩阵：

| 能力 | 需要确认的问题 |
| --- | --- |
| 图片输入 | 支持哪些格式、大小、URL 或 base64 方式？ |
| 音频输入 | 是否支持音频 block，是否需要转写？ |
| 视频输入 | 是否直接支持视频，还是需要抽帧？ |
| 文档输入 | PDF、PPT、PPTX 是否作为文件 block 支持？ |
| Tool result | 工具返回的图片或文件是否能被模型读取？ |
| 输出 | 模型是否会生成 multimodal output，还是只生成文本？ |

如果模型不支持某类内容，Deep Agents 不会凭空把它变成可理解信息。此时需要使用 OCR、转写、视频抽帧、文件解析等工具，把媒体转换为模型能处理的文本或图片。

## 9.3 Multimodal user input：用标准 content blocks 传入

用户消息可以使用 LangChain chat models 的 standard content blocks 传入多模态内容。例如，用户可以在同一条消息中同时包含文本和图片 URL：

```python
result = agent.invoke({
    "messages": [{
        "role": "user",
        "content": [
            {"type": "text", "text": "What is in this screenshot?"},
            {"type": "image", "url": "https://example.com/screenshot.png"},
        ],
    }],
})
```

这里的 `content` 不再是普通字符串，而是一个 block 列表。每个 block 都有明确类型，例如 `text` 或 `image`。这种结构让模型知道哪些内容是文本说明，哪些内容是外部媒体。

在工程上，推荐尽量使用 URL 或文件引用，而不是在长任务中反复传递 base64。Base64 会显著增加消息体大小，也更难被文本导向的压缩机制有效处理。对于大文件或会被重复访问的媒体，先保存到 backend 或对象存储，再传路径或 URL，通常更稳定。

## 9.4 Built-in `read_file`：读取非文本文件

Deep Agent 的内置 `read_file` 工具不仅能读取文本文件，也能对支持的多模态文件返回 standard content blocks。这样 Agent 可以检查存储在 filesystem 中的图片、文档和媒体文件，只要所选模型支持对应 modality。

官方文档列出的支持扩展名包括：

| 类型 | 扩展名 |
| --- | --- |
| Image | `.png`, `.jpg`, `.jpeg`, `.gif`, `.webp`, `.heic`, `.heif` |
| Video | `.mp4`, `.mpeg`, `.mov`, `.avi`, `.flv`, `.mpg`, `.webm`, `.wmv`, `.3gpp` |
| Audio | `.wav`, `.mp3`, `.aiff`, `.aac`, `.ogg`, `.flac` |
| File | `.pdf`, `.ppt`, `.pptx` |

这个机制让 Agent 可以先通过文件系统定位媒体，再用 `read_file` 把内容交给模型理解。例如，一个数据分析 Agent 可以读取生成的图表图片，一个研究 Agent 可以读取 PDF，一个网页自动化 Agent 可以读取截图。

但扩展名支持不等于模型一定能理解。最终仍要看 provider 文档中对应模型支持哪些 MIME types、最大文件大小和输入方式。

## 9.5 Custom tool outputs：工具可以返回多模态内容

自定义工具也可以返回 multimodal content blocks。例如，一个截图工具可以返回一段文字加一张图片：

```python
from langchain.tools import tool

@tool
def capture_screenshot() -> list[dict]:
    """Capture a screenshot of the current page."""
    return [
        {"type": "text", "text": "Screenshot of the current page:"},
        {"type": "image", "url": "https://example.com/page.png"},
    ]
```

工具返回值会被转换为 `ToolMessage`，模型会在下一轮读取它。规范化后的表示可以通过 resulting message 上的 `content_blocks` 访问。

这个能力适合很多场景：

- 浏览器工具返回页面截图；
- 数据分析工具返回图表；
- OCR 工具返回原图和识别文本；
- 视频处理工具返回关键帧；
- 设计工具返回界面预览；
- 文档解析工具返回文件引用和摘要。

需要注意，工具不应把大型二进制数据无节制地塞进消息历史。更稳妥的做法是把 artifact 保存到 backend 或对象存储，然后返回简洁文字说明和 path/URL。

## 9.6 多模态 tool result 的设计原则

设计返回多模态内容的工具时，应把“模型是否需要立即看见原始媒体”作为核心判断。

| 情况 | 推荐返回 |
| --- | --- |
| 模型需要直接检查图片细节 | 图片 block + 简短文字说明 |
| 模型只需要知道文件已生成 | 文本摘要 + 文件路径 |
| 文件很大或会被重复访问 | backend path 或 object URL |
| 需要后续人工下载 | 文件引用 + metadata |
| 模型不支持该 modality | 先用工具转换为文本、关键帧或摘要 |

返回值越大，越容易污染上下文。尤其是在长任务中，如果每次工具调用都返回完整图片或大文件，模型上下文会很快变得笨重，并且 summarization 后旧媒体可能无法保留。

一个好的多模态工具输出通常包含三部分：

1. 简短文字解释：说明这个 artifact 是什么；
2. 稳定引用：路径、URL 或文件 ID；
3. 必要的媒体 block：只在模型需要直接查看时提供。

## 9.7 Context compression：多模态内容不会像文本一样压缩

Deep Agents 的内置 offloading 和 summarization 主要针对文本和消息历史优化。多模态内容需要特别注意。

Offloading 只测量 text tokens。非文本 blocks，包括图片，会保留在 replacement messages 中，而不是基于图片大小自动压缩。也就是说，一条只包含图片的消息，不会因为图片本身很大就触发文本 token 维度的 offloading。

Summarization 则会把旧消息压缩成 text-only summary。如果旧消息范围中包含图片、音频、视频或文件 blocks，这些 blocks 不会被带入新的活动上下文。模型之后只能看到 summarizer 写出的文字描述，而不是原始媒体。

这意味着，在 long-running conversation 中，多媒体内容的生命周期不同于文本：

- 最近的媒体 blocks 可以继续留在上下文中；
- 旧媒体 blocks 可能在 summarization 后从活动上下文消失；
- 原始 conversation 会以文本形式写入文件系统，但媒体本身不一定作为可见 block 留在 prompt 中；
- 如果后续还需要媒体细节，必须保留文件路径或 URL，让 Agent 可以重新读取。

## 9.8 旧媒体为什么会在 summarization 后消失

可以用一个简化流程理解这个问题。

Summarization 前，模型上下文中可能包含这样的消息：

```python
[
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "What trends do you see in this chart?"},
            {"type": "image", "base64": "...", "mime_type": "image/png"},
        ],
    },
    {
        "role": "tool",
        "content": [
            {"type": "text", "text": "Updated chart:"},
            {"type": "image", "base64": "...", "mime_type": "image/png"},
        ],
    },
    {"role": "assistant", "content": "Revenue rose in Q3 based on the chart trend."},
]
```

Summarization 后，旧消息会变成一段文字摘要：

```python
{
    "content": (
        "User asked about trends in a chart screenshot. "
        "Tool returned an updated chart. "
        "Agent identified Q3 revenue growth."
    )
}
```

在这个过程中，图片 block 不再作为图片出现在活动上下文中。模型只能看到摘要对图片的描述。如果摘要没有保留某个细节，例如图表中的坐标、颜色、异常点，后续模型就无法凭空恢复。

因此，对多媒体任务来说，摘要不是完整保真副本。它更像任务进度记录。真正的媒体证据应该保存在 backend 中，并保留可重新读取的引用。

## 9.9 多模态重型任务的推荐架构

官方文档建议，对 multimodal-heavy workloads 使用几种策略：

- 把图片、截图和图表存入 filesystem backend 或外部 object store；
- 在消息中传 file path 或 URL，而不是长时间传 base64 blocks；
- 用 subagents 做 image-heavy inspection，让主 Agent 只接收紧凑文本结论；
- 当 provider 对图片计费 token 很高时，调节 summarization thresholds 或提供自定义 token counter。

可以整理成下面的架构模式：

```mermaid
flowchart LR
    User["用户上传媒体"] --> Store["Backend / Object Store"]
    Store --> Ref["路径或 URL 引用"]
    Ref --> Agent["主 Agent"]
    Agent --> Sub["多模态 Subagent"]
    Sub --> Model["支持多模态的模型"]
    Model --> Report["紧凑文本报告"]
    Report --> Agent
    Agent --> Answer["最终回答或文件产物"]
```

这个模式的核心是：主 Agent 负责计划和整合，subagent 负责多媒体细节检查，backend 负责保存原始媒体。这样既保留证据，又减少主上下文膨胀。

## 9.10 文件引用优先于 base64

Base64 适合小型、一次性、需要立即让模型查看的媒体。但在 Deep Agent 的长任务中，它通常不是最佳默认选择。

优先使用文件引用有几个好处：

- 消息体更小；
- 同一个媒体可以被多次读取，不必重复传输；
- Summarization 后仍可通过路径重新加载；
- 前端和后端都能追踪 artifact；
- 更容易做访问控制、过期清理和审计。

文件引用也有代价：系统必须保证 Agent 有权限读取引用，URL 有效，backend 生命周期足够长，并且引用不会泄漏给无权用户。因此，文件引用应与 sandbox、backend、user scope 和 signed URL 策略一起设计。

## 9.11 与前端和用户体验的关系

多模态 Agent 的前端不应只显示文本流。用户通常需要看到：

- 上传的媒体是否成功进入任务；
- Agent 当前正在分析哪个文件；
- 工具生成了哪些截图、图表或文档；
- 哪些 artifact 可下载；
- 模型对媒体的结论是否有来源引用；
- 如果某个媒体类型不受支持，系统如何提示降级路径。

对于长任务，前端还需要考虑断线重连。媒体文件不应只存在于一次浏览器会话内，而应保存到 backend 或对象存储，并通过 thread、run 或 artifact ID 关联。

这也是多模态任务与普通聊天的差异：聊天记录只需要保存文本，而多模态 Agent 还要管理可预览、可下载、可重新读取的文件资产。

## 9.12 常见误区

第一个误区是认为 Deep Agents 支持多模态，就等于所有模型都能处理图片、视频和 PDF。实际上，多模态能力取决于模型和 provider。

第二个误区是把大图片或 PDF 长期放在消息历史里。Context compression 主要面向文本，媒体 blocks 不会像文本一样被压缩和保真保留。

第三个误区是相信 summarization 会完整保留视觉细节。摘要只能保留模型写出来的描述，不能替代原始图片或文件。

第四个误区是工具直接返回大型二进制内容。更稳妥的模式是保存 artifact，然后返回简洁说明和引用。

第五个误区是不区分“给模型看”和“给用户下载”。模型需要的是完成推理所需的最小媒体内容；用户需要的是可访问、可预览、可审计的最终产物。

## 9.13 推荐落地流程

设计 Deep Agent 的多模态能力时，可以按下面顺序推进：

1. 确认目标模型支持的 modality、MIME types、大小限制和 tool result 能力。
2. 定义媒体存储策略：backend、object store、sandbox 文件系统或临时 URL。
3. 对用户上传内容优先保存，再把路径或 URL 传给 Agent。
4. 小型一次性图片可以使用 content blocks；大型或长期任务优先使用引用。
5. 让 `read_file` 处理已存储的图片、音频、视频、PDF 或 PPT。
6. 自定义工具返回简洁文字说明和必要媒体 block，不返回无界大对象。
7. 对图片密集或视频密集任务使用 subagent 隔离上下文。
8. 为 summarization 后可能丢失的媒体细节保留可重新读取的路径。
9. 根据 provider 计费方式调整 token counter 或 summarization 阈值。
10. 在前端展示 artifact、来源、预览和下载状态。

## 本章小结

Deep Agents 可以处理多模态输入和输出，但多模态能力不是单纯由框架决定，而是由模型能力、content blocks、文件系统、tool outputs、backend 和 context compression 共同决定。

本章最重要的结论是：多媒体内容应被当作 artifact 管理，而不是普通文本上下文。文本可以被摘要压缩，媒体必须有持久引用；模型可以看必要的 block，但原始文件应保存在 backend；主 Agent 可以整合结论，但重型视觉或文档分析更适合交给 subagent。这样才能在保留多模态能力的同时，控制上下文、成本和可靠性。

## 参考资料

- [Multimodal inputs and outputs](https://docs.langchain.com/oss/python/deepagents/multimodal)
- [Multimodal messages](https://docs.langchain.com/oss/python/langchain/messages)
- [Deep Agents Tools](https://docs.langchain.com/oss/python/deepagents/tools)
- [Deep Agents Context Engineering](https://docs.langchain.com/oss/python/deepagents/context-engineering)
- [Deep Agents Backends](https://docs.langchain.com/oss/python/deepagents/backends)
- [Deep Agents Subagents](https://docs.langchain.com/oss/python/deepagents/subagents)
