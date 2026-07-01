# 第 22 章 Reasoning Tokens：把模型思考过程渲染为可折叠上下文

## 导读

这一章对应 LangChain 官方文档中的 Reasoning tokens 页面。前面的前端章节已经讲过 Markdown messages、Tool calling、Human-in-the-Loop 和 Branching chat。它们分别处理最终文本、工具行为、人工审批和对话分支。本章关注另一类输出：模型在生成最终答案之前产生的 reasoning blocks。

支持 extended thinking 的模型，例如 OpenAI GPT-5 或 Anthropic Claude 的 extended thinking 模式，可能会在 `AIMessage` 中输出结构化 content blocks。其中一类是 `reasoning`，表示模型的推理过程、问题拆解或中间分析；另一类是 `text`，表示最终给用户看的回答。

前端要做的不是把 reasoning 当作普通回答直接展示，而是把它渲染成可折叠、可区分、可按需展开的 ThinkingBubble。这样既能提高透明度和调试能力，又不会让内部思考过程淹没最终答案。

## 22.1 本章要解决的问题

Reasoning tokens 的前端展示要解决几个矛盾：

| 矛盾 | 说明 |
| --- | --- |
| 透明度与简洁性 | 用户可能想知道模型如何思考，但主要任务仍是阅读最终答案 |
| 调试与产品体验 | 开发者需要检查推理链，普通用户不一定想看完整过程 |
| 流式更新与稳定布局 | reasoning 可能先流出，最终文本稍后出现 |
| 多模型兼容 | 不是所有模型都会输出 reasoning blocks |
| 语义区分 | reasoning 不是最终答案，不能与 text bubble 混在一起 |

因此，Reasoning tokens UI 的核心目标是：展示思考过程，但默认不干扰答案阅读；保留结构化来源，但不把 reasoning 当成普通 Markdown 文本。

## 22.2 什么是 Reasoning Tokens

官方页面说明，具备 reasoning capabilities 的模型会生成两类 content block：

```ts
// Reasoning block
{ type: "reasoning", reasoning: "Let me think about this step by step..." }

// Text block
{ type: "text", text: "The answer is 42." }
```

这些 block 存在于 `AIMessage.contentBlocks` 中。与旧式纯文本消息不同，`contentBlocks` 保留了生成内容的类型信息。前端不需要猜测某段文本是不是“思考过程”，而可以直接根据 `type` 分支处理。

需要注意：不是所有模型都会输出 reasoning tokens。普通 chat model 可能只返回 `text` block。前端必须把 reasoning blocks 当作可选能力，而不是必然存在的字段。

## 22.3 为什么要展示 Reasoning

官方页面列出几个典型 use cases，可以整理为：

| 场景 | reasoning 展示的价值 |
| --- | --- |
| 透明度 | 用户能看到模型为什么得出某个答案 |
| 调试 | 开发者能定位模型在哪一步误判 |
| 教育工具 | 学生可以观察 AI 如何拆解问题 |
| 决策支持 | 专家可以审查建议背后的推理 |
| 质量保证 | 受监管行业可以审计推理链是否合规 |

这些场景说明，reasoning tokens 并不是所有产品都必须展示。对于简单聊天应用，隐藏 reasoning 可能更好；对于教学、复杂决策、Agent 调试和高风险建议，展示 reasoning 能帮助用户建立判断。

工程上应允许产品配置：默认折叠、按需展开，或者在开发模式中自动展开。

## 22.4 从 contentBlocks 中提取 reasoning 和 text

官方示例通过过滤 `contentBlocks` 分离 reasoning 与 text：

```ts
import { AIMessage } from "langchain";

function extractBlocks(msg: AIMessage) {
  const reasoningBlocks = msg.contentBlocks
    .filter((b) => b.type === "reasoning")
    .map((b) => b.reasoning);

  const textBlocks = msg.contentBlocks
    .filter((b) => b.type === "text")
    .map((b) => b.text);

  return {
    reasoning: reasoningBlocks.join(""),
    text: textBlocks.join(""),
  };
}
```

这里的 `join("")` 有明确含义：一个 message 可能包含多个 reasoning blocks。比如模型先推理一段，输出部分文本，然后继续推理，再输出下一段文本。把同类 block 合并，可以得到完整 reasoning 和完整 text。

不过，合并也会丢失原始交错顺序。如果产品需要展示“推理、文本、再推理、再文本”的时间顺序，就应该按 `contentBlocks` 原顺序遍历，而不是先按类型聚合。后面会专门讨论这个边界。

## 22.5 接入 useStream：最后一条消息通常正在思考

Reasoning tokens 的前端入口仍然是 `useStream`。区别在于，AI message 组件需要读取 `contentBlocks`。

```tsx
import { useStream } from "@langchain/react";
import { AIMessage, HumanMessage } from "langchain";

function Chat() {
  const stream = useStream<typeof myAgent>({
    apiUrl: "http://localhost:2024",
    assistantId: "reasoning",
  });

  return (
    <div className="messages">
      {stream.messages.map((msg, i) => {
        if (HumanMessage.isInstance(msg)) {
          return <HumanBubble key={i} text={msg.text} />;
        }

        if (AIMessage.isInstance(msg)) {
          return (
            <AIResponse
              key={i}
              message={msg}
              isStreaming={stream.isLoading && i === stream.messages.length - 1}
            />
          );
        }

        return null;
      })}
    </div>
  );
}
```

`isStreaming` 的判断很重要。通常只有最后一条 AI message 在继续生成。前端可以用它判断 ThinkingBubble 是否显示 “Thinking...” 状态，以及最终文本是否显示光标。

不要把 `stream.isLoading` 直接应用到所有消息。历史消息已经完成，不应该继续显示 loading 或 cursor。

## 22.6 ThinkingBubble：默认折叠的思考容器

官方示例把 reasoning tokens 放进 `ThinkingBubble`。这个组件的职责是：视觉上与最终答案区分，并允许用户展开查看完整内容。

```tsx
import { useState } from "react";

function ThinkingBubble({
  reasoning,
  isStreaming,
}: {
  reasoning: string;
  isStreaming: boolean;
}) {
  const [isExpanded, setIsExpanded] = useState(false);
  const charCount = reasoning.length;
  const previewLength = 120;
  const preview =
    reasoning.length > previewLength
      ? reasoning.slice(0, previewLength) + "..."
      : reasoning;

  return (
    <div className="thinking-bubble">
      <button
        className="thinking-header"
        onClick={() => setIsExpanded(!isExpanded)}
      >
        <span className="thinking-label">
          {isStreaming ? "Thinking..." : `Thought process (${charCount} chars)`}
        </span>
      </button>

      {isExpanded && (
        <div className="thinking-content">
          <pre>{reasoning}</pre>
        </div>
      )}

      {!isExpanded && !isStreaming && (
        <div className="thinking-preview">{preview}</div>
      )}
    </div>
  );
}
```

这里有几个关键设计：

| 设计 | 目的 |
| --- | --- |
| 默认折叠 | 不让思考过程压过最终答案 |
| 显示字符数 | 给用户一个推理量级感知 |
| streaming 时显示 Thinking | 告诉用户模型还在思考阶段 |
| collapsed preview | 让用户判断是否值得展开 |
| `pre` 展示 | 保留 reasoning 的换行和缩进 |

ThinkingBubble 的视觉样式应明显区别于最终答案，例如更浅背景、细边框、较小字号、可折叠标题。用户必须一眼知道这不是最终回答。

## 22.7 AIResponse：组合思考过程和最终答案

完整 AI response 需要同时处理 reasoning blocks 和 text blocks。

```tsx
function AIResponse({
  message,
  isStreaming,
}: {
  message: AIMessage;
  isStreaming: boolean;
}) {
  const reasoningBlocks = message.contentBlocks
    .filter((b) => b.type === "reasoning")
    .map((b) => b.reasoning)
    .join("");

  const textBlocks = message.contentBlocks
    .filter((b) => b.type === "text")
    .map((b) => b.text)
    .join("");

  const hasReasoning = reasoningBlocks.length > 0;
  const hasText = textBlocks.length > 0;

  const isReasoningPhase = isStreaming && !hasText;
  const isTextPhase = isStreaming && hasText;

  return (
    <div className="ai-response">
      {hasReasoning && (
        <ThinkingBubble
          reasoning={reasoningBlocks}
          isStreaming={isReasoningPhase}
        />
      )}

      {hasText && (
        <div className="ai-text-bubble">
          <p>{textBlocks}</p>
          {isTextPhase && <span className="cursor-blink">▊</span>}
        </div>
      )}
    </div>
  );
}
```

`isReasoningPhase` 和 `isTextPhase` 的区分很实用：

| 阶段 | 条件 | UI 表现 |
| --- | --- | --- |
| 思考阶段 | streaming 且还没有 text | ThinkingBubble 显示 Thinking |
| 作答阶段 | streaming 且已经有 text | 最终答案区显示 cursor |
| 完成阶段 | 不再 streaming | 思考和答案都进入稳定展示 |

这能避免一个常见体验问题：模型还没开始输出最终答案时，用户看到空白等待。ThinkingBubble 至少能说明系统仍在处理。

## 22.8 边界情况一：没有 reasoning blocks

官方页面提醒，不是每条 AI message 都有 reasoning blocks。如果 `contentBlocks` 只有 text blocks，前端应该直接渲染普通 message bubble。

这条规则很重要，因为 reasoning-capable agent 并不保证每次都输出 reasoning。模型、provider、请求参数、系统策略都可能影响 reasoning blocks 是否存在。

实现上应使用：

```ts
const hasReasoning = reasoningBlocks.trim().length > 0;
```

而不是仅仅检查 `contentBlocks.some(b => b.type === "reasoning")`。因为有些模型会输出空 reasoning block 作为占位。

## 22.9 边界情况二：空 reasoning blocks

官方文档专门提到：有些模型会产生空 reasoning blocks。前端应过滤掉这些空内容。

```ts
const meaningfulReasoning = message.contentBlocks
  .filter((b) => b.type === "reasoning" && b.reasoning.trim().length > 0);
```

如果不做过滤，用户可能看到一个空的 ThinkingBubble。这会造成困惑：用户以为模型有思考内容，但展开后什么也没有。

产品上可以采用规则：只有 meaningful reasoning 存在时才显示 ThinkingBubble；否则只显示最终答案。

## 22.10 边界情况三：多个 reasoning-text cycles

一个 AI message 可能不是“先 reasoning，后 text”这么简单。它可能交替出现多个 reasoning 和 text block。官方建议，如果需要保留这种 interleaving，就按 `contentBlocks` 原顺序渲染：

```ts
message.contentBlocks.forEach((block) => {
  if (block.type === "reasoning") {
    // Render ThinkingBubble
  } else if (block.type === "text") {
    // Render text paragraph
  }
});
```

什么时候需要保留 interleaving？

| 需求 | 推荐 |
| --- | --- |
| 普通聊天体验 | 合并所有 reasoning，合并所有 text |
| 调试模型生成顺序 | 按 block 顺序渲染 |
| 教学场景 | 可以按阶段展示 reasoning 与 answer |
| 高风险审计 | 保留原始 block 顺序更有价值 |

合并方式更简单，UI 更清爽；按序方式更忠实，但界面可能更复杂。不要无意识地选择，应根据产品目标决定。

## 22.11 样式与可访问性

官方最佳实践强调几件事：默认折叠、显示字符数、视觉区分、展开动画、ARIA 属性和预览截断。

可以整理成前端检查表：

| 项目 | 建议 |
| --- | --- |
| 默认状态 | collapsed，而不是默认展开 |
| 视觉样式 | 与最终答案明显区分，避免混淆 |
| 字符数 | 展示 reasoning 长度，帮助用户判断是否展开 |
| 预览 | 折叠时展示短 preview，避免完全黑盒 |
| 动画 | 展开和收起要平滑，但不要影响性能 |
| 可访问性 | toggle button 使用 `aria-expanded` 和 `aria-controls` |
| 文本容器 | 使用可滚动区域，防止长 reasoning 撑破布局 |

ThinkingBubble 的交互本质上是 disclosure widget。因此它应该符合常规可访问性语义，而不是只靠 div 和 click handler 实现。

## 22.12 隐私、合规与产品边界

Reasoning tokens 的展示有价值，但也要谨慎。Reasoning 可能包含模型对用户、数据、工具结果的中间分析。对某些产品而言，直接展示完整 reasoning 可能不合适。

需要考虑：

| 风险 | 处理建议 |
| --- | --- |
| 暴露敏感数据 | 对 reasoning 也应用 PII redaction 或权限控制 |
| 用户误把 reasoning 当最终答案 | 视觉上明确标记为思考过程 |
| 过度信任模型推理 | 在 UI 中避免把 reasoning 当作证据本身 |
| 合规审计要求 | 保留原始 block 或摘要，按权限展示 |
| 模型/provider 差异 | 不承诺所有模型都有 reasoning |

在受监管行业中，reasoning 可能用于审计，但也可能暴露不应展示的信息。工程上应把 reasoning 的展示权限与普通 answer 分开设计。

## 22.13 与其他前端 Pattern 的关系

Reasoning tokens 与其它前端 pattern 有清晰分工：

| Pattern | 关系 |
| --- | --- |
| Markdown messages | text block 可以继续用 Markdown 渲染 |
| Tool calling | reasoning 解释模型为什么调用工具，tool card 展示实际调用 |
| Human-in-the-Loop | 审批人可以参考 reasoning，但决策仍基于 action request |
| Branching chat | 不同分支的 reasoning 可以帮助比较模型路径 |
| Structured output | 最终 text 或 structured result 与 reasoning 要分开 |
| Observability | reasoning UI 面向用户或开发者，LangSmith trace 面向系统调试 |

最重要的边界是：reasoning 不是 tool result，也不是 final answer。它是 `AIMessage` 中一种有类型的中间内容，应有单独的 UI 表达。

## 22.14 实现检查表

构建 Reasoning tokens UI 时，可以按以下清单检查：

| 检查项 | 要求 |
| --- | --- |
| 模型支持 reasoning | 不假设所有模型都会输出 reasoning blocks |
| 使用 `contentBlocks` | 根据 block `type` 分离 reasoning 与 text |
| 过滤空 reasoning | 不显示空 ThinkingBubble |
| 最后一条消息才 streaming | `isStreaming = stream.isLoading && i === lastIndex` |
| 默认折叠 | 不让 reasoning 干扰最终答案 |
| text 单独渲染 | 最终答案与 reasoning 分区显示 |
| 处理多 block | 根据需求选择合并或保留 interleaving |
| 加入可访问性属性 | `aria-expanded`、`aria-controls` 等 |
| 控制长内容布局 | 长 reasoning 可滚动或截断预览 |
| 考虑权限和脱敏 | reasoning 也可能包含敏感信息 |

这份清单能避免两个常见错误：把 reasoning 直接混进最终回答，或者假设 reasoning 永远存在且格式稳定。

## 本章小结

Reasoning tokens 让前端可以展示支持 extended thinking 模型的思考过程。模型在 `AIMessage.contentBlocks` 中输出 `reasoning` 和 `text` 两类 block，前端通过类型过滤把 reasoning 渲染为可折叠 ThinkingBubble，把 text 渲染为最终答案。

本章最重要的工程结论是：reasoning 应该可见，但不能喧宾夺主。默认折叠、视觉区分、过滤空 block、正确处理 streaming 阶段、保留 text 与 reasoning 的语义边界，是实现这类 UI 的关键。对调试、教学、决策支持和审计场景，reasoning tokens 很有价值；对普通聊天体验，则应让用户按需展开。

## 参考资料

- LangChain Docs: Reasoning tokens, https://docs.langchain.com/oss/python/langchain/frontend/reasoning-tokens
- LangChain Docs: Frontend overview, https://docs.langchain.com/oss/python/langchain/frontend/overview
- LangChain Docs: Markdown messages, https://docs.langchain.com/oss/python/langchain/frontend/markdown-messages
- LangChain Docs: Tool calling, https://docs.langchain.com/oss/python/langchain/frontend/tool-calling
- LangChain Docs: Human-in-the-Loop, https://docs.langchain.com/oss/python/langchain/frontend/human-in-the-loop
- LangChain Docs: Branching chat, https://docs.langchain.com/oss/python/langchain/frontend/branching-chat
- LangChain Docs: Messages, https://docs.langchain.com/oss/python/langchain/messages
- LangChain Docs: Streaming, https://docs.langchain.com/oss/python/langchain/streaming
