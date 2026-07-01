# 第 49 章 Integration Testing：用真实模型和外部服务验证 Agent 协作

## 导读

这一章对应 LangChain 官方文档中的 Integration testing 页面。上一章讲 Unit testing，重点是用 `GenericFakeChatModel` 和 `InMemorySaver` 在不调用真实 API 的情况下测试确定性逻辑。本章则进入下一层：当 Agent 接入真实 LLM API、真实工具、真实凭证和外部服务时，如何组织集成测试。

Integration tests 的目标不是重复 unit tests，而是验证组件组合后真的能工作。真实模型是否能理解 tool description，真实 API key 是否有效，外部服务是否可访问，网络延迟是否可接受，工具调用参数是否符合真实 provider 的格式，这些都只有集成测试才能暴露。

但是，集成测试也有代价。它更慢，需要 API credentials，会产生真实费用，还会受到 LLM 非确定性的影响。因此，LangChain 文档强调：要把 unit tests 和 integration tests 分开，用结构化断言替代精确文本断言，并通过成本控制和 HTTP 录制回放降低运行负担。

## 49.1 本章要解决的问题

Unit tests 可以证明代码能处理预设响应，但不能证明真实模型和真实服务能协同工作。比如：

- fake model 会按你写的脚本调用 `get_weather`，但真实模型可能不会。
- 工具函数本身通过 unit test，但真实 API key 可能失效。
- 本地 fake retriever 返回固定文档，但真实向量库可能为空或延迟过高。
- mock HTTP client 返回成功，但生产 API 返回 401、429 或 schema 变化。
- prompt 在 fake 测试中无所谓，但真实模型可能因为描述不清而生成错误参数。

Integration testing 解决的是这些跨边界问题。它验证 Agent 在接近真实运行环境下是否能完成关键路径。

但它不是端到端大而全测试。好的集成测试应尽量小而明确：每个测试验证一个真实协作点，例如“真实模型是否会调用天气工具”，而不是一次测试串联十个工具、三个外部服务和复杂多轮对话。

## 49.2 单元测试与集成测试必须分开

官方文档首先强调：integration tests 更慢，而且需要 API credentials，所以应该与 unit tests 分开。这样，开发者可以在每次修改时快速运行 unit tests，把 integration tests 留给 CI、预部署检查或手动验证。

推荐做法是使用 pytest marker：

```python
import pytest

@pytest.mark.integration
def test_agent_with_real_model():
    agent = create_agent("claude-sonnet-4-6", tools=[get_weather])
    result = agent.invoke({
        "messages": [HumanMessage(content="What's the weather in SF?")]
    })
    assert len(result["messages"]) > 1
```

然后在 pytest 配置中声明 marker，并默认排除 integration tests：

```toml
[pytest]
markers =
    integration: tests that call real LLM APIs
addopts = -m "not integration"
```

需要运行集成测试时显式执行：

```bash
pytest -m integration
```

这个分离非常重要。否则测试套件会变慢、变贵、变不稳定，开发者最终会倾向于不跑测试。

## 49.3 API keys：真实凭证只从环境读取

Integration tests 需要真实 API credentials。官方文档建议从环境变量读取，不要把 key 写入源码。

在 `conftest.py` 中可以用 fixture 检查必要 key：

```python
import os
import pytest

@pytest.fixture(autouse=True)
def check_api_keys():
    if not os.environ.get("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY not set")
```

这样，本地没有配置 key 时，测试会被 skip，而不是失败或误用空 key。

本地开发可以用 `.env`：

```text
OPENAI_API_KEY=sk-...
```

并在 `conftest.py` 中加载：

```python
from dotenv import load_dotenv

load_dotenv()
```

关键规则是：`.env` 必须加入 `.gitignore`。CI 环境中应通过 GitHub Actions secrets、GitLab CI variables 或其他 secrets management 注入，不要把凭证写进测试代码、cassette 或日志。

## 49.4 结构化断言：不要精确匹配自然语言回答

LLM response 具有非确定性。Integration tests 如果断言完整文本完全相等，会非常脆弱。官方文档建议 assert on structure, not content。

例如，测试天气 Agent 时，不要断言最终回答必须逐字等于某句话，而应检查：

- 结果中是否有多条 messages；
- 是否出现 `get_weather` tool call；
- 最后一条消息是否是 `AIMessage`；
- 最终内容非空。

官方示例的核心断言是：

```python
tool_calls = [
    tc
    for msg in messages
    if hasattr(msg, "tool_calls")
    for tc in (msg.tool_calls or [])
]

assert any(tc["name"] == "get_weather" for tc in tool_calls)
assert isinstance(messages[-1], AIMessage)
assert len(messages[-1].content) > 0
```

这类断言关注行为结构，而不是自然语言细节。它更适合真实模型测试，因为模型可以用不同措辞表达同样内容，但关键行为应该稳定。

## 49.5 集成测试应该断言什么

Agent 的集成测试可以断言多个层次。

| 断言对象 | 示例 |
| --- | --- |
| Message structure | 最后一条是否为 `AIMessage`，消息数量是否合理 |
| Tool selection | 是否调用了预期 tool，是否没有调用禁止 tool |
| Tool arguments | 参数是否包含必要字段，类型是否正确 |
| Tool result propagation | 工具返回是否出现在后续消息中 |
| State update | graph state 是否包含预期字段 |
| Error behavior | API 失败时是否返回可控错误 |
| Latency | 是否在合理时间内完成 |
| Output shape | structured output 是否符合 schema |

对于更严格的轨迹断言，文档建议使用 AgentEvals evaluators。它们支持 fuzzy matching，例如 `unordered` 和 `superset`，适合在不要求完全一致的情况下评估工具调用轨迹。

## 49.6 成本与延迟控制

Integration tests 会产生真实模型费用和网络延迟。官方文档给出几条降低成本的实践。

第一，使用更小模型。对于只验证 tool calling 和 response structure 的测试，不一定需要生产最强模型。可以使用类似 `gemini-3.1-flash-lite` 的轻量模型。

第二，设置 `max_tokens`，限制响应长度：

```python
agent = create_agent(
    "gemini-3.1-flash-lite",
    tools=[get_weather],
    model_kwargs={"max_tokens": 256},
)
```

第三，限制测试范围。每个测试只验证一个行为，不要在一个集成测试里串联太多 LLM 调用。

第四，选择性运行。集成测试不应在每次文件保存时自动跑，可以放在 CI、pre-deploy 或夜间任务里。

可以把运行层级设计成：

| 运行时机 | 测试范围 |
| --- | --- |
| 本地每次修改 | Unit tests |
| PR / CI | 少量 smoke integration tests |
| 发布前 | 关键路径 integration tests |
| Nightly | 更完整 integration + eval suite |

## 49.7 HTTP 录制回放：减少重复真实调用

对于频繁运行的 CI 测试，文档建议使用 VCR 风格的 HTTP 录制回放。第一次运行时记录 HTTP 请求和响应，后续运行直接重放，不再发真实网络请求。

Python 中常用：

- `vcrpy`：记录 HTTP request/response 到 YAML cassette；
- `pytest-recording`：与 pytest 集成；
- `@pytest.mark.vcr()`：标记需要录制回放的测试。

配置示例：

```python
import pytest

@pytest.fixture(scope="session")
def vcr_config():
    return {
        "filter_headers": [
            ("authorization", "XXXX"),
            ("x-api-key", "XXXX"),
        ],
        "filter_query_parameters": [
            ("api_key", "XXXX"),
            ("key", "XXXX"),
        ],
    }
```

这段配置用于过滤 cassette 中的敏感信息。没有这一步，API key 可能被写入 YAML 文件并提交到仓库。

pytest 配置：

```toml
[pytest]
markers =
    vcr: record/replay HTTP via VCR
addopts = --record-mode=once
```

`--record-mode=once` 表示第一次运行录制，后续运行回放。

## 49.8 VCR 的优势与风险

HTTP 录制回放可以显著降低成本和延迟，但它不是万能方案。

优势：

- 后续运行不再调用真实 API；
- CI 更快、更便宜、更稳定；
- 可以复现某次 API 行为；
- 适合高频回归测试。

风险：

- cassette 会过期；
- prompt、工具或预期轨迹变了，旧 cassette 会导致测试失败；
- provider API 行为变更不会被回放测试发现；
- 如果过滤不完整，敏感信息可能泄漏；
- cassette 可能让你误以为真实服务仍然可用。

官方文档提醒：当你修改 prompts、新增 tools 或改变 expected trajectories 时，保存的 cassettes 会过时。应删除对应 cassette files，并重新运行测试录制新交互。

因此，VCR 适合“稳定场景的回归测试”，不适合完全替代真实 API smoke tests。建议保留少量不使用 VCR 的真实连通性测试。

## 49.9 集成测试的组织方式

一个实用目录结构可以是：

```text
tests/
├── unit/
│   └── test_tools.py
├── integration/
│   └── test_weather_agent.py
├── cassettes/
│   └── test_weather_agent.yaml
├── conftest.py
└── pytest.ini
```

其中：

- `unit/` 默认运行，不需要真实 API；
- `integration/` 用 `@pytest.mark.integration` 标记；
- 使用 VCR 的测试再加 `@pytest.mark.vcr()`；
- `conftest.py` 加载环境变量、检查 keys、配置 VCR 过滤；
- `pytest.ini` 控制默认排除 integration tests。

团队可以在 CI 中配置多个 job：

| Job | 命令 | 目的 |
| --- | --- | --- |
| unit | `pytest` | 快速验证确定性逻辑 |
| integration-smoke | `pytest -m integration` | 验证真实模型和关键服务 |
| vcr-regression | `pytest -m vcr` | 回放已录制轨迹，做低成本回归 |

## 49.10 处理 Flakiness 的策略

Integration tests 天然比 unit tests 更容易 flaky，因为它依赖真实模型和网络服务。

降低 flakiness 的策略包括：

- 断言结构而不是完整文本；
- 降低温度或使用更稳定配置；
- 设置合理超时；
- 对网络临时错误做少量重试；
- 避免测试依赖实时变化数据；
- 使用 VCR 固化常见路径；
- 将高波动测试移出必跑 CI；
- 对失败 trace 做记录，判断是产品问题还是测试问题。

需要注意，如果真实模型经常不调用预期工具，不应简单把测试放宽到“只要返回非空即可”。这可能说明 prompt 或 tool description 本身不稳定。集成测试失败往往暴露了真实用户也可能遇到的问题。

## 49.11 与 Agent Evals 的衔接

Integration tests 适合验证真实组件“能不能协同工作”。但当你需要判断复杂轨迹是否“足够好”，就应进入 Agent Evals。

例如：

- 多个工具调用顺序是否合理；
- 是否在信息不足时追问；
- 是否避免不必要工具；
- 最终答案是否 grounded；
- 工具调用集合是否是预期集合的 superset；
- 多个路径是否都可接受。

这些很难用简单 pytest 断言表达。AgentEvals 的 deterministic matching 和 LLM-as-judge 更适合评估开放式行为。

可以把测试层级理解为：

| 层级 | 核心问题 |
| --- | --- |
| Unit tests | 代码机制是否正确 |
| Integration tests | 真实模型和真实服务是否能协同 |
| Agent Evals | 整体轨迹和回答质量是否达到标准 |

## 49.12 实现检查表

为 LangChain Agent 写 integration tests 时，可以按下面顺序检查。

| 检查项 | 推荐判断 |
| --- | --- |
| 是否与 unit tests 分离 | 使用 `@pytest.mark.integration` |
| 默认是否排除 integration | `addopts = -m "not integration"` |
| API keys 是否安全 | 从环境变量读取，不写源码 |
| 本地 `.env` 是否忽略 | `.env` 加入 `.gitignore` |
| CI secrets 是否正确 | 使用 CI provider 的 secrets management |
| 断言是否结构化 | 检查 message type、tool call、参数形状，而非完整文本 |
| 是否控制模型成本 | 小模型、`max_tokens`、限制测试范围 |
| 是否选择性运行 | CI/pre-deploy/nightly 分层 |
| 是否使用 VCR | 高频测试可录制回放 HTTP |
| 是否过滤敏感信息 | headers、query params、body 中的 key 都要处理 |
| cassette 是否可刷新 | prompt/tool 变化后删除并重新录制 |
| 是否保留真实 smoke test | 不要完全依赖回放替代真实连通性 |

Integration tests 的价值在于暴露真实边界问题。它们不应该太多，也不能太松。好的集成测试用少量真实调用覆盖最关键的协作路径。

## 本章小结

Integration testing 用真实 LLM APIs 和外部服务验证 Agent 的组件协作。它不同于 unit testing：unit tests 使用 fakes 和 mocks，速度快、成本低；integration tests 真实发起网络调用，用来确认模型、工具、凭证、外部服务和延迟都符合预期。

本章最重要的判断有三点。第一，集成测试必须与单元测试分离，用 pytest markers 控制默认运行范围。第二，LLM 输出非确定，因此断言应关注结构和轨迹，例如 message type、tool call 名称、参数形状和最终消息是否存在，而不是逐字匹配回答。第三，真实 API 测试需要成本和安全治理：用环境变量管理 key，用小模型和 `max_tokens` 控制费用，用 VCR 录制回放减少重复调用，并过滤所有敏感信息。

读完这一章后，读者应该能为 LangChain Agent 建立一套真实模型集成测试：本地和 CI 都能安全运行，成本可控，断言稳定，并能与 unit tests 和 Agent Evals 形成清晰分工。

## 参考资料

- LangChain Docs: Integration testing  
  https://docs.langchain.com/oss/python/langchain/test/integration-testing
- LangChain Docs: Unit testing  
  https://docs.langchain.com/oss/python/langchain/test/unit-testing
- LangChain Docs: Agent Evals  
  https://docs.langchain.com/oss/python/langchain/test/agent-evals
- pytest markers  
  https://docs.pytest.org/en/stable/example/markers.html
- python-dotenv  
  https://pypi.org/project/python-dotenv/
- vcrpy  
  https://pypi.org/project/vcrpy/
- pytest-recording  
  https://pypi.org/project/pytest-recording/
