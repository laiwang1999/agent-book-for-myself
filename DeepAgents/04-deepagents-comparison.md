# 第 4 章 Comparison：Deep Agents 与 Claude Agent SDK 的选型边界

## 导读

这一章对应 Deep Agents 官方文档中的 Comparison with Claude Agent SDK 页面。它不是介绍某一个具体 API，而是在回答一个更靠近架构选型的问题：如果团队要构建一个可投入生产的深度 Agent，应当选择 LangChain Deep Agents，还是选择 Claude Agent SDK？

两者都可以理解为构建 custom agent 的 harness，也就是把模型、工具、执行环境、上下文、状态和交互流程组织起来的运行框架。但它们的默认假设不同：Claude Agent SDK 更贴近 Claude 与 Anthropic 生态，强调在 sandbox 中运行 agent；Deep Agents 则更强调模型、后端、sandbox 和部署方式的可替换性。

因此，本章不会把对比停留在“哪个更强”这种表层判断上，而是从工程系统的角度拆解：Agent 运行在哪里、文件系统和命令执行由谁承载、多用户隔离如何实现、部署服务由谁提供、模型供应商是否可替换，以及团队需要自己补齐哪些生产化能力。

## 4.1 本章要解决的问题

在真实项目中，Agent SDK 的选型通常不是只看 demo 是否能跑通。一个 demo 只需要完成一次任务，而生产系统要处理更多约束：

- 多个终端用户同时使用时，如何隔离文件、命令、凭据和状态？
- Agent 的执行环境是和 sandbox 绑定，还是可以把 sandbox 当成远程工具？
- 服务端是否已经提供 streaming、thread、run history、webhook 和认证能力？
- 模型供应商是否被框架绑定？
- 未来从本地开发迁移到托管平台或自托管环境时，是否需要改代码？

Deep Agents 与 Claude Agent SDK 的差异，主要就集中在这些问题上。换句话说，这一章关注的不是“如何调用模型”，而是“如何把一个 agent runtime 放进真实应用架构里”。

## 4.2 一眼看懂两者差异

官方文档给出的总体判断可以整理为下表：

| 维度 | Deep Agents | Claude Agent SDK |
| --- | --- | --- |
| Agent 运行位置 | 可以运行在 sandbox 内，也可以运行在 sandbox 外并远程调用 sandbox | 运行在 sandbox 内 |
| 执行后端 | 可插拔：local、virtual filesystem、remote sandbox 或 custom backend | 使用所在 sandbox 的本地文件系统 |
| 模型供应商 | 支持 Anthropic、OpenAI、Google 以及大量其他 provider | 面向 Claude，可通过 Anthropic、Bedrock、Vertex、Azure 等通道使用 |
| provider/model 调优 | 支持 harness profiles，将 system prompt、tool、middleware、subagent 调整打包 | 通常在各个模型调用位置用代码配置 |
| 部署方式 | 可使用 LangSmith Managed Deep Agents，也可用 `langgraph build` 构建自托管镜像 | SDK 自托管；Claude managed agents 是独立产品 |
| 多租户 | 内置 scoped threads、per-user sandboxes、RBAC 等能力 | 需要自行构建 |
| License | MIT | MIT，但 Claude Code 本身是 proprietary |

这个表格背后的核心区别是：Claude Agent SDK 把 agent、Claude 模型生态和 sandbox 执行方式绑定得更紧；Deep Agents 则试图把模型、执行后端、sandbox 和部署目标拆成可独立选择的层。

## 4.3 Agent 与执行环境：sandbox 是住所还是工具

理解两者差异，首先要看 agent 与 sandbox 的关系。官方文档提到，Agent 接入 sandbox 通常有两种模式：

1. Agent 运行在 sandbox 内部，并直接操作 sandbox 的本地文件系统。
2. Agent 运行在 sandbox 外部，把 sandbox 当成一个远程工具，通过网络执行命令或读取文件。

Claude Agent SDK 主要采用第一种模式。Agent 位于 sandbox 内，工具调用也面向这个 sandbox 的本地环境。这种模型的优点是心智模型直接：Agent 在哪里运行，就操作哪里的文件和命令。对于 Claude 生态内的开发者来说，这也符合 Claude Code 类产品的使用体验。

Deep Agents 同时支持两种模式。它既可以像 Claude Agent SDK 一样让 agent 运行在 sandbox 内，也可以让 agent 位于一个长期运行的容器或服务中，再通过 remote sandbox 执行命令。这样做的意义在于，Agent 的控制平面与执行平面可以被拆开：

- 控制平面负责模型调用、规划、状态、权限、事件流和用户会话。
- 执行平面负责文件系统、shell、外部命令和隔离环境。

这种拆分对生产系统很重要。因为真正的线上 Agent 往往不只是“打开一个临时环境跑命令”，它还需要被应用服务器管理，被权限系统约束，被日志系统观测，并与多个用户的会话状态关联。Deep Agents 允许团队在这些层之间选择不同实现，而不是只能接受一种固定绑定方式。

## 4.4 Backend：Deep Agents 的可插拔层

Deep Agents 的一个关键抽象是 backend。Backend 可以理解为 Agent 与执行环境之间的连接层，决定文件系统、sandbox、状态和命令执行如何接入 harness。

官方 comparison 页强调，Deep Agents 可以使用 local、virtual filesystem、remote sandbox 或 custom backend。这带来几种常见工程路径：

| Backend 形态 | 适合场景 | 价值 |
| --- | --- | --- |
| Local backend | 本地开发、简单 demo、单用户工具 | 快速验证，不引入复杂基础设施 |
| Virtual filesystem | 测试、受控运行、无需真实文件落盘的流程 | 易于构造状态，适合自动化验证 |
| Remote sandbox | 生产任务执行、隔离 shell、远程代码操作 | 将危险或资源密集操作放到隔离环境 |
| Custom backend | 团队已有执行平台、内部容器系统、专用存储 | 与现有基础设施集成 |

Claude Agent SDK 的执行则更直接地绑定到它所在 sandbox 的本地文件系统。对于单个 agent 或单用户开发体验，这种设计可以减少概念数量。但当系统需要接入自定义执行集群、测试替身或多种隔离策略时，可插拔 backend 会更有弹性。

这里的关键判断是：如果你的 Agent 只是一个运行在 Claude 环境中的单体执行者，固定 sandbox 模型会很自然；如果你的 Agent 是应用平台的一部分，需要被不同执行环境承载，Deep Agents 的 backend 抽象更适合演化。

## 4.5 Multi-tenancy：从单用户工具到多用户应用

多租户是 comparison 页中非常重要的一项。很多 Agent demo 默认只有一个使用者，因此不会暴露隔离问题。一旦 Agent 面向多个终端用户，系统就必须回答：

- 用户 A 的文件不能被用户 B 看到。
- 用户 A 的命令执行环境不能污染用户 B 的环境。
- 每个用户的会话、run history 和 thread 需要独立追踪。
- 外部 API 凭据不能被错误复用。
- 管理员和普通用户的权限范围不同。

在 Claude Agent SDK 模型中，SDK 与 sandbox 绑定。如果要支持多用户，应用开发者通常需要自己写一层 API wrapper：为每个用户启动或分配 sandbox，记录用户与 sandbox 的归属关系，在任务结束后清理资源，并处理异常情况下的回收。

Deep Agents 将这部分能力更多地纳入 harness 层。官方文档提到它支持 scoped threads、per-user sandboxes、run history 和 RBAC。如果使用 LangSmith Sandbox，还可以获得 auth proxy，这样终端用户可以在 sandbox 中调用第三方 API，而应用方不必为每个用户单独预置凭据。

在工程上，这个差异决定了团队要把复杂性放在哪里：

- 使用 Claude Agent SDK 时，多租户隔离主要是应用方的架构任务。
- 使用 Deep Agents 时，多租户隔离更多由框架和部署平台提供基础能力，应用方负责配置和策略选择。

这并不意味着 Deep Agents 不需要系统设计。它只是把常见生产化问题抽象成更靠近 harness 的配置项，而不是要求每个团队从零实现一套 agent server。

## 4.6 Production Agent Server：谁来提供服务端骨架

生产环境中的 Agent 通常不能只作为一个本地函数存在。它需要一个可以被前端、其他服务或外部系统调用的服务端。这个服务端至少要处理：

- HTTP、WebSocket 或 SSE 接口；
- token 或 event streaming；
- conversation thread 管理；
- run history 与状态查询；
- webhook；
- authentication；
- 日志、监控和错误处理。

Claude Agent SDK 的自托管路径意味着，团队需要自己构建这个 server 层：SDK 负责 agent 能力，应用方负责 API、鉴权、streaming 和会话管理。

Deep Agents 的部署则包含 agent server 能力。官方文档提到，Deep Agents deployments 提供 streaming endpoints、thread management、run history、webhooks 和 authentication。这使得它更接近“可部署的 Agent 应用运行时”，而不仅是一个可嵌入的 SDK。

这一点在选型时非常现实。如果团队已有成熟后端平台，并且希望完全掌控服务端协议、鉴权和租户模型，自建 server 并不是问题。但如果团队希望尽快把 Agent 能力交付给真实用户，内置 agent server 会显著减少基础设施工作量。

## 4.7 Managed 与 Self-hosted：部署迁移是否改代码

Claude Agent SDK 和 Claude managed agents 在官方文档中被明确区分为不同产品。也就是说，使用 SDK 写出的 self-hosted 应用，并不会天然直接部署到 Claude 的 managed offering。团队需要根据目标平台处理部署、认证、streaming、服务生命周期等工程问题。

Deep Agents 的设计目标是让同一套 agent 代码可以在两种模式下运行：

- Managed：通过 LangSmith Managed Deep Agents 创建、运行和运维 deep agents。
- Self-hosted：使用 `langgraph build` 生成 standalone Docker image，然后部署到自己的基础设施中。

这个差异适合用“迁移成本”来理解。如果一个团队从一开始就决定完全自托管，并且只使用 Claude 生态，那么 Claude Agent SDK 的路径是清晰的。如果团队希望先在 managed 平台上验证，再迁移到自托管，或者反过来从自托管迁移到托管运维，Deep Agents 的同代码多部署目标会更有吸引力。

## 4.8 LLM：模型、后端和部署是否耦合

Claude Agent SDK 的优势来自它与 Claude 生态的深度配合。模型、工具体验、sandbox 和产品形态之间的支持边界更统一。对于已经明确选择 Anthropic 技术栈的团队，这种一致性是价值，而不是限制。

Deep Agents 则选择另一种路线：模型 provider、execution backend 和 deployment target 可以独立选择。你可以使用 Anthropic，也可以使用 OpenAI、Google 或其他 provider；你可以使用本地 backend，也可以使用 remote sandbox；你可以 managed，也可以 self-hosted。

这种灵活性带来的代价是：团队需要更明确地管理组合复杂度。不同模型的 tool calling 行为、上下文窗口、streaming 格式、结构化输出稳定性和成本都可能不同。Deep Agents 通过 profiles 等机制缓解这个问题，但多 provider 策略仍然需要工程治理。

因此，LLM 维度的选型可以这样判断：

| 判断问题 | 更偏 Deep Agents | 更偏 Claude Agent SDK |
| --- | --- | --- |
| 是否需要跨 provider？ | 是 | 否 |
| 是否已经绑定 Claude 生态？ | 不一定 | 是 |
| 是否希望 model/backend/deployment 独立演化？ | 是 | 否 |
| 是否愿意接受单一生态换取一致体验？ | 不一定 | 是 |

## 4.9 Ecosystem：LangChain 生态与 Anthropic 生态

Deep Agents 属于 LangChain 生态的一部分，因此它天然连接 LangGraph、LangSmith、observability、evaluation、deployment 等工具链。对于已经使用 LangChain 或 LangGraph 的团队，Deep Agents 可以接入同一套工程语境：Graph、thread、checkpoint、run、trace、evaluation 和 deployment。

Claude Agent SDK 则更面向 Anthropic 的产品表面。它适合已经围绕 Claude、Claude Code 或 Anthropic 平台构建工作流的团队。在这种场景下，生态一致性会减少学习成本，也能让团队更直接地利用 Claude 相关能力。

这里没有绝对优劣，只有系统边界不同：

- 如果你的 Agent 是 LangChain/LangGraph 系统的一部分，Deep Agents 更自然。
- 如果你的 Agent 是 Claude-first 的开发工具或内部自动化，Claude Agent SDK 更直接。
- 如果你的目标是构建跨模型、跨部署目标的 Agent 平台，Deep Agents 的抽象更完整。
- 如果你的目标是最大化 Claude 体验的一致性，Claude Agent SDK 的约束反而可能降低复杂度。

## 4.10 选型建议：用场景而不是偏好做判断

可以把选择 Deep Agents 的理由总结为三类。

第一，团队需要模型和基础设施灵活性。只要系统未来可能切换 provider、接入自定义 backend、在 managed 与 self-hosted 之间迁移，Deep Agents 的解耦设计就有实际价值。

第二，团队需要多租户生产化能力。面向真实终端用户的 Agent 应用，通常需要 scoped threads、per-user sandbox、RBAC、run history、streaming 和 authentication。Deep Agents 在这些方面给出更完整的默认路径。

第三，团队已经在 LangChain/LangGraph/LangSmith 生态中构建应用。此时使用 Deep Agents 能减少概念断裂，让 Agent harness、状态管理、观测和部署保持一致。

选择 Claude Agent SDK 的理由也很明确。

第一，团队已经深度投入 Anthropic 生态，并且目标模型就是 Claude。此时 provider 灵活性不一定重要，生态一致性可能更重要。

第二，团队愿意自己构建 API server、认证、streaming、多租户和部署层。对于基础设施能力强的团队，自建这些层可以获得更高控制权。

第三，Agent 的主要使用方式就是在 sandbox 内运行，并直接操作本地文件系统。此时 Claude Agent SDK 的模型简单、直接、符合预期。

## 4.11 工程决策清单

如果你要在项目中做正式选型，可以用下面这组问题推动讨论：

| 问题 | 如果答案是“是”，倾向 |
| --- | --- |
| 是否需要支持多个模型 provider？ | Deep Agents |
| 是否需要把 sandbox 当作远程工具，而不是让 agent 永远运行在 sandbox 内？ | Deep Agents |
| 是否需要多租户隔离、thread、run history、RBAC 等内置能力？ | Deep Agents |
| 是否希望 managed 与 self-hosted 之间尽量不改代码？ | Deep Agents |
| 是否已经明确只使用 Claude，并且围绕 Anthropic 生态构建？ | Claude Agent SDK |
| 是否愿意自己实现 agent server、认证和 streaming？ | Claude Agent SDK |
| 是否主要面向单用户或内部开发者工具？ | Claude Agent SDK 或 Deep Agents 都可 |
| 是否已经在 LangGraph/LangSmith 上构建系统？ | Deep Agents |

这张表不应该被当成机械评分表。更好的用法是把它作为架构评审的提纲：每一个“是”背后都意味着一组维护成本、平台依赖和未来迁移路径。

## 4.12 常见误解

一个常见误解是：Deep Agents 与 Claude Agent SDK 的差异只是支持哪些模型。实际上，模型 provider 只是差异之一。更深层的差异在于 runtime architecture：Agent 与 sandbox 的绑定方式、backend 是否可插拔、server 能力是否内置、多租户是否由框架处理。

第二个误解是：自托管一定比 managed 更可控。自托管确实给团队更高控制权，但也意味着团队要承担服务端、安全、隔离、观测和升级成本。Managed 则把一部分运维复杂度交给平台。Deep Agents 同时提供 managed 与 self-hosted 路径，适合希望保留迁移弹性的团队。

第三个误解是：Deep Agents 的灵活性没有代价。事实上，灵活性会带来组合复杂度。多 provider、多 backend、多部署目标意味着测试矩阵会变大。工程团队需要通过 profiles、配置管理、集成测试和 observability 来约束这种复杂度。

## 本章小结

Deep Agents 与 Claude Agent SDK 都是构建 custom agent 的 harness，但它们服务的系统边界不同。Claude Agent SDK 更适合 Claude-first、sandbox-first、自托管且愿意自建服务端能力的团队。Deep Agents 更适合需要跨模型、跨后端、支持多租户、并希望 managed 与 self-hosted 都可走通的 Agent 应用。

从架构角度看，本章最重要的判断是：Claude Agent SDK 更像围绕 Claude 生态组织的 agent SDK；Deep Agents 更像面向生产 Agent 应用的可组合 runtime。选择哪一个，不应只看示例代码是否短，而要看团队愿意把多租户、执行环境、部署、认证和模型治理这些复杂度放在哪一层。

## 参考资料

- [Comparison with Claude Agent SDK](https://docs.langchain.com/oss/python/deepagents/comparison)
- [Deep Agents Overview](https://docs.langchain.com/oss/python/deepagents/overview)
- [Deep Agents Customization](https://docs.langchain.com/oss/python/deepagents/customization)
- [Deep Agents Backends](https://docs.langchain.com/oss/python/deepagents/backends)
- [Deep Agents Profiles](https://docs.langchain.com/oss/python/deepagents/profiles)
- [Claude Agent SDK](https://platform.anthropic.com)
