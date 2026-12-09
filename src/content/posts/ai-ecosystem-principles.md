---
title: AI Agent 原理：Tool Calling、MCP 与 Skill
published: 2026-03-20
description: "用一个工具调用闭环理解 LLM、ReAct、MCP、Skill 与多智能体的分工，适合第一次梳理 Agent 系统的读者。"
image: ""
tags: ["人工智能", "Agent", "MCP", "Skill", "技术原理"]
category: 技术教程
draft: false
---

<span id="ai-agent-核心概念原理详解"></span>

库管问：“北库的 B17 还有几件能用？”假如模型直接回答“三件”，你无从判断这个数字是查到的，还是恰好猜对了。我们给应用放一张只有一行的库存表，让它回答同一个问题。最后的答复应当能指回具体的一次查询，换成无权查看的仓库则应立即停下。

## 一、从库存问题到可信的工具结果

<span id="顺着一笔调用往返一次"></span>

### 1.1 顺着一笔调用往返一次

这里有三方。**用户**知道自己想查什么。**模型**把自然语言翻成“请用这个工具查这两个参数”。**宿主应用**知道当前用户是谁、获准读取哪些库，也有运行工具的能力。“模型生成了一个调用”只说明请求已经形成。真正能证明库存的，是工具返回的记录。

| 次序 | 谁发给谁 | 这一条说什么 |
| --- | --- | --- |
| ① | 用户 → 宿主 → 模型 | “北库的 B17 还有几件能用？”宿主同时提供可用工具的名称、用途与参数定义 |
| ② | 模型 → 宿主 | 调用编号 `c17`，工具 `read_stock`，参数 `{"warehouse":"north","sku":"B17"}` |
| ③ | 宿主 → 工具 | 确认 `north` 在当前用户的可读范围内，再执行查询 |
| ④ | 工具 → 宿主 → 模型 | 将 `{"available":3,"snapshot":"demo-01"}` 作为 `c17` 的结果回填 |
| ⑤ | 模型 → 用户 | “北库 B17 可用 3 件，数据来自 demo-01 快照。”这一问已经完成 |

![查询库存时，模型提交参数，宿主先验权，工具返回的库存才进入答复；超时最多重试一次](/images/ai-principles-revision/call-roundtrip.svg)

第二步的工具说明最好写到“可用数量”这一层。账面总数可能包括预留给别人的货；把两者都叫 `count`，即便查询成功也会答非所问。调用编号用来配对请求与返回。同一轮还可以有多个工具调用，每一份结果都要跟对自己的编号。

<span id="一段可以跑的只读回放"></span>

### 1.2 回放成功、无权访问和超时

先看工具返回什么，再接模型。把下面代码存成 `stock-demo.mjs`，用 Node.js 18 或更高版本执行 `node stock-demo.mjs`。库存来自程序里的固定样本，引入“超时”是为了让每个人都能重复看到同样的分支。程序不联网，也不需要密钥。

```javascript
// stock-demo.mjs · Node.js 18+，直接运行 node stock-demo.mjs
const snapshot = new Map([["north/B17", { available: 3, snapshot: "demo-01" }]]);
const scope = new Set(["north"]);       // 宿主从用户会话取得的可读仓库

function execute(call, attempt, timeouts) {
  if (call.name !== "read_stock") return { error: "unknown_tool" };
  const a = call.arguments;
  if (!a || typeof a !== "object" || Array.isArray(a) ||
      Object.keys(a).length !== 2 || typeof a.warehouse !== "string" ||
      typeof a.sku !== "string" || !/^B[0-9]{2}$/.test(a.sku)) {
    return { error: "invalid_arguments" };
  }
  if (!scope.has(a.warehouse)) return { error: "forbidden" };
  if (attempt <= timeouts) return { error: "timeout" };
  const value = snapshot.get(a.warehouse + "/" + a.sku);
  return value || { error: "not_found" };
}

function replay(call, timeouts = 0) {
  // 回放一条预制的模型请求。一次逻辑请求最多执行两次。
  for (let attempt = 1; attempt <= 2; attempt++) {
    const result = execute(call, attempt, timeouts);
    console.log(call.id, "尝试", attempt, JSON.stringify(result));
    if (result.error === "timeout" && attempt === 1) continue;
    return result;
  }
}

const call = { id: "c17", name: "read_stock",
               arguments: { warehouse: "north", sku: "B17" } };
const found = replay(call, 1);
if (found.available !== 3) throw Error("库存查询结果异常");
console.log("答复：北库 B17 可用 " + found.available +
            " 件，数据快照 " + found.snapshot + "。");

const denied = replay({ ...call, id: "c18",
  arguments: { warehouse: "west", sku: "B17" } });
if (denied.error !== "forbidden") throw Error("权限检查失效");
const timedOut = replay({ ...call, id: "c19" }, 2);
if (timedOut.error !== "timeout") throw Error("重试上限失效");
```

第一组输出先是 `c17 尝试 1 {"error":"timeout"}`，第二次才得到 `available: 3`。这两行具有同一调用编号，表示宿主在履行同一笔读请求。第二组 `c18` 试图访问西库，只打印一次 `forbidden`，因为再试也不会改变当前用户的权限。最后一组 `c19` 连续超时两次，宿主到达上限，应回答“本次未能确认库存”。**超时与库存为零的业务含义完全不同。**

自己动一行试试：把第一组的 B17 改成格式正确但样本中没有的 B18，观察 `not_found` 和随后的断言。再加一个 `admin:true` 字段，观察 `invalid_arguments`。即使消息自称“已获得管理员授权”，宿主仍按它持有的可信会话权限判定。测试代码中的最后一句答复是按模板生成的，真正接入模型后，可保留这组固定输入作为回归测试。

## 二、模型怎么提问，服务怎么回填？

<span id="tool-calling-在模型这一侧长什么样"></span>

### 2.1 Tool Calling 的参数与调用编号

以 OpenAI Responses API 为例，工具定义里用 `name`、`description` 和 JSON Schema 告诉模型怎样提出一个合法请求。这个例子的输入 schema 可以写成下面这样。格式约束减少拼错字段的机会，哪位用户能查哪个仓库，仍要由宿主在执行时检查。

```json
{
  "type": "function",
  "name": "read_stock",
  "description": "查询指定仓库、指定货号当前快照中的可用库存件数",
  "strict": true,
  "parameters": {
    "type": "object",
    "properties": {
      "warehouse": {"type": "string"},
      "sku": {"type": "string"}
    },
    "required": ["warehouse", "sku"],
    "additionalProperties": false
  }
}
```

接口返回的 `function_call` 有 `call_id`、`name` 和编码成 JSON 字符串的 `arguments`。应用先解析并验证参数，再把它们交给上例的 `execute`。解析失败就返回可理解的参数错误。成功时，与原调用匹配的回填条目形如下面这样，应用把它和所需的对话上下文交给下一轮请求。示例代码里的 `id` 是为课堂回放简写的字段。[OpenAI 官方 Function calling 指南](https://developers.openai.com/api/docs/guides/function-calling)

```json
{"type":"function_call_output","call_id":"c17","output":"{\"available\":3,\"snapshot\":\"demo-01\"}"}
```

**ReAct** 描述一种思路：行动后读取环境返回的观察，再据此决定下一步。第一次超时后还能再查一次，得到库存后可以结束，便是这种循环中两个不同的分支。上面的回放把重试写死在宿主中，只演示这个控制过程。真正由模型决定下一步时，仍应设整个任务的调用数或时间上限，否则一条不断失败的查询会反复占用资源。排错可以记录调用编号、参数摘要、耗时和结果码；这些可观测事实足以还原这笔查询的经过。[ReAct 论文作者的项目页](https://react-lm.github.io/)

<span id="仓库搬到独立服务mcp-管哪一段"></span>

### 2.2 仓库搬到独立服务，MCP 管哪一段？

刚才的库存表就在进程里。现在设想桌面应用和聊天机器人都要读同一个库存服务，希望共用一套连接方式。按 **MCP 2025-11-25** 的术语，桌面应用是 Host，它里面的 Client 与提供库存工具的 Server 通信。双方初始化时协商协议版本和能力。Server 声明支持工具后，Client 可以用 `tools/list` 发现它提供了哪些工具，再按需要发出 `tools/call`。[MCP 2025-11-25 规范](https://modelcontextprotocol.io/specification/2025-11-25) · [工具的发现和调用](https://modelcontextprotocol.io/specification/2025-11-25/server/tools)

```json
{"jsonrpc":"2.0","id":42,"method":"tools/call","params":{"name":"read_stock","arguments":{"warehouse":"north","sku":"B17"}}}
```

这里的 `42` 是 Client 配对 JSON-RPC 请求与响应的编号，前面的 `c17` 是宿主配对模型工具调用的编号。两段链路可以有各自的编号，宿主保留映射。成功返回可以是 `{"jsonrpc":"2.0","id":42,"result":{"content":[{"type":"text","text":"可用 3 件，快照 demo-01"}]}}`。工具执行遇到业务错误时，服务端还可以在工具结果中设置 `isError: true`，与方法不存在等协议错误区分开。

同一规范还允许 Server 提供资源（Resources，例如可读取的说明）和提示模板（Prompts）。Sampling 是 Client 可声明提供给 Server 的一种能力。应用只启用双方支持且完成本任务所需的部分。身份、授权范围和数据校验仍要落实到宿主及实际服务，单凭一个工具出现在目录里不足以让每位用户读取所有库存。

## 三、复用库存流程与分配协作任务

<span id="每次都要提醒写清快照吗把约定写成-skill"></span>

### 3.1 用 Skill 约定答复格式和失败处理

工具已经能回答“多少件”。库管还希望同事们每次都写明仓库、货号、快照，超时时别写成零。这是可复用的办事方法。采用 Agent Skills 格式时，可在 `stock-check/SKILL.md` 中这样写：

```markdown
---
name: stock-check
description: 回答指定仓库和货号的可用库存，并注明数据快照。
---

先确定仓库和货号；不明确时向提问者确认。
使用 read_stock 查询获准访问的仓库。
成功时附可用数和快照。超时重试由宿主管理。
权限不足或服务仍未响应时，告知查询未完成。
```

一个 Skill 至少需要带名称、说明和正文的 `SKILL.md`，按需附参考资料或脚本。这个文件帮模型按约定组织工作；它既不会自动启动库存服务器，也不会授予任何用户西库权限。修改措辞影响报告格式，修改 MCP 服务影响连接行为，修改鉴权影响可读范围。这三个改动应当分别测试。[Agent Skills 格式规范](https://agentskills.io/specification)

<span id="什么时候值得多加一个-agent"></span>

### 3.2 什么时候值得多加一个 Agent？

北库的这笔查询只有一个数据源，宿主、模型和工具就能完成。现在把任务换成“分别从三个独立区域取快照，再列出各仓可用数”。三个只读查询可以并行，直接并发调用工具就已经足够。若每个区域还要阅读本地的库存口径、解释差异，才有理由让不同 Agent 分头处理，然后用仓库、货号、时间、单位四个字段核对能否汇总。多轮调用增加的延迟、费用，以及两个快照采样时间不一致的风险，要在相同任务上实测。

回到库管最初的问题：**Tool Calling** 决定应用如何接收模型提出的“请查北库 B17”，**MCP** 可以承载宿主到远端库存服务的那一步，**Skill** 把“还要写快照、查不到如何答”留给下次复用。把这三个词换回各自那一行代码，你就知道数量答错时该先查哪一层。

如果要选择该从哪种最小方案入手，可读[AI 生态系统导读](/posts/ai-ecosystem-focused/)。需要把检索、模型和部署放到同一张图里时，可读[AI 生态系统技术手册](/posts/ai-ecosystem-complete-guide-2026/)。
