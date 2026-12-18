# SafeGate-AI 🛡️

[![SafeGate-AI Security & TDD Gate](https://github.com/xskyyi0916-pixel/SafeGate-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/xskyyi0916-pixel/SafeGate-AI/actions/workflows/ci.yml)

**SafeGate-AI** 是一个采用 **SDD（规范驱动）+ TDD（测试驱动）+ Harness 护栏工程** 构建的企业级 **AI 安全知识库与 Agent 护栏网关**，聚焦解决大型企业/国企/基建行业接入大模型时的四大核心风险：**越权泄密、知识库投毒、提示词注入、Agent 过度授权**。

---

## 核心架构特性

* **四重检索前权限门禁（Pre-filtering RBAC + ABAC）**：在相似度打分前强制过滤未授权、草稿及废止文档，杜绝“先全库召回再靠 Prompt 遮挡”的安全隐患。
* **OWASP AI 安全防火墙（`guardrails.py` v2 两级漏斗）**：入口先做反混淆预处理（NFKC / 去零宽 / 去中文拆字空格 / Base64 解码）→ L3.1 硬规则与多信号风险分（带正常安全咨询降权防误杀）→ 仅灰区请求触发 L3.2 可插拔 `SemanticGuard` 语义复判；入模前清洗外部文档中的**间接提示词注入**；输出侧自动脱敏身份证、手机号、邮箱与银行卡 PII。
* **三层路由 + Verifier v2 防幻觉（`router.py` & `verifier.py`）**：L1 权限感知高频缓存 `<50ms` 直返（实测混合流量降低 LLM 调用 `≥40%`）；L2 经 Verifier v2 两级漏斗核对（V1 查空库拒答、伪造 `[doc_id]` 引用、数字/桩号精确比对、严禁↔允许极性反转；V2 仅对灰区同义改写调用可插拔 `EntailmentJudge`），不达标自动降级为权威原文摘录。
* **全链路参数化审计日志**：基于 SQLite 参数化查询记录每一次 L1/L2/L3 请求的身份、密级、命中文档与延迟，原生防范 SQL 注入并满足等保审计追溯要求。
* **云端自动化 TDD 安全门禁**：集成 GitHub Actions CI，每次提交自动运行 **39 项** `pytest` 越权阻断、抗投毒、反混淆防注入、防误杀、硬事实核对、LLM 路由工厂与防幻觉验证套件。
* **多模型可插拔推理层（`llm_client.py`）**：基于环境变量自动切换 **Gemini API（官方 `google-genai` Interactions API + `gemini-4-hydrogen`，默认 `store=False` 保护隐私）** → **国产 OpenAI 兼容模型（DeepSeek / Qwen / Ollama）** → **离线 `DeterministicMockLLM`**。
* **后续里程碑（见 [SPEC.md](./SPEC.md)）**：LangGraph 最小权限 Agent 与人工审批闭环 → Streamlit 在线演示台与 OWASP 30+ 红队评测。

---

## 3D 实时单步调试平台 v3.0（零模拟 · 直连真实 FastAPI 后端）

* **Architecture-as-Code 数据源**：[docs/architecture.json](./docs/architecture.json)
* **在云端 Codespaces 启动真实后端（自动转发端口 8000，直连 `GEMINI_API_KEY`）**：
  ```bash
  uvicorn safegate.api:app --host 0.0.0.0 --port 8000
  ```
* **支持 7×24 永久云端部署**：仓库内置 `Dockerfile`（默认监听 `7860`），可直接部署到 Hugging Face Spaces / Render / Railway 并配置 `GEMINI_API_KEY`（及可选防刷口令 `SAFEGATE_DEMO_PIN`）。
* **静态预览入口**：[https://xskyyi0916-pixel.github.io/SafeGate-AI/](https://xskyyi0916-pixel.github.io/SafeGate-AI/)（需在顶部填入真实后端地址，绝不使用假 Mock）。

---

## 云端一键运行（零本地环境依赖）

点击仓库右上角 **`Code` → `Codespaces` → `Create codespace on main`**，待云端环境初始化完成后运行：

```bash
pytest -v
```
