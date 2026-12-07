# SafeGate-AI 🛡️

[![SafeGate-AI Security & TDD Gate](https://github.com/xskyyi0916-pixel/SafeGate-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/xskyyi0916-pixel/SafeGate-AI/actions/workflows/ci.yml)

**SafeGate-AI** 是一个采用 **SDD（规范驱动）+ TDD（测试驱动）+ Harness 护栏工程** 构建的企业级 **AI 安全知识库与 Agent 护栏网关**，聚焦解决大型企业/国企/基建行业接入大模型时的四大核心风险：**越权泄密、知识库投毒、提示词注入、Agent 过度授权**。

---

## 核心架构特性

* **四重检索前权限门禁（Pre-filtering RBAC + ABAC）**：在相似度打分前强制过滤未授权、草稿及废止文档，杜绝“先全库召回再靠 Prompt 遮挡”的安全隐患。
* **全链路参数化审计日志**：基于 SQLite 参数化查询记录每一次请求的身份、密级、命中文档与延迟，原生防范 SQL 注入并满足等保审计追溯要求。
* **云端自动化 TDD 安全门禁**：集成 GitHub Actions CI，每次提交自动运行 `pytest` 越权阻断、抗投毒与防注入验证套件。
* **后续里程碑（见 [SPEC.md](./SPEC.md)）**：AI 安全护栏（防直接/间接注入 + PII 脱敏）→ 三层路由与 Verifier 防幻觉 → LangGraph 人工审批闭环 → Streamlit 在线演示台与 OWASP 30+ 红队评测。

---

## 云端一键运行（零本地环境依赖）

点击仓库右上角 **`Code` → `Codespaces` → `Create codespace on main`**，待云端环境初始化完成后运行：

```bash
pytest -v
```
