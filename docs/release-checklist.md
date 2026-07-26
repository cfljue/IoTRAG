# GitHub 公开发布检查清单

这份清单面向仓库所有者。代码治理完成不等于已经适合公开，尤其需要确认法律授权和 Git 历史。

## 必须由所有者决定

- [ ] 选择许可证并添加 `LICENSE`；未添加时默认保留全部权利
- [ ] 确认仓库名、公开/私有可见性和组织归属
- [ ] 确认简历、公司名称、项目时间和量化指标可公开
- [ ] 确认所有示例文档、截图、Logo 和数据有公开权利

## 上传前本地检查

- [ ] `git status` 中没有 `.env`、数据库、模型、会话、日志和个人计划文件
- [ ] 对完整 Git 历史执行密钥扫描，而不只扫描当前工作树
- [ ] `npm run check`、后端测试、Ruff 和 Compose 校验均通过
- [ ] 从干净目录按 README 完成一次 CPU 冷启动
- [ ] 页面截图只包含合成设备与脱敏 Trace
- [ ] 所有外链和本地 Markdown 链接可访问

## GitHub 仓库设置

- [ ] 启用 Branch Protection，要求 CI 通过后合并
- [ ] 启用 Dependabot alerts 和 Secret scanning
- [ ] 启用 Private Vulnerability Reporting
- [ ] 设置仓库描述、Topics 和 Social Preview
- [ ] 首次发布创建带版本说明的 Release，而不是只留一串开发提交

## 建议首个 Release 内容

- 适用场景与非目标
- CPU 快速模式的已验证平台
- GPU/vLLM 的显卡和显存约束
- 合成数据声明
- 已知限制与安全边界
- Dataset SHA 和可复现实测报告

本任务不会自动上传、提交、推送或创建 GitHub 仓库。
