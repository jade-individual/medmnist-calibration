# 贡献与分支约定

本项目按课程规范采用简化的 GitHub 工作流。即使交付时由一人完成，也保留
短分支、可审查的提交和合并记录，便于教师复核每项变更。

## 分支与提交

1. 从最新 `main` 创建短分支，例如 `feat/loss-ablation`、`docs/report-assets`。
2. 每次提交只解决一个逻辑问题，消息采用 `type(scope): summary`，例如
   `feat(losses): add stop-gradient ablation`。
3. 提交前运行 `ruff format .`、`ruff check .` 和 `pytest`。
4. 用 `git merge --no-ff <branch>` 合并。若发布到 GitHub，则创建 Pull Request，
   填写模板中的验证和结果影响，待 CI 变绿后合并并删除分支。
5. 版本发布时使用 `v1.0.0` 标签；不要提交原始数据、权重、密钥或绝对路径。

## 结果变更

任何影响数据划分、超参数、模型选择或指标的修改，都应更新
`docs/experiments.md` 和 `docs/results.md`，并重新生成原始指标与图表。
测试集只在最终评估时使用；不要根据测试结果回选模型。
