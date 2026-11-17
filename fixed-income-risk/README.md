# 固收组合风险与对冲研究平台

当前正在开发首个可运行阶段。金融假设见 [实现约定](implement-stage/ASSUMPTIONS.md)，验收进度见 [开发记录](implement-stage/BUILD_NOTE.md)。

使用独立 Python 环境：

```bash
uv sync
uv run bank-risk analyze
```

规范结果只写入 `reports/analysis.json`。本项目使用模拟债券与持仓，后续支持公开拟合曲线；目前的阶段状态由结果中的 `status` 标识。
