# bink-data (vendored)

这是 bink 内置的 `bink-data` 包副本（版本 **1.5.0**），提供各管线的
查询/预测数据模型（`bink.data.pipeline.*` 等）。

- 来源：上游仓库 `github.com/akagawatsurunaki/bink-data` 的 `1.5.0` 版本。
- 目的：让 bink **离线自包含**，重建 venv 时无需访问 GitHub。
- 不要手动改这里的文件；如需升级，替换整个 `bink/` 目录并同步 `pyproject.toml` 版本。

离线安装：

```powershell
.venv\Scripts\python.exe -m pip install --no-index --no-build-isolation .\vendor\bink_data
```
