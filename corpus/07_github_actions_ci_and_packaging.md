# GitHub Actions CI 与 Python 打包

## workflow 结构
.github/workflows/ci.yml 顶层字段 name、on、permissions、jobs。on 支持 push.branches 与 pull_request.branches。permissions 最小化 contents: read。job 的 runs-on: ubuntu-latest，timeout-minutes: 30。steps 用 uses: actions/checkout@v4 和 actions/setup-python@v5；python-version-file: .python-version 指定版本；cache: pip 与 cache-dependency-path: requirements.lock 开启依赖缓存。

## CPU PyTorch
在 Linux runner 上必须安装 CPU 版 PyTorch：python -m pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu。再执行 pip install -r requirements.lock 与 pip install -e . --no-deps。pip check 用于检查依赖冲突。matrix 用 python-version: [3.11, 3.12]，fail-fast: false 防止一个版本失败取消其他。needs 定义 job 依赖。concurrency group 与 cancel-in-progress: true 自动取消旧的同分支运行。actions/upload-artifact@v4 上传测试报告。

## 打包
pyproject.toml 的 [build-system] 指定 setuptools>=77 与 setuptools.build_meta；[project] 声明 dependencies；[tool.setuptools.packages.find] where=["."]。构建 wheel 用 python -m build，版本用 Semantic Versioning。requires-python>=3.11。依赖锁定 requirements.lock 要包含间接依赖。pip install -e . --no-deps 不重解析依赖。可编辑安装用 .pth 指向源码；脚本入口用 [project.scripts]。
