# Pytest 与 QA 测试设计

## 测试设计方法
等价类划分（equivalence partitioning）把输入分成行为和结果相同的类，每类选代表。边界值分析（boundary value analysis）取 min-1、min、min+1、max-1、max、max+1 六个点（三值法）。状态机测试覆盖合法转移与非法转移：每个边都应有正例，非法逆向流转返回 409 Conflict。异常注入用 monkeypatch.setenv 打开开关并在 teardown 自动恢复。幂等性测试验证同一 Idempotency-Key 两次提交数据库只增加一行。

## Pytest 工具
@pytest.mark.parametrize 可以把一组 (input, expected) 展开成独立 test item。fixture 的 scope 分 function、class、module、session；tmp_path 是函数级临时目录，用来做隔离的 SQLite 文件，别用共享全局库。monkeypatch.setenv 修改环境变量后自动还原。pytest.raises 断言异常类型与 match。conftest.py 放共享 fixture。测试名推荐 test_<unit>_<condition>_<expected>。--junitxml 生成机器可读报告，--html 生成 pytest-html 报告。
- 测试金字塔：单元 70%、集成 20%、E2E 10%。
- 断言行为而非实现；每个用例只验证一个可观察结果。
- 覆盖边界：空字符串、超长、缺失、重复、Unicode 中英混排、特殊字符 %/_。
- Marker 用 @pytest.mark.e2e 区分慢测试，CI 用 -m "not e2e and not live"。

## 度量
Branch coverage 的 --cov-branch 比行覆盖更能发现未走分支。Mutation testing score = killed mutants / total mutants，是测试有效性的体现。Flaky 测试要固定 random seed、禁止 sleep；用 wait_for_selector。对 mock 的依赖用 contract test 守住接口。
