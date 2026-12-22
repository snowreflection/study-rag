# SQLite 事务与索引（Transactions & Indexing）

## 事务模型
SQLite 是单写多读的嵌入式数据库。默认的 BEGIN DEFERRED 直到第一次写才获取写锁；在读写升级时容易遇到 SQLITE_BUSY。需要写入时用 BEGIN IMMEDIATE 立即取得写锁，避免锁升级冲突。PRAGMA foreign_keys = ON 是连接级开关，每个连接都要单独设置。PRAGMA busy_timeout = 5000 让等待锁最多持续 5000 毫秒。WAL 模式（PRAGMA journal_mode = WAL）让读不阻塞写、写不阻塞读。在 WAL 下 PRAGMA synchronous = NORMAL 是常见取舍。事务要保证 ACID，任何异常必须 ROLLBACK，避免脏数据残留。

## 索引
B-tree 索引适合同等值、范围与排序查询。联合索引遵循最左前缀原则：INDEX(a,b,c) 能服务 WHERE a=? AND b=?，但不能跳过 a 只用 b。覆盖索引（covering index）包含查询所需全部列，EXPLAIN QUERY PLAN 会显示 USING COVERING INDEX。EXPLAIN QUERY PLAN 的 SCAN 表示全表扫描，SEARCH 表示走索引。索引提高读性能但增加写入放大，不是越多越好。选择性（selectivity）高的列更适合建索引。WITHOUT ROWID 表把主键当作聚簇索引。VACUUM 不能在事务中执行；ANALYZE 会更新 sqlite_stat1 统计信息供查询优化器使用。

## 事务与并发实践
- 批量更新必须包在同一个事务里；任一条失败就整体回滚（all-or-nothing）。
- 删除主表行时，外键 ON DELETE CASCADE 可以同步清理子表；ON DELETE RESTRICT 会阻止删除被引用的行。
- 不要用字符串拼接 SQL：所有值用 ? 占位符参数化绑定，避免注入。
- 分页 offset 过大时可用基于游标的 keyset pagination。
