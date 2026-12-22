# HTTP 与 REST 契约（HTTP & REST Contracts）

## 状态码契约
一个稳定的 HTTP API 把“请求是否被理解”和“服务器是否正确处理”分开表达。常见状态码：200 OK 表示成功；201 Created 表示创建成功并返回 Location；204 No Content 表示无响应体；400 Bad Request 表示请求格式错误；401 Unauthorized 表示缺少或无效的身份凭证；403 Forbidden 表示身份已认证但没有权限；404 Not Found 表示资源不存在；409 Conflict 表示状态冲突（例如非法状态机流转或幂等键冲突）；422 Unprocessable Entity 表示语法正确但字段校验失败；429 Too Many Requests 表示触发了限流，响应应带 Retry-After；503 Service Unavailable 表示依赖不可用；504 Gateway Timeout 表示上游超时。

## 方法与幂等性
GET、HEAD、PUT、DELETE 按定义是幂等的（idempotent）：重复执行与执行一次的效果相同。POST 不是天然幂等的；对创建资源类 POST，客户端应在请求头提供 Idempotency-Key。服务端以（用户、端点、幂等键）为作用域保存首次结果：同键重放返回原资源，并返回响应头 X-Idempotent-Replay: true，数据库不能新增重复行。幂等键冲突（同键不同请求体）应返回 409 Conflict。PATCH 是部分更新，PUT 是完整替换。

## 缓存与并发控制
ETag 是资源的版本标识。客户端用 If-None-Match 发条件请求，命中时服务端返回 304 Not Modified；写请求用 If-Match 做乐观并发控制，版本不匹配返回 412 Precondition Failed。强 ETag 要求字节级一致，弱 ETag 以 W/ 开头，只保证语义等价。

## 约定
- 请求追踪：每个响应都带 X-Request-ID，并在响应头返回与入口相同的值。
- 错误体遵循 RFC 7807 Problem Details 或统一 JSON 结构：error.code 稳定，error.message 面向调用方，details 只列字段位置与类型，不包含用户原始值。
- 内容协商：Accept 与 Content-Type 使用 application/json; charset=utf-8。
- API 版本放在 URL 路径，例如 /v1/orders；不要通过自定义请求头做版本选择。
- 分页用 page 与 page_size；page>=1 且 1<=page_size<=50，越界返回 422。
