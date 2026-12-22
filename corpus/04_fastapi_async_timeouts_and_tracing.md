# FastAPI 异步、超时与链路追踪

## 异步与线程池
FastAPI 的 async def 路由运行在事件循环上，适合 await IO；同步 def 路由会由 Starlette 放到 threadpool 执行，不会阻塞事件循环。阻塞式 SDK 调用可以用 asyncio.to_thread 或 run_in_threadpool 包装。不要在 async def 里直接调用 time.sleep 或同步 requests。用依赖 yield 管理数据库连接的生命周期，并在 finally 中关闭。

## 超时与重试
asyncio.wait_for(coro, timeout=30) 在 Python 3.11 可用 asyncio.timeout。外部调用策略常用 timeout_seconds=30、max_attempts=3、retry_delay_seconds=0.1，指数退避并有 jitter（例如 1s、2s、4s）。只对 TimeoutError、429 与 5xx 重试；对 400/401/422 这类确定性错误立即失败。超时最终返回 504，上游非超时故障返回 502，依赖未配置返回 503。重试次数耗尽要抛出受控的 ExternalCallTimeoutError，不能把底层异常或密钥细节返回给调用方。

## 链路追踪
每个请求入口生成 UUID 的 X-Request-ID，放到 ContextVar 中，由 logging filter 自动附在每条 JSON 日志；响应头回写同一个 X-Request-ID。异步任务与 threadpool 的上下文由 anyio 复制。一次请求内的多次重试共享同一个 request id，用 attempt=1,2,3 区分。请求结束 finally 里 reset 上下文，防止并发请求串号。日志只记 status_code、duration_ms、error_type、result_count 等安全字段，禁止记录 question、prompt、API key。

## 工程细节
uvicorn 的 --workers 默认 1，可配合 gunicorn 扩容；lifespan 用 asynccontextmanager 实现 startup/shutdown。response_model 由 Pydantic 校验并过滤响应字段。StreamingResponse 适用于流式输出。CORS 只允许可信 Origin。健康检查 /health 不要访问外部依赖太重。
