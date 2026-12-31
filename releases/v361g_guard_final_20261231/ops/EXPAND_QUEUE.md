# ZJU41 扩批下载队列

`zju41_expand_queue.py` 已把冻结计划中除已在算法云运行的 #3 之外的 6 条候选加入持久队列：#7、#32、#171、#168、#17、#2。

它不会凭静态名单盲传。每条记录开始前必须同时满足：

1. ZJU41 `session.py check` 成功；
2. 算法云 `first189_20261231` 仍为 `PENDING`；
3. 算法云没有该记录的重建进程或下载进程；
4. ZJU41 输入目录预检成功。

队列按记录串行执行，复用同一 `LSEQ` 的 `.part` 断点；中继短暂断开时保留断点，下一轮继续，不换记录、不改名、不生成第二份输入。

状态在 `expand_queue_state.json`，总日志在 `logs/expand_queue.log`，单条下载日志在 `logs/expand_<LSEQ>.log`。
