# r1d_records legacy 发送记录冻结字节 fixture

本目录 `diagnostic_send_log.csv` 是**基点旧 writer 的真实产出字节**（不是用当前
writer 反向改写的产物），用于 `tests/test_r1d_acceptance.py` 中旧格式发送记录的
解析/归一化/格式判定 oracle。

## 来源

- 基点 commit：`72cdbda0446b175e09ee7fcfdde1c36315d142e0`
- 生成代码：`src/real/r1d/diagnostics/writing.py`（基点版本
  sha256 `91111a2ad9f55f2fad50a7ab9d39e0ccdb3e4fb1ccd455547f84fba1ab4101c3`）
  的 `write_raw_artifacts`；send 列代码见基点 :330-348
- 生成方式：`git archive 72cdbda` 解包到只读临时目录，用基点 `snapshot_records`
  （sends 两行：step 0 accepted_at 10.0005 code 0 `SEND_ACCEPTED` target 0.1..0.7；
  step 1 accepted_at 10.0025 code 3 `SEND_REJECT_LATCHED` target -0.1..-0.7）
  调用基点 `write_raw_artifacts` 写盘；两次独立解包/重跑字节完全相同。
- 生成环境：Linux x86_64 / Python 3.11.16 / numpy 2.4.6。

## 冻结事实

- 字节数：261
- sha256：`b347276588f0a501fcd247188a15384e740ebbc82f8e6cc2d0dbd685da1b10af`
- 表头：`step,accepted_at,code,code_name,target_model_0..6`
- 行尾为 CRLF（`csv.writer` 默认 `\r\n`），最后一行为 CRLF 结尾、无额外空行。

## 为什么用 `.gitattributes -text`

仓库根 `.gitattributes` 为 `* text=auto`，会将该 CSV 的 CRLF 归一化为 LF，
破坏逐字节 sha256。本目录 `.gitattributes` 对 fixture 指定 `-text`，保证
checkout 后字节与基点 writer 产物一致；不得删除或改成 `text`。
