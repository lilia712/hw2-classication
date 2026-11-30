# dataset_risk：课程数据

课程提供、已脱敏。CSV 已随仓库提交（合计约 104 MB）；**不要把本仓库的数据转发给课程以外的人**。

| 项目 | 内容 |
| --- | --- |
| 来源 | 网络数据风控课程期中大作业的数据目录（`data/`） |
| 复制日期 | 2026-11-30 |
| 编码 | 所有 CSV 为 **GBK**；`var_info.csv` 带 UTF-8 BOM |

> 文档不记录盘符与用户目录，方便分享。重新取数时从课程资料里对应目录复制即可。

## 文件与校验和

| 文件 | 字节 | SHA-256 |
| --- | ---: | --- |
| `Master_Training_Set.csv` | 20,322,725 | `259ac0a2e2d405dc27f677d9760082ef4c2fc0be2d40ee00aeba1d07b16c1107` |
| `Master_Test_Set.csv` | 20,261,359 | `4e6250f68ff10130f9b586761d8bdb71b589b09546a92832d9caf1b31af6d36f` |
| `LogInfo_Training_Set.csv` | 18,962,271 | `3c361829e1f584ab8b35eacf30f7db4aec161d3eb2b3bb8fb1667427bd453db4` |
| `LogInfo_Test_Set.csv` | 18,943,527 | `f60f008efdfaaa0eba5241a73e07b281db6d1a58ff522b1604fd2eff8f643899` |
| `Userupdate_Info_Training_Set.csv` | 15,323,941 | `b86a291291b67f4be50c1030c0fa7e9f053f530293f8900687b45b6887c5a28c` |
| `Userupdate_Info_Test_Set.csv` | 15,293,113 | `9e990b28404d05f8015466ec28b3e0dad084f0f984141e98e3e85033b65cf288` |
| `description.txt` | 2,094 | `43c858a1169bfccea3cfaf2f0761616f6cfa1506753686e315cab52b9e043a4c` |
| `var_info.csv` | 7,024 | `26f500a8e2d276fcfda7e9bc3d3974a1f3b98622690b729d3184c128ef259444` |
| `sample.csv` | 356,337 | `c8d79264fe50136b1378e68d3c827d97800b1ab623d10b35ff3d72175d8f03b8` |

校验：克隆后可用 `Get-FileHash -Algorithm SHA256` 与上表核对；若从课程目录重新取数，也用它确认没有拿错版本。

## 三张表

- **Master**：一行一笔借据，唯一带 `target`（1 = 违约）。
- **LogInfo / Userupdate**：一个 `Idx` 多行，先按 `Idx` 聚合成一行再入模。
- 字段类型以 `var_info.csv` 为准；注意 `ListingInfo` 被字典标为 Numerical，实际是 `2014/3/5` 这类日期，
  以及 `LogInfo` 表头写成 `Listinginfo1`（小写 i）。

## 关于"测试集"

`Master_Test_Set.csv` 没有 `target`，**算不出任何指标**，不能当课程要求的独立测试集。本次的
`test` 划分从 3 万条有标签数据里切出（70/15/15，`seed=42`）；无标签的 3 万条只在
`final --holdout` 里演示部署打分，不参与成绩。
