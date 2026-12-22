# R1双臂π0.5与最新遥操控制对齐

参考基线为`/home/ycb410/nt/r1_arm_teleop-final`；本机打包副本的 home 默认值和验证清单按当前实机配置更新。SDK子模块、编译产物、机械臂标定不会从旧版本猜测补齐。

## 实现

`eval_r1_arm_pi05.py`默认双臂、“pick up the small red apple and place it on the black plate”任务、原版训练的49999 checkpoint及`local/red_apple_black_plate_dual_20261127`统计。服务端`serve_r1arm_pi05.py`同步更正默认值。用户可以显式选择30000等已有step；本次没有训练、没有更改模型或权重。

新`r1arm_pi05_hardware.py`复用参考的`R1ArmDualRealController`与`ArmController`，不是重新复制控制器算法。只替换正常policy目标准备阶段，不调用XR或IK；默认不调用正常动作的q/v/a整形器。home/reset和startup recovery阶段原样走参考状态机。显式传入`--shape-policy-actions`时，policy输出会再经过同一整形器，用于评估动作抖动与目标滞后的权衡。

```text
三相机原图 + 右臂7/右夹爪/左臂7/左夹爪实测状态
 → 原版π0.5 LoRA → 50×16绝对模型坐标动作
 → 后台推理 / 30Hz目标时间轴（默认零阶保持；可选q/v/a二次整形）
 → 参考双臂共享90Hz周期：两臂preflight、准备、并行串口发送、barrier
 → 原生SDK限位/限速/max lead + 最终command差分dq + 指令姿态重力tau
```

“直接下发”指跳过重复轨迹整形，不是跳过SDK限幅。训练action为整形后的q_purpose；默认路径将它直接作为策略目标，保留SDK限速、lead限制、dq和重力前馈。`--shape-policy-actions`是显式的二次整形实验，会有意增加平滑和响应滞后。回home仍使用参考整形器产生从当前姿态到home的轨迹。

## 六项差异的处理

1. 重复平滑：默认正常policy动作直接写参考模型q，只更新q/v/a诊断状态；显式开启`--shape-policy-actions`后才运行轨迹积分。最终SDK速度、lead、限位始终生效。
2. 双臂同步：一个worker共享90Hz周期与目标快照，调用参考的prepare-both→parallel-output→barrier；两臂不同线程的独立时钟被移除。
3. home：并行初始化、两夹爪先完成发现，再使能总线；完全使用参考reset/实测settle和到位后打开夹爪逻辑，默认每臂home `[0,0.2,0,-0.2,0,0,0]`，home 与普通轨迹使用相同的 `1rad/s` 速度上限。若`--skip-home`则仍按参考校验起始范围。
4. dt：引用参考command_interval；非有限、<=0或>0.1秒均报错，不将卡顿截断成正常控制周期。电机调度使用参考PeriodicDeadline，不补发积压控制周期。
5. 夹爪：使用参考Dex1SimGripper与Dex1Single，按90Hz实际dt更新；沿用逐侧dex1_endpoints.json、DDS topic、力矩保护和状态有效性。不是固定0～5rad映射，也不是30Hz固定步长。home时机由参考状态机决定。
6. 推理/hold：实时双臂后台请求不会阻塞电机worker，按原观测时间轴丢弃推理期间过期动作；h/暂停清队列，锁存最后已下发姿态，不追随实测重力下垂。默认0.5秒无新目标锁存停止推进；请求或动作年龄超时退出，不复用迟到包。反馈丢失时参考后端先按原逻辑保持/恢复；策略适配器标记故障、拒绝新策略动作并退出，必须重新开始采新观测，不自动重放故障前计划。XR与策略网络不同，这部分是部署必需的额外状态机，不声称网络逻辑与遥操按键相同。

实时双臂默认每10个30Hz tick发起重规划，保留50步预测中仍在未来且未过期的动作以覆盖推理耗时；新计划替换重叠的未来动作，不叠加窗口融合或模型RTC。`--execute-chunk-steps`在实时双臂中是重规划间隔，Space仍只执行指定数量的实际动作后保持。录制观测/单臂旧路径仍是取前N步。切换观测源后不能假定行为相同。

## 参数和配置

| 项目 | 默认值/来源 |
|---|---|
| policy / motor | 强制30 / 90Hz，防止修改frequency导致动作时间缩放 |
| kp / kd | 60 / 10 |
| max joint speed / max lead | 1rad/s / 0.15rad |
| 速度前馈 | 最终限幅command差分 / 实际dt |
| gravity_ff / tau_clip | true / 12.3Nm |
| q/v/a参数 | 64 / 16，acc6，jerk80；默认用于home/recovery，另传`--shape-policy-actions`时也用于policy目标 |
| 左臂映射、限位、重力模型 | 直接使用参考dual/controller、左右URDF；包含J3 v5与左J3额外0.02rad反馈容差 |
| SDK符号 | 参考robot/r1arm_sdk，不另叠加J7整圈修正 |
| 串口/标定 | 参考dual/config.py，环境或显式CLI覆盖；启动前必须存在且左右独立 |
| 夹爪 | 参考逐侧物理端点、kp5/kd0.05、同机DDS默认lo/domain0 |
| 相机 | 默认参考头部camera spec、JR0001/JR0002腕部，RGB640×480@30 |
| bridge | 显式CLI、R1ARM_BRIDGE_LIB，或参考build/dual_sdk_bridge优先，再标准build/r1arm_sdk_bridge |

运行日志记录参考源码、双侧URDF、SDK包装、夹爪端点的SHA256，以及实际标定文本、原始policy动作和限幅后电机输出。更换机器人时，原始数据的旧标定不能自动替代当前设备标定。

## 使用方式

服务器只读检查checkpoint，无GPU、无机器人、无服务：

```bash
cd /sh/nt/unitree_lerobot
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu /sh/mjn/openpi-RLT/.venv/bin/python \
  unitree_lerobot/eval_robot/serve_r1arm_pi05.py \
  --openpi-root /sh/nt/openpi-RLT --arm-mode dual \
  --checkpoint /sh/nt/checkpoints/openpi/pi05_r1arm_dual_lora/red_apple_black_plate_b16_20261127_070022/49999 \
  --asset-id local/red_apple_black_plate_dual_20261127 --inspect
```

实机客户端应在安装了参考环境的机器人主机运行。示例只供准备，不是本轮已执行命令：

```bash
# 在机器人主机已有r1_teleop环境中
export R1ARM_TELEOP_ROOT=/home/ycb410/nt/r1_arm_teleop-final
source "$R1ARM_TELEOP_ROOT/scripts/real_env.sh"
cd /path/to/unitree_lerobot
python unitree_lerobot/eval_robot/eval_r1_arm_pi05.py \
  --arm-mode dual --mode execute --teleop-root "$R1ARM_TELEOP_ROOT" \
  --sdk-root "$R1ARM_SDK_ROOT" --bridge-lib "$R1ARM_BRIDGE_LIB" \
  --right-port "$PORT_RIGHT" --left-port "$PORT_LEFT" \
  --right-calib "$CALIB_RIGHT" --left-calib "$CALIB_LEFT" \
  --checkpoint /path/to/exported/client_contract/49999 \
  --asset-id local/red_apple_black_plate_dual_20261127 \
  --policy-host SERVER_ADDRESS --policy-port 8000 --no-show \
  --shape-policy-actions
```

不传`--shape-policy-actions`时仍按默认直接路径运行。该选项只加在机器人端`eval_r1_arm_pi05.py`进程，不加在策略服务`serve_r1arm_pi05.py`上。

客户端checkpoint可以是由服务端`--export-client-bundle`导出的契约/统计小包；它不含模型权重，也不含硬件标定。不得用数据集中的录制图像冒充当前实机观测。

## 已知环境边界

用户提供的最新源码副本中SDK子模块为空，没有build产物；对应candidate标定不在本机默认SDK路径或训练服务器内。服务器只发现旧SDK库，不自动复用。源码配置已对齐，但这些缺失项会阻止实机启动；需要机器人上已验证的相同版本SDK/bridge及两份当前标定。缺失会明确报错，不降级为旧参数。训练服务器也没有连接机械臂，训练venv不具备完整硬件依赖。

测试使用独立诊断venv，Pinocchio3.8.0及匹配urdfdom/tinyxml2；没有向训练venv安装依赖。实机90Hz达成率、串口反馈恢复及真实抓取尚未验证。无硬件测试通过不代表可以跳过当前机器的标定和通信检查。

## 最终验证与交付

已更新服务器`/sh/nt/unitree_lerobot/unitree_lerobot/eval_robot`；只替换11个修改/新增文件，未改动UniArmL1入口、原始训练数据和checkpoint。写入前逐项核对原文件SHA256，写入后核对结果；备份在`/sh/nt/diagnostics/r1_pi05_align_20261130/backup_before_alignment`，文件清单见同目录的change_manifest.json。

测试结果：94通过、2项未执行。测试覆盖真实参考控制器与Pinocchio重力计算（模拟串口和DDS）、双侧方向/力矩、回home、正常动作禁止调用整形器、双臂共享周期、丢反馈后拒绝旧计划、超时保持、异步过期动作、暂停队列、接口契约和录制数据硬件路由。两项未执行是新版`lerobot.datasets`API的数据集索引测试；诊断环境复用训练用的v2.1加载器，未为此改动训练环境。结果不等于真实电机或端到端抓取验证。

服务器参考源码138个文件哈希全部与本机来源一致，左右URDF及逐侧夹爪端点已经随源码复制。完整变更可查看本地alignment.patch。
