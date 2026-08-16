# Bug Reproduction

## 包的性质

当前 test_model_fix 保存的是被测模型修复后的结果源码，不是初始含 Bug 源码。要复现原始缺陷，必须检出下面固定的 parent SHA；不要在当前修复结果源码上期待重新出现修复前失败。生成系统使用的可信验证补丁和完整验证日志仅在本地留存，不提交到结果分支。

## 问题现象

自适应积分器在刚性问题上彻底走不动了。跑 y' = -50(y - cos t) 从 t=0 到 t=2、初值 0、初始步长 0.05、容差 1e-8，报告里 accepted steps 是 0、rejected steps 直接顶到步数上限、final t 还停在 0.000000000，completed 是 false，退出码 2；把上限设成 500 也是 500 次全部被拒、一步都没迈出去。同一个问题换成固定步长的 rk4 完全正常跑到 t=2。平缓的问题（y'=-y、简谐振子）用自适应也正常，报告里 rejected steps 是 0——也就是说只要一次都不被拒绝就没事，一旦出现第一次拒绝就再也回不来了。我们靠这个积分器处理带快速初始瞬变的问题，现在这类问题全部卡死在起点。先不要修改代码。请调查为什么出现一次拒绝之后积分器无法恢复，给出可核验证据、完整因果链，并定位具体 Go 文件和符号。

## 含 Bug 版本

- 仓库：zhanglei10281852-gif/gogo-90
- 仓库地址：https://github.com/zhanglei10281852-gif/gogo-90.git
- parent SHA：6719eb6d92afeb5b14d6b9a1253b5dcb273976d8

## 复现步骤

```bash
git clone -- https://github.com/zhanglei10281852-gif/gogo-90.git bug-repro
cd bug-repro
git checkout --detach 6719eb6d92afeb5b14d6b9a1253b5dcb273976d8
go test ./internal/ode -run "^TestCashKarpRecoversFromARejectedStep$" -count=1 -v
```

## 双架构完整错误信息

### linux/amd64

- 容器内复现预期退出码：1
- 容器内复现实际退出码：1

stdout：

```text
$ go test ./internal/ode -run "^TestCashKarpRecoversFromARejectedStep$" -count=1 -v
=== RUN   TestCashKarpRecoversFromARejectedStep
    rejection_test.go:31: the run stopped at t=0 after 0 accepted and 100000 rejected step(s): cash-karp stopped at t=0.000000000 after 0 accepted step(s) without reaching the end of the span
--- FAIL: TestCashKarpRecoversFromARejectedStep (0.03s)
FAIL
FAIL	Numerion/internal/ode	0.037s
FAIL

```

stderr：

```text
warning: internal/ode/rejection_test.go has type 100755, expected 100644
warning: internal/ode/rejection_test.go has type 100755, expected 100644

```

### linux/arm64

- 容器内复现预期退出码：1
- 容器内复现实际退出码：1

stdout：

```text
$ go test ./internal/ode -run "^TestCashKarpRecoversFromARejectedStep$" -count=1 -v
=== RUN   TestCashKarpRecoversFromARejectedStep
    rejection_test.go:31: the run stopped at t=0 after 0 accepted and 100000 rejected step(s): cash-karp stopped at t=0.000000000 after 0 accepted step(s) without reaching the end of the span
--- FAIL: TestCashKarpRecoversFromARejectedStep (1.24s)
FAIL
FAIL	Numerion/internal/ode	1.441s
FAIL

```

stderr：

```text
warning: internal/ode/rejection_test.go has type 100755, expected 100644
warning: internal/ode/rejection_test.go has type 100755, expected 100644

```

## 通过条件

定位 internal/ode/ode.go 的 cashKarp 中处理 errorNorm > 1 的拒绝分支，说明该分支重新计算 h 时用到的指数表达式，以及它与接受分支里增长因子所用表达式在 errorNorm 的方向上有何不同；解释被拒绝时 errorNorm 必然大于 1，因此这个表达式给出的因子大于 1（乘上 0.9 后仍大于 1），于是拒绝一步之后下一次尝试的步长反而变大、误差估计更大、再次被拒，形成单调放大的循环，直到 MaxSteps 用尽；结合 t 与 y 只在接受分支才更新这一点，说明为什么 final t 一直停在 t0、accepted steps 为 0 而 rejected steps 等于步数上限，以及为什么 Completed 为 false 让命令行返回退出码 2；说明为什么平缓问题在默认容差下一次都不触发拒绝因而不可见，而固定步长的 rk4 不走这条控制逻辑所以不受影响；有可核验证据且目标仓库零改动；本题的校准与远端复跑均在 golang:1.22 linux/amd64 单架构完成，结论可用同一环境复核。
