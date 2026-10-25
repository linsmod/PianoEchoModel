# run_checks.ps1 -- R18 一键检查（双仓同名同构；提交前必须全绿）
# 跑全部红线单测（R19）+ 配置自检（pk_contract/decode_profile/split manifest
# 指纹与 norm_scope 审计），任一失败非零退出。
# 用法：powershell -ExecutionPolicy Bypass -File run_checks.ps1

$ErrorActionPreference = "Continue"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = "H:\Python\Python310\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
Set-Location $here

$tests = @(
    "test_acoustic_loss.py",          # 掩码损失算子
    "test_denoise_proto.py",          # 红线1：复述协议 rounds=1+commit=pos
    "test_thr_calibration.py",        # 红线2：0.5 直出劣于扫描阈值（R16）
    "test_f16_feature_parity.py",     # 红线3：训练/推理 f16 特征口径一致
    "test_hop_mismatch_raises.py",    # 红线4：hop 不一致报错退出
    "test_packio_roundtrip.py",       # 红线5：pack 往返 + 掉电对账
    "test_gain_sig_mismatch.py",      # 红线6：渲染标定不一致告警
    "test_eval_coverage.py",          # 红线7：eval 覆盖率/空值显式（R9）
    "test_pk_intake.py",              # 红线9：H2 提交准入五查（CR2 桩 runner）
    "test_pk_blind_eval.py",          # 红线10：H4 盲测反馈裁剪不泄漏
    "test_pk_registry.py",            # 红线11：H5 榜单门槛/Holm/版本化追加
    "test_pk_audit.py",               # 红线12：H6 污染审计三查
    "test_lineage_chain.py",          # 红线13：ckpt 契约训练溯源栈（v0.4）
    "test_golden_parity.py",          # 红线8：金标准逐位一致（R7）
    "test_determinism_smoke.py",      # R15：同 seed 两次训练 history 一致
    "test_echo_bridge.py"             # 线上链路（server+echo_bridge）不破坏
)

$failed = @()
foreach ($t in $tests) {
    if (-not (Test-Path (Join-Path $here $t))) {
        Write-Host "== SKIP（文件不存在）$t"
        continue
    }
    Write-Host "== $t"
    & $py $t 2>&1 | Select-Object -Last 3
    if ($LASTEXITCODE -ne 0) { $failed += $t }
}

# ---- 配置自检（R18：生成器/契约/切分/校准存在性）----
Write-Host "== 配置指纹"
& $py -c "import os, pk_contract as pc; d = os.path.dirname(pc.__file__); print('pk_contract.py md5 =', pc.file_md5(os.path.join(d, 'pk_contract.py'))); p = pc.load_profile(); print('decode_profile md5 =', p['profile_md5'], ' (tol', p['tol_on_ms'], '/', p['tol_off_ms'], 'ms, rounds', p['rounds'], ')')"
if ($LASTEXITCODE -ne 0) { $failed += "pk_contract/profile 自检" }

# 切分清单校验 + norm_scope 审计（R2/R3；pack 存在才跑）
if ((Test-Path "dataset\scale12b\split_manifest.json") -and (Test-Path "F:\packs\scale12b.pack")) {
    & $py split_manifest.py --root dataset/scale12b --pack F:/packs/scale12b.pack --check --audit-norm
    if ($LASTEXITCODE -ne 0) { $failed += "scale12b split/norm_scope 审计" }
}
if ((Test-Path "dataset\scale7b\split_manifest.json") -and (Test-Path "F:\packs\scale7b.pack")) {
    & $py split_manifest.py --root dataset/scale7b --pack F:/packs/scale7b.pack --check --audit-norm
    if ($LASTEXITCODE -ne 0) { $failed += "scale7b split/norm_scope 审计" }
}

# 校准存在性断言（R16）：bridge ckpt 必须带 thr_note
& $py -c "
import glob, torch
bad = []
for p in glob.glob('runs/bridge/*/best.pt'):
    try:
        ck = torch.load(p, map_location='cpu', weights_only=False)
        if ck.get('thr_note') is None:
            bad.append(p)
    except Exception as e:
        bad.append(p + ' (' + type(e).__name__ + ')')
if bad:
    print('!! 缺 thr_note 的 bridge ckpt（旧链路产物，选模型前先重校准/重训）：')
    [print('  -', b) for b in bad]
else:
    print('bridge ckpt thr_note 校准存在性：OK')
"
# 缺校准只列入报告第 0 节声明，不判 run_checks 失败（存量 ckpt 过渡期）
Write-Host ""

# tag 命名规范（AGENTS §8）：正则 + 数据集登记表 + role/目录一致性（强制）
Write-Host "== taglint（run tag 命名规范，AGENTS §8）"
& $py taglint.py --scan 2>&1 | Select-Object -Last 2
if ($LASTEXITCODE -ne 0) { $failed += "tag 命名规范（taglint --scan）" }

if ($failed.Count -gt 0) {
    Write-Host "!! run_checks 失败：$($failed -join ', ')"
    exit 1
}
Write-Host "run_checks 全绿（R19 红线 + 配置自检）"
exit 0
