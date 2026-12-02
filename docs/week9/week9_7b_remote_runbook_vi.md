# Week 9: 7B remote pilot va convergence study

## Instance da chuan bi ngay 2026-09-17

Trang thai hien tai cua instance:

- direct SSH: `root@113.207.71.6`, port `53848`;
- release: `rift-week9-7b-fed42ae987b8`;
- GPU: RTX 5090 32607 MiB, compute capability 12.0;
- RAM: 251 GiB; workspace disk: 150 GB;
- `/workspace` khong phai persistent volume;
- `.venv` da cai va kiem tra: PyTorch `2.7.1+cu128`, Transformers `5.10.2`,
  PEFT `0.20.0`, bitsandbytes `0.50.2`;
- `preflight-convergence` da exit `0`, data audit va test suite deu pass;
- pinned Qwen2.5-7B snapshot `a09a35458c702b33eeacc393d103063234e8bc28`
  da cache du 14/14 file trong `/workspace/hf-cache` va offline load da pass;
- ba marker `bootstrap.exit`, `preflight-convergence.exit` va
  `model-cache.exit` deu bang `0`;
- khong co training result, GPU process hay tmux job dang chay.

Khong can upload/bootstrap/preflight lai neu instance va release tren van con.
Buoc tiep theo nen la smoke, khong phai full convergence:

```powershell
python scripts/remote_week9_7b.py smoke-convergence --host 113.207.71.6 --port 53848 --release outputs/week9_7b_releases/rift-week9-7b-fed42ae987b8/release.json
python scripts/remote_week9_7b.py status --host 113.207.71.6 --port 53848 --release outputs/week9_7b_releases/rift-week9-7b-fed42ae987b8/release.json
```

Chi sau khi smoke exit `0`, peak VRAM an toan va artifacts hop le moi chay full:

```powershell
python scripts/remote_week9_7b.py convergence --host 113.207.71.6 --port 53848 --release outputs/week9_7b_releases/rift-week9-7b-fed42ae987b8/release.json
```

Khong chay `pilot`: mode do la cohort 64-return cu. Khong chay hai mode cung luc;
launcher dung `flock`, mot process/GPU va tu choi bat dau neu GPU con duoi 28 GiB
trong. Sau khi full job ket thuc, tao report va download truoc khi destroy instance:

```powershell
python scripts/remote_week9_7b.py report-convergence --host 113.207.71.6 --port 53848 --release outputs/week9_7b_releases/rift-week9-7b-fed42ae987b8/release.json
python scripts/remote_week9_7b.py download --host 113.207.71.6 --port 53848 --release outputs/week9_7b_releases/rift-week9-7b-fed42ae987b8/release.json
```

## Pham vi

Pilot nay chay Qwen2.5-7B-Instruct NF4 tren mot GPU, cung data/prompt/async
protocol voi development v4:

- seed: `9101` cho moi method;
- regime: `noniid_high_staleness`;
- methods: `raw`, `freshness`, `alignfed_calibration`, `spectral_surgery`,
  `rift`, `rift_diag`, `rift_core`;
- 8 warmup + 64 measured returns;
- khong phai held-out confirmation va khong co gia tri thong ke GO;
- `alignfed_calibration` la whole-update gate proxy, `spectral_surgery` la
  per-return smooth_abs/L1 proxy, khong phai full paper reproduction.

GPU 32GB phu hop de thu NF4, nhung can smoke truoc. Moi job chay tuan tu tren
GPU 0 va duoc bao ve boi `tmux`/`flock`; khong chay dong thoi nhieu method tren
cung GPU.

## Build release local

Trong repo local:

```powershell
python scripts/build_week9_remote_release.py
```

Lenh tao archive trong `outputs/week9_7b_releases/` va manifest SHA256. Snapshot
co the ghi `source_worktree_dirty=true` neu local con thay doi. Pilot la debug/
scale evidence; chi dung lam paper evidence sau khi source/config duoc commit
sach va khoa lai.

## SSH va upload

May hien tai:

```text
root@113.207.71.6 -p 53622
GPU: RTX 5090 32GB
```

Kiem tra:

```powershell
python scripts/remote_week9_7b.py check --host 113.207.71.6 --port 53622
```

Upload archive:

```powershell
python scripts/remote_week9_7b.py upload --host 113.207.71.6 --port 53622 --release outputs/week9_7b_releases/<release-id>/release.json
```

Lenh tren tu chon `~/.ssh/id_ed25519` neu co, nhan host key moi bang
`StrictHostKeyChecking=accept-new`, xac minh SHA256 truoc khi giai nen, va tu choi
ghi de thu muc release da ton tai.

## Setup va preflight

```powershell
python scripts/remote_week9_7b.py bootstrap --host 113.207.71.6 --port 53622 --release outputs/week9_7b_releases/<release-id>/release.json
python scripts/remote_week9_7b.py preflight --host 113.207.71.6 --port 53622 --release outputs/week9_7b_releases/<release-id>/release.json
```

`bootstrap` cai pinned dependencies trong `.venv`, dung PyTorch CUDA 12.8 cho RTX
5090/Blackwell; `preflight` dry-run, prepare
data, plan 7 job va test tiny. Hai lenh duoc chay trong `tmux`, co the dong SSH.

Smoke:

```powershell
python scripts/remote_week9_7b.py smoke --host 113.207.71.6 --port 53622 --release outputs/week9_7b_releases/<release-id>/release.json
```

Smoke chi dung development matrix thu gon va tao output root rieng.

## Chay pilot

```powershell
python scripts/remote_week9_7b.py pilot --host 113.207.71.6 --port 53622 --release outputs/week9_7b_releases/<release-id>/release.json
```

Neu bi gian doan, xem status truoc. Job da co `result.json` hop le se duoc skip;
run partial khong phai checkpoint resume. Dung retry de archive run do va chay
lai seed tu dau:

```powershell
python scripts/remote_week9_7b.py retry --host 113.207.71.6 --port 53622 --release outputs/week9_7b_releases/<release-id>/release.json
```

Xem tien do va report:

```powershell
python scripts/remote_week9_7b.py status --host 113.207.71.6 --port 53622 --release outputs/week9_7b_releases/<release-id>/release.json
python scripts/remote_week9_7b.py report --host 113.207.71.6 --port 53622 --release outputs/week9_7b_releases/<release-id>/release.json
python scripts/remote_week9_7b.py download --host 113.207.71.6 --port 53622 --release outputs/week9_7b_releases/<release-id>/release.json
```

`download` chi chay sau khi pilot ket thuc. Ket qua can doc NLL, ROUGE-L,
precision/recall, harmful/late harmful, acceptance, output length, generation
limit rate, runtime va peak VRAM cung nhau. Khong suy dien 1 seed 7B thanh
confirmation hay thay the cohort 1.5B.

## Audit pilot 64 returns

Config pilot cu van hop le va cong bang, nhung khong du de ket luan ve hoi tu:

- moi method chi thay 8 warmup + 64 measured samples;
- loss monitor cua cac return cuoi van giam trong ket qua da thu duoc;
- `chat_v1` khong yeu cau cau tra loi ngan, trong khi reference Dolly ngan hon
  prediction rat nhieu;
- mot seed va mot regime chi la development evidence.

Khong sua hay ghi de cohort pilot. Config hoi tu moi nam tai
`configs/week9_generation_7b_convergence.json` va dung output root rieng
`outputs/week9_7b_convergence_v1`.

## Convergence study moi

Cohort moi giu nguyen model revision, NF4, LoRA rank/module, local LR, local
steps, calibration budget, server method va lich non-IID/high-staleness. Cac
thay doi chung cho moi method la:

- methods: `raw`, `spectral_surgery`, `alignfed_calibration`, `rift_core`;
- seed development co dinh: `9101`;
- 8 warmup + 512 measured returns;
- danh gia cung mot validation set tai 64, 128, 256 va 512 returns;
- dung `chat_concise_v1` cho client train, calibration, monitor va evaluation;
- giu `max_new_tokens=128`, khong cat output de lam ROUGE-L dep gia tao;
- tat gradient checkpointing cho profile NF4 batch 1 tren GPU 32 GB de doi VRAM
  du lay toc do; tuy chon runtime nay ap dung giong nhau cho moi method;
- lay giao tap mau hop le cua `chat_v1` va `chat_concise_v1`, nen khong tron
  ket qua nay voi pilot cu.

Day van la development study. Mot seed khong du cho confirmation/GO. Muc dich
la kiem tra duong NLL da phang chua, ROUGE-L precision co tang khi prediction
gon hon khong, va RIFT-Core co giu loi the khi ngan sach tang hay khong.

Sau khi build/upload/bootstrap mot release moi, chay:

```powershell
python scripts/remote_week9_7b.py preflight-convergence --host <HOST> --port <PORT> --release outputs/week9_7b_releases/<release-id>/release.json
python scripts/remote_week9_7b.py smoke-convergence --host <HOST> --port <PORT> --release outputs/week9_7b_releases/<release-id>/release.json
python scripts/remote_week9_7b.py convergence --host <HOST> --port <PORT> --release outputs/week9_7b_releases/<release-id>/release.json
```

Theo doi va tao report:

```powershell
python scripts/remote_week9_7b.py status --host <HOST> --port <PORT> --release outputs/week9_7b_releases/<release-id>/release.json
python scripts/remote_week9_7b.py report-convergence --host <HOST> --port <PORT> --release outputs/week9_7b_releases/<release-id>/release.json
python scripts/remote_week9_7b.py download --host <HOST> --port <PORT> --release outputs/week9_7b_releases/<release-id>/release.json
```

## Pipeline hoan tat 2 + 6 job bang mot lenh

Sau khi da co bon ket qua convergence seed `9101`, release completion moi chay
dung hai profile khoa san:

- `qwen7b-rift-diagnostics`: `rift`, `rift_diag`, seed `9101`;
- `qwen7b-seed9102`: sau method, seed `9102`.

Build release o may ca nhan, sau do chi can mot lenh deploy:

```powershell
python scripts/build_week9_remote_release.py
python scripts/remote_week9_7b.py deploy-completion `
  --host <HOST> --port <PORT> `
  --release outputs/week9_7b_releases/<release-id>/release.json
```

Lenh nay upload va tao dung mot tmux pipeline. Ben trong pipeline, `bootstrap`,
`preflight-completion` va `completion` chay blocking theo thu tu; phase sau chi
bat dau neu marker exit cua phase truoc bang `0`. Khong con race cai PyTorch.

Mac dinh co hai worker doc lap tren GPU0. Moi worker giu nguyen config/seed/batch
va model state rieng, nen day chi la concurrency runtime. Voi peak da do khoang
`10.7 GiB` moi process, hai worker dung khoang `21-23 GiB` tren GPU 32 GiB; ba
worker khong du bien an toan. Neu lan chay song song loi, pipeline tu archive job
do dang va retry mot worker; job da hoan tat duoc validate va skip.

Theo doi, resume sau khi instance bi stop, report va tai archive co SHA256:

```powershell
python scripts/remote_week9_7b.py status --host <HOST> --port <PORT> --release outputs/week9_7b_releases/<release-id>/release.json
python scripts/remote_week9_7b.py resume-completion --host <HOST> --port <PORT> --release outputs/week9_7b_releases/<release-id>/release.json
python scripts/remote_week9_7b.py report-completion --host <HOST> --port <PORT> --release outputs/week9_7b_releases/<release-id>/release.json
python scripts/remote_week9_7b.py download --host <HOST> --port <PORT> --release outputs/week9_7b_releases/<release-id>/release.json
```

Khong dung `resume-completion` khi tmux completion con chay. `download` tu choi
snapshot khi session con active va kiem tra SHA256 sau khi SCP.

## Monitor va RIFT diagnostics sau convergence

Monitor co the theo doi cohort convergence lien tuc va tu dong xep cohort
`rift` + `rift_diag` sau khi convergence exit `0`. Hai cohort dung release va
output root rieng; khong ghi de ket qua raw/spectral/AlignFed/RIFT-Core.

Build mot release moi sau khi thay doi code:

```powershell
python scripts/build_week9_remote_release.py
```

Chay monitor trong mot terminal rieng. `--auto-start-post` se upload release
post, bootstrap, preflight, sau do start hai method RIFT:

```powershell
python scripts/monitor_week9_7b.py `
  --host 113.207.71.6 --port 53848 `
  --release outputs/week9_7b_releases/<convergence-release>/release.json `
  --post-release outputs/week9_7b_releases/<post-release>/release.json `
  --interval 60 --auto-start-post
```

Monitor in `completed/running/queued`, milestone log, exit code, tmux session,
GPU utilization/VRAM/power va ket qua post-cohort. Co the dung `Ctrl+C` de
dung monitor; job remote van tiep tuc trong tmux. Khong dung `Ctrl+C` trong
tmux neu khong muon dung job.

Chi lay ket qua post sau khi monitor bao `Post-convergence cohort finished`:

```powershell
python scripts/remote_week9_7b.py report-post --host 113.207.71.6 --port 53848 --release outputs/week9_7b_releases/<post-release>/release.json
python scripts/remote_week9_7b.py download --host 113.207.71.6 --port 53848 --release outputs/week9_7b_releases/<post-release>/release.json
```

Day van la development ablation, mot seed `9101`, khong phai held-out
confirmation hay GO verdict.

## Cohort seed thu hai

Sau cohort seed `9101`, co the chay them sau method voi seed `9102` bang profile
`configs/week9_generation_7b_seed9102.json`. Profile giu nguyen Qwen revision,
prompt, client pool, non-IID/high-staleness schedule, calibration budget va 512
returns; chi doi seed va mo rong decision cohort gom `raw`, `spectral_surgery`,
`alignfed_calibration`, `rift`, `rift_diag`, `rift_core`.

Release va monitor:

```powershell
python scripts/build_week9_remote_release.py
python scripts/monitor_week9_7b_seed_followup.py `
  --host 113.207.71.6 --port 53848 `
  --gate-release outputs/week9_7b_releases/<post-release>/release.json `
  --followup-release outputs/week9_7b_releases/<seed9102-release>/release.json `
  --interval 60
```

Monitor chi upload/bootstrap/preflight/start seed `9102` sau khi gate
`rift`/`rift_diag` cua seed `9101` exit `0` va tmux da dong. Log local cua
monitor ghi tai `outputs/week9_7b_seed9102_monitor.log`; ket qua remote nam tai
`outputs/week9_7b_seed9102_v1` trong follow-up release.

Day la mot seed development bo sung, khong duoc chon seed theo ket qua va
khong duoc goi la held-out confirmation neu chua khoa protocol va chay cohort
confirmation doc lap.

Neu process bi dung, `retry-convergence` archive run partial va chay lai seed tu
dau. Milestone da ghi van doc duoc bang
`scripts/analyze_week9_learning_curve.py`, nhung adapter milestone khong phai
checkpoint co du optimizer/RNG de resume dung trajectory.

## Tieu chi doc convergence

Khong chon checkpoint co diem dep nhat de bao cao nhu ket qua cuoi. Doc toan bo
duong 64/128/256/512 va bao cao checkpoint 512 da khai bao truoc. Co the coi
training gan phang khi:

- NLL va ROUGE-L o 256 -> 512 chi con thay doi nho, cung xu huong qua cac
  method;
- monitor loss cuoi khong con giam manh mot chieu;
- generation-limit rate khong tang va mean generated tokens khong bung no;
- precision tang ma recall khong sup bat thuong;
- harmful, late harmful va acceptance duoc doc cung voi quality.

Neu NLL van giam ro o 512, ket luan dung la "chua hoi tu trong budget", khong
phai tu dong tang budget cho den khi RIFT thang. Khi do khoa mot budget study
moi truoc khi xem them held-out data.
