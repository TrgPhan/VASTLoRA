# Review logic RAVAN async va NLL confirmation

Ngay audit: 2026-09-13. Nguon: `outputs/week9_ravan_confirmation_heldout`.

## Ket luan

Chua phat hien bug dai so RAVAN, sai label mapping, hay sai cach tinh NLL
giai thich duoc cac seed bi sup. Da thay bang chung ro rang cua **label collapse**:
model du doan lech mot nhan va tu tin cao khi sai. Setup async hien tai khuech dai
anh huong cua client nhanh; hai seed QNLI sup co hai client nhanh deu chi chua nhan `no`.

Khong the tu ket qua nay ket luan RAVAN paper yeu, hay Qwen1.5B khong du kha nang.
Day la adaptation async, budget rat ngan, LR ke thua tu LoRA; chua co sweep rieng
tren development de danh gia suc manh cua baseline nay.

## Phat hien quan trong

### 1. Client nhanh cung nhan ap dao server (muc cao, van de protocol)

`scripts/run_ravan_confirmation.py:148` dung freshness theo staleness.
`src/riftlora/data/partitioning.py:68` shuffle shards de gan cho client.
Voi `shards_per_client=1`, mot client co the chi chua mot nhan; seed quyet dinh
nhan nao roi vao may nhanh hay cham. Day la hanh vi dung cua splitter, nhung la
mot confound lon khi chi co 4 clients va compute times `[1, 2, 5, 10]`.

Lich 40 returns giong nhau giua cac seed, khong co jitter:

| Client | Compute time | Returns | Tong he so tron |
|---|---:|---:|---:|
| 0 | 1 | 23 | 10.219534 |
| 1 | 2 | 11 | 3.636372 |
| 2 | 5 | 4 | 0.551777 |
| 3 | 10 | 2 | 0.070472 |

Hai client nhanh chiem 85% returns va 95.70% tong he so tron.
He so nay do exposure, **khong phai 95.70% norm gradient hay contribution cuoi cung**.
RAVAN con co head selection, gradient khac nhau va nhieu lan interpolation.

| QNLI seed | Client 0 labels | Client 1 labels | So mau hoc yes/no | Final predicted yes/no | NLL |
|---|---|---|---|---|---:|
| 6104 | 128 no | 128 no | 6 / 34 | 73 / 951 | 2.280646 |
| 6106 | 128 no | 128 no | 6 / 34 | 14 / 1010 | 2.512900 |

O seed 6106, NLL trung binh cua nhan yes la 4.973203, cua nhan no la 0.004070.
Confidence trung binh tren cac cau du doan sai la 93.6%.
NLL cao phan anh loi thuc te: model bo qua lop yes, khong phai phep do bi nhan sai.

MNLI-m seed 6101 cung co dau hieu nay: 23/40 mau hoc la neutral;
755/1024 du doan la neutral, chi 3 du doan contradiction. MNLI-mm cung seed
khong du doan contradiction lan nao. Hai eval views co events giong nhau o ca 6 seeds,
nen khong duoc coi la 12 training repetitions doc lap.

### 2. Stale-state interpolation khac delta update (muc cao, adaptation)

`src/riftlora/scale/ravan.py:153` va runner dong 145-149:

```text
P = sH
P_new = P_current + w * (P_return - P_current)
      = P_current + w * local_delta + w * (P_base - P_current)
```

Thanh phan cuoi keo head ve snapshot cu. Ke ca local_delta=0, server van thay doi.
Probe dai so: current=10, base=returned=2, w=0.25 -> selected head=8;
cac head khong duoc chon van giu 10.

Runner cu tao `innovations = after - before` tai `scripts/run_kaggle_3b.py:364`,
roi cong vao server qua `src/riftlora/scale/coordinator.py:195`.
Do do cung freshness/LR khong dong nghia cung phep aggregation.
Interpolation la adaptation da duoc cong khai, khong phai loi transpose hoac
vo tinh average scale/core rieng. Can so sanh voi delta variant tren dev de
do tac dong; log hien tai khong luu core snapshots de do norm rollback hau kiem.

Khong nen quy tat ca loi cho late updates. QNLI seed 6106:
22/25 measured returns co tau<4 gay harm, chi 1/7 late returns gay harm.
Tong monitor_delta cua client 0/1 lan luot +1.715867/+1.239022;
client 2/3 la -0.723248/-0.053740, tinh ca warmup.
Client cham trong run nay thuong giup sua lech, du bi giam trong so rat manh.

### 3. Mot mau + mot Adam step moi return (muc vua, optimization)

`scripts/run_ravan_confirmation.py:88` tao AdamW moi moi return.
Cau hinh: LR=0.0002, local_steps=1, batch=1, accumulation=1, weight_decay=0.
Tong 40 luot chi hoc 40 mau duoc boc tu pool 512; QNLI seed 6104 co 36 mau
khac nhau, seed 6106 co 40. Pool 512 khong co nghia la da train du 512 mau.

Adam reset sau moi step lam mat moving averages. O buoc dau, moi coordinate
co buoc cap nhat xap xi `-lr * g/(abs(g)+eps)`. Vi vay gradient nho chua chac
lam buoc cap nhat nho. Probe AdamW cho g=1, 0.01, 0.0001 deu cho buoc gan -0.0002.
Day la hanh vi optimizer, khong phai bug PyTorch. Runner LoRA cu cung reset
optimizer, nhung reparameterization khac nen cung LR khong dam bao cung update norm.

Nam returns cuoi QNLI 6106 co local loss 0.001520, 0.044309, 0.001528,
0.000347, 0.003277, trong khi monitor NLL tang tu 1.517352 len 2.690184.
Khong co bang chung cho nhan dinh 'cu tang epochs la het': loss local rat nho
co the di kem global loss tang khi client chi thay mot lop.

### 4. Muc do fidelity voi paper

[RAVAN v2, Algorithm 1, Eq. 7-8 va Appendix A.3](https://arxiv.org/html/2506.05568v2).

Frozen A/B, H=0 ban dau, train H va scale, reset scale=1, aggregate tich sH,
orthonormal initialization va random head selection deu co co so trong paper.
Paper aggregate dong bo theo round. LLaMA/GLUE recipe ghi batch 16, local
iterations 50, rounds 20 va sweep LR; khac recipe local hien tai.
Do do chi nen ghi `RAVAN async adaptation`, khong ghi full reproduction.

Code `budget_rank` khop trainable parameter cap, khong khop effective rank:
q_proj head rank=78 (tong bound 312), v_proj=59 (tong bound 236).
Khong co server rank-8 truncation cho RAVAN. Day la dung y thiet ke parameter
budget, nhung ngan ket luan 'cung rank/config nen baseline da duoc toi uu ngang nhau'.

## Cac kiem tra da hoan thanh

- 24/24 artifact hashes hop le, aggregate Acc/NLL khop CSV.
- Tinh lai class NLL bang logsumexp tu score tung nhan: sai so lon nhat
  8.80e-7; argmax khop predicted_label. EOS khong tham gia classification decision.
- 24/24 job tai tao dung client/eval/calibration-gradient/monitor hashes,
  partitions, trace hash, data draws va head selections.
- Staleness=arrival_version-base_version, version lien tuc, freshness weights
  va monitor_before/after chain khop; source fingerprint hien tai khop 24/24 outputs.
- 15 tests RAVAN pass, gom dense forward equivalence, frozen/inactive heads,
  Eq.8, giu head khong tham gia, tiny-Qwen 4 tasks, NF4 checkpointed backward.
- Them 1 test suffix loss/gradients so voi full teacher forcing pass.
- Co warning checkpoint API `use_reentrant` tu dependency; test van pass.

Khong thay loi so hoc giai thich NLL cao. Test khong chung minh da loai het moi
bug; chua replay full Qwen counterfactual, chua do update norm/scale trajectory,
va chua lam content-level duplicate audit moi cho cac split.

## Buoc tiep theo hop ly

1. Giua nguyen run cu lam evidence. Chon dev cohort de ablate LR
   `{2e-5, 5e-5, 1e-4, 2e-4}`; theo doi per-class NLL/recall va update norm.
   Day la candidate sweep, khong phai recipe da duoc chung minh tot hon.
2. Ablate effective batch 4/8 bang accumulation de giam single-example noise.
   Batch lon trong client mot nhan khong tu sua duoc thieu nhan; so sanh them
   cung tong examples processed va cung returns, ghi ro hai budget khac nhau.
3. Tach hai thay doi aggregation va label-speed correlation: giu interpolation
   cho baseline hien tai; them delta adaptation co ten rieng va doi chung
   equal-speed/IID hoac balanced client participation. Moi cohort doi protocol
   phai rerun doi thu can so sanh, khong ghep voi metrics cu.
4. Can nhac doi chung RAVAN dong bo theo head-average de tach loi adaptation
   khoi method; khong tu them RIFT gate roi van goi do la original RAVAN.
5. Log local_delta norm, stale drift norm, actual server step norm, scale change,
   labels/weights theo head, per-class monitor loss. Chot tren dev roi confirmation
   tren cohort chua dung de chon hyperparameters.

Chua thay doi logic train/aggregation, config confirmation hay notebook trong audit nay.
Khong chay them training 1.5B. Da bo sung script tai lap audit:

```powershell
python scripts/audit_ravan_results.py --output-root outputs/week9_ravan_confirmation_heldout --report outputs/week9_ravan_audit/audit.json --verify-data
```

JSON chi chua thong ke va ket qua kiem tra; khong sua result.json/events cua run goc.
