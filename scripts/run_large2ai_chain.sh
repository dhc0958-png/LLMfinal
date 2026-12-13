#!/bin/bash
# large2 + AI Hub 학습(약 11시간) → 평가 다섯 가지. 끊겨도 다시 실행하면 학습은 resume.pt 부터 이어 한다.
set -e
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
O=outputs/disc_eval
N=classifier_large2_ai
echo "[0/5] 학습 $(date +%m-%d\ %H:%M)"
if [ ! -f outputs/$N/model.safetensors ]; then
  python scripts/train_disc.py --recipe large2ai --base outputs/classifier_large2 --out outputs/$N --lr 1e-5 \
    >> outputs/$N.train.log 2>&1
fi
for f in ensemble.json ensemble_macro.json community.json community.log ethicsai_half.json ethicsai_half.log; do
  cp $O/$f $O/${f%.*}_before_large2ai.${f##*.}
done
echo "[1/5] eval_disc $(date +%H:%M)"
python scripts/eval_disc.py $N > $O/eval_large2ai.log 2>&1
M="classifier classifier_v7 classifier_v7mix classifier_large classifier_v9 classifier_large_ai classifier_v10 classifier_v11 classifier_v12 classifier_large2 $N"
echo "[2/5] ensemble $(date +%H:%M)"
python scripts/ensemble_search.py $M > $O/ensemble_large2ai.log 2>&1
python scripts/ensemble_search.py $M --macro > $O/ensemble_large2ai_macro.log 2>&1
TH=$(grep "^== $N " $O/ensemble_large2ai.log | sed -E "s/.*'기준값': ([0-9.]+).*/\1/")
echo "기준값 $TH"
[ -n "$TH" ]
grep -q "\"$N\"" scripts/eval_ethicsai.py || sed -i "s|^\(          (\"large2\", \"classifier_large2\", [0-9.]*),.*\)$|\1\n          (\"large2_ai\", \"$N\", $TH),   # 12/12: large2 + AI Hub 로컬 이어 학습|" scripts/eval_ethicsai.py
grep -q "\"$N\"" scripts/eval_community.py || sed -i "s|^          (\"large2\", \"classifier_large2\", \([0-9.]*\))\]$|          (\"large2\", \"classifier_large2\", \1),\n          (\"large2_ai\", \"$N\", $TH)]|" scripts/eval_community.py
grep -q "\"$N\"" scripts/eval_ethicsai.py
grep -q "\"$N\"" scripts/eval_community.py
echo "[3/5] kosbi strict $(date +%H:%M)"
python scripts/eval_kosbi_strict.py classifier_v7mix:0.75 classifier_v12:0.8 classifier_large2:0.8 classifier_large_ai:0.75 $N:$TH > $O/kosbi_strict_large2ai.log 2>&1
echo "[4/5] ethicsai half $(date +%H:%M)"
python scripts/eval_ethicsai.py --half > $O/ethicsai_half_run.out 2>&1
cp $O/ethicsai_half_run.out $O/ethicsai_half.log
echo "[5/5] community $(date +%H:%M)"
python scripts/eval_community.py data/community/커뮤니티_시험세트_판정.xlsx > $O/community_run.out 2>&1
cp $O/community_run.out $O/community.log
echo "끝 $(date +%m-%d\ %H:%M)"
touch outputs/$N.done
