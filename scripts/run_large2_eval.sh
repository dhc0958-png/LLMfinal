#!/bin/bash
# large2 평가를 한 번에: 공개 시험 → 규칙 기준값 → 엄격 KoSBi → EthicsAI 절반 → 커뮤니티
set -e
export PYTHONIOENCODING=utf-8
O=outputs/disc_eval
echo "[1/5] eval_disc $(date +%H:%M)"
python scripts/eval_disc.py classifier_large2 > $O/eval_large2.log 2>&1
M="classifier classifier_v7 classifier_v7mix classifier_large classifier_v9 classifier_large_ai classifier_v10 classifier_v11 classifier_v12 classifier_large2"
echo "[2/5] ensemble $(date +%H:%M)"
python scripts/ensemble_search.py $M > $O/ensemble_large2.log 2>&1
python scripts/ensemble_search.py $M --macro > $O/ensemble_large2_macro.log 2>&1
TH=$(grep "^== classifier_large2 " $O/ensemble_large2.log | sed -E "s/.*'기준값': ([0-9.]+).*/\1/")
echo "기준값 $TH"
[ -n "$TH" ]
sed -i "s|          (\"v12\", \"classifier_v12\", 0.80),   # 12/12: v11 데이터 + KoBBQ·AI 답변 등 정상 집단 언급 문장 추가|&\n          (\"large2\", \"classifier_large2\", $TH),   # 12/12: Kaggle roberta-large + KoSBi 엄격·EthicsAI 절반·KoBBQ·SQuARe (AI Hub 없음)|" scripts/eval_ethicsai.py
sed -i "s|          (\"v12\", \"classifier_v12\", 0.80)\]|          (\"v12\", \"classifier_v12\", 0.80),\n          (\"large2\", \"classifier_large2\", $TH)]|" scripts/eval_community.py
grep -q classifier_large2 scripts/eval_ethicsai.py
grep -q classifier_large2 scripts/eval_community.py
echo "[3/5] kosbi strict $(date +%H:%M)"
python scripts/eval_kosbi_strict.py classifier_v7mix:0.75 classifier_v12:0.8 classifier_large:0.7 classifier_large2:$TH > $O/kosbi_strict_large2.log 2>&1
echo "[4/5] ethicsai half $(date +%H:%M)"
python scripts/eval_ethicsai.py --half > $O/ethicsai_half_run.out 2>&1
cp $O/ethicsai_half_run.out $O/ethicsai_half.log
echo "[5/5] community $(date +%H:%M)"
python scripts/eval_community.py data/community/커뮤니티_시험세트_판정.xlsx > $O/community_run.out 2>&1
cp $O/community_run.out $O/community.log
echo "끝 $(date +%H:%M)"
