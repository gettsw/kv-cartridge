J=${1:-1336278}
sed -n '/## Gate 1/,/## Gate 4/p' ~/kvc-bigmodels/kvc_bigmodels_${J}.log | grep -vE '^\s*$' | head -40
