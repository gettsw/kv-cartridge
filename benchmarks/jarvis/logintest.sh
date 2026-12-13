module load python/3.11.10
unset PYTHONHOME
source ~/exp7-env/bin/activate
pip install -q "cryptography>=42" "fastapi>=0.110" "uvicorn>=0.29" "httpx>=0.27" pytest pysqlite3-binary 2>&1 | tail -2
cat > "$(python -c 'import site; print(site.getsitepackages()[0])')/sitecustomize.py" <<'EOF'
import sys
try:
    import _sqlite3  # noqa: F401
except ImportError:
    import pysqlite3, pysqlite3.dbapi2
    sys.modules["sqlite3"], sys.modules["sqlite3.dbapi2"] = pysqlite3, pysqlite3.dbapi2
EOF
python -c "import sqlite3; print('sqlite', sqlite3.sqlite_version)"
cd ~/kvc-bigmodels
python -m pytest tests -q -p no:cacheprovider > /tmp/kvc_pytest.log 2>&1; echo "pytest exit $?"; tail -3 /tmp/kvc_pytest.log
python benchmarks/eval_operator_runtime.py --selftest 2>&1 | tail -2
