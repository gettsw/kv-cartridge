echo "login shell: data soft=$(ulimit -d) hard=$(ulimit -Hd) (KB)"
grep -i "data" /proc/self/limits
grep -rhiE "^[^#]*(data|[[:space:]]as[[:space:]])" /etc/security/limits.conf /etc/security/limits.d/ 2>/dev/null | head -5
