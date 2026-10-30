#!/usr/bin/env bash
# One-time setup on a fresh Ubuntu 24.04 EC2 instance. Run from the repo root on the server:
#   DOMAIN=dermaguard.duckdns.org bash deploy/setup_ec2.sh
# Model weights must already be in runs/<run>/model.pt (scp them; they are not in git).
set -euo pipefail
: "${DOMAIN:?set DOMAIN, e.g. DOMAIN=dermaguard.duckdns.org}"

sudo apt-get update
sudo apt-get install -y docker.io caddy git
sudo usermod -aG docker "$USER"

echo "== verifying model weights"
for run in effb0_s42 convnext_t_s42 effb3_s42; do
  f="runs/$run/model.pt"
  [ -f "$f" ] || { echo "skip $run (no model.pt)"; continue; }
  want=$(cut -c1-64 "runs/$run/model.sha256")
  got=$(sha256sum "$f" | cut -c1-64)
  [ "$want" = "$got" ] && echo "OK  $run $got" || { echo "SHA MISMATCH $run"; exit 1; }
done

echo "== building and starting the app"
sudo docker build -t dermaguard .
sudo docker rm -f dermaguard 2>/dev/null || true
mkdir -p outputs/audit  # audit chain persists across restarts (owned by the host user, uid 1000)
sudo docker run -d --name dermaguard --restart unless-stopped \
  -p 127.0.0.1:8000:8000 -v "$PWD/runs:/app/runs:ro" -v "$PWD/reports:/app/reports:ro" -v "$PWD/outputs:/app/outputs" dermaguard

echo "== HTTPS via Caddy for $DOMAIN"
sudo sed "s/{\$DOMAIN}/$DOMAIN/" deploy/Caddyfile | sudo tee /etc/caddy/Caddyfile >/dev/null
sudo systemctl restart caddy

echo "== waiting for health check"
for i in $(seq 1 30); do
  curl -fsS http://127.0.0.1:8000/api/health && break || sleep 5
done
echo
echo "Live at https://$DOMAIN (Caddy fetches the certificate on the first request)"
