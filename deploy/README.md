# Deploy on AWS EC2 (issue #37)

Nothing secret lives in this folder or the repo (no `.pem`, tokens or weights).

## 1. Create the instance (AWS console)
- Ubuntu 24.04 LTS, **t3.large** (8 GB RAM), 30 GB gp3 disk, your SSH key pair.
- Security group inbound: 22 from **My IP** only; 80 and 443 from anywhere.
- Note the public IPv4 (better: allocate an Elastic IP so it survives restarts).

## 2. Free domain
duckdns.org → sign in → add e.g. `dermaguard` → set its IP to the instance's public IP.

## 3. On your laptop: code + weights to the server
```bash
chmod 400 ~/Downloads/dermaguard.pem
ssh -i ~/Downloads/dermaguard.pem ubuntu@<IP> 'git clone https://github.com/piyushgargog/agentic-dermaguard.git'
#   (private repo: use a fine-grained read-only token when git asks for a password; never save it in the repo)
for run in effb0_s42 convnext_t_s42 effb3_s42; do
  ssh -i ~/Downloads/dermaguard.pem ubuntu@<IP> "mkdir -p agentic-dermaguard/runs/$run"
  scp -i ~/Downloads/dermaguard.pem <local>/runs/$run/model.pt <local>/runs/$run/model.sha256 \
      ubuntu@<IP>:agentic-dermaguard/runs/$run/
done
```
Weights come from Drive `dermaguard/runs/<run>/` (download `model.pt` + `model.sha256`).

## 4. On the server
```bash
ssh -i ~/Downloads/dermaguard.pem ubuntu@<IP>
cd agentic-dermaguard && git checkout main && git pull
DOMAIN=dermaguard.duckdns.org bash deploy/setup_ec2.sh
```
The script checks every `model.pt` against its `model.sha256`, builds the CPU image, runs it on
127.0.0.1:8000 (`--restart unless-stopped`, weights mounted read-only) and puts Caddy (auto HTTPS) in front.

## Update after a new merge
```bash
cd agentic-dermaguard && git pull && sudo docker build -t dermaguard . \
  && sudo docker rm -f dermaguard && sudo docker run -d --name dermaguard --restart unless-stopped \
     -p 127.0.0.1:8000:8000 -v "$PWD/runs:/app/runs:ro" -v "$PWD/reports:/app/reports:ro" -v "$PWD/outputs:/app/outputs" dermaguard
```

The audit chain is written inside the container (`/app/outputs/audit/web_audit.jsonl`); add
`-v "$PWD/outputs:/app/outputs"` to keep it across container restarts.

## Checks
- `curl -fsS http://127.0.0.1:8000/api/health` on the server; `/api/info` must list 3 models
  (effb0, convnext_t, effb3) and `/api/audit` must report `"ok": true`
- `sudo docker logs -f dermaguard`, `sudo journalctl -u caddy -f`
