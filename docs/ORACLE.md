# Deploying on an Oracle Cloud VM

The Compose stack runs unchanged on an OCI instance, x86 or Ampere (arm64): every image it builds or pulls is multi-arch, and the GPU work happens on Colab or RunPod, never on the VM. 1 OCPU and 6 GB RAM is plenty.

## 1. Host prerequisites

On Ubuntu 22.04/24.04:

```bash
sudo apt-get update && sudo apt-get install -y ca-certificates curl git
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker "$USER"   # log out and back in
```

Open 80 and 443 in two places, or Caddy cannot get a certificate:

1. In the OCI console, the subnet's security list (or the instance's NSG): ingress TCP 80 and 443 from `0.0.0.0/0`.
2. On the instance itself. Oracle's Ubuntu images ship iptables rules that reject everything but SSH:

```bash
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT
sudo netfilter-persistent save
```

Point a DNS A record (for example `bq.example.com`) at the instance's public IP.

## 2. Configure and start

```bash
git clone https://github.com/Honkware/blockquant && cd blockquant
cp .env.example .env
```

In `.env`, set at least `BLOCKQUANT_API_TOKEN`, `BLOCKQUANT_ADMIN_TOKEN`, `HF_TOKEN`, `HF_ORG`, `BLOCKQUANT_CHECKPOINT_REPO`, `CADDY_DOMAIN`, the Discord values, and:

```bash
BLOCKQUANT_COLAB_TRANSPORT=cli
```

Tokens can be any long random string (`openssl rand -hex 32`). Then:

```bash
docker compose up -d --build
docker compose exec -it api colab --auth oauth2 usage   # one-time Colab sign-in
curl -s https://$CADDY_DOMAIN/api/v1/health
```

## 3. First job

From any machine with the `bq` CLI (`pip install -e ./backend`):

```bash
export BLOCKQUANT_API_URL=https://bq.example.com
export BLOCKQUANT_API_TOKEN=... BLOCKQUANT_ADMIN_TOKEN=...
bq quote Qwen/Qwen3-8B --variants 4.0 --provider colab
bq jobs create Qwen/Qwen3-8B --variants 4.0 --provider colab --auto-start
bq jobs events <job_id>
```

Afterwards, `docker compose exec api colab usage` should report `Active assignments: 0`.

## Updating

```bash
git pull && docker compose up -d --build
```

The SQLite database, Caddy certificates and the Colab sign-in live in named volumes and survive rebuilds.
