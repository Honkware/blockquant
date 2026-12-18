# Deploying on an Oracle Cloud VM

The Compose stack runs unchanged on x86 or Ampere (arm64) OCI instances (1 OCPU / 6 GB RAM is enough). Images are multi-arch and GPU work runs on Colab or RunPod.

## Host setup

On Ubuntu 22.04/24.04:

```sh
sudo apt-get update && sudo apt-get install -y ca-certificates curl git
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker "$USER"   # log out and back in
```

Allow inbound TCP `80` and `443` in both the OCI security list/NSG (`0.0.0.0/0`) and the instance firewall (Oracle images reject non-SSH traffic by default):

```sh
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT
sudo netfilter-persistent save
```

Point a DNS A record (for example `bq.example.com`) at the instance IP.

## Configure and start

```sh
git clone https://github.com/Honkware/blockquant && cd blockquant
cp .env.example .env
```

Set `BLOCKQUANT_API_TOKEN`, `BLOCKQUANT_ADMIN_TOKEN` (e.g. `openssl rand -hex 32`), `HF_TOKEN`, `HF_ORG`, `BLOCKQUANT_CHECKPOINT_REPO`, `CADDY_DOMAIN`, the Discord vars, and `BLOCKQUANT_COLAB_TRANSPORT=cli`. Then start and sign in to Colab once:

```sh
docker compose up -d --build
docker compose exec -it api colab --auth oauth2 usage
curl -s https://$CADDY_DOMAIN/api/v1/health
```

## First job and updates

```sh
export BLOCKQUANT_API_URL=https://bq.example.com
export BLOCKQUANT_API_TOKEN=... BLOCKQUANT_ADMIN_TOKEN=...
bq quote Qwen/Qwen3-8B --variants 4.0 --provider colab
bq jobs create Qwen/Qwen3-8B --variants 4.0 --provider colab --auto-start
bq jobs events <job_id>
```

Verify `docker compose exec api colab usage` prints `Active assignments: 0`. Update with:

```sh
git pull && docker compose up -d --build
```

SQLite state, Caddy certificates, and the Colab sign-in live in named volumes and persist across rebuilds.
