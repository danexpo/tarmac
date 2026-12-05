# Tarmac in Docker

Run the Tarmac **coordinator** in a container, with optional **Prometheus + Grafana**
and a pre-provisioned fleet dashboard. GPU nodes keep running the native
`tarmac agent` binary on bare metal (Linux, macOS, Windows) so they can probe
GPUs and launch engines directly; they join the containerized coordinator over the LAN.

| Port | Service | Notes |
|------|---------|-------|
| `8092` | API + control plane | OpenAI/Anthropic clients and agents connect here |
| `8099` | Live dashboard + Prometheus `/metrics` | Read-only without an admin key |
| `9090` | Prometheus (`monitoring` profile) | Bound to `127.0.0.1` by default |
| `3000` | Grafana (`monitoring` profile) | "Tarmac Fleet" dashboard is the home page |

Needs Docker Engine with Compose v2.23 or newer. Run every command below from `examples/docker/`.

## 1. Build the image and generate config

```bash
cd examples/docker
docker compose build

# Run the container as your own user so it can read the 0600 key files.
printf 'TARMAC_UID=%s\nTARMAC_GID=%s\n' "$(id -u)" "$(id -g)" > .env

# Generate coordinator.yaml + 0600 keys (the binary inside the image does the work).
mkdir -p config secrets state
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work" \
  tarmac:dev init --mode coordinator --dir /work/config

# Split keys out of config/ (mounted separately, read-only). The empty
# config/secrets and config/state directories stay as mount points.
mv config/secrets/*.key secrets/
mkdir -p config/state
```

Then edit `config/coordinator.yaml` to add your models (see `../coordinator.yaml` and `../recipes/`).
The generated file uses `./secrets/...` and `./state`, which resolve to the mounted directories.
If you already have a Tarmac setup, copy its `coordinator.yaml` into `config/` and its keys into `secrets/` instead.

## 2. Start the stack

```bash
docker compose up -d                          # coordinator only
docker compose --profile monitoring up -d     # + Prometheus and Grafana

docker compose ps                             # coordinator should show (healthy)
curl -s http://localhost:8092/health          # {"status":"ok"}
curl -s http://localhost:8099/metrics | head  # Prometheus text
```

- Dashboard: `http://<docker-host>:8099/`
- Grafana: `http://<docker-host>:3000/`, user `admin`. Set `GRAFANA_ADMIN_PASSWORD=...` in `.env` before the first start (default `change-me`).
- Hot-reload `coordinator.yaml` with no dropped streams: `docker compose kill -s HUP tarmac-coordinator`
- Logs: `docker compose logs -f tarmac-coordinator`

Optional `.env` settings: `TARMAC_VERSION`, `TZ`, `TARMAC_STATS_ADDR=127.0.0.1` (keep the dashboard and `/metrics` off the LAN),
`GRAFANA_ADDR`, `PROMETHEUS_ADDR`, `PROMETHEUS_RETENTION` (default `30d`).

## 3. Attach bare-metal GPU agents

Every agent needs the coordinator's `secrets/cluster.key`. Copy it over a private channel
(for example `scp`), keep it `0600`, and allow inbound `8190` on each GPU node from the Docker host only.
The coordinator dials agents at their `--data-addr`, so use an address the Docker host can reach.

On each GPU node, scaffold a recipe and then start the agent (the `init` output prints the exact command):

```bash
tarmac init --mode agent --node <node-id> --coordinator-url http://<docker-host>:8092
# replace the generated placeholder with the coordinator's key:
scp <docker-host>:<path>/examples/docker/secrets/cluster.key ./tarmac-config/secrets/cluster.key
```

**Linux** (CUDA / ROCm / Arc). See `../systemd/tarmac-agent.service` for a unit file.

```bash
tarmac agent --node node-cuda --coordinator http://<docker-host>:8092 \
  --cluster-key ./tarmac-config/secrets/cluster.key --recipes ./tarmac-config/recipes \
  --listen 0.0.0.0:8190 --data-addr http://<this-node-ip>:8190
```

**macOS, Apple Silicon** (Mac Studio, MacBook Pro): install the `tarmac-darwin-arm64` release binary as
`/opt/homebrew/bin/tarmac`, then load the LaunchAgent in `../launchd/com.tarmac.agent.plist`
(the file explains the `launchctl` steps).

**Windows gaming PC**: put `tarmac-windows-amd64.exe` in `C:\tarmac\`, then from an elevated PowerShell:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
cd C:\tarmac
.\tarmac-windows-amd64.exe init --mode agent --dir C:\tarmac\tarmac-config --node gaming-pc --coordinator-url http://<docker-host>:8092
# copy the coordinator's secrets\cluster.key into C:\tarmac\tarmac-config\secrets\, edit the recipe, then:
.\install-service.ps1 -Node gaming-pc -Coordinator http://<docker-host>:8092
```

The agent runs as a hidden Scheduled Task (`tarmac-agent`) that starts with Windows, as your user by default
(`-RunAs System` is also available). `-DataAddr` defaults to this PC's LAN IPv4. Use `-Action Status` / `Stop` / `Uninstall` later.

**macOS / any node, exact agent init command** (also used by the LaunchAgent):

```bash
tarmac init --mode agent --dir ~/tarmac-config --node mac-studio --coordinator-url http://<docker-host>:8092
```

Set the Steam launch options of a game to `"C:\tarmac\steam-lease.bat" %command%` so Tarmac
frees the GPUs while you play and hands them back on exit. Both scripts are in `../windows/`.

Check the fleet with `TARMAC_URL=http://<docker-host>:8092 TARMAC_KEY_FILE=secrets/admin.key tarmac status`,
or open the dashboard on `:8099`.

## Grafana dashboard without this stack

`../grafana/tarmac-fleet-dashboard.json` imports into any Grafana 10.4+ (Dashboards, New, Import). Pick a
Prometheus data source that scrapes `http://<coordinator>:8099/metrics`. Use the `Node` selector to filter.
Prometheus can also scrape `:8092/v1/tarmac/metrics` with an admin key as a bearer token.

## Security notes

- The coordinator container runs as a non-root user with a read-only root filesystem, no Linux capabilities and `no-new-privileges`.
  Config and keys are mounted read-only; only `./state` is writable.
- Never commit `secrets/` or `.env`. Rotating keys (`tarmac init --force`) means every agent and client needs the new ones.
- Put a TLS reverse proxy in front of `:8092` and `:8099` if they are reachable from an untrusted network.
